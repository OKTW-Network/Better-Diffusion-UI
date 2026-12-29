"""Quantized safetensors (`comfy_quant`, Unsloth/torchao) and GGUF: grouping, dequantization, and QuantLinear.

comfy-kitchen decodes the packed formats and runs INT8 / W3-W6A8 layers in one kernel on NVIDIA and AMD. The regular
Hadamard rotation is modified from its eager backend (Apache-2.0, Copyright (c) 2025 Comfy Org; see
THIRD_PARTY_NOTICES.md).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import comfy_kitchen as ck
import torch
import torch.nn.functional as F
from comfy_kitchen.backends import eager
from comfy_kitchen.backends.eager.svdquant import (
    _GELU_UNSIGNED_SHIFT,
    _INT4_GROUP_SIZE,
    _TILE_PACKED_BLOCK_N,
    _tile_packed_lora_up_to_natural,
    _tile_packed_scales_to_natural,
    _tile_packed_weight_to_row_major,
    _unpack_int4_row_major,
    _unpack_uint4_row_major,
)
from comfy_kitchen.backends.eager.w4a8_int8 import _dequant_int4_grouped_to_int8
from gguf import GGML_QUANT_SIZES
from torch.utils._pytree import tree_map

from .. import kitchen
from . import gguf_blocks

_FP8 = {"float8_e4m3fn": torch.float8_e4m3fn, "float8_e5m2": torch.float8_e5m2}
_GROUPED_BITS = {"w3a8_int8": 3, "asym_w4a8_int8": 4, "w5a8_int8": 5, "w6a8_int8": 6}
# Elements per block scale along K
_BLOCK_SCALED = {"mxfp8": 32, "nvfp4": 16}
_SUPPORTED = (
    *_FP8,
    "int8_tensorwise",
    "convrot_w4a4",
    *_GROUPED_BITS,
    *_BLOCK_SCALED,
    "awq_w4a16",
    "svdquant_w4a4",
    "gguf",
)
_TENSOR_KEYS = (
    "weight",
    "weight_scale",
    "weight_zero",
    "weight_zero_point",
    "weight_s_rel",
    "weight_s_channel",
    "weight_codebook",
    "weight_scale_2",
    "weight_correction",
    "proj_down",
    "proj_up",
    "smooth_factor",
    "pre_quant_scale",
    "weight_columns",
)
_SIDE_KEYS = (*_TENSOR_KEYS[1:], "input_scale")
# comfy-kitchen's state_dict_tensors() prefixes these side tensors with `weight_`
_SIDE_ALIASES = {
    "weight_zeros": "weight_zero",
    "weight_proj_down": "proj_down",
    "weight_proj_up": "proj_up",
    "weight_smooth_factor": "smooth_factor",
}
_STRAY_SUFFIXES = (
    ".weight_scale",
    ".scale_weight",
    ".weight_zero_point",
    ".weight_zero",
    ".proj_down",
    *(f".{a}" for a in _SIDE_ALIASES),
)
# Per-output-row tensors that a row split (fused qkv chunk) must slice; scalars and codebooks are shared
_ROW_KEYS = (
    "weight",
    "weight_scale",
    "weight_zero",
    "weight_zero_point",
    "weight_s_rel",
    "weight_s_channel",
    "weight_correction",
    "proj_up",
)
# Unsloth prequantized files: torchao tensor subclasses saved as <layer>._weight_<field>
_TORCHAO_FORMATS = {"Float8Tensor": "float8_e4m3fn", "Int8Tensor": "int8_tensorwise"}
_H4 = ((1, 1, 1, -1), (1, 1, -1, 1), (1, -1, 1, 1), (-1, 1, 1, 1))
_HADAMARD: dict[tuple[int, torch.device, torch.dtype], torch.Tensor] = {}


def _option(conf: dict[str, Any], key: str, default: Any) -> Any:
    params = conf.get("params")
    return conf.get(key, params.get(key, default) if isinstance(params, dict) else default)


def _hadamard(size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Normalized regular Hadamard (ConvRot): Kronecker power of H4; symmetric and its own inverse."""
    # Cached: building it copies host->device, which syncs the stream on every layer forward
    key = (size, device, dtype)
    if key not in _HADAMARD:
        h4 = torch.tensor(_H4, dtype=torch.float32, device=device)
        h = h4
        while h.shape[0] < size:
            h = torch.kron(h, h4)
        _HADAMARD[key] = (h / size**0.5).to(dtype)
    return _HADAMARD[key]


def _unrotate(w: torch.Tensor, group: int, dtype: torch.dtype) -> torch.Tensor:
    # In the target dtype: an fp32 matmul here doubled the layer time, for error below int8's own
    n, k = w.shape
    return (w.to(dtype).view(n, k // group, group) @ _hadamard(group, w.device, dtype)).view(n, k)


def _fp8_mm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """fp32 a @ b.T; unit tensorwise scales because ROCm and pre-12.9 CUDA reject rowwise ones."""
    one = torch.ones((), device=a.device)
    return torch._scaled_mm(a, b.t(), scale_a=one, scale_b=one, out_dtype=torch.float32)


def _scale_tiles(n: int, cols: int) -> tuple[int, int]:
    """Row and column tiles of an [n, cols] block-scale matrix in cuBLAS's layout, padded to 128 x 4 tiles."""
    return -(-n // 128), -(-cols // 4)


def _rotation(fmt: str, conf: dict[str, Any]) -> int | None:
    rotated = fmt == "convrot_w4a4" or fmt in _GROUPED_BITS or _option(conf, "convrot", False)
    return int(_option(conf, "convrot_groupsize", 256)) if rotated else None


def _grouped_args(conf: dict[str, Any], t: dict[str, torch.Tensor]) -> dict[str, Any]:
    """Arguments that comfy-kitchen's W3-W6A8 decoder and linear share."""
    codebook = t.get("weight_codebook")
    return {
        "qdata": t["weight"],
        "s_rel": t["weight_s_rel"],
        "s_channel": t["weight_s_channel"].float().view(-1),
        "codebook": None if codebook is None else codebook.float(),
        "correction": t.get("weight_correction"),
        "group_size": int(_option(conf, "group_size", 16)),
        "convrot_groupsize": int(_option(conf, "convrot_groupsize", 256)),
    }


def _int8_grid(fmt: str, conf: dict[str, Any], t: dict[str, torch.Tensor]) -> torch.Tensor:
    """[N, K] INT8 weight before its per-row or per-tensor scale, still rotated."""
    q = t["weight"]
    if fmt == "convrot_w4a4":
        return _unpack_int4_row_major(q)
    if fmt in _GROUPED_BITS:
        return _dequant_int4_grouped_to_int8(
            q, t["weight_s_rel"], t.get("weight_codebook"), int(_option(conf, "group_size", 16))
        )
    return q


def _row_dim(fmt: str, key: str) -> int:
    if key in ("weight_correction", "weight_zero"):
        return 1
    if key == "weight_scale" and fmt in ("awq_w4a16", "svdquant_w4a4"):
        return 1
    return 0


def _unpack_svdquant_tiles(tensors: dict[str, torch.Tensor]) -> None:
    tensors["weight"] = _tile_packed_weight_to_row_major(tensors["weight"])
    tensors["weight_scale"] = _tile_packed_scales_to_natural(tensors["weight_scale"])
    tensors["proj_up"] = _tile_packed_lora_up_to_natural(tensors["proj_up"])


def _dequant_svdquant_residual(t: dict[str, torch.Tensor], dtype: torch.dtype) -> torch.Tensor:
    wgt = _tile_packed_weight_to_row_major(t["weight"])
    wscales = _tile_packed_scales_to_natural(t["weight_scale"])
    n, cols = wgt.shape
    k = cols * 2
    w_int = _unpack_int4_row_major(wgt).to(dtype).view(n, k // _INT4_GROUP_SIZE, _INT4_GROUP_SIZE)
    return (w_int * wscales.to(dtype).t().unsqueeze(-1)).view(n, k)


def _gguf_shape(conf: dict[str, Any], q: torch.Tensor) -> tuple[int, ...]:
    """Shape of a GGUF tensor stored as [..., bytes of whole blocks]."""
    block, block_bytes = GGML_QUANT_SIZES[conf["kind"]]
    return conf["reshaped"] or (*q.shape[:-1], q.shape[-1] // block_bytes * block)


def dequantize(fmt: str, conf: dict[str, Any], t: dict[str, torch.Tensor], dtype: torch.dtype) -> torch.Tensor:
    """Rebuild the dense [N, K] weight of one quantized layer."""
    kernels = eager if torch.compiler.is_compiling() else ck  # torch.compile can trace only the PyTorch versions
    q, scale, rotation = t["weight"], t.get("weight_scale"), _rotation(fmt, conf)
    if fmt == "gguf":
        blocks = q.reshape(-1, GGML_QUANT_SIZES[conf["kind"]][1])
        codebook = (t["weight_codebook"],) if "weight_codebook" in t else ()
        w = gguf_blocks.DECODERS[conf["kind"]](blocks, *codebook).reshape(_gguf_shape(conf, q))
        if (columns := t.get("weight_columns")) is not None:
            w = w[:, columns]
    elif fmt == "awq_w4a16":
        group = int(_option(conf, "group_size", 64))
        n, cols = q.shape
        k = cols * 2
        w_uint = _unpack_uint4_row_major(q).to(dtype).view(n, k // group, group)
        w = ((w_uint - 8.0) * scale.to(dtype).t().unsqueeze(-1) + t["weight_zero"].to(dtype).t().unsqueeze(-1)).view(
            n, k
        )
    elif fmt == "svdquant_w4a4":
        w_res = _dequant_svdquant_residual(t, torch.float32) / t["smooth_factor"].float().view(1, -1)
        w = w_res + _tile_packed_lora_up_to_natural(t["proj_up"]).float() @ t["proj_down"].float().t()
    elif fmt in _GROUPED_BITS:
        w = kernels.dequantize_w4a8_int8_weight(**_grouped_args(conf, t), output_dtype=dtype)
    elif fmt == "convrot_w4a4" and not torch.compiler.is_compiling():  # its PyTorch version rotates in slower fp32
        w = ck.dequantize_convrot_w4a4_weight(q, scale.float().view(-1), rotation, output_dtype=dtype)
    elif fmt == "mxfp8":
        w = kernels.dequantize_mxfp8(q, scale.view(torch.float8_e8m0fnu), dtype)
    elif fmt == "nvfp4":
        w = kernels.dequantize_nvfp4(q.view(torch.uint8), t["weight_scale_2"].float(), scale, dtype)
    elif (
        fmt in _FP8
        and not rotation
        and scale is not None
        and scale.numel() == 1
        and kitchen.accelerates("dequantize_per_tensor_fp8", q.device)
    ):
        w = ck.dequantize_per_tensor_fp8(q, scale.float(), dtype)
    else:
        w = _int8_grid(fmt, conf, t).float()
        if (zero_point := t.get("weight_zero_point")) is not None:
            w = w - zero_point.float().view(-1, 1)
        if scale is not None:
            w = w * scale.float().view(-1, 1)
        if rotation:
            w = _unrotate(w, rotation, dtype)
    if (pre_scale := t.get("pre_quant_scale")) is not None:  # multiplies the input: (x * s) @ W.T == x @ (W * s).T
        w = w * pre_scale.float().view(-1)
    return w.to(dtype)


class QuantWeight:
    """A quantized layer's weight while state dicts are adapted; dense-tensor ops fall back to dequantize()."""

    def __init__(self, layer: str, conf: dict[str, Any], tensors: dict[str, torch.Tensor]) -> None:
        fmt = conf.get("format")
        if fmt not in _SUPPORTED:
            raise ValueError(f"unsupported quantization format {fmt!r} in layer {layer}")
        q = tensors["weight"]
        if fmt in _FP8 and not q.is_floating_point():
            q = tensors["weight"] = q.view(_FP8[fmt])
        if fmt in ("awq_w4a16", "svdquant_w4a4") and q.dtype == torch.uint8:
            q = tensors["weight"] = q.view(torch.int8)
        if (s_rel := tensors.get("weight_s_rel")) is not None and s_rel.dtype == torch.uint8:
            tensors["weight_s_rel"] = s_rel.view(torch.float8_e4m3fn)
        self.layer, self.format, self.conf = layer, fmt, conf
        self.tensors = {k: v for k, v in tensors.items() if k in _TENSOR_KEYS}
        self.shape = torch.Size(self._logical_shape())
        if (zero_point := self.tensors.get("weight_zero_point")) is not None and not zero_point.any():
            del self.tensors["weight_zero_point"]

    def _logical_shape(self) -> tuple[int, ...]:
        q = self.tensors["weight"]
        if self.format == "gguf":
            return _gguf_shape(self.conf, q)
        if self.format == "svdquant_w4a4":
            scale = self.tensors.get("weight_scale")
            proj_down = self.tensors.get("proj_down")
            proj_up = self.tensors.get("proj_up")
            smooth = self.tensors.get("smooth_factor")
            if q.dim() == 4:
                if tuple(q.shape[2:]) != (32, 128):
                    raise ValueError(f"{self.layer}: svdquant_w4a4 has invalid tile-packed shape {tuple(q.shape)}")
                n, k = q.shape[0] * _TILE_PACKED_BLOCK_N, q.shape[1] * _INT4_GROUP_SIZE
                expected_scale = (q.shape[0], q.shape[1], _TILE_PACKED_BLOCK_N)
            elif q.dim() == 2:
                n, cols = q.shape
                k = cols * 2
                if k % _INT4_GROUP_SIZE:
                    raise ValueError(f"{self.layer}: svdquant_w4a4 K={k} must be divisible by {_INT4_GROUP_SIZE}")
                expected_scale = (k // _INT4_GROUP_SIZE, n)
            else:
                raise ValueError(f"quantized weight of {self.layer} must be 2D or 4D, got {tuple(q.shape)}")
            if scale is None or scale.shape != expected_scale:
                raise ValueError(f"{self.layer}: svdquant_w4a4 needs weight_scale of shape {expected_scale}")
            if proj_down is None or proj_down.dim() != 2 or proj_down.shape[0] != k:
                raise ValueError(f"{self.layer}: svdquant_w4a4 needs proj_down of shape [K, R] with K={k}")
            r = proj_down.shape[1]
            tiled = q.dim() == 4 and proj_up is not None and proj_up.dim() == 3
            expected_up = (q.shape[0], r, _TILE_PACKED_BLOCK_N) if tiled else (n, r)
            if proj_up is None or proj_up.shape != expected_up:
                raise ValueError(f"{self.layer}: svdquant_w4a4 needs proj_up of shape {expected_up}")
            if smooth is None or smooth.shape != (k,):
                raise ValueError(f"{self.layer}: svdquant_w4a4 needs smooth_factor of shape ({k},)")
            rotate = False
        elif q.dim() != 2:
            raise ValueError(f"quantized weight of {self.layer} must be 2D, got {tuple(q.shape)}")
        else:
            n, cols = q.shape
            if self.format in _FP8 or self.format == "int8_tensorwise":
                k, rotate = cols, _option(self.conf, "convrot", False)
                scale = self.tensors.get("weight_scale")
                if scale is None and self.format == "int8_tensorwise":
                    raise ValueError(f"{self.layer}: int8_tensorwise needs weight_scale")
                for key in ("weight_scale", "weight_zero_point"):
                    if (t := self.tensors.get(key)) is not None and t.numel() not in (1, n):
                        raise ValueError(f"{self.layer}: {key} must be per-tensor or per-row, got {tuple(t.shape)}")
            elif self.format == "convrot_w4a4":
                k, rotate = cols * 2, True
            elif self.format == "awq_w4a16":
                k, rotate = cols * 2, False
                group = int(_option(self.conf, "group_size", 64))
                if group <= 0 or k % group:
                    raise ValueError(f"{self.layer}: awq_w4a16 K={k} must be divisible by group_size={group}")
                for key in ("weight_scale", "weight_zero"):
                    if (t := self.tensors.get(key)) is None or t.shape != (k // group, n):
                        raise ValueError(f"{self.layer}: awq_w4a16 needs {key} of shape {(k // group, n)}")
            elif self.format in _BLOCK_SCALED:
                k, rotate = cols * (2 if self.format == "nvfp4" else 1), False
                rt, ct = _scale_tiles(n, k // _BLOCK_SCALED[self.format])
                scale = self.tensors.get("weight_scale")
                if k % _BLOCK_SCALED[self.format] or scale is None or scale.numel() != rt * ct * 512:
                    raise ValueError(
                        f"{self.layer}: {self.format} needs weight_scale in cuBLAS's tiled block-scale layout"
                    )
                if self.format == "nvfp4" and "weight_scale_2" not in self.tensors:
                    raise ValueError(f"{self.layer}: nvfp4 needs weight_scale_2")
            else:
                bits = _GROUPED_BITS[self.format]
                s_rel, s_channel = self.tensors.get("weight_s_rel"), self.tensors.get("weight_s_channel")
                if s_rel is None or s_channel is None or s_rel.dim() != 2 or s_rel.shape[0] != n:
                    raise ValueError(
                        f"{self.layer}: {self.format} needs weight_s_rel [N, K/G] and weight_s_channel [N]"
                    )
                k = s_rel.shape[1] * int(_option(self.conf, "group_size", 16))
                if k * bits != cols * 8 or (bits == 3 and "weight_codebook" not in self.tensors):
                    raise ValueError(f"{self.layer}: packed width {cols} does not match K={k} at {bits} bits")
                correction = self.tensors.get("weight_correction")
                if correction is not None and correction.shape != (s_rel.shape[1], n):
                    raise ValueError(f"{self.layer}: weight_correction must be [K/G, N], got {tuple(correction.shape)}")
                rotate = True
        if rotate:
            group = int(_option(self.conf, "convrot_groupsize", 256))
            if group < 4 or group & (group - 1) or group.bit_length() % 2 == 0 or k % group:
                raise ValueError(f"{self.layer}: rotation group {group} must be a power of 4 dividing K={k}")
        if (pre_scale := self.tensors.get("pre_quant_scale")) is not None and pre_scale.numel() not in (1, k):
            raise ValueError(f"{self.layer}: pre_quant_scale must be a scalar or [K], got {tuple(pre_scale.shape)}")
        return n, k

    def dequantize(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return dequantize(self.format, self.conf, self.tensors, dtype)

    def chunk(self, chunks: int, dim: int = 0) -> tuple[Any, ...]:
        """Split output rows (fused qkv) without dequantizing."""
        # tiled scales split only at 128-row boundaries, and reshaped GGUF rows are not whole blocks
        tensors, tiled = dict(self.tensors), self.format in _BLOCK_SCALED
        if dim != 0 or (tiled and self.shape[0] % (128 * chunks)) or self.conf.get("reshaped"):
            return self.dequantize().chunk(chunks, dim)
        if self.format == "svdquant_w4a4" and tensors["weight"].dim() == 4:
            if self.shape[0] % (_TILE_PACKED_BLOCK_N * chunks) == 0:
                parts = [dict(tensors) for _ in range(chunks)]
                for key in ("weight", "weight_scale", "proj_up"):
                    for part, piece in zip(parts, tensors[key].chunk(chunks, 0)):
                        part[key] = piece
                return tuple(QuantWeight(self.layer, self.conf, p) for p in parts)
            _unpack_svdquant_tiles(tensors)
        if tiled:
            tensors["weight_scale"] = tensors["weight_scale"].reshape(self.shape[0], -1)
        parts = [dict(tensors) for _ in range(chunks)]
        for key in _ROW_KEYS:
            rows = _row_dim(self.format, key)
            if (t := tensors.get(key)) is not None and t.dim() > rows and t.shape[rows] == self.shape[0]:
                for part, piece in zip(parts, t.chunk(chunks, rows)):
                    part[key] = piece
        return tuple(QuantWeight(self.layer, self.conf, p) for p in parts)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)
        return getattr(self.dequantize(), name)

    def __getitem__(self, index: Any) -> torch.Tensor:
        return self.dequantize()[index]

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        if func is torch.chunk:
            return args[0].chunk(*args[1:], **(kwargs or {}))
        dense = lambda a: a.dequantize() if isinstance(a, QuantWeight) else a
        return func(*tree_map(dense, args), **tree_map(dense, kwargs or {}))


class QuantLinear(torch.nn.Linear):
    """Linear layer that keeps quantized storage and dequantizes its weight on each forward.

    A Linear subclass so peft wraps it with LoRA and group offload treats it as a leaf layer.
    """

    def __init__(
        self,
        qw: QuantWeight,
        dtype: torch.dtype,
        bias: torch.nn.Parameter | None,
        shape: tuple[int, int] | None = None,
    ) -> None:
        torch.nn.Module.__init__(self)  # nn.Linear.__init__ would allocate a dense weight
        self.format, self.conf, self.dtype = qw.format, qw.conf, dtype
        self.out_features, self.in_features = shape or qw.shape
        tensors = dict(qw.tensors)
        # HIP's scaled_mm_svdquant_w4a4 only supports 2D natural layout
        if self.format == "svdquant_w4a4" and torch.version.hip and tensors["weight"].dim() == 4:
            _unpack_svdquant_tiles(tensors)
        if self.format in ("awq_w4a16", "svdquant_w4a4") and dtype in (torch.float16, torch.bfloat16):
            for key in ("weight_scale", "weight_zero", "proj_down", "proj_up", "smooth_factor"):
                if key in tensors and tensors[key].is_floating_point() and tensors[key].dtype != dtype:
                    tensors[key] = tensors[key].to(dtype)
        q = tensors["weight"]
        self._fp8 = q.dtype if q.is_floating_point() else None
        # Non-floating parameter: offload hooks move it like a weight, and model.dtype lookups skip it
        self.qweight = torch.nn.Parameter(q.view(torch.int8) if self._fp8 else q, requires_grad=False)
        for key, tensor in tensors.items():
            if key != "weight":
                self.register_buffer(key, tensor)
        shift_bias = None
        if self.format == "svdquant_w4a4" and _option(self.conf, "act_unsigned", False):
            w_res = _dequant_svdquant_residual(tensors, torch.float32)
            shift_bias = (w_res * (_GELU_UNSIGNED_SHIFT / tensors["smooth_factor"].float())).sum(1).to(dtype)
        self.register_buffer("_shift_bias", shift_bias)
        self.bias = bias
        self.quant_matmul = False
        # The kernels raise on, or run slower than dense with, other rotation groups
        rotation = _rotation(self.format, self.conf)
        self._fused_op = None
        if self.format == "int8_tensorwise" and rotation in (None, 16, 64, 256):
            self._fused_op = "int8_linear"
        elif self.format in _GROUPED_BITS and rotation == 256:
            self._fused_op = "w4a8_int8_linear"
        elif self.format == "awq_w4a16" and int(_option(self.conf, "group_size", 64)) % 8 == 0:
            self._fused_op = "gemv_awq_w4a16"
        elif self.format == "svdquant_w4a4":
            self._fused_op = "scaled_mm_svdquant_w4a4"

    def _tensors(self) -> dict[str, torch.Tensor]:
        tensors = {k: getattr(self, k) for k in _TENSOR_KEYS[1:] if hasattr(self, k)}
        tensors["weight"] = self.qweight.view(self._fp8) if self._fp8 else self.qweight
        return tensors

    @property
    def weight(self) -> torch.Tensor:
        return dequantize(self.format, self.conf, self._tensors(), self.dtype)[: self.out_features, : self.in_features]

    def _can_fuse(self, device: torch.device) -> bool:
        if not self._fused_op:
            return False
        ops = (
            ("quantize_svdquant_w4a4", "scaled_mm_svdquant_w4a4")
            if self._fused_op == "scaled_mm_svdquant_w4a4"
            else (self._fused_op,)
        )
        return all(kitchen.accelerates(op, device) for op in ops)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.format in ("awq_w4a16", "svdquant_w4a4"):
            fused = (
                self.quant_matmul
                and x.numel() > 0
                and x.dtype == self.dtype
                and self.dtype in (torch.float16, torch.bfloat16)
                and self._can_fuse(x.device)
            )
            if not fused:
                bias = self.bias
                if self._shift_bias is not None:
                    bias = self._shift_bias if bias is None else bias + self._shift_bias
                return F.linear(x, self.weight, bias)
            out = self._svdquant_fused(x) if self.format == "svdquant_w4a4" else self._fused_linear(x)
            y = self.lora_activations(x, out)
            return y if self.bias is None else y + self.bias
        # _int_mm needs more than 16 rows; tiny inputs such as timestep embeddings stay on the dense path
        if not self.quant_matmul or x.numel() // self.in_features <= 16:
            return F.linear(x, self.weight, self.bias)
        y = self.lora_activations(x, self._fused_linear(x) if self._can_fuse(x.device) else self._quant_matmul(x))
        return y if self.bias is None else y + self.bias

    def _svdquant_fused(self, x: torch.Tensor) -> torch.Tensor:
        t = self._tensors()
        act_unsigned = bool(_option(self.conf, "act_unsigned", False))
        x2d = x.reshape(-1, self.in_features).contiguous()
        m = x2d.shape[0]
        x_main = x2d + _GELU_UNSIGNED_SHIFT if act_unsigned else x2d
        lora_x = x2d if act_unsigned else None
        q_x, ascales, lora_act = ck.quantize_svdquant_w4a4(
            x_main, smooth=t["smooth_factor"], lora_down=t["proj_down"], act_unsigned=act_unsigned, lora_x=lora_x
        )
        y = ck.scaled_mm_svdquant_w4a4(
            q_x, t["weight"], ascales, t["weight_scale"], lora_act, t["proj_up"], bias=None, act_unsigned=act_unsigned
        )[:m]
        return y.to(x.dtype).view(*x.shape[:-1], self.out_features)

    def _fused_linear(self, x: torch.Tensor) -> torch.Tensor:
        t = self._tensors()
        if self._fused_op == "gemv_awq_w4a16":
            y = ck.gemv_awq_w4a16(
                x,
                t["weight"],
                t["weight_scale"],
                t["weight_zero"],
                bias=None,
                group_size=int(_option(self.conf, "group_size", 64)),
            )
            return y.to(x.dtype)
        if self._fused_op == "w4a8_int8_linear":
            return ck.w4a8_int8_linear(x, **_grouped_args(self.conf, t), out_dtype=x.dtype)
        rotation = _rotation(self.format, self.conf)
        scale = t["weight_scale"].float().view(-1)
        # shortcut: on RDNA4, bf16 output picks a kernel for large layers that randomly returns wrong values, so ask for
        # fp32, which is slower; drop once a release has Comfy-Org/comfy-kitchen#380
        out_dtype = torch.float32 if torch.version.hip else x.dtype
        y = ck.int8_linear(x, t["weight"], scale, None, out_dtype, rotation is not None, rotation or 256)
        return y.to(x.dtype)

    def _quant_matmul(self, x: torch.Tensor) -> torch.Tensor:
        t, rotation = self._tensors(), _rotation(self.format, self.conf)
        scale = t.get("weight_s_channel", t.get("weight_scale"))
        rows = x.reshape(-1, self.in_features)
        if rotation:  # W = W' @ H per group and H is symmetric, so x @ W.T == (x @ H) @ W'.T
            rows = (
                rows.view(-1, self.in_features // rotation, rotation) @ _hadamard(rotation, x.device, x.dtype)
            ).view(-1, self.in_features)
        if self._fp8:
            x_scale = rows.abs().amax(1, keepdim=True).float().clamp_min(1e-12) / 448
            xq = (rows.float() / x_scale).to(torch.float8_e4m3fn)
            y = _fp8_mm(xq, self.qweight.view(self._fp8)) * x_scale
        else:
            x_scale = rows.abs().amax(1, keepdim=True).float().clamp_min(1e-12) / 127
            xq = (rows.float() / x_scale).round().clamp(-127, 127).to(torch.int8)
            y = torch._int_mm(xq, _int8_grid(self.format, self.conf, t).t()).float() * x_scale
        if scale is not None:
            y = y * scale.float().view(1, -1)
        return y.to(x.dtype).view(*x.shape[:-1], self.out_features)

    def lora_activations(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """LoRA's subclass adds its deltas here, since the quantized matmuls never read self.weight."""
        return y

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}, format={self.format}"


def wrap_unscaled_fp8(key: str, tensor: Any) -> Any:
    """Wrap an unscaled 2D FP8 weight in QuantWeight so it stays 1 byte per element in memory."""
    if isinstance(tensor, torch.Tensor) and tensor.dtype in _FP8.values() and tensor.dim() == 2:
        fmt = str(tensor.dtype).removeprefix("torch.")
        return QuantWeight(key.removesuffix(".weight"), {"format": fmt}, {"weight": tensor})
    return tensor


def group_quantized_layers(state_dict: dict[str, torch.Tensor], metadata: dict[str, str]) -> dict[str, Any]:
    """Replace each quantized layer's weight + side tensors with one QuantWeight under `<layer>.weight`.

    Recognizes per-layer `comfy_quant` entries, legacy `scaled_fp8` keys and `_quantization_metadata`
    headers, and Unsloth's torchao `<layer>._weight_qdata` files (rotation listed in `unsloth_metadata`).
    """
    layers: dict[str, dict[str, Any]] = {}
    if raw := metadata.get("_quantization_metadata"):
        layers.update(json.loads(raw)["layers"])
    unsloth = json.loads(metadata.get("unsloth_metadata") or "{}")
    if unsloth.get("activation_rotation") not in (None, "convrot_hadamard_v1"):
        raise ValueError(f"unsupported Unsloth rotation {unsloth['activation_rotation']!r}")
    rotated = set(unsloth.get("activation_rotation_fqns", ()))
    for key in [k for k in state_dict if k.endswith("._weight_qdata")]:
        layer = key.removesuffix("._weight_qdata")
        kind = json.loads(metadata.get(f"{layer}.weight", "{}")).get("_type")
        if kind not in _TORCHAO_FORMATS:
            raise ValueError(f"unsupported torchao tensor type {kind!r} in layer {layer}")
        state_dict[f"{layer}.weight"] = state_dict.pop(key)
        for field in ("scale", "zero_point"):
            if (t := state_dict.pop(f"{layer}._weight_{field}", None)) is not None:
                state_dict[f"{layer}.weight_{field}"] = t
        layers[layer] = {"format": _TORCHAO_FORMATS[kind]}
        if layer in rotated:
            layers[layer] |= {"convrot": True, "convrot_groupsize": int(unsloth["activation_rotation_group"])}
    for key in [k for k in state_dict if k == "scaled_fp8" or k.endswith(".scaled_fp8")]:
        del state_dict[key]
        for k in [k for k in state_dict if k.endswith(".scale_weight")]:
            layer = k.removesuffix(".scale_weight")
            state_dict[f"{layer}.weight_scale"] = state_dict.pop(k)
            layers.setdefault(layer, {"format": "float8_e4m3fn"})
        for k in [k for k in state_dict if k.endswith(".scale_input")]:
            del state_dict[k]
    for key in [k for k in state_dict if k.endswith(".comfy_quant")]:
        layers[key.removesuffix(".comfy_quant")] = json.loads(state_dict.pop(key).numpy().tobytes())
    for layer, conf in layers.items():
        tensors = {s: state_dict.pop(f"{layer}.{s}") for s in ("weight", *_SIDE_KEYS) if f"{layer}.{s}" in state_dict}
        for alias, canonical in _SIDE_ALIASES.items():
            if (t := state_dict.pop(f"{layer}.{alias}", None)) is not None:
                tensors.setdefault(canonical, t)
        if "weight" in tensors:
            state_dict[f"{layer}.weight"] = QuantWeight(layer, conf, tensors)
    # Otherwise load_state_dict(strict=False) drops the scales and the raw weights decode to noise
    if stray := [k for k in state_dict if k.endswith(_STRAY_SUFFIXES)]:
        raise ValueError(f"unrecognized quantization format: {stray[0]} has no comfy_quant / torchao marker")
    return state_dict


def enable_quant_matmul(module: torch.nn.Module, device: str, compiled: bool) -> None:
    """Run QuantLinear layers as W8A8 INT8 / FP8 matmuls where the format and device allow it.

    Layers that torch.compile will not cover need a fused kernel: in plain PyTorch, quantizing the activations costs
    more than the matmul saves.
    """
    fp8_works: dict[torch.dtype, bool] = {}
    dev = torch.device(device)
    for layer in module.modules():
        if not isinstance(layer, QuantLinear):
            continue
        if layer.format in ("awq_w4a16", "svdquant_w4a4"):
            layer.quant_matmul = not compiled and not hasattr(layer, "pre_quant_scale") and layer._can_fuse(dev)
            continue
        if (
            layer.format in ("gguf", *_BLOCK_SCALED)
            or hasattr(layer, "weight_correction")
            or hasattr(layer, "pre_quant_scale")
            or layer.in_features % 16
            or layer.out_features % 16
            or not (compiled or layer._can_fuse(dev))
        ):
            continue
        if fp8 := layer._fp8:
            if fp8 not in fp8_works:
                probe = torch.zeros(16, 16, device=device)
                try:  # FP8 matmul needs RTX 40+ on NVIDIA, RDNA4 on AMD
                    _fp8_mm(probe.to(torch.float8_e4m3fn), probe.to(fp8))
                    fp8_works[fp8] = True
                except (RuntimeError, NotImplementedError, ValueError):
                    fp8_works[fp8] = False
            layer.quant_matmul = fp8_works[fp8]
        else:
            layer.quant_matmul = not hasattr(layer, "weight_zero_point")


def _accepted_shapes(fmt: str, expected: tuple[int, int]) -> tuple[tuple[int, int], ...]:
    if fmt not in _BLOCK_SCALED:
        return (expected,)
    align = _BLOCK_SCALED[fmt]
    return (expected, (-(-expected[0] // align) * align, -(-expected[1] // align) * align))


def install_quantized_layers(
    model: torch.nn.Module,
    state_dict: dict[str, Any],
    dtype_for: Callable[[str], torch.dtype],
    check: Callable[[], None],
) -> set[str]:
    """Swap Linear modules with quantized weights for QuantLinear; dequantize other layers in place.

    Returns the swapped module names. Call before load_state_dict so biases load into QuantLinear.
    """
    swapped: set[str] = set()
    for key in [k for k, v in state_dict.items() if isinstance(v, QuantWeight)]:
        check()
        qw = state_dict.pop(key)
        name = key.removesuffix(".weight")
        try:
            module = model.get_submodule(name)
        except AttributeError:
            continue
        is_linear = isinstance(module, torch.nn.Linear)
        expected = (
            tuple(module.weight.shape)
            if is_linear or (qw.format in _BLOCK_SCALED and module.weight.dim() == 2)
            else None
        )
        if expected is not None and qw.shape not in _accepted_shapes(qw.format, expected):
            raise ValueError(f"{name}: quantized weight is {tuple(qw.shape)}, model expects {expected}")
        if is_linear:
            parent, _, attr = name.rpartition(".")
            setattr(model.get_submodule(parent), attr, QuantLinear(qw, dtype_for(key), module.bias, shape=expected))
            swapped.add(name)
        else:
            w = qw.dequantize(dtype_for(key))
            if expected is not None:
                w = w[: expected[0], : expected[1]]
            state_dict[key] = w.reshape(module.weight.shape)
    return swapped
