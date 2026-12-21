"""Quantized safetensors (`comfy_quant`, Unsloth/torchao): grouping, dequantization, and QuantLinear.

The decoders (bit-plane unpacking, grouped INT3-6 to INT8 grid, int4 nibbles, regular Hadamard rotation,
MXFP8 / NVFP4 block scales in the cuBLAS tiled layout) are modified from the eager backend of Comfy-Org/comfy-kitchen (Apache-2.0, Copyright (c) 2025 Comfy Org;
see THIRD_PARTY_NOTICES.md).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils._pytree import tree_map

_FP8 = {"float8_e4m3fn": torch.float8_e4m3fn, "float8_e5m2": torch.float8_e5m2}
_GROUPED_BITS = {"w3a8_int8": 3, "asym_w4a8_int8": 4, "w5a8_int8": 5, "w6a8_int8": 6}
# Elements per block scale along K
_BLOCK_SCALED = {"mxfp8": 32, "nvfp4": 16}
_SUPPORTED = (*_FP8, "int8_tensorwise", "convrot_w4a4", *_GROUPED_BITS, *_BLOCK_SCALED)
_TENSOR_KEYS = (
    "weight",
    "weight_scale",
    "weight_zero_point",
    "weight_s_rel",
    "weight_s_channel",
    "weight_codebook",
    "weight_scale_2",
    "weight_correction",
    "pre_quant_scale",
)
_SIDE_KEYS = (*_TENSOR_KEYS[1:], "input_scale")
# Per-output-row tensors that a row split (fused qkv chunk) must slice; scalars and codebooks are shared
_ROW_KEYS = ("weight", "weight_scale", "weight_zero_point", "weight_s_rel", "weight_s_channel", "weight_correction")
# Unsloth prequantized files: torchao tensor subclasses saved as <layer>._weight_<field>
_TORCHAO_FORMATS = {"Float8Tensor": "float8_e4m3fn", "Int8Tensor": "int8_tensorwise"}
_H4 = ((1, 1, 1, -1), (1, 1, -1, 1), (1, -1, 1, 1), (-1, 1, 1, 1))
_HADAMARD: dict[tuple[int, torch.device, torch.dtype], torch.Tensor] = {}
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
_E2M1_LUT: dict[torch.device, torch.Tensor] = {}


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


def _unplane(packed: torch.Tensor, width: int) -> torch.Tensor:
    """Bit plane -> codes: column c lives in byte c // (8/width) at bit width * (c % (8/width))."""
    shifts = torch.arange(0, 8, width, device=packed.device, dtype=torch.int32)
    return ((packed.unsqueeze(-1) >> shifts) & ((1 << width) - 1)).flatten(1)


def _grouped_codes(q: torch.Tensor, k: int, bits: int) -> torch.Tensor:
    packed = q.view(torch.uint8).to(torch.int32)
    if bits == 3:
        return _unplane(packed[:, : k // 4], 2) | (_unplane(packed[:, k // 4 :], 1) << 2)
    codes = _unplane(packed[:, : k // 2], 4)
    if bits > 4:
        codes |= _unplane(packed[:, k // 2 :], bits - 4) << 4
    return codes


def _scale_tiles(n: int, cols: int) -> tuple[int, int]:
    """Row and column tiles of an [n, cols] block-scale matrix in cuBLAS's layout, padded to 128 x 4 tiles."""
    return -(-n // 128), -(-cols // 4)


def _untile_scales(s: torch.Tensor, n: int, cols: int) -> torch.Tensor:
    """cuBLAS block-scale layout -> [n, cols]: each 128x4 tile is stored as 32 rows of (4 row groups x 4 cols)."""
    rt, ct = _scale_tiles(n, cols)
    return s.reshape(rt, ct, 32, 4, 4).permute(0, 3, 2, 1, 4).reshape(rt * 128, ct * 4)[:n, :cols]


def _decode_block_scaled(fmt: str, t: dict[str, torch.Tensor]) -> torch.Tensor:
    q = t["weight"]
    if fmt == "mxfp8":
        w = q.float()
        scales = (t["weight_scale"].view(torch.uint8).to(torch.int32) << 23).view(torch.float32)  # E8M0 = 2^(e-127)
    else:
        if q.device not in _E2M1_LUT:
            _E2M1_LUT[q.device] = torch.tensor(_E2M1, device=q.device)
        x = q.view(torch.uint8)
        w = _E2M1_LUT[q.device][torch.stack((x >> 4, x & 0xF), dim=-1).flatten(1).int()]  # high nibble = even column
        scales = t["weight_scale"].float()
    n, k = w.shape
    block = _BLOCK_SCALED[fmt]
    s = _untile_scales(scales, n, k // block)
    return (w.view(n, k // block, block) * s.unsqueeze(-1)).view(n, k)


def _decode(
    fmt: str, conf: dict[str, Any], t: dict[str, torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor | None, int | None]:
    """(fp32 [N, K] weight before its per-row or per-tensor scale, that scale, rotation group).

    Integer-valued unless fp8 or block-scaled.
    """
    q = t["weight"]
    if fmt in _BLOCK_SCALED:
        return _decode_block_scaled(fmt, t), t.get("weight_scale_2"), None
    rotation = int(_option(conf, "convrot_groupsize", 256))
    if fmt in _FP8 or fmt == "int8_tensorwise":
        zero_point = t.get("weight_zero_point")
        w = q.float() if zero_point is None else q.float() - zero_point.float().view(-1, 1)
        return w, t.get("weight_scale"), rotation if _option(conf, "convrot", False) else None
    if fmt == "convrot_w4a4":
        x = q.to(torch.int32)
        nibbles = torch.stack((x & 0xF, (x >> 4) & 0xF), dim=-1).flatten(1)  # low nibble = even column
        return torch.where(nibbles >= 8, nibbles - 16, nibbles).float(), t["weight_scale"], rotation
    bits = _GROUPED_BITS[fmt]
    s_rel = t["weight_s_rel"].float()
    n, groups = s_rel.shape
    group = int(_option(conf, "group_size", 16))
    codes = _grouped_codes(q, groups * group, bits)
    codebook = t.get("weight_codebook")
    values = codebook.float()[codes] if codebook is not None else (codes - (1 << (bits - 1))).float()
    grid = (values.view(n, groups, group) * s_rel.unsqueeze(-1)).round_().clamp_(-127, 127)
    return grid.view(n, groups * group), t["weight_s_channel"], rotation


def dequantize(fmt: str, conf: dict[str, Any], t: dict[str, torch.Tensor], dtype: torch.dtype) -> torch.Tensor:
    """Rebuild the dense [N, K] weight of one quantized layer."""
    w, scale, rotation = _decode(fmt, conf, t)
    if scale is not None:
        w = w * scale.float().view(-1, 1)
    if (correction := t.get("weight_correction")) is not None:  # [K/G, N] offset of each asymmetric group
        w = (w.unflatten(1, (correction.shape[0], -1)) + correction.float().t().unsqueeze(-1)).flatten(1)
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
        if (s_rel := tensors.get("weight_s_rel")) is not None and s_rel.dtype == torch.uint8:
            tensors["weight_s_rel"] = s_rel.view(torch.float8_e4m3fn)
        self.layer, self.format, self.conf = layer, fmt, conf
        self.tensors = {k: v for k, v in tensors.items() if k in _TENSOR_KEYS}
        self.shape = torch.Size(self._logical_shape())

    def _logical_shape(self) -> tuple[int, int]:
        q = self.tensors["weight"]
        if q.dim() != 2:
            raise ValueError(f"quantized weight of {self.layer} must be 2D, got {tuple(q.shape)}")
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
        elif self.format in _BLOCK_SCALED:
            k, rotate = cols * (2 if self.format == "nvfp4" else 1), False
            rt, ct = _scale_tiles(n, k // _BLOCK_SCALED[self.format])
            scale = self.tensors.get("weight_scale")
            if k % _BLOCK_SCALED[self.format] or scale is None or scale.numel() != rt * ct * 512:
                raise ValueError(f"{self.layer}: {self.format} needs weight_scale in cuBLAS's tiled block-scale layout")
            if self.format == "nvfp4" and "weight_scale_2" not in self.tensors:
                raise ValueError(f"{self.layer}: nvfp4 needs weight_scale_2")
        else:
            bits = _GROUPED_BITS[self.format]
            s_rel, s_channel = self.tensors.get("weight_s_rel"), self.tensors.get("weight_s_channel")
            if s_rel is None or s_channel is None or s_rel.dim() != 2 or s_rel.shape[0] != n:
                raise ValueError(f"{self.layer}: {self.format} needs weight_s_rel [N, K/G] and weight_s_channel [N]")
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
        if dim != 0 or self.format in _BLOCK_SCALED:  # tiled scales split only at 128-row boundaries
            return self.dequantize().chunk(chunks, dim)
        parts = [dict(self.tensors) for _ in range(chunks)]
        for key in _ROW_KEYS:
            rows = 1 if key == "weight_correction" else 0
            if (t := self.tensors.get(key)) is not None and t.dim() > rows and t.shape[rows] == self.shape[0]:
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
        dense = lambda a: a.dequantize() if isinstance(a, QuantWeight) else a
        return func(*tree_map(dense, args), **tree_map(dense, kwargs or {}))


class QuantLinear(torch.nn.Linear):
    """Linear layer that keeps quantized storage and dequantizes its weight on each forward.

    A Linear subclass so peft wraps it with LoRA and group offload treats it as a leaf layer.
    """

    def __init__(self, qw: QuantWeight, dtype: torch.dtype, bias: torch.nn.Parameter | None) -> None:
        torch.nn.Module.__init__(self)  # nn.Linear.__init__ would allocate a dense weight
        self.format, self.conf, self.dtype = qw.format, qw.conf, dtype
        self.out_features, self.in_features = qw.shape
        q = qw.tensors["weight"]
        self._fp8 = q.dtype if q.is_floating_point() else None
        # Non-floating parameter: offload hooks move it like a weight, and model.dtype lookups skip it
        self.qweight = torch.nn.Parameter(q.view(torch.int8) if self._fp8 else q, requires_grad=False)
        for key, tensor in qw.tensors.items():
            if key != "weight":
                self.register_buffer(key, tensor)
        self.bias = bias
        self.quant_matmul = False

    def _tensors(self) -> dict[str, torch.Tensor]:
        tensors = {k: getattr(self, k) for k in _TENSOR_KEYS[1:] if hasattr(self, k)}
        tensors["weight"] = self.qweight.view(self._fp8) if self._fp8 else self.qweight
        return tensors

    @property
    def weight(self) -> torch.Tensor:
        return dequantize(self.format, self.conf, self._tensors(), self.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # _int_mm needs more than 16 rows; tiny inputs such as timestep embeddings stay on the dense path
        if not self.quant_matmul or x.numel() // self.in_features <= 16:
            return F.linear(x, self.weight, self.bias)
        rows = x.reshape(-1, self.in_features)
        if self._fp8:
            w = None
            scale = getattr(self, "weight_scale", None)
            rotation = (
                int(_option(self.conf, "convrot_groupsize", 256)) if _option(self.conf, "convrot", False) else None
            )
        else:
            w, scale, rotation = _decode(self.format, self.conf, self._tensors())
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
            y = torch._int_mm(xq, w.to(torch.int8).t()).float() * x_scale
        if scale is not None:
            y = y * scale.float().view(1, -1)
        y = self.lora_activations(x, y.to(x.dtype).view(*x.shape[:-1], self.out_features))
        return y if self.bias is None else y + self.bias

    def lora_activations(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """LoRA's subclass adds its deltas here, since this path never reads self.weight."""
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
        if "weight" in tensors:
            state_dict[f"{layer}.weight"] = QuantWeight(layer, conf, tensors)
    # Otherwise load_state_dict(strict=False) drops the scales and the raw weights decode to noise
    if stray := [k for k in state_dict if k.endswith((".weight_scale", ".scale_weight", ".weight_zero_point"))]:
        raise ValueError(f"unrecognized quantization format: {stray[0]} has no comfy_quant / torchao marker")
    return state_dict


def enable_quant_matmul(module: torch.nn.Module, device: str) -> None:
    """Run QuantLinear layers as W8A8 INT8 / FP8 matmuls where the format and device allow it.

    Only worth it under torch.compile: eager, the activation quantization costs more than it saves.
    """
    fp8_works: dict[torch.dtype, bool] = {}
    for layer in module.modules():
        if (
            not isinstance(layer, QuantLinear)
            or layer.format in _BLOCK_SCALED
            or hasattr(layer, "weight_correction")
            or hasattr(layer, "pre_quant_scale")
            or layer.in_features % 16
            or layer.out_features % 16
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
            zero_point = getattr(layer, "weight_zero_point", None)
            layer.quant_matmul = zero_point is None or not zero_point.any()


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
        if isinstance(module, torch.nn.Linear):
            if qw.shape != (module.out_features, module.in_features):
                raise ValueError(
                    f"{name}: quantized weight is {tuple(qw.shape)}, model expects "
                    f"{(module.out_features, module.in_features)}"
                )
            parent, _, attr = name.rpartition(".")
            setattr(model.get_submodule(parent), attr, QuantLinear(qw, dtype_for(key), module.bias))
            swapped.add(name)
        else:
            state_dict[key] = qw.dequantize(dtype_for(key)).reshape(module.weight.shape)
    return swapped
