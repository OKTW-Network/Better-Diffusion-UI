"""GGUF headers, with llama.cpp's tensor names turned into transformers' ones.

gguf's own GGUFReader takes seconds on files with a tokenizer. Torch-free: the server reads headers for VRAM estimates.
"""

from __future__ import annotations

import mmap
import re
import struct
from math import prod
from pathlib import Path
from typing import Any, NamedTuple

from gguf import GGML_QUANT_SIZES, GGMLQuantizationType

_SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
_STRING, _ARRAY = 8, 9
_LLAMA_CPP = {
    "token_embd": "embed_tokens",
    "output_norm": "norm",
    "output": "lm_head",
    "attn_norm": "input_layernorm",
    "ffn_norm": "post_attention_layernorm",
    "post_attention_norm": "post_attention_layernorm",
    "ffn_gate": "mlp.gate_proj",
    "ffn_up": "mlp.up_proj",
    "ffn_down": "mlp.down_proj",
    "attn_q": "self_attn.q_proj",
    "attn_k": "self_attn.k_proj",
    "attn_v": "self_attn.v_proj",
    "attn_output": "self_attn.o_proj",
    "attn_q_norm": "self_attn.q_norm",
    "attn_k_norm": "self_attn.k_norm",
    "attn_qkv": "linear_attn.in_proj_qkv",
    "attn_gate": "linear_attn.in_proj_z",
    "ssm_alpha": "linear_attn.in_proj_a",
    "ssm_beta": "linear_attn.in_proj_b",
    "ssm_conv1d": "linear_attn.conv1d",
    "ssm_norm": "linear_attn.norm",
    "ssm_out": "linear_attn.out_proj",
}


class Tensor(NamedTuple):
    name: str
    kind: GGMLQuantizationType
    stored: tuple[int, ...]  # the shape its rows were quantized in
    shape: tuple[int, ...]
    offset: int
    size: int


def _transformers_name(name: str) -> str:
    prefix, rest = "", name
    if m := re.match(r"blk\.(\d+)\.(.+)", name):
        prefix, rest = f"layers.{m[1]}.", m[2]
    if rest == "ssm_a":
        return f"{prefix}linear_attn.A_log"
    if rest == "ssm_dt.bias":
        return f"{prefix}linear_attn.dt_bias"
    module, dot, param = rest.rpartition(".")
    return f"{prefix}{_LLAMA_CPP.get(module, module)}{dot}{param}"


class _Cursor:
    def __init__(self, data: mmap.mmap) -> None:
        self.data, self.pos = data, 0

    def scalars(self, fmt: str, count: int = 1) -> tuple[Any, ...]:
        values = struct.unpack_from(f"<{count}{fmt}", self.data, self.pos)
        self.pos += struct.calcsize(f"<{count}{fmt}")
        return values

    def number(self, fmt: str) -> Any:
        return self.scalars(fmt)[0]

    def string(self) -> str:
        size = self.number("Q")
        self.pos += size
        return self.data[self.pos - size : self.pos].decode()

    def value(self, kind: int) -> Any:
        """One metadata value; None for arrays of strings, which only tokenizers use."""
        if kind == _STRING:
            return self.string()
        if kind != _ARRAY:
            return self.number(_SCALARS[kind])
        item, count = self.number("I"), self.number("Q")
        if item in _SCALARS:
            return self.scalars(_SCALARS[item], count)
        if item != _STRING:
            raise ValueError("nested arrays are not supported")
        for _ in range(count):
            self.pos += 8 + struct.unpack_from("<Q", self.data, self.pos)[0]
        return None


def _parse(data: mmap.mmap) -> tuple[dict[str, Any], list[Tensor]]:
    cursor = _Cursor(data)
    if data[:4] != b"GGUF":
        raise ValueError("wrong magic")
    cursor.pos = 4
    if (version := cursor.number("I")) not in (2, 3):
        raise ValueError(f"unsupported version {version}")
    tensor_count, field_count = cursor.scalars("Q", 2)
    fields = {}
    for _ in range(field_count):
        key = cursor.string()
        fields[key] = cursor.value(cursor.number("I"))
    if any("hadamard" in key for key in fields):  # rotated weights that look like plain ones
        raise ValueError("Hadamard-folded weights are not supported")
    if fields.get("split.count", 1) > 1:
        raise ValueError("split files are not supported; merge them first")
    infos = []
    for _ in range(tensor_count):
        name = cursor.string()
        stored = cursor.scalars("Q", cursor.number("I"))[::-1]
        infos.append((name, stored, GGMLQuantizationType(cursor.number("I")), cursor.number("Q")))
    align = fields.get("general.alignment", 32)
    base = -(-cursor.pos // align) * align
    renamed = any(name == "token_embd.weight" for name, *_ in infos)
    tensors = []
    for name, stored, kind, offset in infos:
        block, block_bytes = GGML_QUANT_SIZES[kind]
        size = prod(stored) // block * block_bytes
        # ComfyUI's converter reshapes tensors whose rows are not whole blocks, and stores the original shape
        shape = tuple(fields.get(f"comfy.gguf.orig_shape.{name}", stored))
        if stored[-1] % block or prod(shape) != prod(stored) or base + offset + size > len(data):
            raise ValueError(f"tensor {name} does not fit its shape or the file")
        tensors.append(Tensor(_transformers_name(name) if renamed else name, kind, stored, shape, base + offset, size))
    return fields, tensors


def read(path: Path) -> tuple[dict[str, Any], list[Tensor]]:
    """Metadata and tensors of a .gguf file; raises ValueError if it is damaged."""
    try:
        with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
            return _parse(data)
    except (ValueError, KeyError, IndexError, TypeError, ZeroDivisionError, OverflowError, struct.error) as e:
        raise ValueError(f"{path.name} is not a readable GGUF file: {e}") from e
