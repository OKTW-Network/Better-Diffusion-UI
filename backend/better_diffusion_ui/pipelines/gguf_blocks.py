"""GGUF block decoders, adapted from diffusers' and gguf-py's (see THIRD_PARTY_NOTICES.md).

diffusers builds its shift tables with torch.tensor(..., device=gpu). That host copy waits for the GPU in every layer, and
on Windows ROCm it can hang forever while offloading streams weights, so these shift by Python scalars instead.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
from gguf import GGMLQuantizationType as Kind

# Values of the 4-bit codes in IQ4 blocks
IQ4_CODEBOOK = (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)


def _fields(b: torch.Tensor, bits: int) -> torch.Tensor:
    """Split each byte of [..., n] into [..., 8 / bits, n], lowest bits first."""
    return torch.stack([(b >> shift) & ((1 << bits) - 1) for shift in range(0, 8, bits)], -2)


def _half(b: torch.Tensor, at: int) -> torch.Tensor:
    return b[:, at : at + 2].view(torch.float16).float()


def _signed(q: torch.Tensor, zero: int) -> torch.Tensor:
    return q.to(torch.int8) - zero


def _high_bit(b: torch.Tensor) -> torch.Tensor:
    """The fifth bits of a 32-value block: 4 bytes, one bit per value in order."""
    return _fields(b, 1).transpose(1, 2).flatten(1) << 4


def _offset_scales(b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Scale and offset [n, 8, 1] of the 32-value groups in a Q4_K / Q5_K block."""
    low, offset, high = b[:, 4:8], b[:, 8:12], b[:, 12:16]
    scales = torch.cat((low & 0x3F, (high & 0x0F) | ((low >> 2) & 0x30)), 1)
    offsets = torch.cat((offset & 0x3F, (high >> 4) | ((offset >> 2) & 0x30)), 1)
    return (_half(b, 0) * scales)[..., None], (_half(b, 2) * offsets)[..., None]


def _q8_0(b: torch.Tensor) -> torch.Tensor:
    return _half(b, 0) * b[:, 2:].view(torch.int8)


def _q4_0(b: torch.Tensor) -> torch.Tensor:
    return _half(b, 0) * _signed(_fields(b[:, 2:], 4).flatten(1), 8)


def _q4_1(b: torch.Tensor) -> torch.Tensor:
    return (_half(b, 0) * _fields(b[:, 4:], 4).flatten(1)).add_(_half(b, 2))


def _q5_0(b: torch.Tensor) -> torch.Tensor:
    return _half(b, 0) * _signed(_fields(b[:, 6:], 4).flatten(1) | _high_bit(b[:, 2:6]), 16)


def _q5_1(b: torch.Tensor) -> torch.Tensor:
    return (_half(b, 0) * (_fields(b[:, 8:], 4).flatten(1) | _high_bit(b[:, 4:8]))).add_(_half(b, 2))


def _q2_k(b: torch.Tensor) -> torch.Tensor:
    q = _fields(b[:, 16:80].view(-1, 2, 32), 2).reshape(-1, 16, 16)
    scale, offset = _half(b, 80) * (b[:, :16] & 0xF), _half(b, 82) * (b[:, :16] >> 4)
    return (scale[..., None] * q).sub_(offset[..., None])


def _q3_k(b: torch.Tensor) -> torch.Tensor:
    low = _fields(b[:, 32:96].view(-1, 2, 32), 2).reshape(-1, 8, 32)
    q = low.to(torch.int8) - ((_fields(b[:, :32], 1) ^ 1) << 2).to(torch.int8)
    scales = _fields(b[:, 96:104], 4).flatten(1) | (_fields(b[:, 104:108], 2).flatten(1) << 4)
    return (_half(b, 108) * _signed(scales, 32))[..., None] * q.view(-1, 16, 16)


def _q4_k(b: torch.Tensor) -> torch.Tensor:
    scale, offset = _offset_scales(b)
    return (scale * _fields(b[:, 16:].view(-1, 4, 32), 4).flatten(1, 2)).sub_(offset)


def _q5_k(b: torch.Tensor) -> torch.Tensor:
    scale, offset = _offset_scales(b)
    q = _fields(b[:, 48:].view(-1, 4, 32), 4).flatten(1, 2) | (_fields(b[:, 16:48], 1) << 4)
    return (scale * q).sub_(offset)


def _q6_k(b: torch.Tensor) -> torch.Tensor:
    low = _fields(b[:, :128].view(-1, 2, 64), 4).reshape(-1, 8, 32)
    high = _fields(b[:, 128:192].view(-1, 2, 32), 2).flatten(1, 2)
    scale = _half(b, 208) * b[:, 192:208].view(torch.int8)
    return scale[..., None] * _signed(low | (high << 4), 32).view(-1, 16, 16)


def _lookup(codebook: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    return codebook.index_select(0, q.flatten().int()).view(q.shape)  # codebook[q] would index with int64


def _iq4_nl(b: torch.Tensor, codebook: torch.Tensor) -> torch.Tensor:
    return _half(b, 0) * _lookup(codebook, _fields(b[:, 2:], 4).flatten(1))


def _iq4_xs(b: torch.Tensor, codebook: torch.Tensor) -> torch.Tensor:
    low = _fields(b[:, 4:8], 4).transpose(1, 2).flatten(1)
    high = _fields(b[:, 2:4], 2).transpose(1, 2).flatten(1)
    scale = _half(b, 0) * _signed(low | (high << 4), 32)
    q = _fields(b[:, 8:].view(-1, 8, 16), 4).flatten(2)
    return scale[..., None] * _lookup(codebook, q)


CODEBOOK_KINDS = (Kind.IQ4_NL, Kind.IQ4_XS)
DECODERS: dict[Kind, Callable[..., torch.Tensor]] = {
    Kind.Q8_0: _q8_0,
    Kind.Q4_0: _q4_0,
    Kind.Q4_1: _q4_1,
    Kind.Q5_0: _q5_0,
    Kind.Q5_1: _q5_1,
    Kind.Q2_K: _q2_k,
    Kind.Q3_K: _q3_k,
    Kind.Q4_K: _q4_k,
    Kind.Q5_K: _q5_k,
    Kind.Q6_K: _q6_k,
    Kind.IQ4_NL: _iq4_nl,
    Kind.IQ4_XS: _iq4_xs,
}
