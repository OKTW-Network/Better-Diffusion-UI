"""comfy-kitchen's fused HIP / CUDA kernels. Callers keep their plain PyTorch path wherever accelerates() is False."""

from __future__ import annotations

import functools

import comfy_kitchen as ck
import torch
import torch.nn.functional as F
from comfy_kitchen.registry import registry

# Its Triton kernels decode some FP8 / NVFP4 weights wrong without an error, and a failed compile has no fallback
registry.disable("triton")

# shortcut: NVIDIA only, since on AMD these kernels are slower than plain PyTorch; add AMD once a release has
# Comfy-Org/comfy-kitchen#254
_NVIDIA_ONLY = ("adaln", "rms_adaln")
_MIN_CUDA_CAP = {"quantize_svdquant_w4a4": (8, 0), "scaled_mm_svdquant_w4a4": (8, 0)}

int8_attention = False  # whether attention() uses INT8; engine sets it before each generation


@functools.cache
def _has_kernel(op: str) -> bool:
    backends = registry.list_backends()
    names = ("cuda",) if op in _NVIDIA_ONLY else ("hip", "cuda")
    return any(backends[name]["available"] and op in backends[name]["capabilities"] for name in names)


def accelerates(op: str, device: torch.device) -> bool:
    """Whether a fused kernel can run `op` on device. Never under torch.compile, which would trace into the kernel."""
    if torch.compiler.is_compiling() or device.type != "cuda" or not _has_kernel(op):
        return False
    if not torch.version.hip and (min_cap := _MIN_CUDA_CAP.get(op)) is not None:
        return torch.cuda.get_device_capability(device) >= min_cap
    return True


def rms_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor,
    eps: float,
    op: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """RMS-normalize and rotate [B, H, L, D] queries and keys at once; cos and sin are [L, D/2] or [B, L, D/2]."""
    table = torch.stack((cos, -sin, sin, cos), dim=-1).view(-1, 1, *cos.shape[-2:], 2, 2)
    return getattr(ck, op)(q, k, table, q_scale, k_scale, eps)


def adaln(x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor, eps: float) -> torch.Tensor:
    """LayerNorm(x) * (1 + scale) + shift."""
    return ck.adaln(x, scale.to(x.dtype), shift.to(x.dtype), eps)  # the CUDA kernel reads all three as x's dtype


def rms_adaln(
    x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor, eps: float
) -> torch.Tensor:
    """RMSNorm(x) * weight * (1 + scale) + shift."""
    scale = weight.float() * (1 + scale.float()) - 1  # bf16 would lose gains near zero
    return ck.rms_adaln(x.float(), scale, shift.float(), eps).to(x.dtype)


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """scaled_dot_product_attention, or its INT8 approximation; both also work under torch.compile."""
    if int8_attention:
        return ck.int8_attention(q, k, v, attn_mask=mask)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
