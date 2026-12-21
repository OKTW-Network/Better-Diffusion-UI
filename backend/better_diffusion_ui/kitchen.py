"""comfy-kitchen's fused HIP / CUDA kernels. Callers keep their plain PyTorch path wherever accelerates() is False."""

from __future__ import annotations

import functools

import comfy_kitchen as ck
import torch
from comfy_kitchen.registry import registry

# Its Triton kernels decode some FP8 / NVFP4 weights wrong without an error, and a failed compile has no fallback
registry.disable("triton")


@functools.cache
def _has_kernel(op: str) -> bool:
    backends = registry.list_backends()
    return any(backends[name]["available"] and op in backends[name]["capabilities"] for name in ("hip", "cuda"))


def accelerates(op: str, device: torch.device) -> bool:
    """Whether a fused kernel can run `op` on device. Never under torch.compile, which would trace into the kernel."""
    return not torch.compiler.is_compiling() and device.type == "cuda" and _has_kernel(op)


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
    """RMS-normalize and rotate [B, H, L, D] queries and keys at once; cos and sin are [L, D/2]."""
    table = torch.stack((cos, -sin, sin, cos), dim=-1).view(1, 1, *cos.shape, 2, 2)
    return getattr(ck, op)(q, k, table, q_scale, k_scale, eps)
