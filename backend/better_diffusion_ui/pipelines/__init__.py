"""Architecture-specific pipeline loaders and shared runtime utilities."""

from __future__ import annotations

from collections.abc import Callable

from .. import schemas
from . import anima, anima_3_8b, calibration, krea2, loading, lora, moss_image, offload, runtime, sdxl, z_image
from .loading import LoadSpec
from .offload import compile_denoiser, enable_fused_matmul, set_vae_tiling
from .runtime import PipelineRunner

_LOADERS: dict[schemas.ArchitectureId, Callable[[LoadSpec], PipelineRunner]] = {
    "sdxl": sdxl.load,
    "sdxl_split": sdxl.load_split,
    "anima": anima.load,
    "anima_3_8b": anima_3_8b.load,
    "moss_image": moss_image.load,
    "krea2": krea2.load,
    "krea2_turbo": krea2.load,
    "z_image": z_image.load,
    "z_image_turbo": z_image.load,
}


def load_pipeline(architecture: schemas.ArchitectureId, spec: LoadSpec) -> PipelineRunner:
    """Load and configure the pipeline runner for the given model architecture."""
    runner = _LOADERS[architecture](spec)
    runner.pipe.set_progress_bar_config(disable=True)
    if (vae := getattr(runner.pipe, "vae", None)) is not None and hasattr(vae, "enable_slicing"):
        vae.enable_slicing()
    return runner


__all__ = [
    "LoadSpec",
    "PipelineRunner",
    "calibration",
    "compile_denoiser",
    "enable_fused_matmul",
    "load_pipeline",
    "loading",
    "lora",
    "offload",
    "runtime",
    "set_vae_tiling",
]
