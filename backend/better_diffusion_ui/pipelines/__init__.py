"""Architecture-specific pipeline loaders and shared runtime utilities."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import torch

from .. import models
from . import anima, moss_image, sdxl
from .common import PipelineRunner, StepTracker, compile_denoiser, set_vae_tiling, sync_device

Loader = Callable[[dict[str, Path], Path, torch.dtype, str, models.CpuOffloadMode], PipelineRunner]

_LOADERS: dict[models.ArchitectureId, Loader] = {
    "sdxl": sdxl.load,
    "sdxl_split": sdxl.load_split,
    "anima": anima.load,
    "moss_image": moss_image.load,
}


def load_pipeline(
    architecture: models.ArchitectureId,
    paths: dict[str, Path],
    config_dir: Path,
    dtype: torch.dtype,
    device: str,
    cpu_offload: models.CpuOffloadMode = "off",
) -> PipelineRunner:
    """Load and configure the pipeline runner for the given model architecture."""
    return _LOADERS[architecture](paths, config_dir, dtype, device, cpu_offload)


__all__ = [
    "Loader",
    "PipelineRunner",
    "StepTracker",
    "compile_denoiser",
    "load_pipeline",
    "set_vae_tiling",
    "sync_device",
]
