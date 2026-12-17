"""Architecture-specific pipeline loaders and shared runtime utilities."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import torch

from .. import models
from . import anima, anima_3_8b, krea2, lora, minimax_h3_image, moss_image, sdxl
from .common import PipelineRunner, compile_denoiser, set_vae_tiling

_Loader = Callable[
    [dict[str, Path], Path, torch.dtype, torch.dtype, str, models.CpuOffloadMode, list[tuple[Path, float | None]]],
    PipelineRunner,
]

_LOADERS: dict[models.ArchitectureId, _Loader] = {
    "sdxl": sdxl.load,
    "sdxl_split": sdxl.load_split,
    "anima": anima.load,
    "anima_3_8b": anima_3_8b.load,
    "moss_image": moss_image.load,
    "krea2": krea2.load,
    "krea2_turbo": krea2.load,
    "minimax_h3_image": minimax_h3_image.load,
}


def load_pipeline(
    architecture: models.ArchitectureId,
    paths: dict[str, Path],
    config_dir: Path,
    dtype: torch.dtype,
    vae_dtype: torch.dtype,
    device: str,
    cpu_offload: models.CpuOffloadMode = "off",
    loras: list[tuple[Path, float | None]] | None = None,
) -> PipelineRunner:
    """Load and configure the pipeline runner for the given model architecture."""
    runner = _LOADERS[architecture](paths, config_dir, dtype, vae_dtype, device, cpu_offload, loras or [])
    runner.pipe.set_progress_bar_config(disable=True)
    return runner


__all__ = [
    "PipelineRunner",
    "compile_denoiser",
    "load_pipeline",
    "lora",
    "set_vae_tiling",
]
