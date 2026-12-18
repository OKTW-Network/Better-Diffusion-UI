"""Architecture-specific pipeline loaders and shared runtime utilities."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import torch

from .. import schemas
from . import anima, anima_3_8b, krea2, loading, lora, moss_image, offload, runtime, sdxl
from .offload import compile_denoiser, set_vae_tiling
from .runtime import PipelineRunner

_Loader = Callable[
    [dict[str, Path], Path, torch.dtype, torch.dtype, str, schemas.CpuOffloadMode, list[tuple[Path, float | None]]],
    PipelineRunner,
]

_LOADERS: dict[schemas.ArchitectureId, _Loader] = {
    "sdxl": sdxl.load,
    "sdxl_split": sdxl.load_split,
    "anima": anima.load,
    "anima_3_8b": anima_3_8b.load,
    "moss_image": moss_image.load,
    "krea2": krea2.load,
    "krea2_turbo": krea2.load,
}


def load_pipeline(
    architecture: schemas.ArchitectureId,
    paths: dict[str, Path],
    tokenizer_dir: Path,
    dtype: torch.dtype,
    vae_dtype: torch.dtype,
    device: str,
    cpu_offload: schemas.CpuOffloadMode = "off",
    loras: list[tuple[Path, float | None]] | None = None,
) -> PipelineRunner:
    """Load and configure the pipeline runner for the given model architecture."""
    runner = _LOADERS[architecture](paths, tokenizer_dir, dtype, vae_dtype, device, cpu_offload, loras or [])
    runner.pipe.set_progress_bar_config(disable=True)
    return runner


__all__ = [
    "PipelineRunner",
    "compile_denoiser",
    "load_pipeline",
    "loading",
    "lora",
    "offload",
    "runtime",
    "set_vae_tiling",
]
