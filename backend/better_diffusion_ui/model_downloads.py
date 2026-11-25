"""Auto-download default .safetensors weights and lightweight configs via huggingface_hub."""

from __future__ import annotations

import os
import shutil
import time
from collections.abc import Callable
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download
from huggingface_hub.utils import tqdm as hf_tqdm

from . import models

# Only architecture configs & tokenizers are ever fetched into data/models/configs/; never model weights.
WEIGHT_IGNORE_PATTERNS = [
    "*.safetensors",
    "*.bin",
    "*.pt",
    "*.pth",
    "*.ckpt",
    "*.onnx",
    "*.onnx_data",
    "*.msgpack",
    "*.h5",
    "*.ot",
    "*.gguf",
]


def _format_bytes(n: int) -> str:
    if n >= 1024**3:
        return f"{n / (1024**3):.2f} GB"
    return f"{n / (1024**2):.0f} MB"


def _make_progress_tqdm(
    on_progress: Callable[[int, int], None] | None,
    cancelled: Callable[[], bool] | None,
) -> type[hf_tqdm]:
    """Build a silent huggingface_hub tqdm subclass that reports progress and checks cancellation."""

    class _ProgressTqdm(hf_tqdm):
        def __init__(self, *args, **kwargs):
            if cancelled and cancelled():
                raise InterruptedError("download cancelled")
            # Force-disable terminal output and track byte counters ourselves because disabled tqdm keeps n=0.
            kwargs["disable"] = True
            self._done = int(kwargs.get("initial") or 0)
            self._total = int(kwargs.get("total") or 0)
            super().__init__(*args, **kwargs)
            if on_progress and self._done > 0:
                on_progress(self._done, int(self.total if self.total is not None else self._total))

        def update(self, n: int | float = 1):
            if cancelled and cancelled():
                raise InterruptedError("download cancelled")
            self._done = max(0, self._done + int(n or 0))
            if on_progress:
                total = int(self.total if self.total is not None else self._total)
                on_progress(self._done, total)
            return super().update(n)

        def reset(self, total: int | float | None = None):
            self._done = 0
            if total is not None:
                self._total = int(total)
            return super().reset(total=total)

    return _ProgressTqdm


def download_default_weight(
    architecture: models.ArchitectureId,
    slot_key: str,
    filename: str | None = None,
    on_progress: Callable[[int, int], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> Path:
    """Download a default .safetensors weight for an architecture slot directly into data/models."""
    arch = models.ARCHITECTURES[architecture]
    slot = next((s for s in arch.slots if s.key == slot_key), None)
    src = models.find_default_source(architecture, slot_key, filename) if slot is not None else None
    if slot is None or not slot.default_files:
        raise ValueError(f"no default weight source for {architecture}.{slot_key}")
    if src is None:
        raise ValueError(f"unknown default weight '{filename}' for {architecture}.{slot_key}")
    if not src.repo_file.lower().endswith(".safetensors") or not src.filename.lower().endswith(".safetensors"):
        raise ValueError(f"default source must be a .safetensors file: {src.filename}")

    target = models.MODELS / slot.folder / src.filename
    if target.is_file():
        return target
    if cancelled and cancelled():
        raise InterruptedError("download cancelled")

    target.parent.mkdir(parents=True, exist_ok=True)
    # Stage inside a hidden sibling folder on the same volume so scans skip .incomplete files and interrupted downloads resume.
    staging = target.parent / f".hf_dl_{target.stem}"
    downloaded = Path(
        hf_hub_download(
            repo_id=src.repo_id,
            filename=src.repo_file,
            revision=src.revision,
            local_dir=str(staging),
            tqdm_class=_make_progress_tqdm(on_progress, cancelled),
        )
    )
    if cancelled and cancelled():
        raise InterruptedError("download cancelled")
    os.replace(downloaded, target)
    shutil.rmtree(staging, ignore_errors=True)
    return target


def ensure_components(
    architecture: models.ArchitectureId,
    components: dict[str, str],
    on_status: Callable[[str], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> dict[str, Path]:
    """Resolve component paths, automatically downloading any missing default .safetensors weights."""
    paths = models.resolve_components(architecture, components, allow_missing_defaults=True)
    for slot in models.ARCHITECTURES[architecture].slots:
        path = paths.get(slot.key)
        if path is None or path.is_file():
            continue
        filename = path.name
        last_report = 0.0

        def report(done: int, total: int, *, _fn: str = filename) -> None:
            nonlocal last_report
            if not on_status:
                return
            now = time.monotonic()
            if total > 0 and done >= total or (now - last_report) >= 0.25 or last_report == 0.0:
                last_report = now
                size_text = (
                    f"{_format_bytes(done)} / {_format_bytes(total)}"
                    if total > 0
                    else _format_bytes(done)
                )
                on_status(f"Downloading {_fn} ({size_text})…")

        download_default_weight(
            architecture, slot.key, filename=filename, on_progress=report, cancelled=cancelled
        )
    return paths


def _has_populated_config(target: Path, arch_id: models.ArchitectureId) -> bool:
    has_index = (target / "model_index.json").is_file() or (target / "modular_model_index.json").is_file()
    if not has_index:
        return False
    if arch_id == "moss_image":
        return (target / "pipeline_moss_image.py").is_file()
    return True


def ensure_config(
    arch: models.ArchitectureInfo,
    config_name: str | None = None,
    on_status: Callable[[str], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> Path:
    """Return the config directory; atomically download lightweight configs for defaults if missing."""
    target = models.resolve_config_dir(arch.id, config_name)
    if not models.is_default_config(arch, config_name) or _has_populated_config(target, arch.id):
        return target

    if cancelled and cancelled():
        raise InterruptedError("download cancelled")
    if on_status:
        on_status(f"Downloading config for {arch.label}…")

    cfg_repo = models.DEFAULT_CONFIG_REPOS[arch.id]
    staging = models.CONFIGS_DIR / f".{arch.default_config}.part"
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True, exist_ok=True)
    try:
        snapshot_download(
            repo_id=cfg_repo.repo_id,
            revision=cfg_repo.revision,
            local_dir=str(staging),
            ignore_patterns=WEIGHT_IGNORE_PATTERNS,
            tqdm_class=_make_progress_tqdm(None, cancelled) if cancelled else None,
        )
        shutil.rmtree(staging / ".cache", ignore_errors=True)
        if cancelled and cancelled():
            raise InterruptedError("download cancelled")
        # ensure_model_dirs() pre-creates an empty target folder, which os.replace cannot overwrite on Windows.
        if target.exists():
            shutil.rmtree(target)
        os.replace(staging, target)
        return target
    finally:
        shutil.rmtree(staging, ignore_errors=True)
