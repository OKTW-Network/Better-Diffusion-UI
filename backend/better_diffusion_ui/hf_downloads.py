"""Auto-download default .safetensors weights and the tokenizer files they need via huggingface_hub."""

from __future__ import annotations

import json
import logging
import os
import posixpath
import shutil
import time
from collections.abc import Callable
from pathlib import Path

from huggingface_hub import hf_hub_download
from huggingface_hub.utils import tqdm as hf_tqdm

from . import architectures, models, schemas

log = logging.getLogger(__name__)
SHARD_INDEX_SUFFIX = ".safetensors.index.json"


def _install_xet_progress_hook() -> None:
    """Wrap XetDownloadProgressReporter.update_progress once so BDUI bars receive total_transfer_bytes."""
    try:
        from huggingface_hub.utils._xet_progress_reporting import XetDownloadProgressReporter
    except ImportError:
        return
    orig = getattr(XetDownloadProgressReporter, "update_progress", None)
    if not callable(orig) or getattr(orig, "_bdui_wrapped", False):
        return

    def _wrapped(self, group_report, _item_reports=None):
        hook = getattr(getattr(self, "transfer_bar", None), "on_xet_progress", None) or getattr(
            getattr(self, "reconstruction_bar", None), "on_xet_progress", None
        )
        if callable(hook):
            hook(group_report)
        return orig(self, group_report, _item_reports)

    _wrapped._bdui_wrapped = True
    XetDownloadProgressReporter.update_progress = _wrapped


def _make_progress_tqdm(
    on_progress: Callable[[int, int], None] | None,
    cancelled: Callable[[], bool] | None,
    *,
    scale_to_expected: bool = False,
) -> type[hf_tqdm]:
    """Build a silent huggingface_hub tqdm subclass that reports progress and checks cancellation."""
    _install_xet_progress_hook()
    recon_bar: _ProgressTqdm | None = None
    has_transfer = False
    recon_done = 0
    tx_done = 0
    expected_total = 0
    est_done = 0
    xet_direct = False
    last_sent: tuple[int, int] | None = None

    def emit(done: int, total: int) -> None:
        nonlocal last_sent
        if on_progress and (done, total) != last_sent:
            last_sent = (done, total)
            on_progress(done, total)

    class _ProgressTqdm(hf_tqdm):
        def __init__(self, *args, **kwargs):
            nonlocal recon_bar, has_transfer, recon_done, tx_done, expected_total, est_done
            if cancelled and cancelled():
                raise InterruptedError("download cancelled")
            # Force-disable terminal output and track byte counters ourselves because disabled tqdm keeps n=0.
            kwargs["disable"] = True
            name = kwargs.get("name")
            self._is_transfer = isinstance(name, str) and name.endswith(".transfer")
            self._done = int(kwargs.get("initial") or 0)
            self._total = int(kwargs.get("total") or 0)
            super().__init__(*args, **kwargs)
            self.n = self._done
            if self._is_transfer:
                has_transfer = True
                tx_done = self._done
            else:
                recon_bar = self
                recon_done = self._done
                expected_total = max(expected_total, self._total)
                if self._done > 0 and not xet_direct:
                    total = int(self.total if self.total is not None else self._total)
                    est_done = max(est_done, self._done)
                    emit(self._done, total)

        def on_xet_progress(self, group_report) -> None:
            nonlocal expected_total, est_done, xet_direct
            if cancelled and cancelled():
                raise InterruptedError("download cancelled")
            xet_direct = True
            tb = max(expected_total, int(getattr(group_report, "total_bytes", 0) or 0))
            expected_total = tb
            bd = max(0, int(getattr(group_report, "total_bytes_completed", 0) or 0))
            td = max(0, int(getattr(group_report, "total_transfer_bytes_completed", 0) or 0))
            ttb = max(0, int(getattr(group_report, "total_transfer_bytes", 0) or 0))
            complete = tb > 0 and bd >= tb
            if ttb > 0 and td > 0:
                wire_total = max(ttb, td)
                if scale_to_expected and tb > 0:
                    if complete:
                        est_done = tb
                        emit(tb, tb)
                    else:
                        scaled = min(tb - 1, int(tb * td / wire_total))
                        est_done = max(est_done, scaled)
                        emit(est_done, tb)
                else:
                    # Hold 1 byte below wire_total until disk reconstruction finishes so prefetch growth
                    # or the final flush never triggers a premature 100%.
                    done = wire_total if (tb <= 0 or complete) else min(td, wire_total - 1)
                    emit(done, wire_total)
            elif bd > 0 and tb > 0:
                emit(min(bd, tb), tb)

        def update(self, n: float = 1):
            nonlocal recon_done, tx_done, expected_total, est_done
            if cancelled and cancelled():
                raise InterruptedError("download cancelled")
            self._done = max(0, self._done + int(n or 0))
            self.n = self._done
            if not xet_direct:
                if self._is_transfer:
                    tx_done = self._done
                else:
                    recon_done = self._done
                    expected_total = max(expected_total, int(self.total if self.total is not None else self._total))
                ref = recon_bar if recon_bar is not None else self
                total = int(ref.total if ref.total is not None else ref._total)
                if has_transfer:
                    if total > 0 and recon_done >= total:
                        est_done = total
                    else:
                        est_done = max(est_done, recon_done, min(tx_done, total - 1) if total > 0 else tx_done)
                    if est_done > 0:
                        emit(est_done, total)
                elif not self._is_transfer:
                    emit(recon_done, total)
            return super().update(n)

        def close(self):
            nonlocal recon_bar
            if recon_bar is self:
                recon_bar = None
            return super().close()

    return _ProgressTqdm


def download_default_weight(
    architecture: schemas.ArchitectureId,
    slot_key: str,
    filename: str | None = None,
    on_progress: Callable[[int, int], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> Path:
    """Download a default .safetensors weight for an architecture slot directly into data/models."""
    arch = architectures.ARCHITECTURES[architecture]
    slot = next((s for s in arch.slots if s.key == slot_key), None)
    src = architectures.find_default_source(architecture, slot_key, filename) if slot is not None else None
    if slot is None or not slot.default_files:
        raise ValueError(f"no default weight source for {architecture}.{slot_key}")
    if src is None:
        raise ValueError(f"unknown default weight '{filename}' for {architecture}.{slot_key}")
    sharded = src.repo_file.endswith(SHARD_INDEX_SUFFIX)
    if not sharded and not all(name.lower().endswith(".safetensors") for name in (src.repo_file, src.filename)):
        raise ValueError(f"default source must be a .safetensors file: {src.filename}")

    target = models.MODELS / slot.folder / src.filename
    if models.component_ready(target):
        return target
    if cancelled and cancelled():
        raise InterruptedError("download cancelled")

    target.parent.mkdir(parents=True, exist_ok=True)
    log.info(
        "Downloading %s (%s) from %s/%s into %s", src.filename, slot.label, src.repo_id, src.repo_file, slot.folder
    )
    # Stage inside a hidden sibling folder on the same volume so scans skip in-progress files and files finished before a
    # cancel (e.g. completed shards) are reused; huggingface_hub deletes partial files, so a single file never resumes.
    staging = target.parent / f".hf_dl_{target.name.removesuffix('.safetensors')}"

    def fetch(
        repo_file: str,
        progress: Callable[[int, int], None] | None,
        *,
        scale_to_expected: bool = False,
    ) -> Path:
        return Path(
            hf_hub_download(
                repo_id=src.repo_id,
                filename=repo_file,
                revision=src.revision,
                local_dir=str(staging),
                tqdm_class=_make_progress_tqdm(progress, cancelled, scale_to_expected=scale_to_expected),
            )
        )

    if sharded:
        index = json.loads(fetch(src.repo_file, None).read_text(encoding="utf-8"))
        total = int(index.get("metadata", {}).get("total_size", 0))
        names = sorted(set(index["weight_map"].values()))
        if names != [p.name for p in models.shard_paths(target / names[0])]:
            raise ValueError(f"shards in {src.repo_id}/{src.repo_file} do not match {src.filename}: {names}")
        shards: list[Path] = []
        base = 0
        last_reported = -1

        def emit_sharded(done: int) -> None:
            nonlocal last_reported
            shown = min(done, total) if total > 0 else done
            if on_progress is not None and shown > last_reported:
                last_reported = shown
                on_progress(shown, total)

        for name in names:
            if (target / name).is_file():
                shard = target / name
            else:
                report = None if on_progress is None else (lambda done, _t, b=base: emit_sharded(b + done))
                shard = fetch(posixpath.join(posixpath.dirname(src.repo_file), name), report, scale_to_expected=True)
            shards.append(shard)
            base += shard.stat().st_size
            emit_sharded(base)
        if cancelled and cancelled():
            raise InterruptedError("download cancelled")
        if total > 0:
            emit_sharded(total)
        target.mkdir(exist_ok=True)
        for shard in shards:
            if shard.parent != target:
                os.replace(shard, target / shard.name)
    else:
        downloaded = fetch(src.repo_file, on_progress)
        if cancelled and cancelled():
            raise InterruptedError("download cancelled")
        os.replace(downloaded, target)
    shutil.rmtree(staging, ignore_errors=True)
    log.info("Downloaded %s into %s", src.filename, slot.folder)
    return target


def ensure_components(
    architecture: schemas.ArchitectureId,
    components: dict[str, str],
    on_status: schemas.OnStatus | None = None,
    cancelled: Callable[[], bool] | None = None,
    on_progress: Callable[[float | None], None] | None = None,
) -> dict[str, Path]:
    """Resolve component paths, automatically downloading any missing default .safetensors weights."""
    paths = models.resolve_components(architecture, components, allow_missing_defaults=True)
    missing_slots = [
        slot
        for slot in architectures.ARCHITECTURES[architecture].slots
        if (path := paths.get(slot.key)) is not None and not models.component_ready(path)
    ]
    total_missing = len(missing_slots)
    try:
        for idx, slot in enumerate(missing_slots, start=1):
            filename = models.validate_component_relpath(components[slot.key])
            component = architectures.slot_component(architecture, slot.key)
            count_args = {"index": idx, "count": total_missing} if total_missing > 1 else {}
            last_report = 0.0
            if on_status:
                on_status("downloading", component=component, **count_args)
            if on_progress:
                on_progress(0.0)

            def report(
                done: int,
                total: int,
                *,
                _component: schemas.ComponentCode = component,
                _count_args: dict[str, int] = count_args,
            ) -> None:
                nonlocal last_report
                if not on_status and not on_progress:
                    return
                if total > 0:
                    done = min(done, total)
                now = time.monotonic()
                if total > 0 and done >= total or (now - last_report) >= 0.25 or last_report == 0.0:
                    last_report = now
                    if on_progress:
                        on_progress(min(1.0, max(0.0, done / total)) if total > 0 else None)
                    if on_status:
                        on_status("downloading", component=_component, done=done, total=total, **_count_args)

            download_default_weight(architecture, slot.key, filename=filename, on_progress=report, cancelled=cancelled)
    finally:
        if on_progress:
            on_progress(None)
    return paths


def ensure_tokenizers(
    arch: schemas.ArchitectureInfo,
    on_status: schemas.OnStatus | None = None,
    cancelled: Callable[[], bool] | None = None,
    on_progress: Callable[[float | None], None] | None = None,
) -> Path:
    """Return the architecture folder after downloading any missing tokenizer files into it."""
    target = models.MODELS / arch.folder
    missing = [
        (src, dst, repo_file)
        for src in architectures.TOKENIZER_SOURCES[arch.folder]
        for dst, repo_file in src.files.items()
        if not (target / dst).is_file()
    ]
    if not missing:
        return target
    log.info("Downloading %d tokenizer file(s) for %s into %s", len(missing), arch.label, target)
    if on_status:
        on_status("downloading_tokenizer", name=arch.label)
    if on_progress:
        on_progress(0.0)

    staging = target / ".hf_cfg"
    try:
        for idx, (src, dst, repo_file) in enumerate(missing, start=1):
            if cancelled and cancelled():
                raise InterruptedError("download cancelled")
            downloaded = hf_hub_download(
                repo_id=src.repo_id,
                filename=repo_file,
                revision=src.revision,
                local_dir=str(staging),
                tqdm_class=_make_progress_tqdm(None, cancelled),
            )
            (target / dst).parent.mkdir(parents=True, exist_ok=True)
            os.replace(downloaded, target / dst)
            if on_progress:
                on_progress(idx / len(missing))
        log.info("Downloaded %d tokenizer file(s) for %s", len(missing), arch.label)
    finally:
        if on_progress:
            on_progress(None)
        shutil.rmtree(staging, ignore_errors=True)
    return target
