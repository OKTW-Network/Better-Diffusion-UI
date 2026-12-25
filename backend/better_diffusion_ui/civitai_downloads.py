"""Civitai download queue: resumable .safetensors downloads into data/models."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import secrets
import urllib.error
import urllib.request
from typing import Literal

from pydantic import BaseModel, Field

from . import civitai, library, models

log = logging.getLogger(__name__)

CHUNK = 1 << 20
DownloadStatus = Literal["queued", "running", "done", "error", "cancelled"]
FINAL = ("done", "error", "cancelled")


class DownloadRequest(BaseModel):
    version_id: int
    file_id: int
    folder: str


class Download(BaseModel):
    id: str
    folder: str
    name: str
    model_name: str
    file_id: int
    status: DownloadStatus = "queued"
    done: int = 0
    total: int = 0
    error: str | None = None
    cancel: bool = Field(False, exclude=True)
    url: str = Field(exclude=True)
    sha256: str | None = Field(None, exclude=True)
    version: civitai.CivitaiVersion = Field(exclude=True)
    model: dict = Field(exclude=True)


# shortcut: downloads live in memory and vanish on restart (a partial file resumes when queued again)
downloads: dict[str, Download] = {}
_queue: asyncio.Queue[Download] = asyncio.Queue()
_shutting_down = False


async def submit(req: DownloadRequest) -> Download:
    """Runs on the event loop, which owns `downloads` and `_queue`; only the API call goes to a thread."""
    data = await asyncio.to_thread(civitai.get_json, f"/model-versions/{req.version_id}")
    if data is None:
        raise ValueError(f"model version {req.version_id} not found")
    model = {"id": data["modelId"], **(data.get("model") or {})}
    version = civitai.parse_version(data, model.get("type") or "")
    file = next((f for f in version.files if f.id == req.file_id), None)
    if file is None:
        raise ValueError("file not found in this version, or not a .safetensors file")
    if req.folder not in version.folders:
        raise ValueError(f"{model.get('type')} for {version.base_model} cannot go into {req.folder}")
    name = models.validate_safetensors_relpath(file.name)
    target = models.model_path(req.folder, name)
    if target.exists() or await asyncio.to_thread(models.find_shortcuts, target):
        raise FileExistsError(f"{name} already exists in {req.folder}")
    if any(d.folder == req.folder and d.name == name and d.status not in FINAL for d in downloads.values()):
        raise FileExistsError(f"{name} is already downloading")
    for old in [k for k, d in downloads.items() if d.folder == req.folder and d.name == name]:
        del downloads[old]
    raw = next(f for f in data["files"] if f["id"] == file.id)
    dl = Download(
        id=secrets.token_hex(8),
        folder=req.folder,
        name=name,
        model_name=model.get("name") or name,
        file_id=file.id,
        total=file.size,
        url=raw["downloadUrl"],
        sha256=file.sha256,
        version=version,
        model=model,
    )
    downloads[dl.id] = dl
    _queue.put_nowait(dl)
    log.info("Download %s queued: %s -> %s (%s, %.1f MB)", dl.id, dl.name, dl.folder, dl.model_name, dl.total / 2**20)
    return dl


def cancel(dl: Download) -> None:
    was_active = dl.status not in FINAL and not dl.cancel
    dl.cancel = True
    if dl.status == "queued":
        dl.status = "cancelled"
        if was_active:
            log.info("Download %s cancelled (was queued): %s", dl.id, dl.name)
    elif was_active:
        log.info("Download %s cancellation requested: %s", dl.id, dl.name)


def shutdown() -> None:
    """Stop every download but keep partial files, so queueing them again after a restart resumes."""
    global _shutting_down
    _shutting_down = True
    for dl in list(downloads.values()):  # may run off the event loop (signal handler, shutdown endpoint)
        cancel(dl)


async def worker() -> None:
    while True:
        dl = await _queue.get()
        if dl.cancel:
            continue
        dl.status = "running"
        log.info("Download %s started: %s -> %s", dl.id, dl.name, dl.folder)
        try:
            await asyncio.to_thread(_download, dl)
            dl.status = "done"
            log.info("Download %s completed: %s -> %s (%.1f MB)", dl.id, dl.name, dl.folder, dl.done / 2**20)
        except InterruptedError:
            dl.status = "cancelled"
            log.info("Download %s cancelled: %s", dl.id, dl.name)
        except Exception as e:  # one failed download must not kill the worker
            log.exception("Download %s failed: %s", dl.id, dl.name)
            dl.error = f"{type(e).__name__}: {e}"
            dl.status = "error"


def _download(dl: Download) -> None:
    target = models.model_path(dl.folder, dl.name)
    # hidden and not .safetensors, so model scans skip it; kept on error so queueing again resumes;
    # the file id keeps another version's file of the same name from appending to it
    part = target.with_name(f".civitai_dl_{dl.file_id}_{dl.name}.part")
    hasher = hashlib.sha256()
    offset = part.stat().st_size if part.is_file() else 0
    if offset:
        log.info("Download %s resuming %s from %.1f MB", dl.id, dl.name, offset / 2**20)
        with part.open("rb") as f:
            while chunk := f.read(CHUNK):
                hasher.update(chunk)
    req = civitai.build_request(dl.url, {"Range": f"bytes={offset}-"} if offset else None)
    try:
        res = urllib.request.urlopen(req, timeout=60)
    except urllib.error.HTTPError as e:
        if e.code == 416:  # the part already holds every byte
            res = None
        else:
            raise civitai.CivitaiError(f"Civitai returned {e.code}: {civitai.error_message(e)}") from e
    if res is not None:
        with res, part.open("ab" if res.status == 206 else "wb") as out:
            if res.status != 206:
                hasher, offset = hashlib.sha256(), 0
            length = int(res.headers.get("Content-Length") or 0)
            expected = offset + length if length else None
            if expected:
                dl.total = expected
            dl.done = offset
            while chunk := res.read(CHUNK):
                if dl.cancel:
                    break
                out.write(chunk)
                hasher.update(chunk)
                dl.done += len(chunk)
        # read() returns b"" instead of raising when the connection drops early
        if expected and dl.done < expected and not dl.cancel:
            raise civitai.CivitaiError("the connection closed early; download again to resume")
        if not expected and not dl.cancel:
            dl.total = dl.done
    else:
        dl.done = dl.total = offset
    if dl.cancel:
        if not _shutting_down:
            part.unlink(missing_ok=True)
        raise InterruptedError("download cancelled")
    if dl.sha256 and hasher.hexdigest().upper() != dl.sha256.upper():
        part.unlink(missing_ok=True)
        raise civitai.CivitaiError("SHA-256 mismatch; the partial file was removed, try again")
    if target.exists() or models.find_shortcuts(target):
        raise FileExistsError(f"{dl.name} appeared in {dl.folder} during the download")
    os.replace(part, target)
    # a sidecar or cover left by an earlier file of the same name describes something else
    library.write_meta(target, library.ModelMeta())
    library.remove_cover(target)
    if dl.sha256:
        st = target.stat()
        library.update_meta(target, sha256=dl.sha256.upper(), hashed_size=st.st_size, hashed_mtime_ns=st.st_mtime_ns)
    civitai.apply_version(target, dl.version, dl.model, cover=True)
