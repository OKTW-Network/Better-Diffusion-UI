"""Civitai REST API: model search, hash lookup, and a download queue that writes into data/models."""

import asyncio
import hashlib
import json
import logging
import os
import re
import secrets
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Literal

from PIL.Image import DecompressionBombError
from pydantic import BaseModel, Field

from . import DATA, auth, library, models

log = logging.getLogger(__name__)

API = "https://civitai.com/api/v1"
KEY_PATH = DATA / "civitai_token"
USER_AGENT = "better-diffusion-ui"
CHUNK = 1 << 20

# Civitai baseModel -> architectures whose folders can take it
BASE_MODELS: dict[str, tuple[models.ArchitectureId, ...]] = {
    "SDXL 1.0": ("sdxl",),
    "Pony": ("sdxl",),
    "Illustrious": ("sdxl",),
    "NoobAI": ("sdxl",),
    "SDXL Lightning": ("sdxl",),
    "SDXL Hyper": ("sdxl",),
    "Anima": ("anima", "anima_3_8b"),
    "Krea 2": ("krea2",),
    "MOSS Image": ("moss_image",),
    "MiniMax H3 Image": ("minimax_h3_image",),
}
LORA_TYPES = ("LORA", "LoCon", "DoRA")
MODEL_TYPES = ("Checkpoint", *LORA_TYPES, "VAE")
_SLOT_KEYS = {"Checkpoint": ("checkpoint", "diffusion_model"), "VAE": ("vae",)}
SFW_MAX_LEVEL = 2  # PG and PG-13


class CivitaiError(Exception):
    pass


def target_folders(model_type: str, base_model: str) -> list[str]:
    """Model folders a Civitai file of this type and base model can go into; empty when unsupported."""
    out: list[str] = []
    for arch_id in BASE_MODELS.get(base_model, ()):
        arch = models.ARCHITECTURES[arch_id]
        if model_type in LORA_TYPES:
            out.append(arch.lora_folder)
        else:
            out += [s.folder for s in arch.slots if s.key in _SLOT_KEYS.get(model_type, ())]
    return list(dict.fromkeys(out))


def api_key() -> str | None:
    try:
        return KEY_PATH.read_text(encoding="utf-8").strip() or None
    except OSError:
        return None


def set_api_key(key: str | None) -> None:
    if key and (key := key.strip()):
        auth.write_private(KEY_PATH, key)
    else:
        KEY_PATH.unlink(missing_ok=True)


def _request(url: str, headers: dict[str, str] | None = None) -> urllib.request.Request:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **(headers or {})})
    if key := api_key():
        # unredirected: downloads redirect to a signed storage URL, which must not receive the key
        req.add_unredirected_header("Authorization", f"Bearer {key}")
    return req


def _get(path: str, params: list[tuple[str, str]] | None = None) -> dict | None:
    """GET a Civitai API path; None on 404."""
    url = f"{API}{path}" + (f"?{urllib.parse.urlencode(params)}" if params else "")
    try:
        with urllib.request.urlopen(_request(url), timeout=30) as res:
            return json.load(res)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise CivitaiError(f"Civitai returned {e.code}: {_error_message(e)}") from e
    except OSError as e:
        raise CivitaiError(f"cannot reach Civitai: {e}") from e


def _error_message(e: urllib.error.HTTPError) -> str:
    try:
        body = json.loads(e.read() or b"{}")
        return str(body.get("message") or body.get("error") or e.reason)
    except (ValueError, OSError, AttributeError):
        return str(e.reason)


def nsfw_level(value: object) -> int:
    """Civitai's bit value; anything else counts as the highest level, so it stays blurred."""
    return value if isinstance(value, int) and value > 0 else 16


def thumbnail_url(url: str, width: int = 450) -> str:
    return url.replace("/original=true/", f"/width={width}/")


class CivitaiImage(BaseModel):
    url: str = Field(description="Resized to 450px wide")
    nsfw_level: int = Field(description="Bit value: 1 PG, 2 PG-13, 4 R, 8 X, 16 XXX")
    width: int | None = None
    height: int | None = None


class CivitaiFile(BaseModel):
    id: int
    name: str
    size: int = Field(description="bytes")
    primary: bool = False
    fp: str | None = None
    sha256: str | None = None


class CivitaiVersion(BaseModel):
    id: int
    name: str
    base_model: str
    trained_words: list[str]
    files: list[CivitaiFile] = Field(description="SafeTensor files only")
    images: list[CivitaiImage]
    folders: list[str] = Field(description="Model folders it can be downloaded into; empty when unsupported")


class CivitaiModel(BaseModel):
    id: int
    name: str
    type: str
    is_lora: bool = False
    nsfw: bool
    creator: str | None = None
    versions: list[CivitaiVersion]


class CivitaiSearch(BaseModel):
    items: list[CivitaiModel]
    next_cursor: str | None = None


class CivitaiStatus(BaseModel):
    has_key: bool
    base_models: list[str]
    types: list[str]


def status() -> CivitaiStatus:
    return CivitaiStatus(has_key=api_key() is not None, base_models=list(BASE_MODELS), types=list(MODEL_TYPES))


def _version(v: dict, model_type: str) -> CivitaiVersion:
    return CivitaiVersion(
        id=v["id"],
        name=v.get("name") or "",
        base_model=v.get("baseModel") or "",
        trained_words=[w for raw in v.get("trainedWords") or [] if raw and (w := raw.strip(" \t\r\n,"))],
        files=[
            CivitaiFile(
                id=f["id"],
                name=f["name"],
                size=round((f.get("sizeKB") or 0) * 1024),
                primary=bool(f.get("primary")),
                fp=(f.get("metadata") or {}).get("fp"),
                sha256=(f.get("hashes") or {}).get("SHA256"),
            )
            for f in v.get("files") or []
            if (f.get("metadata") or {}).get("format") == "SafeTensor" and f["name"].lower().endswith(".safetensors")
        ],
        images=[
            CivitaiImage(
                url=thumbnail_url(i["url"]),
                nsfw_level=nsfw_level(i.get("nsfwLevel")),
                width=i.get("width"),
                height=i.get("height"),
            )
            for i in v.get("images") or []
            if i.get("type", "image") == "image" and i.get("url")
        ],
        folders=target_folders(model_type, v.get("baseModel") or ""),
    )


def _model(m: dict) -> CivitaiModel:
    model_type = m.get("type") or ""
    return CivitaiModel(
        id=m["id"],
        name=m.get("name") or "",
        type=model_type,
        is_lora=model_type in LORA_TYPES,
        nsfw=bool(m.get("nsfw")),
        creator=(m.get("creator") or {}).get("username"),
        versions=[_version(v, model_type) for v in m.get("modelVersions") or []],
    )


_MODEL_URL = re.compile(r"civitai\.[a-z]+/models/(\d+)", re.IGNORECASE)
_VERSION_PARAM = re.compile(r"[?&]modelVersionId=(\d+)")


def model_ref(query: str) -> tuple[int, int | None] | None:
    """(model id, version id) from a bare model ID or a civitai.com model URL; None for a text query."""
    q = query.strip()
    if q.isdigit():
        return int(q), None
    if m := _MODEL_URL.search(q):
        version = _VERSION_PARAM.search(q)
        return int(m[1]), int(version[1]) if version else None
    return None


def search(
    query: str = "",
    types: list[str] | None = None,
    base_models: list[str] | None = None,
    sort: str = "Highest Rated",
    nsfw: bool = False,
    cursor: str | None = None,
    period: str = "AllTime",
) -> CivitaiSearch:
    # a model ID or URL opens that model regardless of filters; a number that is no model ID searches as text
    if (ref := model_ref(query)) and (m := _get(f"/models/{ref[0]}")):
        m["modelVersions"] = sorted(m.get("modelVersions") or [], key=lambda v: v.get("id") != ref[1])
        return CivitaiSearch(items=[_model(m)])
    params = [("limit", "24"), ("sort", sort), ("period", period), ("nsfw", str(nsfw).lower())]
    if query.strip():
        params.append(("query", query.strip()))
    params += [("types", t) for t in types or MODEL_TYPES]
    params += [("baseModels", b) for b in base_models or BASE_MODELS]
    if cursor:
        params.append(("cursor", cursor))
    data = _get("/models", params) or {}
    items = [_model(m) for m in data.get("items") or []]
    return CivitaiSearch(items=items, next_cursor=(data.get("metadata") or {}).get("nextCursor"))


def _fetch_bytes(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as res:
        return res.read()


def _cover_from(images: list[CivitaiImage], target: Path) -> None:
    """Save the lowest-rated image as the cover; a failure only means no cover."""
    if not images:
        return
    image = min(images, key=lambda i: i.nsfw_level)
    try:
        library.save_cover(target, _fetch_bytes(image.url), nsfw=image.nsfw_level > SFW_MAX_LEVEL)
    except (OSError, ValueError, DecompressionBombError) as e:
        log.warning("Cover download failed for %s: %s", target.name, e)


def _apply_version(target: Path, version: CivitaiVersion, model: dict, cover: bool) -> None:
    meta = library.read_meta(target)
    ref = library.CivitaiRef(
        model_id=model["id"],
        version_id=version.id,
        model_name=model.get("name") or "",
        version_name=version.name,
        type=model.get("type") or "",
        base_model=version.base_model,
    )
    if target.parent.name == "lora":
        library.update_meta(target, civitai=ref, trigger_words=meta.trigger_words or version.trained_words)
    else:
        library.update_meta(
            target,
            civitai=ref,
            default_prompt=meta.default_prompt or ", ".join(version.trained_words),
        )
    if cover and library.cover_path(target) is None:
        _cover_from(version.images, target)


class IdentifyResult(BaseModel):
    found: bool = Field(description="False when Civitai doesn't know the file's hash, or for shard sets")
    entry: library.ModelEntry


def identify(target: Path) -> bool:
    """Look a local file up on Civitai by SHA-256 and fill its sidecar and cover; False when Civitai doesn't know it."""
    digest = library.sha256(target)
    if digest is None:
        return False
    data = _get(f"/model-versions/by-hash/{digest}")
    if data is None:
        return False
    model = {"id": data["modelId"], **(data.get("model") or {})}
    _apply_version(target, _version(data, model.get("type") or ""), model, cover=True)
    return True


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
    version: CivitaiVersion = Field(exclude=True)
    model: dict = Field(exclude=True)


# shortcut: downloads live in memory and vanish on restart (a partial file resumes when queued again)
downloads: dict[str, Download] = {}
_queue: asyncio.Queue[Download] = asyncio.Queue()
_shutting_down = False


async def submit(req: DownloadRequest) -> Download:
    """Runs on the event loop, which owns `downloads` and `_queue`; only the API call goes to a thread."""
    data = await asyncio.to_thread(_get, f"/model-versions/{req.version_id}")
    if data is None:
        raise ValueError(f"model version {req.version_id} not found")
    model = {"id": data["modelId"], **(data.get("model") or {})}
    version = _version(data, model.get("type") or "")
    file = next((f for f in version.files if f.id == req.file_id), None)
    if file is None:
        raise ValueError("file not found in this version, or not a .safetensors file")
    if req.folder not in version.folders:
        raise ValueError(f"{model.get('type')} for {version.base_model} cannot go into {req.folder}")
    name = models.validate_safetensors_relpath(file.name)
    target = models.model_path(req.folder, name)
    if target.exists():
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
    return dl


def cancel(dl: Download) -> None:
    dl.cancel = True
    if dl.status == "queued":
        dl.status = "cancelled"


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
        try:
            await asyncio.to_thread(_download, dl)
            dl.status = "done"
            log.info("Downloaded %s into %s", dl.name, dl.folder)
        except InterruptedError:
            dl.status = "cancelled"
        except Exception as e:  # one failed download must not kill the worker
            log.exception("Download of %s failed", dl.name)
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
        with part.open("rb") as f:
            while chunk := f.read(CHUNK):
                hasher.update(chunk)
    req = _request(dl.url, {"Range": f"bytes={offset}-"} if offset else None)
    try:
        res = urllib.request.urlopen(req, timeout=60)
    except urllib.error.HTTPError as e:
        if e.code == 416:  # the part already holds every byte
            res = None
        else:
            raise CivitaiError(f"Civitai returned {e.code}: {_error_message(e)}") from e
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
            raise CivitaiError("the connection closed early; download again to resume")
    if dl.cancel:
        if not _shutting_down:
            part.unlink(missing_ok=True)
        raise InterruptedError("download cancelled")
    if dl.sha256 and hasher.hexdigest().upper() != dl.sha256.upper():
        part.unlink(missing_ok=True)
        raise CivitaiError("SHA-256 mismatch; the partial file was removed, try again")
    if target.exists():
        raise FileExistsError(f"{dl.name} appeared in {dl.folder} during the download")
    os.replace(part, target)
    # a sidecar or cover left by an earlier file of the same name describes something else
    library.write_meta(target, library.ModelMeta())
    library.remove_cover(target)
    if dl.sha256:
        st = target.stat()
        library.update_meta(target, sha256=dl.sha256.upper(), hashed_size=st.st_size, hashed_mtime_ns=st.st_mtime_ns)
    _apply_version(target, dl.version, dl.model, cover=True)
