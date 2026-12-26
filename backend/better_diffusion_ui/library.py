"""Local model library: a `<stem>.bdui.json` sidecar and `<stem>.preview.<ext>` cover next to each weight file."""

import hashlib
import io
import json
import logging
import os
import shutil
import threading
from collections import Counter
from pathlib import Path

from PIL import Image
from pydantic import BaseModel, Field
from safetensors import SafetensorError, safe_open

from . import architectures, models, schemas

log = logging.getLogger(__name__)

SIDECAR_SUFFIX = ".bdui.json"
# .preview.<ext> is the common cover-image sidecar convention, so existing covers next to weights show up as-is
COVER_EXTS = (".webp", ".png", ".jpg", ".jpeg")
COVER_MAX_SIDE = 512
_lock = threading.Lock()


class CivitaiRef(BaseModel):
    model_id: int
    version_id: int
    model_name: str
    version_name: str
    type: str
    base_model: str


class ModelMeta(BaseModel):
    """Sidecar contents; sha256 is cached against the file's size and mtime."""

    sha256: str | None = None
    hashed_size: int | None = None
    hashed_mtime_ns: int | None = None
    civitai: CivitaiRef | None = None
    trigger_words: list[str] = Field(default_factory=list)
    default_prompt: str = ""
    preferred_weight: float | None = Field(None, ge=-4, le=4)
    notes: str = ""
    cover_nsfw: bool = Field(False, description="Cover came from Civitai with an R or higher rating")
    calibration: schemas.CacheCalibration | None = Field(None, description="Replaces the built-in cache calibration")


class ModelMetaUpdate(BaseModel):
    trigger_words: list[str] = Field(default_factory=list)
    default_prompt: str = ""
    preferred_weight: float | None = Field(None, ge=-4, le=4)
    notes: str = ""


class ModelEntry(BaseModel):
    folder: str
    name: str
    size: int
    meta: ModelMeta
    cover: int | None = Field(None, description="Cover file mtime (cache key for the cover URL); null without a cover")


class HeaderInfo(BaseModel):
    title: str | None = None
    tags: list[str] = Field(default_factory=list, description="Most frequent training caption tags (kohya)")


def resolve(folder: str, name: str) -> Path:
    """Validate a model reference coming from a request; raises ValueError / FileNotFoundError."""
    if folder not in architectures.SLOT_FOLDERS:
        raise ValueError(f"unknown model folder: {folder}")
    clean = models.validate_component_relpath(name)
    target = models.model_path(folder, clean)
    weights = models.follow(target)
    # sidecars, covers, tokenizer files and download parts share the folder but are no models
    if clean.startswith(".") or (weights.is_file() and not models.is_weight_file(folder, clean)):
        raise ValueError(f"not a model: {name}")
    if not models.component_ready(weights):
        raise FileNotFoundError(f"model not found in {folder}: {name}")
    return target


def denoiser(p: models.GenerateParams) -> Path:
    """The model a cache calibration belongs to."""
    slot = architectures.ARCHITECTURES[p.architecture].slots[0]
    return models.model_path(slot.folder, p.components[slot.key])


def _stem(target: Path) -> Path:
    return target.with_name(target.name.removesuffix(".safetensors"))


def sidecar_path(target: Path) -> Path:
    return _stem(target).with_name(_stem(target).name + SIDECAR_SUFFIX)


def cover_path(target: Path) -> Path | None:
    stem = _stem(target)
    return next((p for ext in COVER_EXTS if (p := stem.with_name(f"{stem.name}.preview{ext}")).is_file()), None)


def read_meta(target: Path) -> ModelMeta:
    try:
        return ModelMeta.model_validate_json(sidecar_path(target).read_bytes())
    except (OSError, ValueError):
        return ModelMeta()


def write_meta(target: Path, meta: ModelMeta) -> ModelMeta:
    path = sidecar_path(target)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(meta.model_dump_json(indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return meta


def update_meta(target: Path, **changes) -> ModelMeta:
    """Change some fields of the sidecar. One with invalid contents is kept as .bak; one that cannot be read raises."""
    path = sidecar_path(target)
    with _lock:
        try:
            meta = ModelMeta.model_validate_json(path.read_bytes())
        except FileNotFoundError:
            meta = ModelMeta()
        except ValueError as e:
            backup = path.with_name(path.name + ".bak")
            os.replace(path, backup)
            log.warning("%s is invalid; moved it to %s and started a new one: %s", path, backup.name, e)
            meta = ModelMeta()
        return write_meta(target, meta.model_copy(update=changes))


def entry(folder: str, target: Path, weights: Path | None = None) -> ModelEntry:
    cover = cover_path(target)
    return ModelEntry(
        folder=folder,
        name=target.name,
        size=sum(p.stat().st_size for p in models.shard_paths(weights or models.follow(target))),
        meta=read_meta(target),
        cover=cover.stat().st_mtime_ns if cover else None,
    )


def list_entries() -> list[ModelEntry]:
    return [
        entry(folder, models.MODELS / folder / name, weights)
        for folder in architectures.SLOT_FOLDERS
        for name, weights in models.model_files(folder).items()
    ]


def used_by(p: models.GenerateParams) -> dict[str, Path]:
    """The models `p` selects, by slot key or "lora:<name>"."""
    arch = architectures.ARCHITECTURES[p.architecture]
    used = {s.key: models.model_path(s.folder, p.components[s.key]) for s in arch.slots if s.key in p.components}
    return used | {f"lora:{Path(lora.file).stem}": models.model_path(arch.lora_folder, lora.file) for lora in p.loras}


def cached_sha256(target: Path) -> str | None:
    """SHA-256 from the sidecar; None if there is none, or the file changed since or cannot be read."""
    meta = read_meta(target)
    try:
        st = models.follow(target).stat()
    except OSError:
        return None
    return meta.sha256 if (meta.hashed_size, meta.hashed_mtime_ns) == (st.st_size, st.st_mtime_ns) else None


def _is_single_file(weights: Path) -> bool:
    return not weights.is_dir() and len(models.shard_paths(weights)) == 1


def unhashed(p: models.GenerateParams) -> dict[Path, Path]:
    """{weight file: model} of the single-file models `p` selects that have no cached SHA-256."""
    files = {models.follow(target): target for target in used_by(p).values() if cached_sha256(target) is None}
    return {weights: target for weights, target in files.items() if _is_single_file(weights)}


def hashes(p: models.GenerateParams) -> dict[str, str]:
    """Cached SHA-256 of the models `p` selects, keyed like `used_by`."""
    return {key: digest for key, target in used_by(p).items() if (digest := cached_sha256(target))}


def sha256(target: Path) -> str | None:
    """SHA-256 of a single-file model (cached in the sidecar); None for shard sets, which Civitai never hosts."""
    weights = models.follow(target)
    if not _is_single_file(weights):
        return None
    if digest := cached_sha256(target):
        return digest
    st = weights.stat()
    with weights.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest().upper()
    update_meta(target, sha256=digest, hashed_size=st.st_size, hashed_mtime_ns=st.st_mtime_ns)
    return digest


def save_cover(target: Path, data: bytes, *, nsfw: bool = False) -> None:
    """Re-encode any image Pillow reads into a small WebP cover, replacing other cover files."""
    with Image.open(io.BytesIO(data)) as im:
        im.thumbnail((COVER_MAX_SIDE, COVER_MAX_SIDE))
        out = im.convert("RGBA" if im.mode in ("RGBA", "LA", "P") else "RGB")
    stem = _stem(target)
    path = stem.with_name(f"{stem.name}.preview.webp")
    tmp = path.with_name(path.name + ".tmp")
    out.save(tmp, format="WEBP", quality=90)
    remove_cover(target)  # only once the new cover is safely written
    os.replace(tmp, path)
    update_meta(target, cover_nsfw=nsfw)


def remove_cover(target: Path) -> None:
    while cover := cover_path(target):
        cover.unlink()


def delete_model(target: Path) -> None:
    """Delete a model (single file, flat shard set, or shard directory) along with its sidecar and covers.

    For a model behind shortcuts or a symlink, delete every link and never the weights they point to.
    """
    with _lock:
        if shortcuts := models.find_shortcuts(target):
            for link, _ in shortcuts:
                link.unlink()
        elif target.is_dir():
            if target.is_symlink() or target.is_junction():
                target.unlink()
            else:
                shutil.rmtree(target)
        else:
            for p in models.shard_paths(target):
                p.unlink(missing_ok=True)
        sidecar_path(target).unlink(missing_ok=True)
        remove_cover(target)


def header_info(target: Path) -> HeaderInfo:
    """Title and top caption tags from the safetensors header metadata, when the trainer wrote them."""
    try:
        with safe_open(str(models.shard_paths(models.follow(target))[0]), "np") as f:
            meta = f.metadata() or {}
    except (OSError, ValueError, SafetensorError):
        return HeaderInfo()
    counts: Counter[str] = Counter()
    try:
        for folder_tags in json.loads(meta.get("ss_tag_frequency") or "{}").values():
            counts.update({k.strip(): int(v) for k, v in folder_tags.items() if k.strip()})
    except (ValueError, AttributeError, TypeError):
        pass
    return HeaderInfo(
        title=meta.get("modelspec.title") or meta.get("ss_output_name"),
        tags=[tag for tag, _ in counts.most_common(20)],
    )
