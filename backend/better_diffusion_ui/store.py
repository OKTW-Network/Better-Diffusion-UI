"""Image storage: parameters live in PNG metadata (A1111-compatible `parameters` + our `better_diffusion_ui` JSON)."""

import io
import json
import os
import re
import secrets
from datetime import datetime
from pathlib import Path
from typing import Any

from PIL import Image
from PIL.PngImagePlugin import PngInfo
from pydantic import model_validator

from . import DATA, schemas

OUTPUTS = DATA / "outputs"
THUMB_SIDE = 256  # history tiles are ~112 CSS px squares; covers 2x DPR
_ID = re.compile(r"(\d{4})(\d{2})(\d{2})-\d{6}-[0-9a-f]{4}")


class ImageMeta(schemas.SamplingOptions):
    id: str
    created_at: str
    model: str
    architecture: schemas.ArchitectureId
    variant: str | None = None
    components: dict[str, str]
    loras: list[schemas.LoraRef] = []  # noqa: RUF012
    prompt: str
    negative_prompt: str
    width: int
    height: int
    steps: int
    cfg: float
    seed: schemas.Seed
    sampler: str
    scheduler: str | None = None
    duration_sec: float
    timings: schemas.Timings | None = None
    cpu_offload: schemas.CpuOffloadMode | None = None
    batch_id: str | None = None
    batch_size: int | None = None
    batch_count: int | None = None
    batch_seed_mode: schemas.BatchSeedMode | None = None
    batch_pos: int | None = None
    cache: schemas.CacheOptions | None = None

    @model_validator(mode="before")
    @classmethod
    def _migrate_legacy(cls, data: Any) -> Any:
        return schemas.migrate_legacy_architecture(data)


def path_of(image_id: str) -> Path | None:
    """The id comes from user requests; only the fixed format is accepted, preventing path traversal."""
    m = _ID.fullmatch(image_id)
    if not m:
        return None
    base = os.path.normpath(OUTPUTS)
    path = os.path.normpath(os.path.join(base, f"{m[1]}-{m[2]}-{m[3]}", f"{image_id}.png"))
    if not path.startswith(base + os.sep):  # redundant with the regex, but the form CodeQL recognizes
        return None
    return Path(path)


def a1111_parameters(m: ImageMeta, hashes: dict[str, str] | None = None) -> str:
    """`hashes` are the models' SHA-256 from library.hashes, written in the usual 10-digit short form."""
    short = {key: digest[:10].lower() for key, digest in (hashes or {}).items()}
    lines = [m.prompt + "".join(f" <lora:{Path(lora.file).stem}:{lora.weight}>" for lora in m.loras)]
    if m.negative_prompt:
        lines.append(f"Negative prompt: {m.negative_prompt}")
    summary = f"Steps: {m.steps}, Sampler: {m.sampler}, "
    if m.scheduler:
        summary += f"Schedule type: {m.scheduler}, "
    summary += f"CFG scale: {m.cfg}, Seed: {m.seed}, Size: {m.width}x{m.height}"
    if model_hash := short.get("checkpoint") or short.get("diffusion_model"):
        summary += f", Model hash: {model_hash}"
    # some parsers split "Model: sdxl: name" at the second colon and lose the model
    summary += f", Model: {m.model.removeprefix(f'{m.architecture}: ')}"
    if m.shift is not None:
        summary += f", Shift: {m.shift}"
    if m.clip_skip is not None:
        summary += f", Clip skip: {m.clip_skip}"
    if vae := m.components.get("vae"):
        summary += f", VAE: {vae}"
    names = [Path(lora.file).stem for lora in m.loras]
    if lora_hashes := ", ".join(f"{name}: {short[f'lora:{name}']}" for name in names if f"lora:{name}" in short):
        summary += f", Lora hashes: {json.dumps(lora_hashes, ensure_ascii=False)}"
    if (m.batch_size or 1) > 1:
        summary += f", Batch size: {m.batch_size}"
    if (m.batch_count or 1) > 1:
        summary += f", Batch count: {m.batch_count}"
    if m.batch_pos is not None:
        summary += f", Batch pos: {m.batch_pos}"
    if m.cache is not None:
        options = m.cache.model_dump()
        # A1111 parsers split on commas, so the values are separated by spaces
        summary += f", Cache: {options.pop('method')} " + " ".join(f"{k}={v}" for k, v in options.items())
    lines.append(summary)
    return "\n".join(lines)


def save(image: Image.Image, fields: dict, hashes: dict[str, str] | None = None) -> ImageMeta:
    now = datetime.now()
    stamp = f"{now:%Y%m%d-%H%M%S}"
    while True:
        image_id = f"{stamp}-{secrets.token_hex(2)}"
        path = path_of(image_id)
        if not path.exists():
            break
    meta = ImageMeta(
        id=image_id,
        created_at=now.astimezone().isoformat(timespec="seconds"),
        **fields,
    )
    path.parent.mkdir(parents=True, exist_ok=True)

    info = PngInfo()
    # Pillow switches to iTXt automatically for non-Latin-1 text (e.g. Chinese prompts)
    info.add_text("parameters", a1111_parameters(meta, hashes))
    info.add_text("better_diffusion_ui", meta.model_dump_json(exclude_none=True))

    tmp = path.with_suffix(".tmp")
    image.save(tmp, format="PNG", pnginfo=info)
    os.replace(tmp, path)  # rename only after a full write, so a crash never leaves a partial file
    return meta


def read(path: Path) -> ImageMeta | None:
    # .info, not .text: our text chunks precede the image data, so no full decode is needed
    try:
        with Image.open(path) as im:
            raw = im.info.get("better_diffusion_ui")
        return ImageMeta.model_validate_json(raw) if raw else None
    except (OSError, ValueError):  # skip broken or foreign PNGs instead of failing the whole gallery
        return None


def thumbnail(path: Path) -> bytes:
    """Lossless WebP with the short side at THUMB_SIDE, made on every request; decoding the PNG is most of the cost."""
    with Image.open(path) as im:
        # keep alpha (e.g. RGBA VAEs); convert before resizing, which would use nearest-neighbor on palette images
        im = im.convert("RGBA" if im.has_transparency_data else "RGB")
        # short side, not long side: tiles crop to a square, so a portrait image must stay sharp across its width
        scale = THUMB_SIDE / min(im.size)
        if scale < 1:
            im = im.resize((round(im.width * scale), round(im.height * scale)), reducing_gap=2.0)
        buf = io.BytesIO()
        # method 0 + quality 0 (lowest effort): higher efforts shrink the file little and cost far more time
        im.save(buf, format="WEBP", lossless=True, method=0, quality=0)
    return buf.getvalue()


def list_images() -> list[ImageMeta]:
    # shortcut: rescans the whole directory every call; build an in-memory cache at startup
    # once tens of thousands of images make this slow
    paths = sorted(OUTPUTS.glob("*/*.png"), key=lambda p: p.name, reverse=True)
    return [m for p in paths if (m := read(p))]


def delete(image_id: str) -> bool:
    path = path_of(image_id)
    if not path or not path.is_file():
        return False
    try:
        path.unlink()
    except FileNotFoundError:
        return False
    try:
        path.parent.rmdir()
    except OSError:
        pass
    return True
