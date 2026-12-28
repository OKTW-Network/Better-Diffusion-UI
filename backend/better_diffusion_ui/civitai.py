"""Civitai REST API: model search and hash-based identification."""

from __future__ import annotations

import json
import logging
import re
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from PIL.Image import DecompressionBombError
from pydantic import BaseModel, Field

from . import DATA, architectures, auth, library, schemas

log = logging.getLogger(__name__)

API = "https://civitai.com/api/v1"
KEY_PATH = DATA / "civitai_token"
USER_AGENT = "better-diffusion-ui"

# Civitai baseModel -> architectures whose folders can take it
BASE_MODELS: dict[str, tuple[schemas.ArchitectureId, ...]] = {
    "SDXL 1.0": ("sdxl",),
    "Pony": ("sdxl",),
    "Illustrious": ("sdxl",),
    "NoobAI": ("sdxl",),
    "SDXL Lightning": ("sdxl",),
    "SDXL Hyper": ("sdxl",),
    "Anima": ("anima", "anima_3_8b"),
    "Krea 2": ("krea2",),
    "MOSS Image": ("moss_image",),
    "ZImageBase": ("z_image",),
    "ZImageTurbo": ("z_image_turbo",),
}
# search filter option -> Civitai baseModels it covers
BASE_MODEL_FILTERS: dict[str, list[str]] = {
    "SDXL": [b for b, archs in BASE_MODELS.items() if "sdxl" in archs],
    **{b: [b] for b, archs in BASE_MODELS.items() if "sdxl" not in archs},
}
LORA_TYPES = ("LORA", "LoCon", "DoRA")
MODEL_TYPES = ("Checkpoint", *LORA_TYPES, "VAE")
# model type, or the type of a file attached to a model -> slots it goes into
_SLOT_KEYS = {
    "Checkpoint": ("checkpoint", "diffusion_model"),
    "VAE": ("vae",),
    "Text Encoder": ("text_encoder", "text_encoder_2"),
}
SFW_MAX_LEVEL = 2  # PG and PG-13


class CivitaiError(Exception):
    pass


def target_folders(model_type: str, base_model: str) -> list[str]:
    """Model folders a Civitai file of this type and base model can go into; empty when unsupported."""
    out: list[str] = []
    for arch_id in BASE_MODELS.get(base_model, ()):
        arch = architectures.ARCHITECTURES[arch_id]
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


def build_request(url: str, headers: dict[str, str] | None = None) -> urllib.request.Request:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **(headers or {})})
    if key := api_key():
        # unredirected: downloads redirect to a signed storage URL, which must not receive the key
        req.add_unredirected_header("Authorization", f"Bearer {key}")
    return req


def error_message(e: urllib.error.HTTPError) -> str:
    try:
        body = json.loads(e.read() or b"{}")
        return str(body.get("message") or body.get("error") or e.reason)
    except (ValueError, OSError, AttributeError):
        return str(e.reason)


def get_json(path: str, params: list[tuple[str, str]] | None = None) -> dict | None:
    """GET a Civitai API path; None on 404."""
    url = f"{API}{path}" + (f"?{urllib.parse.urlencode(params)}" if params else "")
    try:
        with urllib.request.urlopen(build_request(url), timeout=30) as res:
            return json.load(res)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise CivitaiError(f"Civitai returned {e.code}: {error_message(e)}") from e
    except OSError as e:
        raise CivitaiError(f"cannot reach Civitai: {e}") from e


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
    folders: list[str] = Field(description="Model folders it can be downloaded into; empty when unsupported")


class CivitaiVersion(BaseModel):
    id: int
    name: str
    base_model: str
    trained_words: list[str]
    files: list[CivitaiFile] = Field(description="SafeTensor files only")
    images: list[CivitaiImage]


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
    return CivitaiStatus(has_key=api_key() is not None, base_models=list(BASE_MODEL_FILTERS), types=list(MODEL_TYPES))


def parse_version(v: dict, model_type: str) -> CivitaiVersion:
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
                folders=target_folders(
                    f["type"] if f.get("type") in _SLOT_KEYS else model_type, v.get("baseModel") or ""
                ),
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
    )


def parse_model(m: dict) -> CivitaiModel:
    model_type = m.get("type") or ""
    return CivitaiModel(
        id=m["id"],
        name=m.get("name") or "",
        type=model_type,
        is_lora=model_type in LORA_TYPES,
        nsfw=bool(m.get("nsfw")),
        creator=(m.get("creator") or {}).get("username"),
        versions=[parse_version(v, model_type) for v in m.get("modelVersions") or []],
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
    if (ref := model_ref(query)) and (m := get_json(f"/models/{ref[0]}")):
        m["modelVersions"] = sorted(m.get("modelVersions") or [], key=lambda v: v.get("id") != ref[1])
        return CivitaiSearch(items=[parse_model(m)])
    params = [("limit", "24"), ("sort", sort), ("period", period), ("nsfw", str(nsfw).lower())]
    if query.strip():
        params.append(("query", query.strip()))
    params += [("types", t) for t in types or MODEL_TYPES]
    params += [("baseModels", b) for f in base_models or BASE_MODEL_FILTERS for b in BASE_MODEL_FILTERS.get(f, [f])]
    if cursor:
        params.append(("cursor", cursor))
    data = get_json("/models", params) or {}
    items = [parse_model(m) for m in data.get("items") or []]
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


def apply_version(target: Path, version: CivitaiVersion, model: dict, cover: bool) -> None:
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
    data = get_json(f"/model-versions/by-hash/{digest}")
    if data is None:
        return False
    model = {"id": data["modelId"], **(data.get("model") or {})}
    apply_version(target, parse_version(data, model.get("type") or ""), model, cover=True)
    return True
