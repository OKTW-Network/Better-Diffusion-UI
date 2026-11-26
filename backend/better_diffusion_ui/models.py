"""Local model catalog, ComfyUI-style directory layout, and path validation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from . import MODELS

ComponentFolder = Literal["checkpoints", "diffusion_models", "text_encoders", "vae"]
COMPONENT_FOLDERS: tuple[ComponentFolder, ...] = (
    "checkpoints",
    "diffusion_models",
    "text_encoders",
    "vae",
)
CONFIGS_DIR = MODELS / "configs"
ArchitectureId = Literal["sdxl", "sdxl_split", "anima", "moss_image"]
CpuOffloadMode = Literal["off", "model", "sequential"]

MOSS_CONFIG_REVISION = "f972bd4b4b9e3852133cc5da954d87bc32cd8fb9"
MOSS_PIPELINE_SHA256 = "1dac1aca9feb1bfdfc727a401e4b67d61a505d3190706d1b7d2d784f88678b31"


@dataclass(frozen=True)
class DefaultWeightSource:
    filename: str
    repo_id: str
    repo_file: str
    revision: str | None = None


@dataclass(frozen=True)
class ConfigRepoSource:
    repo_id: str
    revision: str | None = None


class ComponentSlot(BaseModel):
    key: str
    label: str
    folder: ComponentFolder
    required: bool = True
    default_files: list[str] = Field(default_factory=list)


class ArchitectureInfo(BaseModel):
    id: ArchitectureId
    label: str
    default_config: str
    default_steps: int
    default_cfg: float
    dimension_multiple: int
    slots: list[ComponentSlot]


class ModelsCatalog(BaseModel):
    models_dir: str
    architectures: list[ArchitectureInfo]
    files: dict[ComponentFolder, list[str]]
    configs: list[str]


DEFAULT_CONFIG_REPOS: dict[ArchitectureId, ConfigRepoSource] = {
    "sdxl": ConfigRepoSource("stabilityai/stable-diffusion-xl-base-1.0"),
    "sdxl_split": ConfigRepoSource("stabilityai/stable-diffusion-xl-base-1.0"),
    "anima": ConfigRepoSource("circlestone-labs/Anima-Base-v1.0-Diffusers"),
    "moss_image": ConfigRepoSource("OpenMOSS-Team/MOSS-Image-SFT", revision=MOSS_CONFIG_REVISION),
}

DEFAULT_WEIGHT_SOURCES: dict[tuple[ArchitectureId, str], tuple[DefaultWeightSource, ...]] = {
    ("sdxl", "checkpoint"): (
        DefaultWeightSource(
            filename="sd_xl_base_1.0.safetensors",
            repo_id="stabilityai/stable-diffusion-xl-base-1.0",
            repo_file="sd_xl_base_1.0.safetensors",
        ),
    ),
    ("sdxl", "vae"): (
        DefaultWeightSource(
            filename="sdxl_vae.safetensors",
            repo_id="madebyollin/sdxl-vae-fp16-fix",
            repo_file="sdxl_vae.safetensors",
        ),
    ),
    ("sdxl_split", "diffusion_model"): (
        DefaultWeightSource(
            filename="sdxl_base_1.0_unet_fp16.safetensors",
            repo_id="stabilityai/stable-diffusion-xl-base-1.0",
            repo_file="unet/diffusion_pytorch_model.fp16.safetensors",
        ),
    ),
    ("sdxl_split", "text_encoder"): (
        DefaultWeightSource(
            filename="sdxl_clip_l_fp16.safetensors",
            repo_id="stabilityai/stable-diffusion-xl-base-1.0",
            repo_file="text_encoder/model.fp16.safetensors",
        ),
    ),
    ("sdxl_split", "text_encoder_2"): (
        DefaultWeightSource(
            filename="sdxl_clip_g_fp16.safetensors",
            repo_id="stabilityai/stable-diffusion-xl-base-1.0",
            repo_file="text_encoder_2/model.fp16.safetensors",
        ),
    ),
    ("sdxl_split", "vae"): (
        DefaultWeightSource(
            filename="sdxl_vae.safetensors",
            repo_id="madebyollin/sdxl-vae-fp16-fix",
            repo_file="sdxl_vae.safetensors",
        ),
    ),
    ("anima", "diffusion_model"): (
        DefaultWeightSource(
            filename="anima-aesthetic-v1.1.safetensors",
            repo_id="circlestone-labs/Anima",
            repo_file="split_files/diffusion_models/anima-aesthetic-v1.1.safetensors",
        ),
        DefaultWeightSource(
            filename="anima-turbo-v1.1.safetensors",
            repo_id="circlestone-labs/Anima",
            repo_file="split_files/diffusion_models/anima-turbo-v1.1.safetensors",
        ),
        DefaultWeightSource(
            filename="anima-base-v1.0.safetensors",
            repo_id="circlestone-labs/Anima",
            repo_file="split_files/diffusion_models/anima-base-v1.0.safetensors",
        ),
    ),
    ("anima", "text_encoder"): (
        DefaultWeightSource(
            filename="qwen_3_06b_base.safetensors",
            repo_id="circlestone-labs/Anima",
            repo_file="split_files/text_encoders/qwen_3_06b_base.safetensors",
        ),
    ),
    ("anima", "vae"): (
        DefaultWeightSource(
            filename="qwen_image_vae.safetensors",
            repo_id="circlestone-labs/Anima",
            repo_file="split_files/vae/qwen_image_vae.safetensors",
        ),
    ),
    ("moss_image", "diffusion_model"): (
        DefaultWeightSource(
            filename="moss_image_sft_bf16.safetensors",
            repo_id="Comfy-Org/MOSS-Image",
            repo_file="diffusion_models/moss_image_sft_bf16.safetensors",
        ),
        DefaultWeightSource(
            filename="moss_image_base_bf16.safetensors",
            repo_id="Comfy-Org/MOSS-Image",
            repo_file="diffusion_models/moss_image_base_bf16.safetensors",
        ),
    ),
    ("moss_image", "text_encoder"): (
        DefaultWeightSource(
            filename="qwen3.5_9b_bf16.safetensors",
            repo_id="Comfy-Org/MOSS-Image",
            repo_file="text_encoders/qwen3.5_9b_bf16.safetensors",
        ),
    ),
    ("moss_image", "vae"): (
        DefaultWeightSource(
            filename="flux2-vae_small.safetensors",
            repo_id="Comfy-Org/MOSS-Image",
            repo_file="vae/flux2-vae_small.safetensors",
        ),
    ),
}


def _slot(
    arch_id: ArchitectureId,
    key: str,
    label: str,
    folder: ComponentFolder,
    *,
    required: bool = True,
) -> ComponentSlot:
    sources = DEFAULT_WEIGHT_SOURCES.get((arch_id, key), ())
    return ComponentSlot(
        key=key,
        label=label,
        folder=folder,
        required=required,
        default_files=[s.filename for s in sources],
    )


ARCHITECTURES: dict[ArchitectureId, ArchitectureInfo] = {
    "sdxl": ArchitectureInfo(
        id="sdxl",
        label="SDXL",
        default_config="sdxl",
        default_steps=25,
        default_cfg=7.0,
        dimension_multiple=8,
        slots=[
            _slot("sdxl", "checkpoint", "Checkpoint", "checkpoints"),
            _slot("sdxl", "vae", "VAE", "vae", required=False),
        ],
    ),
    "sdxl_split": ArchitectureInfo(
        id="sdxl_split",
        label="SDXL (Split)",
        default_config="sdxl",
        default_steps=25,
        default_cfg=7.0,
        dimension_multiple=8,
        slots=[
            _slot("sdxl_split", "diffusion_model", "Diffusion Model (UNet)", "diffusion_models"),
            _slot("sdxl_split", "text_encoder", "Text Encoder 1 (CLIP-L)", "text_encoders"),
            _slot("sdxl_split", "text_encoder_2", "Text Encoder 2 (CLIP-G)", "text_encoders"),
            _slot("sdxl_split", "vae", "VAE", "vae"),
        ],
    ),
    "anima": ArchitectureInfo(
        id="anima",
        label="Anima",
        default_config="anima",
        default_steps=30,
        default_cfg=4.0,
        dimension_multiple=16,
        slots=[
            _slot("anima", "diffusion_model", "Diffusion Model", "diffusion_models"),
            _slot("anima", "text_encoder", "Text Encoder (Qwen3-0.6B)", "text_encoders"),
            _slot("anima", "vae", "VAE (Qwen-Image)", "vae"),
        ],
    ),
    "moss_image": ArchitectureInfo(
        id="moss_image",
        label="MOSS-Image",
        default_config="moss_image",
        default_steps=50,
        default_cfg=3.0,
        dimension_multiple=16,
        slots=[
            _slot("moss_image", "diffusion_model", "Diffusion Model", "diffusion_models"),
            _slot("moss_image", "text_encoder", "Text Encoder (Qwen3.5-9B)", "text_encoders"),
            _slot("moss_image", "vae", "VAE (FLUX.2)", "vae"),
        ],
    ),
}


def ensure_model_dirs() -> None:
    """Create ComfyUI-style component directories and default config folders inside data/models."""
    MODELS.mkdir(parents=True, exist_ok=True)
    for folder in COMPONENT_FOLDERS:
        (MODELS / folder).mkdir(parents=True, exist_ok=True)
    CONFIGS_DIR.mkdir(parents=True, exist_ok=True)
    for config_name in {arch.default_config for arch in ARCHITECTURES.values()}:
        (CONFIGS_DIR / config_name).mkdir(parents=True, exist_ok=True)


def _scan_safetensors(folder: Path) -> list[str]:
    if not folder.is_dir():
        return []
    found: list[str] = []
    for p in folder.rglob("*"):
        if not p.is_file() or p.suffix.lower() != ".safetensors":
            continue
        rel = p.relative_to(folder)
        if any(part.startswith(".") for part in rel.parts):
            continue
        found.append(rel.as_posix())
    return sorted(found)


def catalog() -> ModelsCatalog:
    """Ensure model folders exist and return architectures, discovered .safetensors files, and configs."""
    ensure_model_dirs()
    files: dict[ComponentFolder, list[str]] = {
        folder: _scan_safetensors(MODELS / folder) for folder in COMPONENT_FOLDERS
    }
    configs = (
        sorted(p.name for p in CONFIGS_DIR.iterdir() if p.is_dir() and not p.name.startswith("."))
        if CONFIGS_DIR.is_dir()
        else []
    )
    return ModelsCatalog(
        models_dir=str(MODELS),
        architectures=list(ARCHITECTURES.values()),
        files=files,
        configs=configs,
    )


def validate_safetensors_relpath(relpath: str) -> str:
    """Validate and normalize a relative .safetensors path inside a component folder."""
    normalized = relpath.strip().replace("\\", "/")
    if not normalized:
        raise ValueError("component filename cannot be empty")
    if normalized.startswith("/") or ":" in normalized.split("/", 1)[0]:
        raise ValueError(f"invalid component path: {relpath}")
    parts = [part for part in normalized.split("/") if part]
    if not parts or any(part in (".", "..") for part in parts):
        raise ValueError(f"invalid component path: {relpath}")
    clean = "/".join(parts)
    if not clean.lower().endswith(".safetensors"):
        raise ValueError(f"only .safetensors files are supported: {relpath}")
    return clean


def validate_config_name(name: str) -> str:
    """Validate a config directory name under data/models/configs."""
    clean = name.strip()
    if not clean or clean in (".", "..") or clean.startswith(".") or any(c in clean for c in ("/", "\\", ":")):
        raise ValueError(f"invalid config name: {name}")
    return clean


def _component_target(folder: ComponentFolder, relpath: str) -> tuple[str, Path]:
    clean = validate_safetensors_relpath(relpath)
    base = (MODELS / folder).resolve()
    target = (base / clean).resolve()
    if not target.is_relative_to(base):
        raise ValueError(f"component path escapes {folder}: {relpath}")
    return clean, target


def find_default_source(
    architecture: ArchitectureId, slot_key: str, filename: str | None = None
) -> DefaultWeightSource | None:
    """Look up a registered default Hugging Face weight source for an architecture slot."""
    sources = DEFAULT_WEIGHT_SOURCES.get((architecture, slot_key), ())
    if not sources:
        return None
    if filename is None:
        return sources[0]
    return next((src for src in sources if src.filename == filename), None)


def resolve_components(
    architecture: ArchitectureId,
    components: dict[str, str],
    *,
    allow_missing_defaults: bool = False,
) -> dict[str, Path]:
    """Validate and resolve all component files for an architecture."""
    arch = ARCHITECTURES[architecture]
    slots_by_key = {slot.key: slot for slot in arch.slots}
    unknown = set(components) - set(slots_by_key)
    if unknown:
        raise ValueError(f"unknown component(s) for {architecture}: {', '.join(sorted(unknown))}")

    resolved: dict[str, Path] = {}
    for slot in arch.slots:
        raw = (components.get(slot.key) or "").strip()
        if not raw:
            if slot.required:
                raise ValueError(f"missing required component '{slot.key}' ({slot.label}) for {architecture}")
            continue
        clean, target = _component_target(slot.folder, raw)
        if target.is_file():
            resolved[slot.key] = target
        elif allow_missing_defaults and find_default_source(architecture, slot.key, clean) is not None:
            resolved[slot.key] = target
        else:
            raise FileNotFoundError(f"safetensors file not found in {slot.folder}: {clean}")
    return resolved


def is_default_config(arch: ArchitectureInfo, config_name: str | None) -> bool:
    """Return True if config_name selects the architecture's built-in default config folder."""
    return config_name is None or not config_name.strip() or config_name.strip() == arch.default_config


def resolve_config_dir(architecture: ArchitectureId, config_name: str | None) -> Path:
    """Validate the target config directory (without downloading default configs)."""
    arch = ARCHITECTURES[architecture]
    ensure_model_dirs()
    if is_default_config(arch, config_name):
        return CONFIGS_DIR / arch.default_config
    assert config_name is not None
    clean = validate_config_name(config_name)
    target = (CONFIGS_DIR / clean).resolve()
    if not target.is_relative_to(CONFIGS_DIR.resolve()):
        raise ValueError(f"invalid config name: {config_name}")
    if not target.is_dir():
        raise FileNotFoundError(f"custom config folder not found in configs: {clean}")
    return target
