"""Local model directory layout, shard scanning, path validation, and GenerateParams."""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import Any

from pydantic import Field, model_validator

from . import MODELS, lnk
from .architectures import ARCHITECTURES, GGUF_FOLDERS, SLOT_FOLDERS, find_default_source, resolve_variant
from .schemas import (
    ArchitectureId,
    BatchSeedMode,
    CacheOptions,
    LoraRef,
    ModelsCatalog,
    SamplingOptions,
    Seed,
    migrate_legacy_architecture,
)

_SHARD_RE = re.compile(r"^(.+)-(\d{5})-of-(\d{5})\.safetensors$", re.IGNORECASE)


def validate_common_generation_fields(obj: Any) -> None:
    """Normalize and validate fields shared by GenerateParams and ProfileGeneration without touching unset fields."""
    if obj.components is not None:
        obj.components = {k: validate_component_relpath(v) for k, v in obj.components.items() if v.strip()}
    if obj.loras is not None:
        for lora in obj.loras:
            lora.file = validate_safetensors_relpath(lora.file)
        if len({lora.file for lora in obj.loras}) != len(obj.loras):
            raise ValueError("each LoRA can only be added once")
    if obj.sampler is not None:
        obj.sampler = obj.sampler.strip() or None
    if obj.scheduler is not None:
        obj.scheduler = obj.scheduler.strip() or None


class GenerateParams(SamplingOptions):
    """Omitted sampler, schedule type and sampling options are filled with the architecture defaults."""

    architecture: ArchitectureId = "sdxl"
    variant: str | None = Field(None, description="Architecture variant (e.g. turbo); omitted uses the default")
    components: dict[str, str] = Field(default_factory=dict)
    loras: list[LoraRef] = Field(default_factory=list)
    prompt: str = Field(min_length=1)
    negative_prompt: str = ""
    width: int = Field(1024, ge=256, le=2048, multiple_of=8)
    height: int = Field(1024, ge=256, le=2048, multiple_of=8)
    steps: int = Field(25, ge=1, le=150)
    cfg: float = Field(7.0, ge=0, le=30)
    sampler: str | None = None
    scheduler: str | None = Field(None, description="Schedule type, e.g. Karras")
    seed: Seed | None = Field(None, description="random if omitted")
    batch_size: int = Field(1, ge=1, le=16, description="Images generated in parallel per batch")
    batch_count: int = Field(1, ge=1, le=100, description="Number of sequential batches to run")
    batch_seed_mode: BatchSeedMode = Field("increment", description="How seeds are assigned across images in a batch")
    cache: CacheOptions | None = Field(
        None, description="Denoiser cache; omitted parameters use the architecture's defaults, null turns it off"
    )

    @model_validator(mode="before")
    @classmethod
    def _migrate_legacy(cls, data: Any) -> Any:
        return migrate_legacy_architecture(data)

    @model_validator(mode="after")
    def _validate_model_selection(self):
        validate_common_generation_fields(self)

        arch = ARCHITECTURES[self.architecture]
        active_variant = resolve_variant(arch, self.variant)
        self.variant = active_variant.id if active_variant is not None else None
        default_sampler = (
            active_variant.default_sampler
            if active_variant is not None and active_variant.default_sampler is not None
            else arch.default_sampler
        )
        defaults = active_variant.defaults if active_variant is not None else arch.defaults
        caches = active_variant.caches if active_variant is not None else arch.caches

        if arch.samplers:
            self.sampler = self.sampler or default_sampler
            if self.sampler not in arch.samplers:
                raise ValueError(
                    f"{arch.label} does not support sampler '{self.sampler}'; choose one of: {', '.join(arch.samplers)}"
                )
            schedules = arch.schedulers[self.sampler]
            self.scheduler = self.scheduler or schedules[0]
            if self.scheduler not in schedules:
                raise ValueError(
                    f"{self.sampler} does not support schedule type '{self.scheduler}'; choose one of: {', '.join(schedules)}"
                )
        elif self.sampler is not None:
            raise ValueError(f"{arch.label} does not support custom samplers")
        else:
            self.scheduler = None

        for name, default in defaults.model_dump().items():
            if default is None:
                setattr(self, name, None)
            elif getattr(self, name) is None:
                setattr(self, name, default)
        if self.skip_layer_start is not None and self.skip_layer_start > self.skip_layer_stop:
            raise ValueError("skip_layer_start must not exceed skip_layer_stop")
        if self.prediction == "v_prediction" and self.sampler in arch.v_pred_unsupported_samplers:
            raise ValueError(f"{self.sampler} does not support v-prediction models")
        if self.prediction == "v_prediction" and self.scheduler in arch.v_pred_unsupported_schedules:
            raise ValueError(f"The {self.scheduler} schedule does not support v-prediction models")
        if arch.dit_layers is not None:
            for layer in (*(self.skip_layers or ()), *(self.slg_layers or ())):
                if layer >= arch.dit_layers:
                    raise ValueError(f"{arch.label} skip layers must be 0-{arch.dit_layers - 1}, got {layer}")

        if self.cache is not None:
            default = next((c for c in caches if c.method == self.cache.method), None)
            if default is None:
                raise ValueError(f"{arch.label} does not support the {self.cache.method} cache")
            self.cache = default.model_copy(update=self.cache.model_dump(exclude_unset=True))

        mult = arch.dimension_multiple
        if self.width % mult != 0 or self.height % mult != 0:
            raise ValueError(
                f"{arch.label} requires width and height divisible by {mult}, got {self.width}x{self.height}"
            )
        return self

    def model_summary(self) -> str:
        primary = (
            self.components.get("checkpoint")
            or self.components.get("diffusion_model")
            or next(iter(self.components.values()), "")
        )
        return f"{self.architecture}: {primary}" if primary else self.architecture


def ensure_model_dirs() -> None:
    """Create every architecture's component folders inside data/models."""
    for folder in SLOT_FOLDERS:
        (MODELS / folder).mkdir(parents=True, exist_ok=True)


def shard_paths(path: Path) -> list[Path]:
    """Return every file of a shard folder or of a set named like model-00001-of-00004.safetensors, or just path."""
    if path.is_dir():
        path = next((p for p in sorted(path.iterdir()) if _SHARD_RE.match(p.name)), path)
    m = _SHARD_RE.match(path.name)
    if not m:
        return [path]
    prefix, count = m.group(1), int(m.group(3))
    if count < 1:
        return [path]
    return [path.with_name(f"{prefix}-{k:05d}-of-{count:05d}{path.suffix}") for k in range(1, count + 1)]


def is_weight_file(folder: str, name: str) -> bool:
    """Return whether a component folder loads files with this name's extension."""
    return name.lower().endswith((".safetensors", ".gguf") if folder in GGUF_FOLDERS else ".safetensors")


def component_ready(path: Path) -> bool:
    """Return whether path is a weight file or a shard set with every shard in place."""
    return all(p.is_file() for p in shard_paths(path))


def _shortcuts(folder: Path) -> list[tuple[Path, Path]]:
    """Every Windows shortcut in a component folder with its target; none on other systems."""
    if sys.platform != "win32":
        return []
    return [(link, target) for link in sorted(folder.glob("*.lnk")) if (target := lnk.target(link))]


def find_shortcuts(path: Path) -> list[tuple[Path, Path]]:
    """Return the shortcuts that stand in for a model missing from path itself, with their unchecked targets."""
    if path.exists():
        return []
    name = path.name.casefold()  # Windows file names ignore case
    return [(link, target) for link, target in _shortcuts(path.parent) if target.name.casefold() == name]


def follow(path: Path) -> Path:
    """Return where a model's weights are: path, or the target of the shortcut standing in for it. Only read there."""
    shortcuts = find_shortcuts(path)
    if not shortcuts:
        return path
    for _, target in shortcuts:
        if component_ready(target):
            return target
    link, target = shortcuts[0]
    raise FileNotFoundError(f"shortcut '{link.name}' points to a missing or incomplete model: {target}")


def model_files(folder: str) -> dict[str, Path]:
    """Return every ready model of a component folder by name, with where its weights are."""
    base = MODELS / folder
    if not base.is_dir():
        return {}
    found: dict[str, Path] = {}
    seen: set[str] = set()
    linked = [target for _, target in _shortcuts(base) if not (base / target.name).exists()]
    for p in (*base.iterdir(), *linked):
        name = p.name.casefold()
        if name.startswith(".") or (name in seen and p in linked):
            continue
        shard = _SHARD_RE.match(p.name)
        try:
            if p.is_file() and (not is_weight_file(folder, p.name) or (shard and int(shard.group(2)) != 1)):
                continue
            ready = component_ready(p)
        except OSError:  # one unreadable folder must not hide every other model
            continue
        if ready:
            found[p.name] = p
            seen.add(name)
    return dict(sorted(found.items()))


def catalog() -> ModelsCatalog:
    """Ensure model folders exist and return architectures and discovered model files."""
    ensure_model_dirs()
    return ModelsCatalog(
        models_dir=str(MODELS),
        architectures=list(ARCHITECTURES.values()),
        files={folder: list(model_files(folder)) for folder in SLOT_FOLDERS},
    )


def validate_component_relpath(relpath: str) -> str:
    """Validate a model file or shard folder name directly inside a component folder."""
    name = relpath.strip()
    if not name:
        raise ValueError("component filename cannot be empty")
    if name in (".", "..") or any(c in name for c in "/\\:"):
        raise ValueError(f"invalid component path: {relpath}")
    return name


def validate_safetensors_relpath(relpath: str) -> str:
    """Validate a .safetensors file name directly inside a component folder."""
    clean = validate_component_relpath(relpath)
    if not clean.lower().endswith(".safetensors"):
        raise ValueError(f"only .safetensors files are supported: {relpath}")
    return clean


def model_path(folder: str, name: str) -> Path:
    """Join a validated name onto a model folder, rejecting anything that would land outside it."""
    base = os.path.normpath(MODELS / folder)
    target = os.path.normpath(os.path.join(base, name))
    if not target.startswith(base + os.sep):
        raise ValueError(f"invalid component path: {name}")
    return Path(target)


def resolve_lora(architecture: ArchitectureId, relpath: str) -> Path:
    folder = ARCHITECTURES[architecture].lora_folder
    clean = validate_safetensors_relpath(relpath)
    target = follow(model_path(folder, clean))
    if not target.is_file():
        raise FileNotFoundError(f"LoRA not found in {folder}: {clean}")
    return target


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
        clean = validate_component_relpath(raw)
        target = follow(model_path(slot.folder, clean))
        if target.is_file() and not is_weight_file(slot.folder, clean):
            supported = ".safetensors and .gguf" if slot.folder in GGUF_FOLDERS else ".safetensors"
            raise ValueError(f"only {supported} files are supported: {clean}")
        if component_ready(target) or (
            allow_missing_defaults and find_default_source(architecture, slot.key, clean) is not None
        ):
            resolved[slot.key] = target
        else:
            raise FileNotFoundError(f"model file not found in {slot.folder}: {clean}")
    return resolved
