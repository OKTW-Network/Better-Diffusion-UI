"""Saved generation & system profiles persisted as individual JSON files under data/profiles/."""

from __future__ import annotations

import json
import logging
import os
import re
import threading
from pathlib import Path
from typing import Annotated, Any

from pydantic import BaseModel, Field, ValidationError, create_model, field_validator, model_validator

from . import DATA, architectures, models, schemas, settings

log = logging.getLogger(__name__)
PROFILES = DATA / "profiles"
_lock = threading.Lock()
_INVALID_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f\x7f]+')
_WS_DOT = "." + "".join(c for c in map(chr, range(0x3001)) if c.isspace())
_MAX_STEM_BYTES = 240
_WIN_RESERVED = frozenset(
    {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}
)


def _partial_model(
    name: str,
    source: type[BaseModel],
    *,
    overrides: dict[str, Any] | None = None,
    base: type[BaseModel] = BaseModel,
) -> type[BaseModel]:
    """Derive a partial Pydantic model from source where every field is optional and defaults to None."""
    fields: dict[str, Any] = {}
    for key, info in source.model_fields.items():
        if overrides and key in overrides:
            fields[key] = overrides[key]
            continue
        ann = info.annotation
        if info.metadata:
            ann = Annotated[(ann, *info.metadata)]
        fields[key] = (ann, Field(None, description=info.description))
    return create_model(name, __base__=base, **fields)


class _ProfileGenerationBase(BaseModel):
    @model_validator(mode="before")
    @classmethod
    def _migrate_legacy(cls, data: Any) -> Any:
        return schemas.migrate_legacy_architecture(data)

    @model_validator(mode="after")
    def _validate_partial(self):
        models.validate_common_generation_fields(self)
        if (
            self.skip_layer_start is not None
            and self.skip_layer_stop is not None
            and self.skip_layer_start > self.skip_layer_stop
        ):
            raise ValueError("skip_layer_start must not exceed skip_layer_stop")
        return self


ProfileGeneration = _partial_model(
    "ProfileGeneration",
    models.GenerateParams,
    overrides={"prompt": (str, None)},
    base=_ProfileGenerationBase,
)
ProfileSystem = _partial_model("ProfileSystem", settings.SystemSettings)
_SECTIONS: dict[str, type[BaseModel]] = {"generation": ProfileGeneration, "system": ProfileSystem}
_SKIP_RANGE = frozenset({"skip_layer_start", "skip_layer_stop"})


class ProfileWrite(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    notes: str = Field("", max_length=2000)
    generation: ProfileGeneration = Field(default_factory=ProfileGeneration)
    system: ProfileSystem = Field(default_factory=ProfileSystem)

    @field_validator("name")
    @classmethod
    def _validate_name(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("profile name cannot be empty")
        return cleaned


class ProfilePatch(BaseModel):
    generation: ProfileGeneration | None = None
    system: ProfileSystem | None = None


class Profile(BaseModel):
    # Every top-level field is required so response_model_exclude_unset=True always emits them
    # while omitting unset fields only inside `generation` and `system`.
    id: str
    name: str
    notes: str
    generation: ProfileGeneration
    system: ProfileSystem


def ensure_profiles_dir() -> None:
    PROFILES.mkdir(parents=True, exist_ok=True)


def _truncate_stem(s: str, max_chars: int = 120, max_bytes: int = _MAX_STEM_BYTES) -> str:
    s = s[:max_chars]
    encoded = s.encode("utf-8")
    if len(encoded) > max_bytes:
        s = encoded[:max_bytes].decode("utf-8", errors="ignore")
    return s.rstrip(_WS_DOT)


def _is_valid_id(stem: str) -> bool:
    return (
        bool(stem)
        and len(stem) <= 120
        and len(stem.encode("utf-8")) <= _MAX_STEM_BYTES
        and stem == stem.strip()
        and not stem.startswith(".")
        and not stem.endswith(".")
        and _INVALID_CHARS.search(stem) is None
        and stem.split(".", 1)[0].upper() not in _WIN_RESERVED
    )


def _stem_from_name(name: str) -> str:
    stem = _INVALID_CHARS.sub("_", name).strip(_WS_DOT)
    if not stem:
        return "profile"
    if stem.split(".", 1)[0].upper() in _WIN_RESERVED:
        stem = f"_{stem}"
    return _truncate_stem(stem) or "profile"


def _unique_id(name: str, *, exclude_path: Path | None = None) -> str:
    base = _stem_from_name(name)
    taken = {p.stem.casefold() for p in PROFILES.glob("*.json") if exclude_path is None or not p.samefile(exclude_path)}
    if base.casefold() not in taken:
        return base
    n = 2
    while True:
        suffix = f" ({n})"
        prefix = _truncate_stem(base, 120 - len(suffix), _MAX_STEM_BYTES - len(suffix.encode("utf-8")))
        candidate = f"{prefix}{suffix}"
        if candidate.casefold() not in taken:
            return candidate
        n += 1


def path_of(profile_id: str) -> Path | None:
    """Validate a profile id and return its JSON path inside PROFILES, rejecting path traversal."""
    if not _is_valid_id(profile_id):
        return None
    base = os.path.normpath(PROFILES)
    target = os.path.normpath(os.path.join(base, f"{profile_id}.json"))
    if not target.startswith(base + os.sep):
        return None
    return Path(target)


def _unknown_keys(raw: dict[str, Any], model_cls: type[BaseModel]) -> dict[str, Any]:
    return {k: v for k, v in raw.items() if k not in model_cls.model_fields}


def _validate_tolerant(
    model_cls: type[BaseModel],
    raw: dict[str, Any],
    path: Path,
    section: str,
) -> tuple[BaseModel, set[str]]:
    """Validate a profile section dict, dropping and reporting keys whose value is invalid."""
    unknown = _unknown_keys(raw, model_cls)
    if unknown:
        log.warning("Ignoring unknown %s setting(s) in profile %s: %s", section, path.name, ", ".join(sorted(unknown)))
    kept: dict[str, Any] = {}
    for k, v in raw.items():
        try:
            model_cls.model_validate({k: v})
        except ValidationError:
            continue
        kept[k] = v
    try:
        result = model_cls.model_validate(kept)
    except ValidationError:
        # The skip-layer range is the only rule spanning several fields
        kept = {k: v for k, v in kept.items() if k not in _SKIP_RANGE}
        result = model_cls.model_validate(kept)
    invalid = set(raw) - set(kept)
    if invalid:
        log.warning("Ignoring invalid %s setting(s) in profile %s: %s", section, path.name, ", ".join(sorted(invalid)))
    return result, invalid


def _read_record(path: Path) -> tuple[Profile, dict[str, Any], set[str]] | None:
    stem = path.stem
    if not _is_valid_id(stem):
        log.warning("Skipping profile file with invalid id: %s", path.name)
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(raw, dict):
            raise TypeError("profile JSON must be an object")
        raw_name = raw.get("name")
        name = raw_name.strip() if isinstance(raw_name, str) and raw_name.strip() else stem
        notes = raw.get("notes") if isinstance(raw.get("notes"), str) else ""
        invalid: set[str] = set()
        sections: dict[str, BaseModel] = {}
        for section, model_cls in _SECTIONS.items():
            section_raw = raw.get(section, {})
            if not isinstance(section_raw, dict):
                invalid.add(section)
                section_raw = {}
            sections[section], dropped = _validate_tolerant(model_cls, section_raw, path, section)
            invalid |= {f"{section}.{k}" for k in dropped}
        return Profile(id=stem, name=name, notes=notes, **sections), raw, invalid
    except (OSError, TypeError, ValueError) as e:
        log.warning("Skipping invalid profile %s: %s", path.name, e)
        return None


def _read_path(path: Path) -> Profile | None:
    rec = _read_record(path)
    return rec[0] if rec is not None else None


def _write_json_unlocked(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _write_unlocked(profile: Profile, previous: dict[str, Any] | None = None) -> None:
    """Write a profile, carrying over keys of the previous JSON that this version does not know."""
    path = path_of(profile.id)
    if path is None:
        raise ValueError(f"invalid profile id: {profile.id}")
    exclude = {"id", "name"} if profile.name == profile.id else {"id"}
    data = profile.model_dump(mode="json", exclude=exclude, exclude_unset=True)
    if previous:
        for section, model_cls in _SECTIONS.items():
            data[section] |= _unknown_keys(previous.get(section, {}), model_cls)
        data |= _unknown_keys(previous, Profile)
    _write_json_unlocked(path, data)


def list_profiles() -> list[Profile]:
    with _lock:
        items = [p for path in PROFILES.glob("*.json") if (p := _read_path(path)) is not None]
    items.sort(key=lambda p: (p.name.casefold(), p.id))
    return items


def create(body: ProfileWrite) -> Profile:
    with _lock:
        profile_id = _unique_id(body.name)
        profile = Profile(
            id=profile_id,
            name=body.name,
            notes=body.notes,
            generation=body.generation,
            system=body.system,
        )
        _write_unlocked(profile)
    log.info("Created profile %s", profile.id)
    return profile


def replace(profile_id: str, body: ProfileWrite) -> Profile | None:
    old_path = path_of(profile_id)
    if old_path is None or not old_path.is_file():
        return None
    with _lock:
        rec = _read_record(old_path)
        if rec is None:
            return None
        existing, raw, invalid = rec
        if invalid:
            raise ValueError(
                f"Profile contains invalid settings ({', '.join(sorted(invalid))}); "
                "fix the JSON file before replacing it"
            )
        new_id = _unique_id(body.name, exclude_path=old_path)
        new_path = path_of(new_id)
        if new_path is None:
            raise ValueError(f"invalid profile id: {new_id}")
        updated = Profile(
            id=new_id,
            name=body.name,
            notes=body.notes,
            generation=body.generation,
            system=body.system,
        )
        if new_id != existing.id:
            os.rename(old_path, new_path)
        _write_unlocked(updated, raw)
    log.info("Updated profile %s", updated.id)
    return updated


def patch(profile_id: str, body: ProfilePatch) -> Profile | None:
    path = path_of(profile_id)
    if path is None or not path.is_file():
        return None
    with _lock:
        rec = _read_record(path)
        if rec is None:
            return None
        profile, raw, invalid = rec
        for section, model_cls in _SECTIONS.items():
            section_patch = getattr(body, section)
            if section_patch is None:
                continue
            changes = section_patch.model_dump(mode="json", exclude_unset=True)
            current = getattr(profile, section).model_dump(mode="json", exclude_unset=True)
            base = raw[section] if isinstance(raw.get(section), dict) else {}
            if section == "generation":
                base = schemas.migrate_legacy_architecture(base)
                if "architecture" in changes and "variant" not in changes:
                    new_arch = changes["architecture"]
                    old_arch = current.get("architecture")
                    arch_info = architectures.ARCHITECTURES.get(new_arch) if isinstance(new_arch, str) else None
                    if new_arch != old_arch or (arch_info is not None and not arch_info.variants):
                        current.pop("variant", None)
                        base = {k: v for k, v in base.items() if k != "variant"}
            setattr(profile, section, model_cls.model_validate({**current, **changes}))
            if _SKIP_RANGE & changes.keys():
                # A stale invalid bound would make the next read drop the one being set
                base = {k: v for k, v in base.items() if k not in _SKIP_RANGE or f"{section}.{k}" not in invalid}
            raw[section] = {**base, **changes}
        _write_json_unlocked(path, raw)
    log.info("Patched profile %s", profile.id)
    return profile


def delete(profile_id: str) -> bool:
    path = path_of(profile_id)
    if path is None or not path.is_file():
        return False
    with _lock:
        try:
            path.unlink()
        except FileNotFoundError:
            return False
    log.info("Deleted profile %s", profile_id)
    return True
