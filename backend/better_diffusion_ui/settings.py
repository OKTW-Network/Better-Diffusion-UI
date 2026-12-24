"""Server-side system settings persisted in data/settings.json."""

import json
import logging
import os
import threading

from pydantic import BaseModel, Field, ValidationError

from . import DATA, schemas

log = logging.getLogger(__name__)
SETTINGS_PATH = DATA / "settings.json"
_lock = threading.Lock()
_pinned: "SystemSettings | None" = None


class SystemSettings(BaseModel):
    device_index: int | None = Field(None, ge=0, description="GPU to run on; null picks the largest discrete GPU")
    compute_dtype: schemas.Precision = Field("auto", description="diffusion model and text encoders")
    vae_dtype: schemas.Precision = "auto"
    cpu_offload: schemas.CpuOffloadMode = "model"
    vae_tiling: bool = True
    vae_tile_size: int = Field(512, ge=256, le=2048, multiple_of=64, description="pixels")
    torch_compile: bool = False
    quant_matmul: bool = Field(False, description="INT8 / FP8 matmul for quantized layers")
    int8_attention: bool = Field(False, description="approximate self-attention in INT8")
    lora_fuse: bool = Field(
        False, description="add LoRAs into the model weights at load: no per-step cost, but a strength change reloads"
    )
    tunable_op: bool = False
    fast_safetensors: bool = Field(True, description="load weights with parallel reads instead of mmap")
    cpu_rng: bool = Field(True, description="draw seeded noise on the CPU so a seed gives the same image on any GPU")


def pin(s: SystemSettings) -> None:
    """Make load() return s: the generation process gets settings from the server and never touches the file."""
    global _pinned
    _pinned = s


def format_settings(s: SystemSettings) -> str:
    return ", ".join(f"{k}={v}" for k, v in s.model_dump().items())


def _load_unlocked() -> SystemSettings:
    if not SETTINGS_PATH.is_file():
        return SystemSettings()
    try:
        text = SETTINGS_PATH.read_text(encoding="utf-8")
        return SystemSettings.model_validate_json(text)
    except ValidationError as e:
        invalid = {err["loc"][0] for err in e.errors() if err["loc"]}
        if not invalid:  # not a JSON object at all
            log.warning("Invalid %s; using default settings", SETTINGS_PATH)
            return SystemSettings()
        log.warning("Ignoring invalid setting(s) in %s: %s", SETTINGS_PATH, ", ".join(sorted(map(str, invalid))))
        return SystemSettings.model_validate({k: v for k, v in json.loads(text).items() if k not in invalid})
    except (OSError, ValueError) as e:
        log.warning("Failed to read %s (%s); using default settings", SETTINGS_PATH, e)
        return SystemSettings()


def load() -> SystemSettings:
    """Load persisted system settings from disk, with defaults for a missing file and for each invalid setting."""
    if _pinned is not None:
        return _pinned
    with _lock:
        return _load_unlocked()


def save(new_settings: SystemSettings) -> SystemSettings:
    """Atomically persist system settings to disk."""
    payload = new_settings.model_dump_json(indent=2) + "\n"
    with _lock:
        prev = _load_unlocked()
        SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = SETTINGS_PATH.with_suffix(".tmp")
        tmp.write_text(payload, encoding="utf-8")
        os.replace(tmp, SETTINGS_PATH)
    old, new = prev.model_dump(), new_settings.model_dump()
    changes = [f"{k}={old[k]}->{new[k]}" for k in new if old[k] != new[k]]
    if changes:
        log.info("System settings updated: %s", ", ".join(changes))
    else:
        log.info("System settings saved (no changes)")
    return new_settings
