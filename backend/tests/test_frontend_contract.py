"""Values the frontend repeats from the backend: renaming or changing one side alone breaks the UI silently."""

import inspect
import json
import re
import tomllib
from pathlib import Path
from typing import get_args

import numpy as np
import torch

from better_diffusion_ui import architectures, events, vram
from better_diffusion_ui.models import GenerateParams
from better_diffusion_ui.pipelines import schedulers, sdxl
from better_diffusion_ui.schemas import CacheOptions, ComponentCode
from better_diffusion_ui.settings import SystemSettings

SRC = Path(__file__).resolve().parents[2] / "frontend" / "src"


def _bound(field: str, name: str) -> float:
    return next(getattr(m, name) for m in GenerateParams.model_fields[field].metadata if hasattr(m, name))


def test_invalidated_query_keys_exist_in_frontend():
    frontend = set(re.findall(r"_KEY = \['([^']+)'\]", (SRC / "api" / "queryKeys.ts").read_text(encoding="utf-8")))
    sent = {
        key
        for path in Path(events.__file__).parent.glob("*.py")
        for args in re.findall(r"invalidate\(([^)]*)\)", path.read_text(encoding="utf-8"))
        for key in re.findall(r'"([^"]+)"', args)
    }
    assert sent and sent <= frontend


def test_frontend_limits_match_generate_params():
    source = (SRC / "lib" / "generation.ts").read_text(encoding="utf-8")
    consts = {k: float(v) for k, v in re.findall(r"export const (\w+) = (\d+)\b", source)}
    assert consts["MIN_DIM"] == _bound("width", "ge") == _bound("height", "ge")
    assert consts["MAX_DIM"] == _bound("width", "le") == _bound("height", "le")
    assert consts["MAX_STEPS"] == _bound("steps", "le")
    assert consts["MAX_CFG"] == _bound("cfg", "le")
    assert consts["MAX_BATCH_SIZE"] == _bound("batch_size", "le")
    assert consts["MAX_BATCH_COUNT"] == _bound("batch_count", "le")


def test_sampler_menu_groups_match_which_samplers_draw_noise():
    def sample(sched, seed: int) -> torch.Tensor:
        torch.manual_seed(seed)  # for the schedulers that were not given a generator
        latents = torch.ones(1, 4, 8, 8) * sched.init_noise_sigma
        for t in sched.timesteps:
            latents = sched.step(0.1 * sched.scale_model_input(latents, t), t, latents).prev_sample
        return latents

    def sdxl_sample(name: str, seed: int) -> torch.Tensor:
        sched = sdxl._make_scheduler(name, seed=seed)
        sched.set_timesteps(10)
        return sample(sched, seed)

    def flow_sample(name: str, seed: int) -> torch.Tensor:
        sched = schedulers.make_shifted_flow_scheduler(name, "Simple", 3.0, torch.Generator().manual_seed(seed))
        sched.set_timesteps(sigmas=np.linspace(1.0, 0.1, 10))
        sched.init_noise_sigma, sched.scale_model_input = 1.0, lambda x, _t: x
        return sample(sched, seed)

    noisy = {
        name
        for names, run in ((architectures.SDXL_SAMPLERS, sdxl_sample), (architectures.FLOW_SAMPLERS, flow_sample))
        for name in names
        if not torch.equal(run(name, 1), run(name, 2))
    }
    source = (SRC / "lib" / "generation.ts").read_text(encoding="utf-8")
    listed = re.search(r"SDE_SAMPLERS[^=]*= new Set\(\[(.*?)\]\)", source, re.DOTALL).group(1)
    assert set(re.findall(r"'([^']+)'", listed)) == noisy


def test_cache_parameters_match_the_backend():
    source = (SRC / "lib" / "cache.ts").read_text(encoding="utf-8")
    block = re.search(r"export const CACHE_PARAMS[^=]*= \{\n(.*?)\n\}", source, re.DOTALL).group(1)
    frontend = {
        method: {
            key: (float(low), float(high))
            for key, low, high in re.findall(r"key: '(\w+)', min: ([\d.]+), max: ([\d.]+)", params)
        }
        for method, params in re.findall(r"^  (\w+): \[\n(.*?)^  \]", block, re.DOTALL | re.MULTILINE)
    }
    bounds = lambda info: tuple(next(getattr(m, b) for m in info.metadata if hasattr(m, b)) for b in ("ge", "le"))
    backend = {
        method: {name: bounds(info) for name, info in cls.model_fields.items() if name != "method"}
        for cls in get_args(get_args(CacheOptions)[0])
        for method in get_args(cls.model_fields["method"].annotation)
    }
    assert frontend == backend


def test_frontend_version_matches_pyproject():
    root = SRC.parents[1]
    backend = tomllib.loads((root / "backend" / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    frontend = json.loads((root / "frontend" / "package.json").read_text(encoding="utf-8"))["version"]
    assert frontend == backend


def test_profile_fields_cover_all_settings():
    source = (SRC / "lib" / "profiles.ts").read_text(encoding="utf-8")
    skip_block = re.search(r"const SKIP_LAYER_KEYS = \[(.*?)\] as const", source, re.DOTALL)
    groups_block = re.search(r"export const PROFILE_GROUPS[^=]*= \[(.*?)\] as const", source, re.DOTALL)
    assert skip_block and groups_block
    keys = set(re.findall(r"'([a-z0-9_]+)'", skip_block.group(1)))
    for arr in re.findall(r"\b(?:gen|sys)\([^)]*\[([^\]]+)\]", groups_block.group(1)):
        keys.update(re.findall(r"'([a-z0-9_]+)'", arr))
    expected = set(GenerateParams.model_fields) | set(SystemSettings.model_fields)
    assert keys == expected, (
        f"PROFILE_GROUPS mismatch: missing={sorted(expected - keys)}, extra={sorted(keys - expected)}"
    )


def test_component_codes_match_frontend():
    source = (SRC / "i18n.ts").read_text(encoding="utf-8")
    block = re.search(r"const COMPONENT_LABELS[^=]*= \{(.*?)\}", source, re.DOTALL).group(1)
    frontend = set(re.findall(r"^\s*([a-z0-9_]+):", block, re.MULTILINE))
    backend = set(get_args(ComponentCode))
    assert frontend == backend
    for arch_id, arch in architectures.ARCHITECTURES.items():
        for slot in arch.slots:
            assert architectures.slot_component(arch_id, slot.key) in backend


def test_vram_memory_affecting_fields_match_backend():
    profiles_src = (SRC / "lib" / "profiles.ts").read_text(encoding="utf-8")
    skip_block = re.search(r"const SKIP_LAYER_KEYS = \[(.*?)\] as const", profiles_src, re.DOTALL)
    groups_block = re.search(r"export const PROFILE_GROUPS[^=]*= \[(.*?)\] as const", profiles_src, re.DOTALL)
    assert skip_block and groups_block
    skip_keys = set(re.findall(r"'([a-z0-9_]+)'", skip_block.group(1)))

    field_json_keys: dict[str, set[str]] = {}
    for key, raw_keys in re.findall(
        r"\b(?:gen|sys)\(\s*'([a-z0-9_]+)'[^)]*?(\[[^\]]+\]|SKIP_LAYER_KEYS)", groups_block.group(1)
    ):
        field_json_keys[key] = (
            skip_keys if raw_keys == "SKIP_LAYER_KEYS" else set(re.findall(r"'([a-z0-9_]+)'", raw_keys))
        )

    vram_keys = (
        (set(vram.VramRequest.model_fields) - {"settings"})
        | (set(re.findall(r"\bs\.([a-z0-9_]+)\b", inspect.getsource(vram.estimate))) & set(SystemSettings.model_fields))
        | {"device_index"}
    )
    expected = {field for field, keys in field_json_keys.items() if keys & vram_keys}

    vram_src = (SRC / "lib" / "vram.ts").read_text(encoding="utf-8")
    block = re.search(r"MEMORY_AFFECTING_FIELDS[^=]*= new Set\(\[(.*?)\]\)", vram_src, re.DOTALL)
    assert block
    frontend = set(re.findall(r"'([a-z0-9_]+)'", block.group(1)))
    assert frontend == expected, (
        f"MEMORY_AFFECTING_FIELDS mismatch: missing={sorted(expected - frontend)}, extra={sorted(frontend - expected)}"
    )
