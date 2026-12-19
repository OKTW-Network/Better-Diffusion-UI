"""Values the frontend repeats from the backend: renaming or changing one side alone breaks the UI silently."""

import json
import re
import tomllib
from pathlib import Path

from better_diffusion_ui import events
from better_diffusion_ui.models import GenerateParams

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


def test_frontend_version_matches_pyproject():
    root = SRC.parents[1]
    backend = tomllib.loads((root / "backend" / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    frontend = json.loads((root / "frontend" / "package.json").read_text(encoding="utf-8"))["version"]
    assert frontend == backend
