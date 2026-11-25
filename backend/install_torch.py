"""Install dependencies plus the PyTorch build matching this GPU (use instead of plain uv sync).

    uv run --no-project --with rocm-bootstrap install_torch.py

torch is not in uv.lock; it is installed from the vendor's official index.
If detection is wrong, override it, e.g. ROCM_BOOTSTRAP_FORCE_GFX_ARCH=gfx1201.
"""

import os
import subprocess
import sys
from pathlib import Path

from rocm_bootstrap.detect import detect_gfx_targets

AMD_INDEX = "https://stable.repo.amd.com/rocm/whl-next/"
TORCH = "2.15.0+rocm10.2.0"
# Architectures with a device-<arch> extra on AMD's torch; an unknown extra is silently ignored,
# which would install torch without GPU support
SUPPORTED = (
    "gfx1010 gfx1011 gfx1012 gfx1030 gfx1031 gfx1032 gfx1033 gfx1034 gfx1035 gfx1036 "
    "gfx1100 gfx1101 gfx1102 gfx1103 gfx1150 gfx1151 gfx1152 gfx1153 gfx1200 gfx1201 "
    "gfx908 gfx90a"
).split()

root = Path(__file__).resolve().parent
uv = os.environ.get("UV", "uv")
# This script runs in uv run's throwaway env; keep child commands from installing into it
env = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}


def run(*args: str | Path) -> None:
    print(">", " ".join(map(str, args)), flush=True)
    if code := subprocess.call([uv, *map(str, args)], env=env):
        sys.exit(code)


detected = [t.name for t in detect_gfx_targets()]
targets = [t for t in detected if t in SUPPORTED]
if not targets:
    sys.exit(
        f"找不到支援的 AMD 顯示卡（偵測到：{', '.join(detected) or '無'}）。\n"
        f"可用 ROCM_BOOTSTRAP_FORCE_GFX_ARCH 指定，支援：{', '.join(SUPPORTED)}"
    )
print("偵測到", ", ".join(targets))

extras = ",".join(f"device-{t}" for t in targets)
# Install locked packages first so shared deps (filelock etc.) already satisfy torch
# and pip won't replace them with AMD's mirrored versions
run("sync", "--inexact", "--project", root)
# --no-config: otherwise pyproject's "never install torch" override applies and nothing is installed
run(
    "pip", "install", "--no-config", "--python", root / ".venv",
    "--index-url", AMD_INDEX, f"torch[{extras}]=={TORCH}",
)  # fmt: skip
