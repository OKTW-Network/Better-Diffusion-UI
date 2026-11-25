"""Install dependencies plus the PyTorch build matching this GPU (use instead of plain uv sync).

    uv run --no-project --with rocm-bootstrap install_torch.py

torch is not in uv.lock; it is installed exactly as AMD's Windows instructions say:
https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/frameworks/pytorch/install.html
(ROCm 10.2.0, PyTorch 2.15.0, pip). The device-<arch> variant is picked by detecting the GPU.
If detection is wrong, override it, e.g. ROCM_BOOTSTRAP_FORCE_GFX_ARCH=gfx1201.
"""

import os
import subprocess
import sys
from pathlib import Path

from rocm_bootstrap.detect import detect_gfx_targets

AMD_INDEX = "https://stable.repo.amd.com/rocm/whl-next/"
# Versions from the doc's Windows command for ROCm 10.2.0 / PyTorch 2.15.0
# (the doc also installs torchaudio; skipped, nothing here uses audio)
TORCH = "2.15.0+rocm10.2.0"
TORCHVISION = "0.29.2+rocm10.2.0"
# Architectures the doc lists for Windows; an unknown extra is silently ignored,
# which would install torch without GPU support
SUPPORTED = (
    "gfx1100 gfx1101 gfx1102 gfx1103 gfx1150 gfx1151 gfx1152 gfx1153 gfx1200 gfx1201"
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
        f"No supported AMD GPU found (detected: {', '.join(detected) or 'none'}).\n"
        f"Set ROCM_BOOTSTRAP_FORCE_GFX_ARCH to override. Supported: {', '.join(SUPPORTED)}"
    )
print("Detected:", ", ".join(targets))

extras = ",".join(f"device-{t}" for t in targets)
# Install locked packages first so shared deps (filelock etc.) already satisfy torch
# and pip won't replace them with AMD's mirrored versions
run("sync", "--inexact", "--project", root)
# --no-config: otherwise pyproject's "never install torch" override applies and nothing is installed
run(
    "pip", "install", "--no-config", "--python", root / ".venv",
    "--index-url", AMD_INDEX,
    f"torch[{extras}]=={TORCH}", f"torchvision[{extras}]=={TORCHVISION}",
)  # fmt: skip
# The doc's verification step
run(
    "run", "--no-sync", "--project", root, "python", "-c",
    "import torch; print('PyTorch:', torch.__version__); print('HIP available:', torch.cuda.is_available()); "
    "print('HIP version:', torch.version.hip); "
    "print('Devices:', [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])",
)  # fmt: skip
