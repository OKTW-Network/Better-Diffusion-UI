# /// script
# requires-python = ">=3.14"
# dependencies = ["rocm-bootstrap"]
# ///
"""Install dependencies plus the PyTorch build matching this GPU (use instead of plain uv sync).

    uv run --no-project install_torch.py

torch and torchvision are not in uv.lock; they are installed per GPU vendor:
- NVIDIA (Windows, CUDA 13.2): PyTorch 2.15.0+cu132 from https://download.pytorch.org/whl/cu132
  (requires Turing / GTX 16 / RTX 20+ with compute capability >= 7.5 and driver >= 580, R595+ recommended).
- AMD (Windows, ROCm 10.2.0): PyTorch 2.15.0+rocm10.2.0 from AMD's Windows instructions:
  https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/frameworks/pytorch/install.html
  Override AMD architecture detection with e.g. ROCM_BOOTSTRAP_FORCE_GFX_ARCH=gfx1201.

Use --gpu nvidia or --gpu amd to override automatic GPU vendor selection.
"""

import argparse
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

AMD_INDEX = "https://stable.repo.amd.com/rocm/whl-next/"
# Versions from AMD's Windows command for ROCm 10.2.0 / PyTorch 2.15.0
# (the doc also installs torchaudio; skipped, nothing here uses audio)
AMD_TORCH = "2.15.0+rocm10.2.0"
AMD_TORCHVISION = "0.29.2+rocm10.2.0"
# Architectures AMD's doc lists for Windows; an unknown extra is silently ignored,
# which would install torch without GPU support
SUPPORTED_AMD = (
    "gfx1100 gfx1101 gfx1102 gfx1103 gfx1150 gfx1151 gfx1152 gfx1153 gfx1200 gfx1201"
).split()

# PyTorch 2.15.0 default CUDA 13.2 wheels
NVIDIA_INDEX = "https://download.pytorch.org/whl/cu132"
NVIDIA_TORCH = "2.15.0+cu132"
NVIDIA_TORCHVISION = "0.29.2+cu132"
MIN_CUDA_CAP = (7, 5)
MIN_NVIDIA_DRIVER = 580

ROOT = Path(__file__).resolve().parent
UV = os.environ.get("UV", "uv")
# This script runs in uv run's throwaway env; keep child commands from installing into it
ENV = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}


@dataclass(frozen=True)
class NvidiaGpu:
    name: str
    compute_cap: tuple[int, int] | None
    driver: str


def run(*args: str | Path) -> None:
    print(">", " ".join(map(str, args)), flush=True)
    if code := subprocess.call([UV, *map(str, args)], env=ENV):
        sys.exit(code)


def _find_nvidia_smi() -> str | None:
    if smi := shutil.which("nvidia-smi"):
        return smi
    candidates = (
        Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "nvidia-smi.exe",
        Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
        / "NVIDIA Corporation"
        / "NVSMI"
        / "nvidia-smi.exe",
    )
    for path in candidates:
        if path.is_file():
            return str(path)
    return None


def _parse_compute_cap(raw: str) -> tuple[int, int] | None:
    parts = raw.strip().split(".")
    if len(parts) != 2:
        return None
    try:
        return (int(parts[0]), int(parts[1]))
    except ValueError:
        return None


def _parse_driver_major(raw: str) -> int | None:
    head = raw.strip().split(".", 1)[0]
    try:
        return int(head)
    except ValueError:
        return None


def detect_nvidia() -> list[NvidiaGpu]:
    smi = _find_nvidia_smi()
    if not smi:
        return []
    try:
        res = subprocess.run(
            [smi, "--query-gpu=name,compute_cap,driver_version", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return []
    if res.returncode != 0:
        return []
    gpus: list[NvidiaGpu] = []
    for line in res.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.rsplit(",", 2)]
        if len(parts) != 3:
            continue
        name, cap_raw, driver = parts
        gpus.append(NvidiaGpu(name=name, compute_cap=_parse_compute_cap(cap_raw), driver=driver))
    return gpus


def _is_supported_nvidia(gpu: NvidiaGpu) -> bool:
    return gpu.compute_cap is None or gpu.compute_cap >= MIN_CUDA_CAP


def _format_nvidia_gpu(gpu: NvidiaGpu) -> str:
    cap = f"{gpu.compute_cap[0]}.{gpu.compute_cap[1]}" if gpu.compute_cap else "unknown"
    return f"{gpu.name} (compute capability {cap}, driver {gpu.driver or 'unknown'})"


def detect_amd() -> list[str]:
    from rocm_bootstrap.detect import detect_gfx_targets

    return [t.name for t in detect_gfx_targets()]


def select_backend(choice: str) -> tuple[str, list]:
    if choice == "nvidia":
        gpus = detect_nvidia()
        supported = [g for g in gpus if _is_supported_nvidia(g)]
        if gpus and not supported:
            min_cap = f"{MIN_CUDA_CAP[0]}.{MIN_CUDA_CAP[1]}"
            detected_str = "; ".join(_format_nvidia_gpu(g) for g in gpus)
            sys.exit(
                f"No supported NVIDIA GPU found (detected: {detected_str}).\n"
                f"CUDA 13.2 requires compute capability >= {min_cap} (Turing / GTX 16 / RTX 20 or newer)."
            )
        if not gpus:
            print(
                "Warning: no NVIDIA GPU detected via nvidia-smi; proceeding because --gpu nvidia was specified."
            )
            return ("nvidia", [])
        return ("nvidia", supported)

    if choice == "amd":
        detected = detect_amd()
        targets = [t for t in detected if t in SUPPORTED_AMD]
        if not targets:
            sys.exit(
                f"No supported AMD GPU found (detected: {', '.join(detected) or 'none'}).\n"
                f"Set ROCM_BOOTSTRAP_FORCE_GFX_ARCH to override. Supported: {', '.join(SUPPORTED_AMD)}"
            )
        return ("amd", targets)

    # choice == "auto"
    if os.environ.get("ROCM_BOOTSTRAP_FORCE_GFX_ARCH"):
        return select_backend("amd")

    nvidia_gpus = detect_nvidia()
    if supported_nvidia := [g for g in nvidia_gpus if _is_supported_nvidia(g)]:
        return ("nvidia", supported_nvidia)

    amd_detected = detect_amd()
    if supported_amd := [t for t in amd_detected if t in SUPPORTED_AMD]:
        return ("amd", supported_amd)

    min_cap = f"{MIN_CUDA_CAP[0]}.{MIN_CUDA_CAP[1]}"
    nvidia_str = "; ".join(_format_nvidia_gpu(g) for g in nvidia_gpus) or "none"
    amd_str = ", ".join(amd_detected) or "none"
    sys.exit(
        f"No supported NVIDIA or AMD GPU found.\n"
        f"Detected NVIDIA: {nvidia_str}\n"
        f"Detected AMD: {amd_str}\n"
        f"Supported NVIDIA: compute capability >= {min_cap} (Turing / GTX 16 / RTX 20 or newer)\n"
        f"Supported AMD: {', '.join(SUPPORTED_AMD)}\n"
        f"Override with --gpu nvidia|amd or ROCM_BOOTSTRAP_FORCE_GFX_ARCH."
    )


def build_install_commands(root: Path, vendor: str, targets: list) -> list[list[str | Path]]:
    # Install locked packages first so shared deps (filelock etc.) already satisfy torch
    # and pip won't replace them with vendor-mirrored versions
    sync_cmd: list[str | Path] = ["sync", "--inexact", "--project", root]
    # --no-config: otherwise pyproject's "never install torch" override applies and nothing is installed.
    pip_cmd: list[str | Path] = ["pip", "install", "--no-config", "--python", root / ".venv"]

    if vendor == "nvidia":
        # --index + unsafe-first-match lets PyPI supply transitive deps missing cp314 wheels on PyTorch's index.
        pip_cmd.extend(
            [
                "--index",
                NVIDIA_INDEX,
                "--index-strategy",
                "unsafe-first-match",
                f"torch=={NVIDIA_TORCH}",
                f"torchvision=={NVIDIA_TORCHVISION}",
            ]
        )
        label, attr = ("CUDA", "cuda")
    else:
        extras = ",".join(f"device-{t}" for t in targets)
        pip_cmd.extend(
            [
                "--default-index",
                AMD_INDEX,
                f"torch[{extras}]=={AMD_TORCH}",
                f"torchvision[{extras}]=={AMD_TORCHVISION}",
            ]
        )
        label, attr = ("HIP", "hip")

    verify_code = (
        "import torch; print('PyTorch:', torch.__version__); "
        f"print('{label} available:', torch.cuda.is_available()); "
        f"print('{label} version:', torch.version.{attr}); "
        "print('Devices:', [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])"
    )
    verify_cmd: list[str | Path] = ["run", "--no-sync", "--project", root, "python", "-c", verify_code]
    return [sync_cmd, pip_cmd, verify_cmd]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Install dependencies and GPU-matched PyTorch.")
    parser.add_argument(
        "--gpu",
        choices=("auto", "nvidia", "amd"),
        default="auto",
        help="GPU vendor to install PyTorch for (default: auto-detect, preferring NVIDIA on hybrid systems)",
    )
    args = parser.parse_args(argv)

    vendor, targets = select_backend(args.gpu)
    if vendor == "nvidia":
        if targets:
            print("Detected NVIDIA GPU(s):", "; ".join(_format_nvidia_gpu(g) for g in targets))
            for gpu in targets:
                major = _parse_driver_major(gpu.driver)
                if major is not None and major < MIN_NVIDIA_DRIVER:
                    print(
                        f"Warning: {gpu.name} driver {gpu.driver} is older than {MIN_NVIDIA_DRIVER}; "
                        f"CUDA 13.2 requires NVIDIA driver >= {MIN_NVIDIA_DRIVER} (R595+ recommended)."
                    )
    else:
        print("Detected AMD GPU(s):", ", ".join(targets))

    for cmd in build_install_commands(ROOT, vendor, targets):
        run(*cmd)


if __name__ == "__main__":
    main()
