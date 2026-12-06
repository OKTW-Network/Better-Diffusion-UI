# /// script
# requires-python = ">=3.14"
# dependencies = ["rocm-bootstrap"]
# ///
"""Install dependencies plus the PyTorch build matching this GPU (use instead of plain uv sync).

    uv run --no-project install_torch.py

torch and torchvision are not in uv.lock; they are installed per GPU vendor (Windows x64 and Linux x86_64 / WSL2):
- NVIDIA (CUDA 13.2): PyTorch 2.15.0+cu132 from https://download.pytorch.org/whl/cu132
  (requires Turing / GTX 16 / RTX 20+ with compute capability >= 7.5 and driver >= 580, R595+ recommended).
- AMD (ROCm 10.2.0): PyTorch 2.15.0+rocm10.2.0 from AMD's instructions:
  https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/frameworks/pytorch/install.html
  Override AMD architecture detection with e.g. ROCM_BOOTSTRAP_FORCE_GFX_ARCH=gfx1201.
- Intel (XPU): PyTorch 2.14.1+xpu from https://download.pytorch.org/whl/xpu
  (Arc A/B-Series discrete GPUs and Core Ultra integrated Arc graphics; latest Intel graphics driver recommended).
On Linux, torch pulls its own Triton; Windows NVIDIA / AMD get the triton-windows extra.

Use --gpu nvidia, --gpu amd, or --gpu intel to override automatic GPU vendor selection.
Use --no-triton to skip (and remove) Triton; the app then disables torch.compile
and linear-attention models fall back to a slower PyTorch implementation.
"""

import argparse
import os
import re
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
SUPPORTED_AMD = [
    "gfx1100",
    "gfx1101",
    "gfx1102",
    "gfx1103",
    "gfx1150",
    "gfx1151",
    "gfx1152",
    "gfx1153",
    "gfx1200",
    "gfx1201",
]

# PyTorch 2.15.0 default CUDA 13.2 wheels
NVIDIA_INDEX = "https://download.pytorch.org/whl/cu132"
NVIDIA_TORCH = "2.15.0+cu132"
NVIDIA_TORCHVISION = "0.29.2+cu132"
MIN_CUDA_CAP = (7, 5)
MIN_NVIDIA_DRIVER = 580

# PyTorch 2.14.1 Intel XPU wheels (2.15.0+xpu crashes with UR_RESULT_ERROR_DEVICE_LOST on Arc Alchemist)
INTEL_INDEX = "https://download.pytorch.org/whl/xpu"
INTEL_TORCH = "2.14.1+xpu"
INTEL_TORCHVISION = "0.29.2+xpu"
INTEL_VENDOR_ID = 0x8086
DXGI_ADAPTER_FLAG_SOFTWARE = 0x2
SUPPORTED_INTEL_DEVICE_RANGES = (
    (0x0BD0, 0x0BDF),  # Data Center GPU Max (Ponte Vecchio)
    (0x5680, 0x56FF),  # Arc A-Series / Alchemist (DG2) & Flex
    (0x6400, 0x64FF),  # Core Ultra Series 2 Mobile (Lunar Lake)
    (0x7D00, 0x7DFF),  # Core Ultra Series 1/2 (Meteor Lake / Arrow Lake)
    (0xB000, 0xB0FF),  # Core Ultra Series 3 (Panther Lake)
    (0xB600, 0xB6FF),  # Arrow Lake / Xe2-lite variants
    (0xE200, 0xE2FF),  # Arc B-Series / Battlemage (BMG)
)

# triton-windows (Windows NVIDIA / AMD extra), triton-xpu (Intel's Windows XPU torch dependency),
# and the Triton each vendor's Linux torch depends on
TRITON_PACKAGES = ("triton-windows", "triton-xpu", "triton", "pytorch-triton-xpu")

ROOT = Path(__file__).resolve().parent
UV = os.environ.get("UV", "uv")
# This script runs in uv run's throwaway env; keep child commands from installing into it
ENV = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}


@dataclass(frozen=True)
class NvidiaGpu:
    name: str
    compute_cap: tuple[int, int] | None
    driver: str


@dataclass(frozen=True)
class IntelGpu:
    name: str
    device_id: int


def run(*args: str | Path) -> None:
    print(">", " ".join(map(str, args)), flush=True)
    if code := subprocess.call([UV, *map(str, args)], env=ENV):
        sys.exit(code)


def long_paths_enabled() -> bool:
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\FileSystem") as key:
            return winreg.QueryValueEx(key, "LongPathsEnabled")[0] == 1
    except OSError:
        return False


def _find_nvidia_smi() -> str | None:
    if smi := shutil.which("nvidia-smi"):
        return smi
    candidates = (
        Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "nvidia-smi.exe",
        Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "NVIDIA Corporation" / "NVSMI" / "nvidia-smi.exe",
        Path("/usr/lib/wsl/lib/nvidia-smi"),  # WSL2 maps the Windows driver here, often not on PATH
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


def _detect_amd_via_clinfo_exe() -> list[str]:
    # WSL2 has no KFD sysfs (the GPU sits behind /dev/dxg); the Windows driver's clinfo.exe runs through interop
    if not (clinfo := shutil.which("clinfo.exe")):
        return []
    try:
        res = subprocess.run([clinfo], capture_output=True, text=True, check=False)
    except OSError:
        return []
    return list(dict.fromkeys(re.findall(r"^\s*Name:\s*(gfx[0-9a-f]+)", res.stdout, re.MULTILINE)))


def detect_amd() -> list[str]:
    from rocm_bootstrap.detect import detect_gfx_targets

    if targets := [t.name for t in detect_gfx_targets()]:
        return targets
    return _detect_amd_via_clinfo_exe() if sys.platform == "linux" else []


def _enum_dxgi_adapters() -> list[tuple[str, int, int, int]]:
    if sys.platform != "win32":
        return []

    import ctypes
    import ctypes.wintypes as wt

    class _LUID(ctypes.Structure):
        _fields_ = [("LowPart", wt.DWORD), ("HighPart", wt.LONG)]

    class _DXGI_ADAPTER_DESC1(ctypes.Structure):
        _fields_ = [
            ("Description", wt.WCHAR * 128),
            ("VendorId", wt.UINT),
            ("DeviceId", wt.UINT),
            ("SubSysId", wt.UINT),
            ("Revision", wt.UINT),
            ("DedicatedVideoMemory", ctypes.c_size_t),
            ("DedicatedSystemMemory", ctypes.c_size_t),
            ("SharedSystemMemory", ctypes.c_size_t),
            ("AdapterLuid", _LUID),
            ("Flags", wt.UINT),
        ]

    class _GUID(ctypes.Structure):
        _fields_ = [
            ("Data1", wt.DWORD),
            ("Data2", wt.WORD),
            ("Data3", wt.WORD),
            ("Data4", ctypes.c_ubyte * 8),
        ]

    iid_factory1 = _GUID(
        0x770AAE78,
        0xF26F,
        0x4DBA,
        (ctypes.c_ubyte * 8)(0xA8, 0x29, 0x25, 0x3C, 0x83, 0xD1, 0xB3, 0x87),
    )

    try:
        dxgi = ctypes.windll.dxgi
    except OSError:
        return []

    factory = ctypes.c_void_p()
    if dxgi.CreateDXGIFactory1(ctypes.byref(iid_factory1), ctypes.byref(factory)) != 0 or not factory:
        return []

    adapters: list[tuple[str, int, int, int]] = []
    vtbl = ctypes.cast(
        ctypes.cast(factory, ctypes.POINTER(ctypes.c_void_p))[0],
        ctypes.POINTER(ctypes.c_void_p),
    )
    release_factory = ctypes.WINFUNCTYPE(wt.ULONG, ctypes.c_void_p)(vtbl[2])
    enum_adapters1 = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, wt.UINT, ctypes.POINTER(ctypes.c_void_p))(
        vtbl[12]
    )
    try:
        index = 0
        while True:
            adapter = ctypes.c_void_p()
            if enum_adapters1(factory, index, ctypes.byref(adapter)) != 0 or not adapter:
                break
            avtbl = ctypes.cast(
                ctypes.cast(adapter, ctypes.POINTER(ctypes.c_void_p))[0],
                ctypes.POINTER(ctypes.c_void_p),
            )
            release_adapter = ctypes.WINFUNCTYPE(wt.ULONG, ctypes.c_void_p)(avtbl[2])
            get_desc1 = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(_DXGI_ADAPTER_DESC1))(
                avtbl[10]
            )
            try:
                desc = _DXGI_ADAPTER_DESC1()
                if get_desc1(adapter, ctypes.byref(desc)) == 0:
                    adapters.append((desc.Description, desc.VendorId, desc.DeviceId, desc.Flags))
            finally:
                release_adapter(adapter)
            index += 1
    finally:
        release_factory(factory)
    return adapters


def _enum_drm_adapters(root: Path = Path("/sys/class/drm")) -> list[tuple[str, int, int, int]]:
    adapters: list[tuple[str, int, int, int]] = []
    # WSL2 has no DRM sysfs (GPUs go through /dev/dxg), so it finds nothing there
    for card in sorted(root.glob("card*")):
        if not re.fullmatch(r"card\d+", card.name):
            continue
        try:
            vendor_id, device_id = (int((card / "device" / f).read_text(), 16) for f in ("vendor", "device"))
        except (OSError, ValueError):
            continue
        adapters.append((card.name, vendor_id, device_id, 0))
    return adapters


def detect_intel() -> list[IntelGpu]:
    return [
        IntelGpu(name=name, device_id=device_id)
        for name, vendor_id, device_id, flags in [*_enum_dxgi_adapters(), *_enum_drm_adapters()]
        if vendor_id == INTEL_VENDOR_ID and not (flags & DXGI_ADAPTER_FLAG_SOFTWARE)
    ]


def _is_supported_intel(gpu: IntelGpu) -> bool:
    if re.search(r"\barc\b", gpu.name, re.IGNORECASE):
        return True
    return any(lo <= gpu.device_id <= hi for lo, hi in SUPPORTED_INTEL_DEVICE_RANGES)


def _format_intel_gpu(gpu: IntelGpu) -> str:
    return f"{gpu.name} (PCI 8086:{gpu.device_id:04X})"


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
                "Warning: no NVIDIA GPU detected via nvidia-smi; proceeding because --gpu nvidia was specified.",
                flush=True,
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

    if choice == "intel":
        gpus = detect_intel()
        if supported := [g for g in gpus if _is_supported_intel(g)]:
            return ("intel", supported)
        if gpus:
            detected_str = "; ".join(_format_intel_gpu(g) for g in gpus)
            print(
                f"Warning: no recognized PyTorch XPU Intel GPU found (detected: {detected_str}); "
                "proceeding because --gpu intel was specified.",
                flush=True,
            )
            return ("intel", gpus)
        print("Warning: no Intel GPU detected; proceeding because --gpu intel was specified.", flush=True)
        return ("intel", [])

    # choice == "auto"
    if os.environ.get("ROCM_BOOTSTRAP_FORCE_GFX_ARCH"):
        return select_backend("amd")

    nvidia_gpus = detect_nvidia()
    if supported_nvidia := [g for g in nvidia_gpus if _is_supported_nvidia(g)]:
        return ("nvidia", supported_nvidia)

    amd_detected = detect_amd()
    if supported_amd := [t for t in amd_detected if t in SUPPORTED_AMD]:
        return ("amd", supported_amd)

    intel_gpus = detect_intel()
    if supported_intel := [g for g in intel_gpus if _is_supported_intel(g)]:
        return ("intel", supported_intel)

    min_cap = f"{MIN_CUDA_CAP[0]}.{MIN_CUDA_CAP[1]}"
    nvidia_str = "; ".join(_format_nvidia_gpu(g) for g in nvidia_gpus) or "none"
    amd_str = ", ".join(amd_detected) or "none"
    intel_str = "; ".join(_format_intel_gpu(g) for g in intel_gpus) or "none"
    sys.exit(
        f"No supported NVIDIA, AMD, or Intel GPU found.\n"
        f"Detected NVIDIA: {nvidia_str}\n"
        f"Detected AMD: {amd_str}\n"
        f"Detected Intel: {intel_str}\n"
        f"Supported NVIDIA: compute capability >= {min_cap} (Turing / GTX 16 / RTX 20 or newer)\n"
        f"Supported AMD: {', '.join(SUPPORTED_AMD)}\n"
        f"Supported Intel: Arc A/B-Series and Core Ultra integrated Arc graphics\n"
        f"Override with --gpu nvidia|amd|intel or ROCM_BOOTSTRAP_FORCE_GFX_ARCH."
    )


def build_install_commands(root: Path, vendor: str, targets: list, triton: bool = True) -> list[list[str | Path]]:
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
        if triton:
            sync_cmd.extend(["--extra", "triton-windows"])
        mod, label, attr = ("cuda", "CUDA", "cuda")
    elif vendor == "amd":
        extras = ",".join(f"device-{t}" for t in targets)
        pip_cmd.extend(
            [
                "--default-index",
                AMD_INDEX,
                f"torch[{extras}]=={AMD_TORCH}",
                f"torchvision[{extras}]=={AMD_TORCHVISION}",
            ]
        )
        if triton:
            sync_cmd.extend(["--extra", "triton-windows"])
        mod, label, attr = ("cuda", "HIP", "hip")
    elif vendor == "intel":
        # Exact sync removes triton-windows (and the triton-xpu it overwrote) left by an older install;
        # torch is removed too, but pip_cmd reinstalls it with a clean triton-xpu
        sync_cmd.remove("--inexact")
        # --index + unsafe-first-match lets PyPI supply Intel oneAPI runtime packages and cp314 transitive deps.
        pip_cmd.extend(
            [
                "--index",
                INTEL_INDEX,
                "--index-strategy",
                "unsafe-first-match",
                f"torch=={INTEL_TORCH}",
                f"torchvision=={INTEL_TORCHVISION}",
            ]
        )
        mod, label, attr = ("xpu", "XPU", "xpu")
    else:
        raise ValueError(f"Unsupported GPU vendor: {vendor}")

    verify_code = (
        "import torch; print('PyTorch:', torch.__version__); "
        f"print('{label} available:', torch.{mod}.is_available()); "
        f"print('{label} version:', torch.version.{attr}); "
        f"print('Devices:', [torch.{mod}.get_device_name(i) for i in range(torch.{mod}.device_count())])"
    )
    verify_cmd: list[str | Path] = ["run", "--no-sync", "--project", root, "python", "-c", verify_code]
    if triton:
        return [sync_cmd, pip_cmd, verify_cmd]
    uninstall_cmd: list[str | Path] = ["pip", "uninstall", "--python", root / ".venv", *TRITON_PACKAGES]
    return [sync_cmd, pip_cmd, uninstall_cmd, verify_cmd]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Install dependencies and GPU-matched PyTorch.")
    parser.add_argument(
        "--gpu",
        choices=("auto", "nvidia", "amd", "intel"),
        default="auto",
        help="GPU vendor to install PyTorch for (default: auto-detect, preferring NVIDIA > AMD > Intel)",
    )
    parser.add_argument(
        "--no-triton",
        action="store_true",
        help="Skip Triton (and remove an installed one); disables torch.compile and slows linear-attention models",
    )
    args, _ = parser.parse_known_args(argv)

    if sys.platform == "win32" and not long_paths_enabled():
        print(
            "Warning: Windows long path support is disabled; PyTorch and its dependencies contain paths "
            "longer than 260 characters and may fail to install or import.\n"
            "To enable it, run this in an administrator Command Prompt:\n"
            "  reg add HKLM\\SYSTEM\\CurrentControlSet\\Control\\FileSystem /v LongPathsEnabled /t REG_DWORD /d 1 /f",
            flush=True,
        )

    vendor, targets = select_backend(args.gpu)
    if vendor == "nvidia":
        if targets:
            print("Detected NVIDIA GPU(s):", "; ".join(_format_nvidia_gpu(g) for g in targets), flush=True)
            for gpu in targets:
                major = _parse_driver_major(gpu.driver)
                if major is not None and major < MIN_NVIDIA_DRIVER:
                    print(
                        f"Warning: {gpu.name} driver {gpu.driver} is older than {MIN_NVIDIA_DRIVER}; "
                        f"CUDA 13.2 requires NVIDIA driver >= {MIN_NVIDIA_DRIVER} (R595+ recommended).",
                        flush=True,
                    )
    elif vendor == "amd":
        print("Detected AMD GPU(s):", ", ".join(targets), flush=True)
    elif targets:
        print("Detected Intel GPU(s):", "; ".join(_format_intel_gpu(g) for g in targets), flush=True)

    step_labels = [
        "Installing Python dependencies...",
        f"Installing PyTorch for {vendor.upper()}...",
        "Verifying PyTorch and GPU...",
    ]
    if args.no_triton:
        step_labels.insert(2, "Removing Triton...")
    cmds = build_install_commands(ROOT, vendor, targets, triton=not args.no_triton)
    for i, (label, cmd) in enumerate(zip(step_labels, cmds, strict=True), 1):
        print(f"\n[{i}/{len(cmds)}] {label}", flush=True)
        run(*cmd)

    print("\nInstallation complete.", flush=True)


if __name__ == "__main__":
    main()
