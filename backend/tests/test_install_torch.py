import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import install_torch  # noqa: E402


def test_detect_nvidia_single_and_multi(monkeypatch):
    monkeypatch.setattr(install_torch, "_find_nvidia_smi", lambda: "nvidia-smi")

    def fake_run(*args, **kwargs):
        return SimpleNamespace(
            returncode=0,
            stdout=(
                "NVIDIA GeForce RTX 4090, 8.9, 595.45\n"
                "NVIDIA GeForce GTX 1080 Ti, 6.1, 580.10\n"
                "NVIDIA RTX A6000, PCIe, [N/A], 572.16\n"
            ),
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    gpus = install_torch.detect_nvidia()
    assert gpus == [
        install_torch.NvidiaGpu("NVIDIA GeForce RTX 4090", (8, 9), "595.45"),
        install_torch.NvidiaGpu("NVIDIA GeForce GTX 1080 Ti", (6, 1), "580.10"),
        install_torch.NvidiaGpu("NVIDIA RTX A6000, PCIe", None, "572.16"),
    ]


def test_detect_nvidia_missing_or_failed(monkeypatch):
    monkeypatch.setattr(install_torch, "_find_nvidia_smi", lambda: None)
    assert install_torch.detect_nvidia() == []

    monkeypatch.setattr(install_torch, "_find_nvidia_smi", lambda: "nvidia-smi")
    monkeypatch.setattr(
        subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=1, stdout="error")
    )
    assert install_torch.detect_nvidia() == []


def test_detect_intel(monkeypatch):
    monkeypatch.setattr(
        install_torch,
        "_enum_dxgi_adapters",
        lambda: [
            ("AMD Radeon RX 9070 XT", 0x1002, 0x7550, 0x0),
            ("NVIDIA GeForce RTX 4090", 0x10DE, 0x2684, 0x0),
            ("Microsoft Basic Render Driver", 0x1414, 0x008C, 0x2),
            ("Intel(R) Arc(TM) B580 Graphics (Software)", 0x8086, 0xE20B, 0x2),
            ("Intel(R) Arc(TM) B580 Graphics", 0x8086, 0xE20B, 0x0),
            ("Intel(R) Arc(TM) Graphics", 0x8086, 0x7D55, 0x0),
        ],
    )
    assert install_torch.detect_intel() == [
        install_torch.IntelGpu("Intel(R) Arc(TM) B580 Graphics", 0xE20B),
        install_torch.IntelGpu("Intel(R) Arc(TM) Graphics", 0x7D55),
    ]


@pytest.mark.skipif(sys.platform != "win32", reason="DXGI is Windows-only")
def test_enum_dxgi_adapters_windows():
    adapters = install_torch._enum_dxgi_adapters()
    assert adapters
    for desc, vendor_id, device_id, flags in adapters:
        assert isinstance(desc, str) and desc
        assert isinstance(vendor_id, int) and 0 <= vendor_id <= 0xFFFF
        assert isinstance(device_id, int) and 0 <= device_id <= 0xFFFF
        assert isinstance(flags, int) and flags >= 0


def test_is_supported_intel():
    for gpu in (
        install_torch.IntelGpu("Intel(R) Arc(TM) A770 Graphics", 0x56A0),
        install_torch.IntelGpu("Intel(R) Arc(TM) B580 Graphics", 0xE20B),
        install_torch.IntelGpu("Intel(R) Arc(TM) Graphics", 0x7D55),
        install_torch.IntelGpu("Intel(R) Graphics", 0x7D67),
        install_torch.IntelGpu("Intel(R) Arc(TM) 140V GPU", 0x64A0),
        install_torch.IntelGpu("Intel(R) Graphics", 0xB080),
        install_torch.IntelGpu("Intel(R) Data Center GPU Max 1550", 0x0BD5),
        install_torch.IntelGpu("Intel(R) Arc(TM) C770 Graphics", 0xF001),
    ):
        assert install_torch._is_supported_intel(gpu), gpu

    for gpu in (
        install_torch.IntelGpu("Intel(R) UHD Graphics 770", 0x4680),
        install_torch.IntelGpu("Intel(R) Iris(R) Xe Graphics", 0x9A49),
        install_torch.IntelGpu("Intel(R) HD Graphics 630", 0x5912),
        install_torch.IntelGpu("Intel(R) Architecture Graphics", 0x1234),
    ):
        assert not install_torch._is_supported_intel(gpu), gpu


def test_select_backend_auto_prefers_nvidia_on_hybrid(monkeypatch):
    monkeypatch.delenv("ROCM_BOOTSTRAP_FORCE_GFX_ARCH", raising=False)
    rtx = install_torch.NvidiaGpu("NVIDIA GeForce RTX 4070", (8, 9), "595.45")
    monkeypatch.setattr(install_torch, "detect_nvidia", lambda: [rtx])
    monkeypatch.setattr(install_torch, "detect_amd", lambda: ["gfx1150"])
    monkeypatch.setattr(
        install_torch,
        "detect_intel",
        lambda: [install_torch.IntelGpu("Intel(R) Arc(TM) Graphics", 0x7D55)],
    )

    vendor, targets = install_torch.select_backend("auto")
    assert vendor == "nvidia"
    assert targets == [rtx]


def test_select_backend_auto_respects_rocm_force_env(monkeypatch):
    monkeypatch.setenv("ROCM_BOOTSTRAP_FORCE_GFX_ARCH", "gfx1201")
    rtx = install_torch.NvidiaGpu("NVIDIA GeForce RTX 4070", (8, 9), "595.45")
    monkeypatch.setattr(install_torch, "detect_nvidia", lambda: [rtx])
    monkeypatch.setattr(install_torch, "detect_amd", lambda: ["gfx1201"])
    monkeypatch.setattr(install_torch, "detect_intel", lambda: [])

    vendor, targets = install_torch.select_backend("auto")
    assert vendor == "amd"
    assert targets == ["gfx1201"]


def test_select_backend_auto_falls_back_to_amd_when_nvidia_unsupported(monkeypatch):
    monkeypatch.delenv("ROCM_BOOTSTRAP_FORCE_GFX_ARCH", raising=False)
    pascal = install_torch.NvidiaGpu("NVIDIA GeForce GTX 1080 Ti", (6, 1), "580.10")
    monkeypatch.setattr(install_torch, "detect_nvidia", lambda: [pascal])
    monkeypatch.setattr(install_torch, "detect_amd", lambda: ["gfx1201"])
    monkeypatch.setattr(install_torch, "detect_intel", lambda: [])

    vendor, targets = install_torch.select_backend("auto")
    assert vendor == "amd"
    assert targets == ["gfx1201"]


def test_select_backend_auto_prefers_amd_over_intel(monkeypatch):
    monkeypatch.delenv("ROCM_BOOTSTRAP_FORCE_GFX_ARCH", raising=False)
    monkeypatch.setattr(install_torch, "detect_nvidia", lambda: [])
    monkeypatch.setattr(install_torch, "detect_amd", lambda: ["gfx1150"])
    monkeypatch.setattr(
        install_torch,
        "detect_intel",
        lambda: [install_torch.IntelGpu("Intel(R) Arc(TM) B580 Graphics", 0xE20B)],
    )

    vendor, targets = install_torch.select_backend("auto")
    assert vendor == "amd"
    assert targets == ["gfx1150"]


def test_select_backend_auto_pure_amd(monkeypatch):
    monkeypatch.delenv("ROCM_BOOTSTRAP_FORCE_GFX_ARCH", raising=False)
    monkeypatch.setattr(install_torch, "detect_nvidia", lambda: [])
    monkeypatch.setattr(install_torch, "detect_amd", lambda: ["gfx1201"])
    monkeypatch.setattr(install_torch, "detect_intel", lambda: [])

    vendor, targets = install_torch.select_backend("auto")
    assert vendor == "amd"
    assert targets == ["gfx1201"]


def test_select_backend_auto_intel_fallback_and_pure(monkeypatch):
    monkeypatch.delenv("ROCM_BOOTSTRAP_FORCE_GFX_ARCH", raising=False)
    pascal = install_torch.NvidiaGpu("NVIDIA GeForce GTX 1080 Ti", (6, 1), "580.10")
    b580 = install_torch.IntelGpu("Intel(R) Arc(TM) B580 Graphics", 0xE20B)
    monkeypatch.setattr(install_torch, "detect_nvidia", lambda: [pascal])
    monkeypatch.setattr(install_torch, "detect_amd", lambda: [])
    monkeypatch.setattr(install_torch, "detect_intel", lambda: [b580])

    assert install_torch.select_backend("auto") == ("intel", [b580])

    core_ultra = install_torch.IntelGpu("Intel(R) Arc(TM) Graphics", 0x7D55)
    monkeypatch.setattr(install_torch, "detect_nvidia", lambda: [])
    monkeypatch.setattr(install_torch, "detect_intel", lambda: [core_ultra])
    assert install_torch.select_backend("auto") == ("intel", [core_ultra])


def test_select_backend_auto_errors_on_unsupported_or_missing_gpus(monkeypatch):
    monkeypatch.delenv("ROCM_BOOTSTRAP_FORCE_GFX_ARCH", raising=False)
    pascal = install_torch.NvidiaGpu("NVIDIA GeForce GTX 1080 Ti", (6, 1), "580.10")
    monkeypatch.setattr(install_torch, "detect_nvidia", lambda: [pascal])
    monkeypatch.setattr(install_torch, "detect_amd", lambda: [])
    monkeypatch.setattr(install_torch, "detect_intel", lambda: [])

    with pytest.raises(SystemExit) as exc:
        install_torch.select_backend("auto")
    assert "7.5" in str(exc.value)

    uhd = install_torch.IntelGpu("Intel(R) UHD Graphics 770", 0x4680)
    monkeypatch.setattr(install_torch, "detect_nvidia", lambda: [])
    monkeypatch.setattr(install_torch, "detect_intel", lambda: [uhd])
    with pytest.raises(SystemExit) as exc_uhd:
        install_torch.select_backend("auto")
    assert "No supported NVIDIA, AMD, or Intel GPU found" in str(exc_uhd.value)
    assert "UHD Graphics 770" in str(exc_uhd.value)

    monkeypatch.setattr(install_torch, "detect_intel", lambda: [])
    with pytest.raises(SystemExit) as exc2:
        install_torch.select_backend("auto")
    assert "No supported NVIDIA, AMD, or Intel GPU found" in str(exc2.value)


def test_select_backend_explicit_overrides(monkeypatch, capsys):
    monkeypatch.setattr(install_torch, "detect_nvidia", lambda: [])
    vendor, targets = install_torch.select_backend("nvidia")
    assert vendor == "nvidia"
    assert targets == []
    assert "Warning:" in capsys.readouterr().out

    pascal = install_torch.NvidiaGpu("NVIDIA GeForce GTX 1080 Ti", (6, 1), "580.10")
    monkeypatch.setattr(install_torch, "detect_nvidia", lambda: [pascal])
    with pytest.raises(SystemExit) as exc:
        install_torch.select_backend("nvidia")
    assert "7.5" in str(exc.value)

    monkeypatch.setattr(install_torch, "detect_amd", lambda: ["gfx1100"])
    assert install_torch.select_backend("amd") == ("amd", ["gfx1100"])

    monkeypatch.setattr(install_torch, "detect_amd", lambda: [])
    with pytest.raises(SystemExit):
        install_torch.select_backend("amd")

    b580 = install_torch.IntelGpu("Intel(R) Arc(TM) B580 Graphics", 0xE20B)
    monkeypatch.setattr(install_torch, "detect_intel", lambda: [b580])
    assert install_torch.select_backend("intel") == ("intel", [b580])
    assert capsys.readouterr().out == ""

    uhd = install_torch.IntelGpu("Intel(R) UHD Graphics 770", 0x4680)
    monkeypatch.setattr(install_torch, "detect_intel", lambda: [uhd])
    assert install_torch.select_backend("intel") == ("intel", [uhd])
    assert "Warning:" in capsys.readouterr().out

    monkeypatch.setattr(install_torch, "detect_intel", lambda: [])
    assert install_torch.select_backend("intel") == ("intel", [])
    assert "Warning:" in capsys.readouterr().out


def test_build_install_commands_nvidia_amd_and_intel():
    root = Path("/repo/backend")

    nv_cmds = install_torch.build_install_commands(root, "nvidia", [])
    assert nv_cmds[0] == ["sync", "--inexact", "--project", root]
    assert nv_cmds[1] == [
        "pip",
        "install",
        "--no-config",
        "--python",
        root / ".venv",
        "--index",
        install_torch.NVIDIA_INDEX,
        "--index-strategy",
        "unsafe-first-match",
        f"torch=={install_torch.NVIDIA_TORCH}",
        f"torchvision=={install_torch.NVIDIA_TORCHVISION}",
    ]
    assert "torch.version.cuda" in nv_cmds[2][-1]

    amd_cmds = install_torch.build_install_commands(root, "amd", ["gfx1201"])
    assert amd_cmds[0] == ["sync", "--inexact", "--project", root]
    assert amd_cmds[1] == [
        "pip",
        "install",
        "--no-config",
        "--python",
        root / ".venv",
        "--default-index",
        install_torch.AMD_INDEX,
        f"torch[device-gfx1201]=={install_torch.AMD_TORCH}",
        f"torchvision[device-gfx1201]=={install_torch.AMD_TORCHVISION}",
    ]
    assert "torch.version.hip" in amd_cmds[2][-1]

    intel_cmds = install_torch.build_install_commands(root, "intel", [])
    assert intel_cmds[0] == ["sync", "--inexact", "--project", root]
    assert intel_cmds[1] == [
        "pip",
        "install",
        "--no-config",
        "--python",
        root / ".venv",
        "--index",
        install_torch.INTEL_INDEX,
        "--index-strategy",
        "unsafe-first-match",
        f"torch=={install_torch.INTEL_TORCH}",
        f"torchvision=={install_torch.INTEL_TORCHVISION}",
    ]
    assert "torch.xpu.is_available()" in intel_cmds[2][-1]
    assert "torch.version.xpu" in intel_cmds[2][-1]
    assert "torch.xpu.get_device_name(i)" in intel_cmds[2][-1]
    assert "torch.xpu.device_count()" in intel_cmds[2][-1]

    with pytest.raises(ValueError, match="Unsupported GPU vendor"):
        install_torch.build_install_commands(root, "unknown", [])


def test_main_warns_on_old_driver_and_runs_commands(monkeypatch, capsys):
    monkeypatch.delenv("ROCM_BOOTSTRAP_FORCE_GFX_ARCH", raising=False)
    gpu = install_torch.NvidiaGpu("NVIDIA GeForce RTX 3080", (8, 6), "572.16")
    monkeypatch.setattr(install_torch, "detect_nvidia", lambda: [gpu])
    recorded: list[list] = []
    monkeypatch.setattr(install_torch, "run", lambda *args: recorded.append(list(args)))

    install_torch.main(["--gpu", "auto"])

    out = capsys.readouterr().out
    assert "older than 580" in out
    assert recorded == install_torch.build_install_commands(install_torch.ROOT, "nvidia", [gpu])


def test_main_intel_runs_commands(monkeypatch, capsys):
    monkeypatch.delenv("ROCM_BOOTSTRAP_FORCE_GFX_ARCH", raising=False)
    b580 = install_torch.IntelGpu("Intel(R) Arc(TM) B580 Graphics", 0xE20B)
    monkeypatch.setattr(install_torch, "detect_nvidia", lambda: [])
    monkeypatch.setattr(install_torch, "detect_amd", lambda: [])
    monkeypatch.setattr(install_torch, "detect_intel", lambda: [b580])
    recorded: list[list] = []
    monkeypatch.setattr(install_torch, "run", lambda *args: recorded.append(list(args)))

    install_torch.main(["--gpu", "auto"])

    out = capsys.readouterr().out
    assert "Detected Intel GPU(s):" in out
    assert "8086:E20B" in out
    assert recorded == install_torch.build_install_commands(install_torch.ROOT, "intel", [b580])
