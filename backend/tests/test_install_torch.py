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


def test_detect_amd_via_clinfo_exe(monkeypatch):
    stdout = (
        "  Platform Name:\t\t\t\t AMD Accelerated Parallel Processing\r\n"
        "  Board name:\t\t\t\t\t AMD Radeon RX 9070 XT\r\n"
        "  Name:\t\t\t\t\t\t gfx1201\r\n"
        "  Board name:\t\t\t\t\t AMD Radeon RX 9070\r\n"
        "  Name:\t\t\t\t\t\t gfx1201\r\n"
        "  Name:\t\t\t\t\t\t gfx1036:xnack-\r\n"
    )
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0, stdout=stdout))
    monkeypatch.setattr(install_torch.shutil, "which", lambda name: name)
    assert install_torch._detect_amd_via_clinfo_exe() == ["gfx1201", "gfx1036"]

    monkeypatch.setattr(install_torch.shutil, "which", lambda name: None)
    assert install_torch._detect_amd_via_clinfo_exe() == []


def test_detect_intel(monkeypatch):
    monkeypatch.setattr(install_torch, "_enum_drm_adapters", lambda: [])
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


def test_enum_drm_adapters(tmp_path):
    for card, ids in (("card1", ("0x8086\n", "0xe20b\n")), ("card0", ("0x10de\n", "0x2684\n"))):
        (tmp_path / card / "device").mkdir(parents=True)
        for name, value in zip(("vendor", "device"), ids, strict=True):
            (tmp_path / card / "device" / name).write_text(value)
    (tmp_path / "card1-DP-1").mkdir()
    (tmp_path / "card2" / "device").mkdir(parents=True)
    (tmp_path / "renderD128").mkdir()

    assert install_torch._enum_drm_adapters(tmp_path) == [
        ("card0", 0x10DE, 0x2684, 0),
        ("card1", 0x8086, 0xE20B, 0),
    ]
    assert install_torch._enum_drm_adapters(tmp_path / "missing") == []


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


@pytest.mark.parametrize(
    ("force_rocm", "nvidia", "amd", "intel", "expected"),
    [
        (
            None,
            [install_torch.NvidiaGpu("NVIDIA GeForce RTX 4070", (8, 9), "595.45")],
            ["gfx1150"],
            [install_torch.IntelGpu("Intel(R) Arc(TM) Graphics", 0x7D55)],
            ("nvidia", [install_torch.NvidiaGpu("NVIDIA GeForce RTX 4070", (8, 9), "595.45")]),
        ),
        (
            "gfx1201",
            [install_torch.NvidiaGpu("NVIDIA GeForce RTX 4070", (8, 9), "595.45")],
            ["gfx1201"],
            [],
            ("amd", ["gfx1201"]),
        ),
        (
            None,
            [install_torch.NvidiaGpu("NVIDIA GeForce GTX 1080 Ti", (6, 1), "580.10")],
            ["gfx1201"],
            [],
            ("amd", ["gfx1201"]),
        ),
        (
            None,
            [],
            ["gfx1150"],
            [install_torch.IntelGpu("Intel(R) Arc(TM) B580 Graphics", 0xE20B)],
            ("amd", ["gfx1150"]),
        ),
        (
            None,
            [install_torch.NvidiaGpu("NVIDIA GeForce GTX 1080 Ti", (6, 1), "580.10")],
            [],
            [install_torch.IntelGpu("Intel(R) Arc(TM) B580 Graphics", 0xE20B)],
            ("intel", [install_torch.IntelGpu("Intel(R) Arc(TM) B580 Graphics", 0xE20B)]),
        ),
    ],
)
def test_select_backend_auto(monkeypatch, force_rocm, nvidia, amd, intel, expected):
    if force_rocm is None:
        monkeypatch.delenv("ROCM_BOOTSTRAP_FORCE_GFX_ARCH", raising=False)
    else:
        monkeypatch.setenv("ROCM_BOOTSTRAP_FORCE_GFX_ARCH", force_rocm)
    monkeypatch.setattr(install_torch, "detect_nvidia", lambda: nvidia)
    monkeypatch.setattr(install_torch, "detect_amd", lambda: amd)
    monkeypatch.setattr(install_torch, "detect_intel", lambda: intel)

    assert install_torch.select_backend("auto") == expected


def test_select_backend_auto_errors_when_no_supported_gpu(monkeypatch):
    monkeypatch.delenv("ROCM_BOOTSTRAP_FORCE_GFX_ARCH", raising=False)
    pascal = install_torch.NvidiaGpu("NVIDIA GeForce GTX 1080 Ti", (6, 1), "580.10")
    uhd = install_torch.IntelGpu("Intel(R) UHD Graphics 770", 0x4680)
    monkeypatch.setattr(install_torch, "detect_amd", lambda: [])

    for nvidia, intel in (([pascal], []), ([], [uhd]), ([], [])):
        monkeypatch.setattr(install_torch, "detect_nvidia", lambda nvidia=nvidia: nvidia)
        monkeypatch.setattr(install_torch, "detect_intel", lambda intel=intel: intel)
        with pytest.raises(SystemExit):
            install_torch.select_backend("auto")


def test_select_backend_explicit_overrides(monkeypatch):
    monkeypatch.setattr(install_torch, "detect_nvidia", lambda: [])
    assert install_torch.select_backend("nvidia") == ("nvidia", [])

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

    uhd = install_torch.IntelGpu("Intel(R) UHD Graphics 770", 0x4680)
    monkeypatch.setattr(install_torch, "detect_intel", lambda: [uhd])
    assert install_torch.select_backend("intel") == ("intel", [uhd])

    monkeypatch.setattr(install_torch, "detect_intel", lambda: [])
    assert install_torch.select_backend("intel") == ("intel", [])


def test_main_ignores_unknown_args(monkeypatch):
    seen: list[str] = []

    def fake_select(choice: str):
        seen.append(choice)
        return ("intel", [])

    monkeypatch.setattr(install_torch, "select_backend", fake_select)
    monkeypatch.setattr(install_torch, "run", lambda *args: None)

    install_torch.main(["--host", "0.0.0.0", "--gpu", "intel", "--port", "9000"])
    assert seen == ["intel"]


@pytest.mark.parametrize("vendor, targets", [("nvidia", []), ("amd", ["gfx1201"]), ("intel", [])])
def test_no_triton_skips_extra_and_removes_triton(vendor, targets):
    root = Path("app")
    with_triton = install_torch.build_install_commands(root, vendor, targets)
    sync, _, uninstall, _ = install_torch.build_install_commands(root, vendor, targets, triton=False)
    assert ("triton-windows" in with_triton[0]) == (vendor != "intel")
    assert "triton-windows" not in sync
    assert uninstall[:2] == ["pip", "uninstall"] and set(install_torch.TRITON_PACKAGES) <= set(uninstall)
