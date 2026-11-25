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


def test_select_backend_auto_prefers_nvidia_on_hybrid(monkeypatch):
    monkeypatch.delenv("ROCM_BOOTSTRAP_FORCE_GFX_ARCH", raising=False)
    rtx = install_torch.NvidiaGpu("NVIDIA GeForce RTX 4070", (8, 9), "595.45")
    monkeypatch.setattr(install_torch, "detect_nvidia", lambda: [rtx])
    monkeypatch.setattr(install_torch, "detect_amd", lambda: ["gfx1150"])

    vendor, targets = install_torch.select_backend("auto")
    assert vendor == "nvidia"
    assert targets == [rtx]


def test_select_backend_auto_respects_rocm_force_env(monkeypatch):
    monkeypatch.setenv("ROCM_BOOTSTRAP_FORCE_GFX_ARCH", "gfx1201")
    rtx = install_torch.NvidiaGpu("NVIDIA GeForce RTX 4070", (8, 9), "595.45")
    monkeypatch.setattr(install_torch, "detect_nvidia", lambda: [rtx])
    monkeypatch.setattr(install_torch, "detect_amd", lambda: ["gfx1201"])

    vendor, targets = install_torch.select_backend("auto")
    assert vendor == "amd"
    assert targets == ["gfx1201"]


def test_select_backend_auto_falls_back_to_amd_when_nvidia_unsupported(monkeypatch):
    monkeypatch.delenv("ROCM_BOOTSTRAP_FORCE_GFX_ARCH", raising=False)
    pascal = install_torch.NvidiaGpu("NVIDIA GeForce GTX 1080 Ti", (6, 1), "580.10")
    monkeypatch.setattr(install_torch, "detect_nvidia", lambda: [pascal])
    monkeypatch.setattr(install_torch, "detect_amd", lambda: ["gfx1201"])

    vendor, targets = install_torch.select_backend("auto")
    assert vendor == "amd"
    assert targets == ["gfx1201"]


def test_select_backend_auto_pure_amd(monkeypatch):
    monkeypatch.delenv("ROCM_BOOTSTRAP_FORCE_GFX_ARCH", raising=False)
    monkeypatch.setattr(install_torch, "detect_nvidia", lambda: [])
    monkeypatch.setattr(install_torch, "detect_amd", lambda: ["gfx1201"])

    vendor, targets = install_torch.select_backend("auto")
    assert vendor == "amd"
    assert targets == ["gfx1201"]


def test_select_backend_auto_errors_on_unsupported_or_missing_gpus(monkeypatch):
    monkeypatch.delenv("ROCM_BOOTSTRAP_FORCE_GFX_ARCH", raising=False)
    pascal = install_torch.NvidiaGpu("NVIDIA GeForce GTX 1080 Ti", (6, 1), "580.10")
    monkeypatch.setattr(install_torch, "detect_nvidia", lambda: [pascal])
    monkeypatch.setattr(install_torch, "detect_amd", lambda: [])

    with pytest.raises(SystemExit) as exc:
        install_torch.select_backend("auto")
    assert "7.5" in str(exc.value)

    monkeypatch.setattr(install_torch, "detect_nvidia", lambda: [])
    with pytest.raises(SystemExit) as exc2:
        install_torch.select_backend("auto")
    assert "No supported NVIDIA or AMD GPU found" in str(exc2.value)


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


def test_build_install_commands_nvidia_and_amd():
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
