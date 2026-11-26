from types import SimpleNamespace

import torch

from better_diffusion_ui import engine, model_loaders


def test_device_info_nvidia(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.xpu, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda idx=0: "NVIDIA GeForce RTX 4090")
    monkeypatch.setattr(torch.version, "cuda", "13.2")
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.version, "xpu", None, raising=False)

    info = engine.device_info()
    assert info.torch == torch.__version__
    assert info.cuda == "13.2"
    assert info.hip is None
    assert info.xpu is None
    assert info.gpu == "NVIDIA GeForce RTX 4090"


def test_device_info_amd(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.xpu, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda idx=0: "AMD Radeon RX 9070 XT")
    monkeypatch.setattr(torch.version, "cuda", None)
    monkeypatch.setattr(torch.version, "hip", "7.17.26434")
    monkeypatch.setattr(torch.version, "xpu", None, raising=False)

    info = engine.device_info()
    assert info.cuda is None
    assert info.hip == "7.17.26434"
    assert info.xpu is None
    assert info.gpu == "AMD Radeon RX 9070 XT"


def test_device_info_intel(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.xpu, "is_available", lambda: True)
    monkeypatch.setattr(torch.xpu, "get_device_name", lambda idx=0: "Intel(R) Arc(TM) B580 Graphics")
    monkeypatch.setattr(torch.version, "cuda", None)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.version, "xpu", "20250101", raising=False)

    info = engine.device_info()
    assert info.torch == torch.__version__
    assert info.cuda is None
    assert info.hip is None
    assert info.xpu == "20250101"
    assert info.gpu == "Intel(R) Arc(TM) B580 Graphics"


def test_device_info_no_gpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.xpu, "is_available", lambda: False)
    info = engine.device_info()
    assert info.gpu is None


def test_device_selection(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.xpu, "is_available", lambda: False)
    assert engine._device() == "cuda"

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.xpu, "is_available", lambda: True)
    assert engine._device() == "xpu"

    monkeypatch.setattr(torch.xpu, "is_available", lambda: False)
    monkeypatch.setattr(torch.version, "xpu", "20250101", raising=False)
    assert engine._device() == "xpu"

    monkeypatch.setattr(torch.version, "xpu", None, raising=False)
    assert engine._device() == "cuda"


def test_dtype_selection(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.xpu, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation=False: True)
    assert engine._dtype() == torch.bfloat16

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation=False: False)
    assert engine._dtype() == torch.float16

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.xpu, "is_available", lambda: True)
    monkeypatch.setattr(torch.xpu, "is_bf16_supported", lambda including_emulation=False: True)
    assert engine._dtype() == torch.bfloat16

    monkeypatch.setattr(torch.xpu, "is_bf16_supported", lambda including_emulation=False: False)
    assert engine._dtype() == torch.float16


def test_device_vram_gb(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda idx=0: SimpleNamespace(total_memory=16 * 1024**3),
    )
    assert model_loaders._device_vram_gb("cuda") == 16.0

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.xpu, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.xpu,
        "get_device_properties",
        lambda idx=0: SimpleNamespace(total_memory=12 * 1024**3),
    )
    assert model_loaders._device_vram_gb("xpu") == 12.0

    monkeypatch.setattr(torch.xpu, "is_available", lambda: False)
    assert model_loaders._device_vram_gb("xpu") is None
