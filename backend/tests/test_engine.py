import torch

from better_diffusion_ui import engine


def test_device_info_nvidia(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda idx=0: "NVIDIA GeForce RTX 4090")
    monkeypatch.setattr(torch.version, "cuda", "13.2")
    monkeypatch.setattr(torch.version, "hip", None)

    info = engine.device_info()
    assert info.torch == torch.__version__
    assert info.cuda == "13.2"
    assert info.hip is None
    assert info.gpu == "NVIDIA GeForce RTX 4090"


def test_device_info_amd(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda idx=0: "AMD Radeon RX 9070 XT")
    monkeypatch.setattr(torch.version, "cuda", None)
    monkeypatch.setattr(torch.version, "hip", "7.17.26434")

    info = engine.device_info()
    assert info.cuda is None
    assert info.hip == "7.17.26434"
    assert info.gpu == "AMD Radeon RX 9070 XT"


def test_device_info_no_gpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    info = engine.device_info()
    assert info.gpu is None


def test_dtype_selection(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation=False: True)
    assert engine._dtype() == torch.bfloat16

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation=False: False)
    assert engine._dtype() == torch.float16
