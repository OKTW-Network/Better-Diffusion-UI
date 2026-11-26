import pytest
import torch

from better_diffusion_ui import engine, model_downloads, model_loaders, settings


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


def test_system_settings_persistence(tmp_path, monkeypatch):
    settings_path = tmp_path / "settings.json"
    monkeypatch.setattr(settings, "SETTINGS_PATH", settings_path)

    assert settings.load() == settings.SystemSettings(cpu_offload="off")

    saved = settings.save(settings.SystemSettings(cpu_offload="model"))
    assert saved == settings.SystemSettings(cpu_offload="model")
    assert settings_path.is_file()
    assert not list(tmp_path.glob("*.tmp"))
    assert settings.load() == settings.SystemSettings(cpu_offload="model")

    settings_path.write_text("{broken json", encoding="utf-8")
    assert settings.load() == settings.SystemSettings(cpu_offload="off")

    settings_path.write_text('{"cpu_offload": "auto"}', encoding="utf-8")
    assert settings.load() == settings.SystemSettings(cpu_offload="off")


def test_anima_offload_and_runner_cleanup():
    class CompositeModule(torch.nn.Sequential):
        @property
        def dtype(self) -> torch.dtype:
            return next(self.parameters()).dtype

    def make_pipe():
        pipe = model_loaders.AnimaAutoBlocks().init_pipeline()
        pipe.update_components(
            text_encoder=CompositeModule(torch.nn.Linear(2, 2)),
            text_conditioner=CompositeModule(torch.nn.Linear(2, 2)),
            transformer=CompositeModule(torch.nn.Linear(2, 2)),
            vae=CompositeModule(torch.nn.Linear(2, 2)),
        )
        return pipe

    model_pipe = make_pipe()
    hooks = model_loaders._apply_anima_offload(model_pipe, "cuda", "model")
    assert len(hooks) == 4
    assert model_pipe._execution_device == torch.device("cuda:0")

    seq_pipe = make_pipe()
    seq_hooks = model_loaders._apply_anima_offload(seq_pipe, "cuda", "sequential")
    assert seq_hooks == []
    assert seq_pipe._execution_device == torch.device("cuda:0")

    off_pipe = make_pipe()
    off_hooks = model_loaders._apply_anima_offload(off_pipe, "cpu", "off")
    assert off_hooks == []

    class DummyScheduler:
        def step(self, pred, t, latents, return_dict=False):
            return (latents + 1,)

    class DummyAnimaPipe:
        def __init__(self):
            self.scheduler = DummyScheduler()

        def update_components(self, **kwargs):
            pass

        def __call__(self, **kwargs):
            latents = torch.zeros(1)
            for i in range(kwargs["num_inference_steps"]):
                latents = self.scheduler.step(latents, i, latents, return_dict=False)[0]
            return [latents]

    class FakeHook:
        def __init__(self):
            self.offloads = 0

        def offload(self):
            self.offloads += 1

    fake_hooks = [FakeHook(), FakeHook()]
    runner = model_loaders._AnimaRunner(DummyAnimaPipe(), "cpu", offload_hooks=fake_hooks)
    params = engine.GenerateParams(
        architecture="anima",
        components={
            "diffusion_model": "a.safetensors",
            "text_encoder": "b.safetensors",
            "vae": "c.safetensors",
        },
        prompt="cat",
        steps=2,
        seed=1,
    )
    runner.generate(params, on_step=lambda _: None, cancelled=lambda: False)
    assert [h.offloads for h in fake_hooks] == [1, 1]

    with pytest.raises(InterruptedError):
        runner.generate(params, on_step=lambda _: None, cancelled=lambda: True)
    assert [h.offloads for h in fake_hooks] == [2, 2]


def test_offload_hooks_freed_on_cancel_and_error(monkeypatch):
    class DummyScheduler:
        def step(self, pred, t, latents, return_dict=False):
            return (latents + 1,)

    class DummyMossPipe:
        def __init__(self):
            self.scheduler = DummyScheduler()
            self.free_calls = 0

        def maybe_free_model_hooks(self):
            self.free_calls += 1

        def __call__(self, **kwargs):
            self.scheduler.step(torch.zeros(1), 0, torch.zeros(1), return_dict=False)
            return type("Out", (), {"images": [object()]})()

    moss_pipe = DummyMossPipe()
    moss_runner = model_loaders._MossImageRunner(moss_pipe, "cpu")
    moss_params = engine.GenerateParams(
        architecture="moss_image",
        components={
            "diffusion_model": "a.safetensors",
            "text_encoder": "b.safetensors",
            "vae": "c.safetensors",
        },
        prompt="cat",
        steps=1,
        seed=1,
    )
    moss_runner.generate(moss_params, on_step=lambda _: None, cancelled=lambda: False)
    assert moss_pipe.free_calls == 1

    with pytest.raises(InterruptedError):
        moss_runner.generate(moss_params, on_step=lambda _: None, cancelled=lambda: True)
    assert moss_pipe.free_calls == 2

    class DummyDiffusersPipe:
        def __init__(self):
            self.scheduler = DummyScheduler()
            self.free_calls = 0
            self.should_fail = False

        def maybe_free_model_hooks(self):
            self.free_calls += 1

        def __call__(self, **kwargs):
            if self.should_fail:
                raise RuntimeError("boom")
            return type("Out", (), {"images": [object()]})()

    sdxl_pipe = DummyDiffusersPipe()
    monkeypatch.setattr(engine, "_load", lambda *_args, **_kwargs: sdxl_pipe)
    monkeypatch.setattr(engine, "_device", lambda: "cpu")

    sdxl_params = engine.GenerateParams(
        architecture="sdxl",
        components={"checkpoint": "model.safetensors"},
        prompt="cat",
        steps=1,
        seed=1,
    )
    engine.generate(sdxl_params, on_step=lambda _: None, cancelled=lambda: False)
    assert sdxl_pipe.free_calls == 0

    sdxl_pipe.should_fail = True
    with pytest.raises(RuntimeError, match="boom"):
        engine.generate(sdxl_params, on_step=lambda _: None, cancelled=lambda: False)
    assert sdxl_pipe.free_calls == 1


def test_engine_load_cache_invalidates_on_offload(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "SETTINGS_PATH", tmp_path / "settings.json")
    monkeypatch.setattr(engine, "_pipe", None)
    monkeypatch.setattr(engine, "_loaded_key", None)
    monkeypatch.setattr(engine, "_device", lambda: "cuda")
    monkeypatch.setattr(engine, "_dtype", lambda: torch.float16)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(engine, "_xpu_available", lambda: False)

    ckpt = tmp_path / "model.safetensors"
    cfg = tmp_path / "cfg"
    monkeypatch.setattr(
        model_downloads,
        "ensure_components",
        lambda *_args, **_kwargs: {"checkpoint": ckpt},
    )
    monkeypatch.setattr(
        model_downloads,
        "ensure_config",
        lambda *_args, **_kwargs: cfg,
    )

    loads: list[tuple[str, str]] = []

    def fake_load_pipeline(arch, _paths, _cfg, _dtype, _device, cpu_offload="off"):
        loads.append((arch, cpu_offload))
        return object()

    monkeypatch.setattr(model_loaders, "load_pipeline", fake_load_pipeline)

    params = engine.GenerateParams(
        architecture="sdxl",
        components={"checkpoint": "model.safetensors"},
        prompt="cat",
    )

    settings.save(settings.SystemSettings(cpu_offload="off"))
    first = engine._load(params)
    second = engine._load(params)
    assert second is first
    assert loads == [("sdxl", "off")]

    settings.save(settings.SystemSettings(cpu_offload="model"))
    third = engine._load(params)
    assert third is not first
    assert loads == [("sdxl", "off"), ("sdxl", "model")]

    settings.save(settings.SystemSettings(cpu_offload="sequential"))
    fourth = engine._load(params)
    assert fourth is not third
    assert loads == [("sdxl", "off"), ("sdxl", "model"), ("sdxl", "sequential")]
