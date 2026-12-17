import contextlib
import inspect
import os
import re
import sys
import sysconfig
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from diffusers import (
    DPMSolverMultistepScheduler,
    EulerAncestralDiscreteScheduler,
    EulerDiscreteScheduler,
    HeunDiscreteScheduler,
)
from diffusers.modular_pipelines.anima.before_denoise import retrieve_timesteps
from PIL import Image

from better_diffusion_ui import (
    engine,
    generation,
    jobs,
    main,
    model_downloads,
    models,
    pipelines,
    prompt_syntax,
    settings,
    store,
)
from better_diffusion_ui.pipelines import anima, common, moss_image, schedulers, sdxl
from better_diffusion_ui.vendor.pipeline_moss_image import MOSSImageScheduler


class _DummyScheduler:
    def set_timesteps(self, num_inference_steps):
        pass

    def step(self, pred, t, latents, return_dict=False):
        return (latents + 1,)

    def register_to_config(self, **kwargs):
        self.config = kwargs


@pytest.mark.parametrize(
    ("xpu", "hip", "cuda", "expected"),
    [(None, None, "13.2", "nvidia"), ("20250101", None, None, "intel"), (None, "10.2", None, "amd")],
)
def test_pin_triton_backend_picks_torch_build(monkeypatch, xpu, hip, cuda, expected):
    fake = SimpleNamespace(backends={"nvidia": 0, "amd": 0, "intel": 0})
    monkeypatch.setitem(sys.modules, "triton", SimpleNamespace(backends=fake))
    monkeypatch.setitem(sys.modules, "triton.backends", fake)
    monkeypatch.setattr(torch.version, "xpu", xpu, raising=False)
    monkeypatch.setattr(torch.version, "hip", hip)
    monkeypatch.setattr(torch.version, "cuda", cuda)
    monkeypatch.delenv("TRITON_DEFAULT_BACKEND", raising=False)

    engine._pin_triton_backend()

    assert os.environ["TRITON_DEFAULT_BACKEND"] == expected


def test_triton_import_failure_is_logged(monkeypatch, caplog):
    monkeypatch.setitem(sys.modules, "triton", None)  # import raises ImportError, as with a broken libtriton

    assert engine._triton_works.__wrapped__("cuda:0") is False
    assert "Triton test failed on cuda:0" in caplog.text


@pytest.mark.parametrize(("wanted", "expected"), [(None, 1), (2, 2), (5, 1)])
def test_device_index_prefers_largest_discrete_gpu(monkeypatch, wanted, expected):
    def gpu(i, memory, integrated):
        return engine.GpuInfo(index=i, name=f"gpu{i}", memory=memory, integrated=integrated)

    # an APU with lots of shared memory enumerates first; a stale index (GPU removed) falls back to auto
    found = [gpu(0, 64 << 30, True), gpu(1, 16 << 30, False), gpu(2, 8 << 30, False)]
    monkeypatch.setattr(engine, "gpus", lambda: found)
    monkeypatch.setattr(settings, "load", lambda: settings.SystemSettings(device_index=wanted))

    assert engine._device_index() == expected


@pytest.mark.parametrize(
    ("backend", "major", "runs_bf16", "warning", "auto"),
    [
        ("cuda", 8, True, "", torch.bfloat16),
        ("cuda", 7, True, "emulates it", torch.bfloat16),
        ("cuda", 7, False, "cannot run bf16", torch.float16),
        ("xpu", 0, True, "", torch.bfloat16),
    ],
)
def test_auto_precision_and_bf16_warning(monkeypatch, caplog, backend, major, runs_bf16, warning, auto):
    # has_bfloat16_conversions is False on every Intel GPU without ocloc, so it must not count as emulation
    props = SimpleNamespace(name="gpu", total_memory=8 << 30, major=major, has_bfloat16_conversions=False)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "_check_bf16_tensor_supported", lambda _device: runs_bf16)
    monkeypatch.setattr(torch.accelerator, "device_index", lambda _idx: contextlib.nullcontext())
    for name in ("cuda", "xpu"):
        accel = getattr(torch, name)
        monkeypatch.setattr(accel, "is_available", lambda name=name: name == backend)
        monkeypatch.setattr(accel, "device_count", lambda: 1)
        monkeypatch.setattr(accel, "current_device", lambda: 0)
        monkeypatch.setattr(accel, "get_device_properties", lambda _i=0: props)

    assert len(engine._gpus.__wrapped__()) == 1
    assert warning in caplog.text and bool(caplog.text) is bool(warning)
    assert engine._dtype("auto") == auto
    assert engine._dtype("bf16") == torch.bfloat16  # an explicit choice is obeyed


def test_system_settings_persistence(tmp_path, monkeypatch):
    settings_path = tmp_path / "settings.json"
    monkeypatch.setattr(settings, "SETTINGS_PATH", settings_path)

    assert settings.load() == settings.SystemSettings(cpu_offload="off")

    wanted = settings.SystemSettings(cpu_offload="model", vae_tiling=False, vae_tile_size=256)
    saved = settings.save(wanted)
    assert saved == wanted
    assert settings_path.is_file()
    assert not list(tmp_path.glob("*.tmp"))
    assert settings.load() == wanted

    settings_path.write_text("{broken json", encoding="utf-8")
    assert settings.load() == settings.SystemSettings(cpu_offload="off")

    settings_path.write_text('{"cpu_offload": "auto"}', encoding="utf-8")
    assert settings.load() == settings.SystemSettings(cpu_offload="off")

    settings_path.write_text('{"cpu_offload": "model"}', encoding="utf-8")
    assert settings.load().vae_tile_size == 512  # old settings files get the new default


def test_set_vae_tiling():
    from diffusers import AutoencoderKL, AutoencoderKLQwenImage

    vae = AutoencoderKL(block_out_channels=(8, 8, 8, 8), norm_num_groups=8, sample_size=1024)
    pipelines.set_vae_tiling(vae, 512)
    assert vae.use_tiling
    assert (vae.tile_sample_min_size, vae.tile_latent_min_size) == (512, 64)
    pipelines.set_vae_tiling(vae, None)
    assert not vae.use_tiling

    qwen = AutoencoderKLQwenImage(base_dim=8, z_dim=4, dim_mult=[1, 1, 1, 1], num_res_blocks=1)
    pipelines.set_vae_tiling(qwen, 512)
    assert qwen.use_tiling
    assert (qwen.tile_sample_min_height, qwen.tile_sample_stride_width) == (512, 384)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="group offload needs a CUDA stream")
def test_group_offload_fp16_vae_upcast():
    from diffusers import AutoencoderKL

    vae = AutoencoderKL(block_out_channels=(32, 32), norm_num_groups=32).to(torch.float16)
    common.apply_group_offload(SimpleNamespace(components={"vae": vae}), torch.device("cuda"))
    vae.to(dtype=torch.float32)  # StableDiffusionXLPipeline.upcast_vae on fp16-only GPUs
    vae.decode(torch.randn(1, 4, 8, 8, device="cuda"))


@pytest.mark.skipif(not torch.xpu.is_available(), reason="needs an Intel GPU")
def test_anima_transformer_avoids_rotary_cat_on_xpu(monkeypatch):
    with torch.device("xpu"):
        model = anima.CosmosTransformer3DModel(**anima._TRANSFORMER_CONFIG, num_layers=1).to(torch.bfloat16)
        inputs = {
            "hidden_states": torch.randn(1, 16, 1, 16, 16, dtype=torch.bfloat16),
            "timestep": torch.tensor([0.5], dtype=torch.bfloat16),
            "encoder_hidden_states": torch.randn(1, 8, 1024, dtype=torch.bfloat16),
            "padding_mask": torch.zeros(1, 1, 128, 128, dtype=torch.bfloat16),
        }
    cat = torch.cat
    callers = set()

    def spy(*args, **kwargs):
        callers.add(sys._getframe(1).f_code.co_name)
        return cat(*args, **kwargs)

    monkeypatch.setattr(torch, "cat", spy)
    with torch.inference_mode():
        actual = model(**inputs).sample
        assert "apply_rotary_emb" not in callers
        monkeypatch.setattr(anima.embeddings, "apply_rotary_emb", anima._orig_apply_rotary_emb)
        expected = model(**inputs).sample
    assert "apply_rotary_emb" in callers  # the spy does see diffusers' own version
    assert torch.equal(actual, expected)


class FakeT5Tokenizer:
    def __call__(self, text, **_kwargs):
        words = list(re.finditer(r"\S+", text))
        return SimpleNamespace(
            input_ids=[int(m[0]) for m in words] + [1],
            offset_mapping=[m.span() for m in words] + [(0, 0)],
        )


def test_anima_a1111_prompt_weights_t5_tokens_only():
    from diffusers.models import AnimaTextConditioner
    from diffusers.modular_pipelines import PipelineState

    torch.manual_seed(0)
    conditioner = AnimaTextConditioner(
        source_dim=8, target_dim=8, model_dim=8, num_layers=1, num_attention_heads=2, target_vocab_size=16
    ).eval()
    step = anima._T5WeightsStep()
    components = SimpleNamespace(
        text_conditioner=conditioner, transformer=SimpleNamespace(dtype=torch.float32), _execution_device="cpu"
    )

    def condition(t5_ids):
        state = PipelineState()
        for name, value in {
            "qwen_prompt_embeds": torch.randn(1, 3, 8, generator=torch.Generator().manual_seed(1)),
            "qwen_attention_mask": torch.ones(1, 3),
            "t5_input_ids": torch.tensor([t5_ids]),
            "t5_attention_mask": torch.ones(1, len(t5_ids)),
        }.items():
            state.set(name, value)
        with torch.no_grad():
            return step(components, state)[1].get("prompt_embeds")

    assert anima.t5_weighted_ids(FakeT5Tokenizer(), prompt_syntax.parse("2 3")) is None
    ids, weights = anima.t5_weighted_ids(FakeT5Tokenizer(), prompt_syntax.parse("5 BREAK 6 [7] (8:3)"))
    assert ids.tolist() == [[5, 6, 7, 8, 1]]
    torch.testing.assert_close(weights, torch.tensor([1.0, 1.0, 1 / 1.1, 3.0, 1.0]))
    step.weighted = {"": anima.t5_weighted_ids(FakeT5Tokenizer(), prompt_syntax.parse("2 (3:2) 4"))}
    weighted = condition([9])  # replaced by the weighted ids
    step.weighted = {}
    plain = condition([2, 3, 4, 1])
    torch.testing.assert_close(weighted[0, :4], plain[0, :4] * torch.tensor([1.0, 2.0, 1.0, 1.0])[:, None])


def test_anima_offload_and_runner_cleanup():
    class CompositeModule(torch.nn.Sequential):
        @property
        def dtype(self) -> torch.dtype:
            return next(self.parameters()).dtype

    def make_pipe():
        pipe = anima.AnimaAutoBlocks().init_pipeline()
        transformer = CompositeModule(torch.nn.Linear(2, 2))
        transformer.transformer_blocks = torch.nn.ModuleList([torch.nn.Linear(2, 2)])
        pipe.update_components(
            text_encoder=CompositeModule(torch.nn.Linear(2, 2)),
            text_conditioner=CompositeModule(torch.nn.Linear(2, 2)),
            transformer=transformer,
            vae=CompositeModule(torch.nn.Linear(2, 2)),
        )
        return pipe

    model_pipe = make_pipe()
    hooks = anima._apply_offload(model_pipe, "cuda", "model")
    assert len(hooks) == 4
    assert model_pipe._execution_device == torch.device("cuda:0")

    seq_pipe = make_pipe()
    seq_hooks = anima._apply_offload(seq_pipe, "cuda", "sequential")
    assert seq_hooks == []
    assert seq_pipe._execution_device == torch.device("cuda:0")
    assert not hasattr(seq_pipe.transformer.transformer_blocks[0], "_hf_hook")  # streamed by stream_blocks instead

    off_pipe = make_pipe()
    off_hooks = anima._apply_offload(off_pipe, "cpu", "off")
    assert off_hooks == []

    class DummyAnimaPipe:
        def __init__(self):
            self.scheduler = _DummyScheduler()
            self.t5_tokenizer = FakeT5Tokenizer()

        def update_components(self, **kwargs):
            self.sampler_scheduler = kwargs["scheduler"]

        def __call__(self, **kwargs):
            self.generator = kwargs["generator"]
            self.prompts = kwargs["prompt"], kwargs["negative_prompt"]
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
    dummy = DummyAnimaPipe()
    t5_step = anima._T5WeightsStep()
    runner = anima.AnimaRunner(dummy, "cpu", fake_hooks, t5_step)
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
    # a separately seeded step generator replays the initial latent noise on the first ancestral step
    assert dummy.sampler_scheduler.generator is dummy.generator

    weighted = params.model_copy(update={"prompt": "(2:1.5) 3", "negative_prompt": "[4]", "a1111_prompt": True})
    runner.generate(weighted, on_step=lambda _: None, cancelled=lambda: False)
    assert dummy.prompts == ("2 3", "4")  # Qwen3 never sees the syntax
    assert t5_step.weighted.keys() == {"", "negative_"}
    runner.generate(params.model_copy(update={"prompt": "2 3"}), on_step=lambda _: None, cancelled=lambda: False)
    assert t5_step.weighted == {}  # the last job's T5 weights don't leak into the next

    with pytest.raises(InterruptedError):
        runner.generate(params, on_step=lambda _: None, cancelled=lambda: True)
    assert [h.offloads for h in fake_hooks] == [4, 4]


def test_offload_hooks_freed_on_cancel_and_error(monkeypatch):
    monkeypatch.setattr(sdxl, "_encode_chunked_prompts", lambda *a, **k: {})

    class DummyMossPipe:
        def __init__(self):
            self.scheduler = None
            self.free_calls = 0

        def maybe_free_model_hooks(self):
            self.free_calls += 1

        def encode_prompt(self, *_a, **_k):
            raise AssertionError("DummyMossPipe.encode_prompt should not be called")

        def __call__(self, **kwargs):
            self.scheduler.set_timesteps(kwargs["num_inference_steps"])
            self.scheduler.step(torch.zeros(1), self.scheduler.timesteps[0], torch.zeros(1), return_dict=False)
            return type("Out", (), {"images": [object()]})()

    moss_pipe = DummyMossPipe()
    moss_runner = moss_image.MossImageRunner(moss_pipe, "cpu")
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
    assert moss_pipe.free_calls == 0

    with pytest.raises(InterruptedError):
        moss_runner.generate(moss_params, on_step=lambda _: None, cancelled=lambda: True)
    assert moss_pipe.free_calls == 1

    class DummyDiffusersPipe:
        def __init__(self):
            self.scheduler = _DummyScheduler()
            self.free_calls = 0
            self.should_fail = False

        def maybe_free_model_hooks(self):
            self.free_calls += 1

        def encode_prompt(self, *_a, **_k):
            raise AssertionError("DummyMossPipe.encode_prompt should not be called")

        def __call__(self, **kwargs):
            if self.should_fail:
                raise RuntimeError("boom")
            return type("Out", (), {"images": [object()]})()

    sdxl_pipe = DummyDiffusersPipe()
    sdxl_runner = sdxl.SDXLRunner(sdxl_pipe, "cpu")
    sdxl_params = engine.GenerateParams(
        architecture="sdxl",
        components={"checkpoint": "model.safetensors"},
        prompt="cat",
        steps=1,
        seed=1,
    )
    sdxl_runner.generate(sdxl_params, on_step=lambda _: None, cancelled=lambda: False)
    assert sdxl_pipe.free_calls == 0

    sdxl_pipe.should_fail = True
    with pytest.raises(RuntimeError, match="boom"):
        sdxl_runner.generate(sdxl_params, on_step=lambda _: None, cancelled=lambda: False)
    assert sdxl_pipe.free_calls == 1


def test_engine_load_cache_invalidates_on_offload(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "SETTINGS_PATH", tmp_path / "settings.json")
    monkeypatch.setattr(models, "MODELS", tmp_path)
    monkeypatch.setattr(engine, "_pipe", None)
    monkeypatch.setattr(engine, "_loaded_key", None)
    monkeypatch.setattr(engine, "_device", lambda _s=None: "cuda")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(engine, "_xpu_available", lambda: False)

    ckpt_dir = tmp_path / "sdxl" / "checkpoint"
    ckpt_dir.mkdir(parents=True)
    ckpt = (ckpt_dir / "model.safetensors").resolve()
    ckpt.write_bytes(b"ok")
    cfg = tmp_path / "sdxl"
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

    dtypes: list[tuple[torch.dtype, torch.dtype]] = []

    def fake_load_pipeline(arch, _paths, _cfg, dtype, vae_dtype, _device, cpu_offload="off", loras=None):
        loads.append((arch, cpu_offload))
        dtypes.append((dtype, vae_dtype))
        return object()

    monkeypatch.setattr(pipelines, "load_pipeline", fake_load_pipeline)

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

    lora_dir = tmp_path / "sdxl" / "lora"
    lora_dir.mkdir(parents=True)
    (lora_dir / "style.safetensors").write_bytes(b"ok")
    with_lora = params.model_copy(update={"loras": [models.LoraRef(file="style.safetensors", weight=0.5)]})
    lora_pipe = engine._load(with_lora)
    assert lora_pipe is not first and len(loads) == 2  # a new LoRA file reloads
    stronger = params.model_copy(update={"loras": [models.LoraRef(file="style.safetensors", weight=1.5)]})
    assert engine._load(stronger) is lora_pipe and len(loads) == 2  # a strength change does not
    loads.pop()

    settings.save(settings.SystemSettings(compute_dtype="fp16", vae_dtype="fp32"))
    assert engine._load(params) is not lora_pipe
    assert dtypes[0] == (torch.bfloat16, torch.bfloat16) and dtypes[-1] == (torch.float16, torch.float32)
    loads.pop()

    settings.save(settings.SystemSettings(cpu_offload="model"))
    third = engine._load(params)
    assert third is not first
    assert loads == [("sdxl", "off"), ("sdxl", "model")]

    compiled: list[tuple[object, bool]] = []
    monkeypatch.setattr(pipelines, "compile_denoiser", lambda pipe, _device, qmm: compiled.append((pipe, qmm)))
    settings.save(settings.SystemSettings(cpu_offload="model", quant_matmul=True))
    assert engine._load(params) is third  # quant matmul alone is ignored without torch.compile
    settings.save(settings.SystemSettings(cpu_offload="model", torch_compile=True, quant_matmul=True))
    monkeypatch.setattr(engine, "_triton_available", lambda _s=None: False)
    assert engine._load(params) is third and compiled == []  # no Triton: compile settings are ignored
    monkeypatch.setattr(engine, "_triton_available", lambda _s=None: True)
    settings.save(settings.SystemSettings(cpu_offload="model", torch_compile=True))
    fourth = engine._load(params)
    assert fourth is not third
    assert compiled == [(fourth, False)]
    assert engine._load(params) is fourth
    settings.save(settings.SystemSettings(cpu_offload="model", torch_compile=True, quant_matmul=True))
    fifth = engine._load(params)
    assert compiled == [(fourth, False), (fifth, True)]
    settings.save(
        settings.SystemSettings(cpu_offload="model", torch_compile=True, quant_matmul=True, fast_safetensors=False)
    )
    assert engine._load(params) is not fifth  # weights already in RAM do not become file-backed

    class Denoiser(torch.nn.Module):
        def forward(self, x):
            return x + self.load

    def compile_denoiser(pipe, _device, _qmm):
        pipe.load = len(compiled)
        compiled.append(pipe)
        pipe.compile(backend="eager")

    monkeypatch.setattr(pipelines, "load_pipeline", lambda *_args, **_kwargs: Denoiser())
    monkeypatch.setattr(pipelines, "compile_denoiser", compile_denoiser)
    # A long-running server swaps models: graphs of discarded ones must not use up the new model's recompile budget
    with torch._dynamo.config.patch(recompile_limit=2, fail_on_recompile_limit_hit=True):
        for qmm in (False, True, False):
            settings.save(settings.SystemSettings(cpu_offload="model", torch_compile=True, quant_matmul=qmm))
            engine._load(params)(torch.zeros(1))


def test_tunable_op_tunes_once_per_model_and_size(monkeypatch, tmp_path):
    calls: list[tuple[str, bool]] = []
    tunable = torch.cuda.tunable
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    for name in ("enable", "tuning_enable", "wildcard_fallback_enable"):
        monkeypatch.setattr(tunable, name, lambda v, name=name: calls.append((name, v)))
    monkeypatch.setattr(tunable, "set_filename", lambda *_a, **_k: None)
    monkeypatch.setattr(tunable, "get_validators", lambda: (("PT_VERSION", "2.15.0"),))
    monkeypatch.setattr(
        tunable, "dynamic_dims_mask", lambda **kw: calls.append(("mask", kw)) or contextlib.nullcontext()
    )
    monkeypatch.setattr(engine, "_tuned", set())
    monkeypatch.setattr(engine, "_loaded_key", ("sdxl",))
    monkeypatch.setattr(engine, "DATA", tmp_path)

    def run(p, cancelled=False):
        calls.clear()
        with engine._tunable_op(True, p, lambda: cancelled):
            pass

    p = engine.GenerateParams(prompt="cat")
    run(p)
    assert ("tuning_enable", True) in calls and ("mask", {"M": True}) in calls
    run(p.model_copy(update={"prompt": "a much longer prompt"}))
    assert ("tuning_enable", False) in calls
    run(p.model_copy(update={"width": 768}), cancelled=True)
    assert ("tuning_enable", True) in calls
    run(p.model_copy(update={"width": 768}))
    assert ("tuning_enable", True) in calls  # the cancelled run's tuning was incomplete
    run(p.model_copy(update={"width": 768}), cancelled=True)
    run(p.model_copy(update={"width": 768}))
    assert ("tuning_enable", False) in calls  # cancelling an already-tuned size keeps its tuning
    calls.clear()
    with engine._tunable_op(False, p, lambda: False):
        pass
    assert calls == [("enable", False)]


def test_generate_runs_on_loaded_gpu_with_tunable_op(monkeypatch):
    rng_devices, tunable = [], []

    def run(p, on_step, cancelled, rng_device, **_kw):
        rng_devices.append(rng_device)
        return None, "euler"

    runner = SimpleNamespace(pipe=None, device="cuda:0", generate=run)
    monkeypatch.setattr(engine, "_load", lambda p, **_kw: runner)
    monkeypatch.setattr(engine, "_device", lambda _s=None: "cuda:1")  # GPU setting changed while the model loaded
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(settings, "load", lambda: settings.SystemSettings(tunable_op=True, cpu_rng=False))
    monkeypatch.setattr(
        engine, "_tunable_op", lambda enabled, p, _cancelled: tunable.append(enabled) or contextlib.nullcontext()
    )

    engine._generate(engine.GenerateParams(prompt="cat"), lambda _: None, lambda: False, None, None, None, None)

    assert rng_devices == ["cuda:0"]
    assert tunable == [True]


def test_tunable_op_keeps_a_results_file_per_validator_set(monkeypatch, tmp_path):
    tunable = torch.cuda.tunable
    files: list[str] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    for name in ("enable", "tuning_enable", "wildcard_fallback_enable"):
        monkeypatch.setattr(tunable, name, lambda _v: None)
    monkeypatch.setattr(tunable, "set_filename", lambda f, **_k: files.append(f))
    monkeypatch.setattr(tunable, "dynamic_dims_mask", lambda **_kw: contextlib.nullcontext())
    monkeypatch.setattr(engine, "DATA", tmp_path)
    p = engine.GenerateParams(prompt="cat")

    for version in ("2.15.0", "2.15.0", "2.16.0"):
        monkeypatch.setattr(tunable, "get_validators", lambda v=version: (("PT_VERSION", v),))
        with engine._tunable_op(True, p, lambda: False):
            pass
    assert files[0] == files[1] != files[2]
    assert all(os.path.dirname(f) == str(tmp_path / "tunableop") for f in files)
    assert (tmp_path / "tunableop").is_dir()


def test_step_tracker_first_order_dedup_and_higher_order():
    # Standard 1st-order scheduler
    steps: list[int] = []
    totals: list[int] = []
    statuses: list[str] = []
    tracker = common.StepTracker(3, steps.append, on_status=statuses.append, on_total_steps=totals.append)
    sched = EulerDiscreteScheduler()
    sched.set_timesteps(3)
    for _ in sched.timesteps:
        tracker.step_end(sched)
    assert steps == [1, 2, 3]
    assert totals == [3]
    assert statuses == ["decoding"]

    # Deduplicated 1st-order scheduler (len(timesteps) < expected_steps, e.g. MOSSImageScheduler)
    dedup_steps: list[int] = []
    dedup_totals: list[int] = []
    dedup_statuses: list[str] = []
    dedup_tracker = common.StepTracker(
        5, dedup_steps.append, on_status=dedup_statuses.append, on_total_steps=dedup_totals.append
    )
    dedup_sched = SimpleNamespace(timesteps=[999, 700, 300], order=1)
    for _ in range(3):
        dedup_tracker.step_end(dedup_sched)
    assert dedup_steps == [1, 2, 3]
    assert dedup_totals == [3]
    assert dedup_statuses == ["decoding"]

    # 2nd-order scheduler (e.g. Heun: 5 callbacks for 3 requested steps)
    ho_steps: list[int] = []
    ho_totals: list[int] = []
    ho_statuses: list[str] = []
    ho_tracker = common.StepTracker(3, ho_steps.append, on_status=ho_statuses.append, on_total_steps=ho_totals.append)
    ho_sched = HeunDiscreteScheduler()
    ho_sched.set_timesteps(3)
    for _ in ho_sched.timesteps:
        ho_tracker.step_end(ho_sched)
    assert ho_steps == [1, 2, 3]
    assert ho_totals == [3]
    assert ho_statuses == ["decoding"]


def test_sdxl_runner_progress_and_interrupt(monkeypatch):
    monkeypatch.setattr(sdxl, "_encode_chunked_prompts", lambda *a, **k: {})

    class DummyScheduler:
        order = 1
        timesteps = (1000, 500, 100)

    class DummySDXLPipe:
        def __init__(self):
            self.scheduler = DummyScheduler()
            self._interrupt = False
            self.completed_iters = 0

        def __call__(self, **kwargs):
            cb = kwargs["callback_on_step_end"]
            self.scheduler.set_timesteps(kwargs["num_inference_steps"])
            for i, t in enumerate(self.scheduler.timesteps):
                if self._interrupt:
                    break
                self.completed_iters += 1
                cb(self, i, t, {"latents": None})
            return SimpleNamespace(images=[Image.new("RGB", (8, 8))])

    pipe = DummySDXLPipe()
    params = engine.GenerateParams(
        architecture="sdxl",
        components={"checkpoint": "sdxl.safetensors"},
        prompt="cat",
        steps=3,
        seed=1,
    )
    steps: list[int] = []
    totals: list[int] = []
    statuses: list[str] = []
    sdxl.SDXLRunner(pipe, "cpu").generate(
        params,
        on_step=steps.append,
        cancelled=lambda: False,
        on_status=statuses.append,
        on_total_steps=totals.append,
    )
    assert steps == [1, 2, 3]
    assert totals == [3]
    assert statuses == ["encoding_prompt", "preparing", "decoding"]

    # Cancellation during step 2 sets _interrupt and skips step 2 reporting / decoding status
    pipe2 = DummySDXLPipe()
    cancel_steps: list[int] = []
    cancel_statuses: list[str] = []
    cancel_flag = False

    def on_step_cancel(s: int) -> None:
        nonlocal cancel_flag
        cancel_steps.append(s)
        if s == 1:
            cancel_flag = True

    sdxl.SDXLRunner(pipe2, "cpu").generate(
        params,
        on_step=on_step_cancel,
        cancelled=lambda: cancel_flag,
        on_status=cancel_statuses.append,
    )
    assert pipe2._interrupt is True
    assert pipe2.completed_iters == 2
    assert cancel_steps == [1]
    assert cancel_statuses == ["encoding_prompt", "preparing"]


def test_sdxl_prompt_cache_and_lora_invalidation() -> None:
    from peft import LoraConfig, inject_adapter_in_model

    pipe = _make_tiny_sdxl_pipe()
    unet_mod = torch.nn.Sequential(torch.nn.Linear(4, 4, bias=False))
    unet_mod.config = SimpleNamespace(time_cond_proj_dim=None)
    unet_mod.dtype = torch.float32
    pipe.unet = unet_mod
    pipe.components = {"unet": pipe.unet, "text_encoder": pipe.text_encoder, "text_encoder_2": pipe.text_encoder_2}
    inject_adapter_in_model(
        LoraConfig(r=2, lora_alpha=2, target_modules=["0"], init_lora_weights=False),
        pipe.unet,
        adapter_name=pipelines.lora.adapter_name(0),
    )
    inject_adapter_in_model(
        LoraConfig(r=2, lora_alpha=2, target_modules=["q_proj"], init_lora_weights=False),
        pipe.text_encoder,
        adapter_name=pipelines.lora.adapter_name(1),
    )
    pipelines.lora.unwrap_peft(pipe)
    pipelines.lora.set_weights(pipe, [1.0, 1.0])

    te_calls = [0, 0]
    pipe.text_encoder.register_forward_pre_hook(lambda *_a: te_calls.__setitem__(0, te_calls[0] + 1))
    pipe.text_encoder_2.register_forward_pre_hook(lambda *_a: te_calls.__setitem__(1, te_calls[1] + 1))

    runner = sdxl.SDXLRunner(pipe, "cpu")
    base = engine.GenerateParams(
        architecture="sdxl",
        components={"checkpoint": "sdxl.safetensors"},
        prompt="1 2",
        negative_prompt="3",
        steps=1,
        cfg=7.0,
        seed=1,
    )

    def run(params: engine.GenerateParams) -> list[str]:
        statuses: list[str] = []
        runner.generate(params, on_step=lambda _: None, cancelled=lambda: False, on_status=statuses.append)
        return statuses

    assert "encoding_prompt" in run(base)
    assert te_calls == [1, 1]

    # Same prompt with different seed/steps skips TE and encoding_prompt
    assert "encoding_prompt" not in run(base.model_copy(update={"seed": 2, "steps": 4}))
    assert te_calls == [1, 1]

    # UNet-only LoRA weight change keeps TE cached
    pipelines.lora.set_weights(pipe, [0.25, 1.0])
    assert "encoding_prompt" not in run(base)
    assert te_calls == [1, 1]

    # TE LoRA weight change, clip_skip, a1111_prompt, do_cfg, and prompt changes re-encode
    pipelines.lora.set_weights(pipe, [0.25, 0.5])
    assert "encoding_prompt" in run(base)
    assert te_calls == [2, 2]

    assert "encoding_prompt" in run(base.model_copy(update={"clip_skip": 1}))
    assert te_calls == [3, 3]
    assert "encoding_prompt" in run(base.model_copy(update={"a1111_prompt": True}))
    assert te_calls == [4, 4]
    assert "encoding_prompt" in run(base.model_copy(update={"cfg": 1.0}))
    assert te_calls == [5, 5]
    assert "encoding_prompt" in run(base.model_copy(update={"prompt": "4 5"}))
    assert te_calls == [6, 6]


def test_anima_text_encoder_step_caches_qwen_per_prompt() -> None:
    from diffusers.modular_pipelines import PipelineState

    qwen_calls: list[list[int]] = []

    class _FakeQwen(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))

        @property
        def dtype(self) -> torch.dtype:
            return torch.float32

        def forward(self, input_ids, attention_mask=None, output_hidden_states=False):
            qwen_calls.append(input_ids.tolist()[0])
            val = input_ids.float().sum(dim=-1, keepdim=True).unsqueeze(-1).expand(-1, input_ids.shape[1], 4)
            return SimpleNamespace(last_hidden_state=val)

    class _FakeTok:
        def __call__(self, prompts, **_kwargs):
            rows = [[int(x) for x in p.split()] for p in prompts]
            width = max((len(r) for r in rows), default=0)
            ids = [r + [0] * (width - len(r)) for r in rows]
            mask = [[1] * len(r) + [0] * (width - len(r)) for r in rows]
            return SimpleNamespace(input_ids=torch.tensor(ids), attention_mask=torch.tensor(mask))

    step = anima._CachedTextEncoderStep()
    components = SimpleNamespace(
        text_encoder=_FakeQwen(),
        tokenizer=_FakeTok(),
        t5_tokenizer=_FakeTok(),
        guider=SimpleNamespace(num_conditions=2),
        _execution_device=torch.device("cpu"),
        _prompt_cache=common.PromptCache(),
    )

    def run(prompt: str, neg: str, cfg_branches: int = 2):
        components.guider.num_conditions = cfg_branches
        statuses: list[str] = []
        state = PipelineState()
        state.set("prompt", prompt)
        state.set("negative_prompt", neg)
        state.set("max_sequence_length", 512)
        with components._prompt_cache.status(statuses.append):
            _, out = step(components, state)
        return out, statuses

    out1, st1 = run("1 2", "9")
    assert st1 == ["encoding_prompt", "encoding_prompt"] and qwen_calls == [[1, 2], [9]]

    # Identical pos + neg skips text_encoder and encoding_prompt
    out2, st2 = run("1 2", "9")
    assert st2 == [] and len(qwen_calls) == 2
    assert torch.equal(out2.get("qwen_prompt_embeds"), out1.get("qwen_prompt_embeds"))
    assert torch.equal(out2.get("negative_qwen_prompt_embeds"), out1.get("negative_qwen_prompt_embeds"))

    # Changing only positive keeps negative cached
    out3, st3 = run("3 4", "9")
    assert st3 == ["encoding_prompt"] and qwen_calls == [[1, 2], [9], [3, 4]]
    assert torch.equal(out3.get("negative_qwen_prompt_embeds"), out1.get("negative_qwen_prompt_embeds"))

    # Disabling CFG reuses cached positive and emits no negative embeds
    out4, st4 = run("3 4", "9", cfg_branches=1)
    assert st4 == [] and len(qwen_calls) == 3
    assert out4.get("negative_qwen_prompt_embeds") is None


class _FakeClipTokenizer:
    def __init__(self, pad_token_id: int) -> None:
        self.bos_token_id = 61
        self.eos_token_id = 62
        self.pad_token_id = pad_token_id
        self.model_max_length = 77

    def __call__(
        self,
        text: str,
        *,
        add_special_tokens: bool = True,
        truncation: bool = False,
        verbose: bool = True,
    ) -> dict[str, list[int]]:
        ids = [int(tok) for tok in text.split()] if text else []
        if add_special_tokens:
            ids = [self.bos_token_id, *ids, self.eos_token_id]
        return {"input_ids": ids}


def _make_tiny_sdxl_pipe(*, force_zeros: bool = True):
    from transformers import CLIPTextConfig, CLIPTextModel, CLIPTextModelWithProjection

    torch.manual_seed(0)
    cfg_l = CLIPTextConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        max_position_embeddings=77,
        bos_token_id=61,
        eos_token_id=62,
        pad_token_id=63,
    )
    cfg_g = CLIPTextConfig(
        vocab_size=64,
        hidden_size=24,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=2,
        max_position_embeddings=77,
        projection_dim=24,
        bos_token_id=61,
        eos_token_id=62,
        pad_token_id=0,
    )
    enc_l = CLIPTextModel(cfg_l).eval()
    enc_g = CLIPTextModelWithProjection(cfg_g).eval()
    tok_l = _FakeClipTokenizer(pad_token_id=63)
    tok_g = _FakeClipTokenizer(pad_token_id=0)

    class _DummySDXLEncoderPipe:
        def __init__(self) -> None:
            self.tokenizer = tok_l
            self.tokenizer_2 = tok_g
            self.text_encoder = enc_l
            self.text_encoder_2 = enc_g
            self.config = SimpleNamespace(force_zeros_for_empty_prompt=force_zeros)
            self.unet = SimpleNamespace(config=SimpleNamespace(time_cond_proj_dim=None), dtype=torch.float32)
            self.scheduler = SimpleNamespace(order=1, timesteps=[1000])
            self.last_kwargs: dict[str, object] | None = None

        def __call__(self, **kwargs):
            self.last_kwargs = kwargs
            return SimpleNamespace(images=[Image.new("RGB", (8, 8))])

    return _DummySDXLEncoderPipe()


def test_sdxl_chunked_prompts():
    pipe = _make_tiny_sdxl_pipe()
    recorded: list[tuple[str, torch.Tensor]] = []
    pipe.text_encoder.register_forward_pre_hook(
        lambda _m, args: recorded.append(("text_encoder", args[0].detach().clone()))
    )
    pipe.text_encoder_2.register_forward_pre_hook(
        lambda _m, args: recorded.append(("text_encoder_2", args[0].detach().clone()))
    )

    # 1. Short prompt parity with direct single-chunk CLIP encoding
    short_out = sdxl._encode_chunked_prompts(pipe, "1 2 3 4 5", "6 7 8", do_cfg=True)
    with torch.no_grad():
        pos_l = torch.tensor([[61, 1, 2, 3, 4, 5, 62] + [63] * 70], dtype=torch.long)
        neg_l = torch.tensor([[61, 6, 7, 8, 62] + [63] * 72], dtype=torch.long)
        pos_g = torch.tensor([[61, 1, 2, 3, 4, 5, 62] + [0] * 70], dtype=torch.long)
        neg_g = torch.tensor([[61, 6, 7, 8, 62] + [0] * 72], dtype=torch.long)
        ref_pos_l = pipe.text_encoder(pos_l, output_hidden_states=True).hidden_states[-2]
        ref_neg_l = pipe.text_encoder(neg_l, output_hidden_states=True).hidden_states[-2]
        ref_out_pos_g = pipe.text_encoder_2(pos_g, output_hidden_states=True)
        ref_out_neg_g = pipe.text_encoder_2(neg_g, output_hidden_states=True)
        ref_pos = torch.cat([ref_pos_l, ref_out_pos_g.hidden_states[-2]], dim=-1)
        ref_neg = torch.cat([ref_neg_l, ref_out_neg_g.hidden_states[-2]], dim=-1)

    assert torch.allclose(short_out["prompt_embeds"], ref_pos, atol=1e-6, rtol=1e-6)
    assert torch.allclose(short_out["negative_prompt_embeds"], ref_neg, atol=1e-6, rtol=1e-6)
    assert torch.allclose(short_out["pooled_prompt_embeds"], ref_out_pos_g[0], atol=1e-6, rtol=1e-6)
    assert torch.allclose(short_out["negative_pooled_prompt_embeds"], ref_out_neg_g[0], atol=1e-6, rtol=1e-6)

    # 2. Long prompt (> 75 content tokens -> 2 chunks = 154 tokens, no truncation, distinct pads)
    recorded.clear()
    tokens = [(i % 50) + 1 for i in range(100)]
    long_prompt = " ".join(str(t) for t in tokens)
    mutated_tokens = list(tokens)
    mutated_tokens[80] = 55
    mutated_prompt = " ".join(str(t) for t in mutated_tokens)

    out_long = sdxl._encode_chunked_prompts(pipe, long_prompt, "9 10", do_cfg=True)
    out_mut = sdxl._encode_chunked_prompts(pipe, mutated_prompt, "9 10", do_cfg=True)

    assert out_long["prompt_embeds"].shape == (1, 154, 40)
    assert out_long["pooled_prompt_embeds"].shape == (1, 24)
    assert torch.equal(out_long["prompt_embeds"][:, :77, :], out_mut["prompt_embeds"][:, :77, :])
    assert not torch.equal(out_long["prompt_embeds"][:, 77:, :], out_mut["prompt_embeds"][:, 77:, :])
    assert torch.equal(out_long["pooled_prompt_embeds"], out_mut["pooled_prompt_embeds"])

    first_l_ids = recorded[0][1]
    first_g_ids = recorded[1][1]
    assert recorded[0][0] == "text_encoder"
    assert recorded[1][0] == "text_encoder_2"
    assert first_l_ids.shape == (4, 77)
    assert first_g_ids.shape == (4, 77)
    # Chunk 2 of 100 tokens has 25 body tokens + BOS + EOS = 27 tokens -> padded from index 27 onward
    assert torch.all(first_l_ids[1, 27:] == 63)
    assert torch.all(first_g_ids[1, 27:] == 0)

    # 3. Asymmetric alignment: long/short and short/long both pad to 2 chunks (154)
    short_text = "1 2 3"
    out_lp_sn = sdxl._encode_chunked_prompts(pipe, long_prompt, short_text, do_cfg=True)
    assert out_lp_sn["prompt_embeds"].shape == out_lp_sn["negative_prompt_embeds"].shape == (1, 154, 40)
    out_sp_ln = sdxl._encode_chunked_prompts(pipe, short_text, long_prompt, do_cfg=True)
    assert out_sp_ln["prompt_embeds"].shape == out_sp_ln["negative_prompt_embeds"].shape == (1, 154, 40)

    # 4. Empty negative with force_zeros_for_empty_prompt=True skips negative forward batch in offload order
    recorded.clear()
    out_zero = sdxl._encode_chunked_prompts(pipe, long_prompt, "", do_cfg=True)
    assert [(name, ids.shape[0]) for name, ids in recorded] == [("text_encoder", 2), ("text_encoder_2", 2)]
    assert out_zero["negative_prompt_embeds"].shape == (1, 154, 40)
    assert out_zero["negative_pooled_prompt_embeds"].shape == (1, 24)
    assert torch.count_nonzero(out_zero["negative_prompt_embeds"]) == 0
    assert torch.count_nonzero(out_zero["negative_pooled_prompt_embeds"]) == 0

    # 5. force_zeros_for_empty_prompt=False encodes empty negative chunks instead of zeroing
    pipe.config.force_zeros_for_empty_prompt = False
    out_no_zero = sdxl._encode_chunked_prompts(pipe, short_text, "", do_cfg=True)
    assert torch.count_nonzero(out_no_zero["negative_prompt_embeds"]) > 0

    # 6. do_cfg=False omits negative embeddings
    out_no_cfg = sdxl._encode_chunked_prompts(pipe, long_prompt, short_text, do_cfg=False)
    assert set(out_no_cfg.keys()) == {"prompt_embeds", "pooled_prompt_embeds"}


def test_sdxl_a1111_prompt_weights_and_break():
    pipe = _make_tiny_sdxl_pipe()
    plain = sdxl._encode_chunked_prompts(pipe, "1 2 3", "", do_cfg=False)["prompt_embeds"]
    weighted = sdxl._encode_chunked_prompts(pipe, "1 (2:1.5) 3", "", do_cfg=False, a1111_prompt=True)
    scale = torch.ones(77, 1)
    scale[2] = 1.5  # tokens: BOS 1 2 3 EOS
    torch.testing.assert_close(weighted["prompt_embeds"], plain * scale)

    ids: list[torch.Tensor] = []
    pipe.text_encoder.register_forward_pre_hook(lambda _m, args: ids.append(args[0]))
    out = sdxl._encode_chunked_prompts(pipe, "1 BREAK 2", "", do_cfg=False, a1111_prompt=True)
    assert out["prompt_embeds"].shape == (1, 154, 40)
    assert ids[0][:, :3].tolist() == [[61, 1, 62], [61, 2, 62]]


def test_sdxl_clip_skip_selects_layer():
    pipe = _make_tiny_sdxl_pipe()
    ids = torch.tensor([[61, 1, 2, 62] + [63] * 73])
    with torch.no_grad():
        out_l = pipe.text_encoder(ids, output_hidden_states=True)
    assert not torch.allclose(out_l.hidden_states[-1], out_l.last_hidden_state)
    for clip_skip, expected in ((1, out_l.hidden_states[-1]), (3, out_l.hidden_states[-3])):
        out = sdxl._encode_chunked_prompts(pipe, "1 2", "", do_cfg=False, clip_skip=clip_skip)
        assert torch.allclose(out["prompt_embeds"][..., :16], expected, atol=1e-6)


def test_sdxl_clip_skip_rejects_nan_layer():
    pipe = _make_tiny_sdxl_pipe()
    with torch.no_grad():
        pipe.text_encoder.encoder.layers[-1].mlp.fc1.weight.fill_(float("nan"))
    assert not sdxl._encode_chunked_prompts(pipe, "1 2", "", do_cfg=False, clip_skip=2)["prompt_embeds"].isnan().any()
    with pytest.raises(ValueError, match="CLIP-L output at clip skip 1 is NaN"):
        sdxl._encode_chunked_prompts(pipe, "1 2", "", do_cfg=False, clip_skip=1)


def test_sdxl_runner_uses_chunked_embeddings():
    from diffusers.models.attention_processor import Attention

    pipe = _make_tiny_sdxl_pipe()
    long_text = " ".join(str((i % 50) + 1) for i in range(100))
    params_cfg = engine.GenerateParams(
        architecture="sdxl",
        components={"checkpoint": "sdxl.safetensors"},
        prompt=long_text,
        negative_prompt="4 5",
        steps=1,
        cfg=7.0,
        seed=1,
    )
    runner = sdxl.SDXLRunner(pipe, "cpu")
    runner.generate(params_cfg, on_step=lambda _: None, cancelled=lambda: False)

    assert pipe.last_kwargs is not None
    assert "prompt" not in pipe.last_kwargs
    assert "negative_prompt" not in pipe.last_kwargs
    assert pipe.last_kwargs["prompt_embeds"].shape == (1, 154, 40)
    assert pipe.last_kwargs["negative_prompt_embeds"].shape == (1, 154, 40)
    assert pipe.last_kwargs["pooled_prompt_embeds"].shape == (1, 24)
    assert pipe.last_kwargs["negative_pooled_prompt_embeds"].shape == (1, 24)
    assert pipe.last_kwargs["cross_attention_kwargs"] is None

    runner.generate(params_cfg.model_copy(update={"cfg": 1.0}), on_step=lambda _: None, cancelled=lambda: False)
    assert "prompt" not in pipe.last_kwargs
    assert "negative_prompt" not in pipe.last_kwargs
    assert "negative_prompt_embeds" not in pipe.last_kwargs
    assert "negative_pooled_prompt_embeds" not in pipe.last_kwargs
    assert pipe.last_kwargs["cross_attention_kwargs"] is None

    attn = Attention(query_dim=8, cross_attention_dim=40, heads=2, dim_head=4, bias=False).to(torch.bfloat16).eval()
    pipe.unet.dtype = torch.bfloat16
    cached_runner = sdxl.SDXLRunner(pipe, "cpu", cross_attns=(attn,))
    cached_runner.generate(params_cfg, on_step=lambda _: None, cancelled=lambda: False)

    k, v = pipe.last_kwargs["cross_attention_kwargs"]["kv_cache"][0]
    assert k.dtype == v.dtype == torch.bfloat16
    assert k.shape == v.shape == (2, 2, 154, 4)
    neg_k, neg_v = sdxl._precompute_cross_attn_kv(
        (attn,), pipe.last_kwargs["negative_prompt_embeds"].to(torch.bfloat16)
    )[0]
    pos_k, pos_v = sdxl._precompute_cross_attn_kv((attn,), pipe.last_kwargs["prompt_embeds"].to(torch.bfloat16))[0]
    assert not torch.allclose(neg_k, pos_k)
    torch.testing.assert_close(k[:1], neg_k)
    torch.testing.assert_close(v[:1], neg_v)
    torch.testing.assert_close(k[1:], pos_k)
    torch.testing.assert_close(v[1:], pos_v)

    cached_runner.generate(params_cfg.model_copy(update={"cfg": 1.0}), on_step=lambda _: None, cancelled=lambda: False)
    k_nocfg, v_nocfg = pipe.last_kwargs["cross_attention_kwargs"]["kv_cache"][0]
    pos_k_nocfg, pos_v_nocfg = sdxl._precompute_cross_attn_kv(
        (attn,), pipe.last_kwargs["prompt_embeds"].to(torch.bfloat16)
    )[0]
    assert k_nocfg.shape == (1, 2, 154, 4)
    torch.testing.assert_close(k_nocfg, pos_k_nocfg)
    torch.testing.assert_close(v_nocfg, pos_v_nocfg)


def test_sdxl_sampler_schedule_and_v_prediction(monkeypatch):
    encode_kwargs: dict = {}
    monkeypatch.setattr(sdxl, "_encode_chunked_prompts", lambda *a, **k: encode_kwargs.update(k) or {})

    class _DummyPipe:
        def __init__(self) -> None:
            self.unet = SimpleNamespace(config=SimpleNamespace(time_cond_proj_dim=None), dtype=torch.float32)
            self.scheduler = None
            self.last_kwargs: dict = {}

        def __call__(self, **kwargs):
            self.last_kwargs = kwargs
            return SimpleNamespace(images=[Image.new("RGB", (8, 8))])

    def run(runner, **update):
        params = engine.GenerateParams(
            architecture="sdxl", components={"checkpoint": "sdxl.safetensors"}, prompt="cat", steps=2, seed=1, **update
        )
        return runner.generate(params, on_step=lambda _: None, cancelled=lambda: False)[1]

    pipe = _DummyPipe()
    runner = sdxl.SDXLRunner(pipe, "cpu")
    assert run(runner) == "Euler a"
    assert isinstance(pipe.scheduler, EulerAncestralDiscreteScheduler)
    # diffusers only passes the seeded generator to step() if its signature lists one
    assert "generator" in inspect.signature(pipe.scheduler.step).parameters
    assert pipe.scheduler.config.timestep_spacing == "leading"
    assert pipe.scheduler.config.prediction_type == "epsilon"
    assert (encode_kwargs["clip_skip"], pipe.last_kwargs["guidance_rescale"]) == (2, 0.0)

    assert run(runner, sampler="DPM++ 2M", scheduler="Karras", clip_skip=1, cfg_rescale=0.7) == "DPM++ 2M"
    assert isinstance(pipe.scheduler, DPMSolverMultistepScheduler)
    assert pipe.scheduler.config.use_karras_sigmas is True
    assert (encode_kwargs["clip_skip"], pipe.last_kwargs["guidance_rescale"]) == (1, 0.7)

    run(runner, sampler="Euler", scheduler="SGM Uniform")
    assert isinstance(pipe.scheduler, EulerDiscreteScheduler)
    assert pipe.scheduler.config.timestep_spacing == "trailing"

    vpred_runner = sdxl.SDXLRunner(pipe, "cpu", v_pred=True)
    auto = engine.GenerateParams(
        architecture="sdxl", components={"checkpoint": "sdxl.safetensors"}, prompt="cat", steps=2, seed=1
    )
    assert auto.prediction == "auto"
    vpred_runner.generate(auto, on_step=lambda _: None, cancelled=lambda: False)
    assert auto.prediction == "v_prediction"
    assert pipe.scheduler.config.prediction_type == "v_prediction"
    assert pipe.scheduler.config.rescale_betas_zero_snr is True
    run(vpred_runner, prediction="epsilon")
    assert pipe.scheduler.config.prediction_type == "epsilon"
    run(runner, prediction="v_prediction")
    assert pipe.scheduler.config.prediction_type == "v_prediction"

    with pytest.raises(ValueError, match="does not support v-prediction"):
        run(vpred_runner, sampler="Heun")


def test_every_listed_sampler_and_schedule_runs():
    sample = torch.randn(1, 4, 8, 8)
    for name, schedules in models.SDXL_SAMPLERS.items():
        for schedule in schedules:
            for v_pred in (False, True):
                if v_pred and (name in models.SDXL_NO_V_PRED_SAMPLERS or schedule in models.SDXL_NO_V_PRED_SCHEDULES):
                    with pytest.raises(ValueError, match="does not support v-prediction"):
                        sdxl._make_scheduler(name, schedule, v_pred)
                    continue
                sched = sdxl._make_scheduler(name, schedule, v_pred)
                sched.set_timesteps(4)
                latents = sample * sched.init_noise_sigma
                for t in sched.timesteps:
                    latents = sched.step(torch.randn_like(latents), t, sched.scale_model_input(latents, t)).prev_sample
                assert torch.isfinite(latents).all(), (name, schedule, v_pred)

    # diffusers' trailing spacing returns 62 timesteps for 61 steps, the last one -1; LCM / TCD cap steps at 50
    refused = {"Euler a", "LMS", "DPM2", "DPM2 a", "DPM++ SDE", "DEIS", "SA-Solver", "UniPC", "DDIM", "PLMS"}
    for name, schedules in models.SDXL_SAMPLERS.items():
        if "SGM Uniform" in schedules:
            sched = sdxl._make_scheduler(name, "SGM Uniform")
            if name in ("LCM", "TCD"):
                with pytest.raises(ValueError, match="original_steps"):
                    sched.set_timesteps(61)
                continue
            if name in refused:
                with pytest.raises(ValueError, match="use 60 or 62"):
                    sched.set_timesteps(61)
                continue
            sched.set_timesteps(61)
            assert sched.timesteps.min() >= 0, name
            assert torch.unique(sched.timesteps[:: sched.order]).numel() == 61, name

    # Beta(0.6, 0.6) is symmetric and spaces timesteps over the full 0..999 range, so they mirror around 499.5
    # whatever the sampler's timestep spacing ("leading" Euler, "trailing" v-pred)
    for name, v_pred in (("DPM++ 2M", False), ("Euler", False), ("Euler", True)):
        sched = sdxl._make_scheduler(name, "Beta", v_pred)
        sched.set_timesteps(8)
        t = sched.timesteps.float()
        assert torch.allclose(t + t.flip(0), torch.tensor(999.0), atol=1.0), (name, v_pred, t)

    for name, schedules in models.SHIFTED_FLOW_SAMPLERS.items():
        for schedule in schedules:
            sched = schedulers.make_shifted_flow_scheduler(name, schedule, 3.0)
            # mirrors Anima's set-timesteps block, which always passes custom sigmas
            sched.set_timesteps(sigmas=np.linspace(1.0, 0.25, 4))
            latents = sample
            for t in sched.timesteps:
                latents = sched.step(torch.randn_like(latents), t, latents).prev_sample
            assert torch.isfinite(latents).all(), (name, schedule)

    # Beta spaces unshifted time, so the shift still bends the whole schedule, not just its last sigma
    flat, shifted = (schedulers.make_shifted_flow_scheduler("Euler", "Beta", shift) for shift in (1.0, 3.0))
    for sched in (flat, shifted):
        sched.set_timesteps(sigmas=np.linspace(1.0, 1 / 8, 8))
    assert torch.allclose(shifted.sigmas, 3 * flat.sigmas / (1 + 2 * flat.sigmas), atol=1e-5)
    assert flat.sigmas[0].item() == pytest.approx(1, rel=1e-4)

    for name in models.MOSS_IMAGE_SAMPLERS:
        sched = moss_image._make_scheduler(name, 2.0)
        sched.set_timesteps(4)
        latents = sample
        for t in sched.timesteps:
            latents = sched.step(torch.randn_like(latents), t, latents).prev_sample
        assert torch.isfinite(latents).all(), name
    ref = MOSSImageScheduler(shift=2.0)
    ref.set_timesteps(20)
    for name in models.MOSS_IMAGE_SAMPLERS:
        sched = moss_image._make_scheduler(name, 2.0, torch.Generator().manual_seed(1))
        sched.set_timesteps(20)
        # each step starts every `order` model calls (Heun / RES nS add stages); DEIS / SA-Solver stop above 0
        assert torch.allclose(sched.sigmas.cpu()[: -1 : sched.order], ref.sigmas[:-1], atol=1e-5), name
        assert torch.allclose(sched.timesteps.float()[:: sched.order], ref.timesteps, atol=1e-2), name
        twin = moss_image._make_scheduler(name, 2.0, torch.Generator().manual_seed(1))
        twin.set_timesteps(20)
        t = sched.timesteps[0]
        assert torch.equal(sched.step(sample, t, sample).prev_sample, twin.step(sample, t, sample).prev_sample), name

    # x0 ~ N(0, s^2) has an exact denoiser whose output changes every step, so the higher-order terms are exercised
    s = 0.5
    for name in models.FLOW_SAMPLERS:
        sched = schedulers.make_shifted_flow_scheduler(name, "Karras", 3.0, torch.Generator().manual_seed(1))
        retrieve_timesteps(sched, sigmas=np.linspace(1.0, 1 / 30, 30))
        latents = torch.randn(1, 1, 128, 128, generator=torch.Generator().manual_seed(0))
        for t in sched.timesteps:
            sigma = t.item() / 1000
            x0 = (1 - sigma) * s**2 / ((1 - sigma) ** 2 * s**2 + sigma**2) * latents
            latents = sched.step((latents - x0) / sigma, t, latents).prev_sample
        # LCM and the ancestral samplers end on a posterior mean, so allow some shrinkage
        assert latents.std().item() == pytest.approx(s, abs=0.2), name

    # the probability-flow ODE only rescales Gaussian latents, so an order-p RES's error must fall ~2^p x when the
    # steps double. The final step to sigma 0 is skipped: it is the same x = D(x) for every sampler
    def res_error(name: str, steps: int, flow: bool) -> float:
        if flow:
            sched = schedulers.make_shifted_flow_scheduler(name, "Simple", 3.0)
            retrieve_timesteps(sched, sigmas=np.linspace(1.0, 0.05, steps))
        else:
            sched = sdxl._make_scheduler(name, "Karras")
            sched.set_timesteps(steps)
        alpha = (lambda sigma: 1 - sigma) if flow else (lambda sigma: 1.0)
        std = lambda sigma: (alpha(sigma) ** 2 * s**2 + sigma**2) ** 0.5
        start = torch.randn(1, 1, 64, 64, generator=torch.Generator().manual_seed(0)).double()
        latents = start
        for k, t in enumerate(sched.timesteps[:-1]):
            sigma = sched.sigmas[k].item()
            x0 = alpha(sigma) * s**2 / std(sigma) ** 2 * latents
            latents = sched.step((latents - x0) / sigma, t, latents).prev_sample
        exact = start * std(sched.sigmas[-2].item()) / std(sched.sigmas[0].item())
        return (latents - exact).abs().max().item()

    # 3M's first-order start dominates on the flow grid until ~80 steps
    for name, order, flow_steps in (("RES Multistep", 2, 20), ("RES 3M", 3, 80), ("RES 2S", 2, 20), ("RES 3S", 3, 20)):
        for flow, steps in ((True, flow_steps), (False, 20)):
            ratio = res_error(name, steps, flow) / res_error(name, 2 * steps, flow)
            assert ratio > 0.75 * 2**order, (name, flow, ratio)

    # same check for SDXL epsilon models; s > 1 so clip_sample's [-1, 1] clamp would show
    s = 2.0
    for name, schedules in models.SDXL_SAMPLERS.items():
        for schedule in schedules:
            sched = sdxl._make_scheduler(name, schedule, seed=1)
            sched.set_timesteps(20)
            alphas = sched.alphas_cumprod.double()
            gen = torch.Generator().manual_seed(1)
            kwargs = {"generator": gen} if "generator" in inspect.signature(sched.step).parameters else {}
            latents = torch.randn(1, 1, 64, 64, generator=torch.Generator().manual_seed(0)) * sched.init_noise_sigma
            for t in sched.timesteps:
                a = np.interp(float(t), np.arange(len(alphas)), alphas.numpy()) ** 0.5
                x = sched.scale_model_input(latents, t)
                x0 = a * s**2 / (a**2 * s**2 + 1 - a**2) * x
                latents = sched.step((x - a * x0) / (1 - a**2) ** 0.5, t, latents, **kwargs).prev_sample
            # loose: LCM / TCD re-noise a posterior mean and shrink, the SDE solvers overshoot on Beta's coarse tail
            assert 0.6 * s < latents.std().item() < 2 * s, (name, schedule)

    cases = []
    # RES Multistep SDE is only second order: ~5% std drift at 30 steps, ~1% at 60
    for name, steps in (("ER SDE", 30), ("RES Multistep SDE", 60)):
        flow = schedulers.make_shifted_flow_scheduler(name, "Simple", 3.0)
        retrieve_timesteps(flow, sigmas=np.linspace(1.0, 1 / steps, steps))
        cases.append((flow, "flow", lambda sigma: 1 - sigma))
        for v_pred in (False, True):
            sched = sdxl._make_scheduler(name, v_pred=v_pred)
            sched.set_timesteps(steps)
            cases.append((sched, sched.config.prediction_type, lambda sigma: 1.0))
    for sched, kind, alpha in cases:
        gen = torch.Generator().manual_seed(1)
        sigmas = sched.sigmas.tolist()
        marginal_std = [(alpha(sigma) ** 2 * s**2 + sigma**2) ** 0.5 for sigma in sigmas]
        latents = torch.randn(1, 1, 256, 256, generator=gen) * marginal_std[0]
        # the last step returns the posterior mean, whose std is below s by design
        for i, t in enumerate(sched.timesteps[:-1]):
            sigma = sigmas[i]
            x0 = alpha(sigma) * s**2 / marginal_std[i] ** 2 * latents
            if kind == "v_prediction":
                output = (latents / (sigma**2 + 1) - x0) * (sigma**2 + 1) ** 0.5 / sigma
            else:
                output = (latents - x0) / sigma
            latents = sched.step(output, t, latents, generator=gen).prev_sample
            assert latents.std().item() == pytest.approx(marginal_std[i + 1], rel=0.03), (kind, i)


def test_flow_samplers_keep_gaussian_data_std():
    s = 0.5

    def std_ratio(sampler: str, schedule: str, steps: int) -> float:
        sched = schedulers.make_shifted_flow_scheduler(sampler, schedule, 3.0, torch.Generator().manual_seed(1))
        retrieve_timesteps(sched, sigmas=np.linspace(1.0, 1 / steps, steps))
        latents = torch.randn(1, 1, 128, 128, generator=torch.Generator().manual_seed(0))
        for t in sched.timesteps:
            sigma = t.item() / 1000
            x0 = (1 - sigma) * s**2 / ((1 - sigma) ** 2 * s**2 + sigma**2) * latents
            latents = sched.step((latents - x0) / sigma, t, latents).prev_sample
        return latents.std().item() / s

    # diffusers' third-order SDE weight is alpha_t * D2 off, an error that grows with the steps (1.14 at 100)
    assert std_ratio("DPM++ 3M SDE", "Simple", 100) == pytest.approx(1, abs=0.04)
    # a Beta grid ending at sigma 1/T makes the step into it too long for multistep extrapolation (1.29)
    assert std_ratio("RES Multistep", "Beta", 20) == pytest.approx(1, abs=0.15)


def _run_sync(coro):
    try:
        coro.send(None)
    except StopIteration as exc:
        return exc.value
    finally:
        coro.close()
    raise AssertionError("coroutine suspended unexpectedly")


def test_jobs_submit_and_worker_lifecycle(monkeypatch):
    class _StopWorker(BaseException):
        pass

    class _FakeQueue:
        def __init__(self) -> None:
            self.items: list[jobs.Job] = []

        def put_nowait(self, item: jobs.Job) -> None:
            self.items.append(item)

        async def get(self) -> jobs.Job:
            if not self.items:
                raise _StopWorker
            return self.items.pop(0)

    monkeypatch.setattr(jobs, "jobs", {})
    monkeypatch.setattr(jobs, "_queue", _FakeQueue())

    async def _to_thread(fn, *args, **kwargs):
        return fn(*args, **kwargs)

    monkeypatch.setattr(jobs.asyncio, "to_thread", _to_thread)

    orig_setattr = jobs.Job.__setattr__

    def _spy_setattr(self: jobs.Job, name: str, value: object) -> None:
        if name == "status" and value in jobs.FINAL:
            assert self.phase is None
            assert self.phase_args == {}
            assert self.progress is None
            if value == "done":
                assert self.image is not None
            elif value == "error":
                assert self.error is not None
        orig_setattr(self, name, value)

    monkeypatch.setattr(jobs.Job, "__setattr__", _spy_setattr)

    base_params = engine.GenerateParams(
        architecture="sdxl",
        components={"checkpoint": "sdxl.safetensors"},
        prompt="cat",
        steps=5,
        seed=1,
    )
    job_ok = jobs.submit(base_params)
    assert job_ok.status == "queued"
    assert job_ok.total_steps == 5
    assert jobs.jobs[job_ok.id] is job_ok

    job_cancel = jobs.submit(base_params.model_copy(update={"seed": 2}))
    job_err = jobs.submit(base_params.model_copy(update={"seed": 3}))

    saved_meta: store.ImageMeta | None = None
    save_calls: list[dict] = []

    def _fake_generate(p, on_step, cancelled, on_status, on_total_steps, on_preview, on_progress):
        if p.seed == 1:
            on_status("preparing")
            assert job_ok.phase == "preparing"
            on_progress(0.5)
            assert job_ok.progress == 0.5
            on_progress(1.5)
            assert job_ok.progress == 1.0
            on_total_steps(3)
            assert job_ok.total_steps == 3
            on_step(1)
            assert job_ok.step_rate is None
            on_step(2)
            on_step(3)
            assert job_ok.step == 3
            assert job_ok.step_rate > 0
            on_step(1)
            assert job_ok.step_rate is None
            on_step(3)
            assert job_ok.phase is None
            assert job_ok.progress is None
            on_preview("data:image/jpeg;base64,AA==")
            assert job_ok.preview == "data:image/jpeg;base64,AA=="
            return Image.new("RGB", (8, 8)), "FakeSampler"
        if p.seed == 2:
            on_progress(0.4)
            on_status("decoding")
            job_cancel.cancel = True
            return Image.new("RGB", (8, 8)), "FakeSampler"
        on_progress(0.4)
        on_status("compiling", graphs=3)
        assert (job_err.phase, job_err.phase_args) == ("compiling", {"graphs": 3})
        raise RuntimeError("oom")

    def _fake_save(image, fields):
        nonlocal saved_meta
        save_calls.append(fields)
        assert job_ok.phase == "saving"
        assert job_ok.status == "running"
        assert fields["sampler"] == "FakeSampler"
        assert fields["steps"] == 5
        assert fields["model"] == "sdxl: sdxl.safetensors"
        saved_meta = store.ImageMeta(
            id="20261126-160000-abcd",
            created_at="2026-11-26T16:00:00+08:00",
            **fields,
        )
        return saved_meta

    monkeypatch.setattr(jobs.generation, "generate", _fake_generate)
    monkeypatch.setattr(jobs.store, "save", _fake_save)

    with pytest.raises(_StopWorker):
        _run_sync(jobs.worker())

    assert len(save_calls) == 1
    assert job_ok.status == "done"
    assert job_ok.phase is None
    assert job_ok.progress is None
    assert job_ok.image == saved_meta
    assert job_ok.step == 3
    assert job_ok.total_steps == 3
    assert job_ok.preview is None

    assert job_cancel.status == "cancelled"
    assert job_cancel.phase is None
    assert job_cancel.progress is None
    assert job_cancel.image is None

    assert job_err.status == "error"
    assert job_err.phase is None
    assert job_err.progress is None
    assert job_err.error == "RuntimeError: oom"


def test_progress_logger_throttles_within_a_phase(monkeypatch, caplog):
    now = [0.0]
    monkeypatch.setattr(jobs.time, "monotonic", lambda: now[0])
    log_progress = jobs._progress_logger("j1")
    with caplog.at_level("INFO", logger=jobs.log.name):
        for t, key, msg in [
            (0, "Compiling", "Compiling (1 graphs)"),
            (1, "Compiling", "Compiling (2 graphs)"),
            (11, "Compiling", "Compiling (9 graphs)"),
            (12, "step", "Step 1 / 5"),
            (13, "step", "Step 2 / 5"),
        ]:
            now[0] = t
            log_progress(key, msg)
    assert [r.getMessage() for r in caplog.records] == [
        "Job j1: Compiling (1 graphs)",
        "Job j1: Compiling (9 graphs)",
        "Job j1: Step 1 / 5",
    ]


def test_cli_ignores_unknown_args(monkeypatch):
    served: list[tuple[str, int]] = []
    monkeypatch.setattr(main, "serve", lambda host, port: served.append((host, port)))
    monkeypatch.setattr(generation, "start", lambda: None)
    monkeypatch.setattr(
        generation,
        "device_info",
        lambda: engine.DeviceInfo(
            torch="2.15.0", cuda=None, hip=None, xpu=None, gpu=None, device_index=None, gpus=[], triton=False
        ),
    )

    main.run(["--gpu", "amd", "--host", "0.0.0.0", "--port", "9000"])
    assert served == [("0.0.0.0", 9000)]


def test_triton_falls_back_to_tinycc_only_without_msvc(monkeypatch, tmp_path):
    tcc = tmp_path / "triton" / "runtime" / "tcc" / "tcc.exe"
    clang_cl = tmp_path / "_rocm_sdk_core" / "lib" / "llvm" / "bin" / "clang-cl.exe"
    for f in (tcc, clang_cl):
        f.parent.mkdir(parents=True)
        f.touch()
    monkeypatch.setattr(sysconfig, "get_path", lambda name: str(tmp_path))
    msvc: list = [None, [], []]
    winsdk: list = [["ucrt"], []]
    utils = SimpleNamespace(find_msvc=lambda env_only: msvc, find_winsdk=lambda env_only: winsdk)
    monkeypatch.setitem(sys.modules, "triton.windows_utils", utils)
    monkeypatch.setenv("CC", "user-cc")

    assert main.use_tinycc_without_msvc() is None

    monkeypatch.delenv("CC")
    msvc[0] = "cl.exe"
    assert main.use_tinycc_without_msvc() is None
    assert "CC" not in os.environ

    msvc[0] = None
    assert main.use_tinycc_without_msvc() == str(tcc)
    assert os.environ["CC"] == str(tcc)


@pytest.mark.parametrize(("shift", "steps"), [(5.0, 150), (10.0, 100)])
def test_flow_ersde_beta_high_shift_and_steps_stays_finite(shift: float, steps: int):
    sched = schedulers.make_shifted_flow_scheduler("ER SDE", "Beta", shift, torch.Generator().manual_seed(0))
    sched.set_timesteps(steps)
    latents = torch.randn(1, 4, 8, 8, generator=torch.Generator().manual_seed(0))
    for t in sched.timesteps:
        latents = sched.step(torch.randn_like(latents), t, latents).prev_sample
    assert torch.isfinite(latents).all()


def test_generate_snapshots_settings_before_download(monkeypatch):
    found = [
        engine.GpuInfo(index=0, name="gpu0", memory=8 << 30, integrated=False),
        engine.GpuInfo(index=1, name="gpu1", memory=16 << 30, integrated=False),
    ]
    precisions = ["fp16", "auto"]
    current_idx = [0]
    seen: dict[str, object] = {}

    monkeypatch.setattr(engine, "gpus", lambda: found)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(engine, "_triton_available", lambda _s=None: False)
    monkeypatch.setattr(
        settings,
        "load",
        lambda: settings.SystemSettings(
            device_index=(i := current_idx[0]), compute_dtype=precisions[i], vae_dtype=precisions[i]
        ),
    )
    monkeypatch.setattr(torch.accelerator, "device_index", lambda _idx: contextlib.nullcontext())
    monkeypatch.setattr(engine, "_tunable_op", lambda *_a, **_k: contextlib.nullcontext())
    monkeypatch.setattr(engine, "free_memory", lambda: None)
    monkeypatch.setattr(engine, "_pipe", None)
    monkeypatch.setattr(engine, "_loaded_key", None)
    monkeypatch.setattr(models, "resolve_components", lambda *_a, **_k: {})
    monkeypatch.setattr(model_downloads, "ensure_config", lambda *_a, **_k: None)

    def fake_ensure_components(*_a, **_k):
        current_idx[0] = 1  # user changes GPU and precision during model download
        return {}

    class FakeRunner:
        def __init__(self, device: str):
            self.pipe = SimpleNamespace()
            self.device = device

        def generate(self, p, on_step, cancelled, **_kw):
            return Image.new("RGB", (8, 8)), "Euler"

    def fake_load_pipeline(_arch, _paths, _cfg, dtype, _vae_dtype, device, **_kw):
        seen["load_dtype"] = dtype
        seen["load_device"] = device
        seen["load_inference_mode"] = torch.is_inference_mode_enabled()
        return FakeRunner(device)

    monkeypatch.setattr(model_downloads, "ensure_components", fake_ensure_components)
    monkeypatch.setattr(pipelines, "load_pipeline", fake_load_pipeline)
    monkeypatch.setattr(
        engine.preview,
        "decoder",
        lambda _arch, dev, dt, _status=None: seen.update({"preview_device": dev, "preview_dtype": dt}) or None,
    )

    p = engine.GenerateParams(architecture="sdxl", prompt="cat", steps=1, seed=1)
    engine.generate(p, lambda _: None, lambda: False, on_preview=lambda _: None)

    assert seen == {
        "load_dtype": torch.float16,
        "load_device": "cuda:0",
        "load_inference_mode": True,
        "preview_device": "cuda:0",
        "preview_dtype": torch.float16,
    }


def test_previews_are_the_predicted_clean_latents():
    """Decoding the stepped latents instead showed noise until the last steps."""
    gen = torch.Generator().manual_seed(0)
    x0 = torch.randn(1, 4, 16, 16, generator=gen)
    noise = torch.randn(1, 4, 16, 16, generator=gen)

    for name in models.FLOW_SAMPLERS:
        sched = schedulers.make_shifted_flow_scheduler(name, "Simple", 5.0, torch.Generator().manual_seed(1))
        previews: list[torch.Tensor] = []
        with common.track_scheduler_steps(sched, lambda _: None, lambda: False, on_latents=previews.append):
            retrieve_timesteps(sched, sigmas=np.linspace(1.0, 0.1, 10))
            latents = noise
            for t in sched.timesteps:
                latents = sched.step((latents - x0) / (t / 1000), t, latents, return_dict=False)[0]
        assert len(previews) == len(sched.timesteps), name
        assert all(torch.allclose(p, x0, atol=1e-3) for p in previews), name

    cases = [(name, schedule, False) for name, schedules in models.SDXL_SAMPLERS.items() for schedule in schedules]
    cases += [("Euler", "Automatic", True), ("DDIM", "Automatic", True), ("DPM++ 2M", "Automatic", True)]
    for name, schedule, v_pred in cases:
        sched = sdxl._make_scheduler(name, schedule, v_pred, seed=1)
        previews = []
        sdxl._preview_x0(sched, previews.append)
        sched.set_timesteps(10)
        abar = sched.alphas_cumprod.double().numpy()
        latents = noise * sched.init_noise_sigma
        for t in sched.timesteps:
            a = float(np.interp(float(t), np.arange(len(abar)), abar))
            x = sched.scale_model_input(latents, t)
            if v_pred:  # v = sqrt(a) * eps - sqrt(1 - a) * x0, with eps = (x - sqrt(a) * x0) / sqrt(1 - a)
                out = (a**0.5 * x - x0) / (1 - a) ** 0.5
            else:
                out = (x - a**0.5 * x0) / (1 - a) ** 0.5
            latents = sched.step(out, t, latents, return_dict=False)[0]
        assert len(previews) == len(sched.timesteps), (name, schedule, v_pred)
        assert all(torch.allclose(p, x0, atol=1e-2) for p in previews), (name, schedule, v_pred)


def test_generate_ignores_preview_decode_error(monkeypatch, caplog):
    class FakeRunner:
        pipe = SimpleNamespace()
        device = "cpu"

        def generate(self, p, on_step, cancelled, on_latents=None, **_kw):
            on_latents(torch.zeros(1, 4, 8, 8))
            return Image.new("RGB", (8, 8)), "Euler"

    monkeypatch.setattr(engine, "_load", lambda *_a, **_k: FakeRunner())
    monkeypatch.setattr(settings, "load", lambda: settings.SystemSettings())
    monkeypatch.setattr(
        engine.preview, "decoder", lambda *_a, **_k: lambda _latents: (_ for _ in ()).throw(RuntimeError("oom"))
    )

    img, sampler = engine._generate(
        engine.GenerateParams(architecture="sdxl", prompt="cat", steps=1, seed=1),
        lambda _: None,
        lambda: False,
        None,
        None,
        lambda _url: None,
        None,
    )
    assert img.size == (8, 8) and sampler == "Euler"
    assert "preview failed" in caplog.text


def test_generate_drops_queued_preview_once_cancelled(monkeypatch):
    cancel = [False]

    class FakeEvent:
        def __init__(self, *_a):
            pass

        def record(self):
            pass

        def query(self):
            return cancel[0]  # the decode finishes only after the user cancelled

    class FakeRunner:
        pipe = SimpleNamespace()
        device = "cpu"

        def generate(self, p, on_step, cancelled, on_latents=None, **_kw):
            on_latents(torch.zeros(1, 4, 8, 8))
            cancel[0] = True
            return Image.new("RGB", (8, 8)), "Euler"

    published: list[str] = []
    monkeypatch.setattr(torch, "Event", FakeEvent)
    monkeypatch.setattr(engine, "_load", lambda *_a, **_k: FakeRunner())
    monkeypatch.setattr(settings, "load", lambda: settings.SystemSettings())
    monkeypatch.setattr(engine.preview, "decoder", lambda *_a, **_k: lambda latents: latents)
    monkeypatch.setattr(engine.preview, "to_data_url", lambda _image: "data:")

    engine._generate(
        engine.GenerateParams(architecture="sdxl", prompt="cat", steps=1, seed=1),
        lambda _: None,
        lambda: cancel[0],
        None,
        None,
        published.append,
        None,
    )
    assert published == []


@pytest.mark.skipif(not torch.accelerator.is_available(), reason="needs a GPU")
def test_preview_publishes_while_the_next_step_runs(monkeypatch):
    device = torch.accelerator.current_accelerator()
    published = threading.Event()
    in_time = []

    class FakeRunner:
        pipe = SimpleNamespace()

        def __init__(self):
            self.device = device

        def generate(self, p, on_step, cancelled, on_latents=None, **_kw):
            weight = torch.ones(4096, 4096, device=device, dtype=torch.float16)
            for _ in range(300):  # still running when the next step is queued, like a real denoising step
                weight @ weight
            on_latents(torch.zeros(8, 8, 3, dtype=torch.uint8, device=device))
            for _ in range(500):
                weight @ weight
            step_done = torch.Event(device)
            step_done.record()
            while not published.wait(0.005) and not step_done.query():
                pass
            in_time.append(published.is_set() and not step_done.query())
            return Image.new("RGB", (8, 8)), "Euler"

    monkeypatch.setattr(engine, "_load", lambda *_a, **_k: FakeRunner())
    monkeypatch.setattr(settings, "load", lambda: settings.SystemSettings())
    monkeypatch.setattr(engine.preview, "decoder", lambda *_a, **_k: lambda latents: latents)

    engine._generate(
        engine.GenerateParams(architecture="sdxl", prompt="cat", steps=1, seed=1),
        lambda _: None,
        lambda: False,
        None,
        None,
        lambda _url: published.set(),
        None,
    )
    assert in_time == [True]


def test_sdxl_optimize_unet_qkv_fusion_and_kv_cache():
    from diffusers import UNet2DConditionModel

    torch.manual_seed(0)
    unet = UNet2DConditionModel(
        sample_size=8,
        in_channels=4,
        out_channels=4,
        down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"),
        up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"),
        block_out_channels=(8, 16),
        layers_per_block=1,
        cross_attention_dim=16,
        attention_head_dim=4,
        norm_num_groups=8,
        use_linear_projection=True,
        addition_embed_type="text_time",
        addition_time_embed_dim=4,
        projection_class_embeddings_input_dim=20,
    ).eval()

    x = torch.randn(2, 4, 8, 8)
    t = torch.tensor(500)
    emb = torch.randn(2, 5, 16)
    added = {"text_embeds": torch.randn(2, 16), "time_ids": torch.randn(2, 1)}
    with torch.no_grad():
        expected = unet(x, t, encoder_hidden_states=emb, added_cond_kwargs=added, return_dict=False)[0]

    # Mark one self-attention layer with a Linear subclass (e.g. unfused LoRA / QuantLinear) so it stays unfused
    class _CustomLinear(torch.nn.Linear):
        pass

    fused_attn = unet.down_blocks[0].attentions[0].transformer_blocks[0].attn1
    unfused_attn = unet.up_blocks[1].attentions[0].transformer_blocks[0].attn1
    unfused_attn.to_q.__class__ = _CustomLinear

    cross_attns = sdxl._optimize_unet(unet)
    assert len(cross_attns) == 4
    assert hasattr(fused_attn, "to_qkv") and not hasattr(fused_attn, "to_q")
    assert not hasattr(unfused_attn, "to_qkv") and hasattr(unfused_attn, "to_q")

    kv_cache = sdxl._precompute_cross_attn_kv(cross_attns, emb)
    with torch.no_grad():
        out_nocache = unet(x, t, encoder_hidden_states=emb, added_cond_kwargs=added, return_dict=False)[0]
        out_cached = unet(
            x,
            t,
            encoder_hidden_states=emb,
            added_cond_kwargs=added,
            cross_attention_kwargs={"kv_cache": kv_cache},
            return_dict=False,
        )[0]
    torch.testing.assert_close(out_nocache, expected, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out_cached, expected, atol=1e-5, rtol=1e-5)


def test_sdxl_denoiser_dtype_and_mixed_vae_decode(monkeypatch):
    from diffusers import AutoencoderKL

    monkeypatch.setattr(settings, "load", settings.SystemSettings)

    class _FakeQuantWeight:
        @property
        def dtype(self):
            raise AssertionError("QuantWeight.dtype must not be accessed during dtype detection")

    # Full checkpoint: only model.diffusion_model.* decides denoiser dtype, ignoring larger VAE tensors
    fp16_ckpt = {
        "model.diffusion_model.w": torch.empty(4, 4, dtype=torch.float16),
        "first_stage_model.w": torch.empty(16, 16, dtype=torch.bfloat16),
    }
    bf16_ckpt = {
        "model.diffusion_model.w": torch.empty(4, 4, dtype=torch.bfloat16),
        "first_stage_model.w": torch.empty(16, 16, dtype=torch.float16),
    }
    assert sdxl._denoiser_dtype(fp16_ckpt, torch.bfloat16) == torch.float16
    assert sdxl._denoiser_dtype(bf16_ckpt, torch.bfloat16) == torch.bfloat16

    # Bare / split UNet dicts, fp32 fallback, and QuantWeight skip
    assert sdxl._denoiser_dtype({"w": torch.empty(2, 2, dtype=torch.bfloat16)}, torch.bfloat16) == torch.bfloat16
    assert sdxl._denoiser_dtype({"w": torch.empty(2, 2, dtype=torch.float16)}, torch.bfloat16) == torch.float16
    assert sdxl._denoiser_dtype({"w": torch.empty(2, 2, dtype=torch.float32)}, torch.bfloat16) == torch.float16
    assert sdxl._denoiser_dtype({"q": _FakeQuantWeight()}, torch.bfloat16) == torch.float16
    assert (
        sdxl._denoiser_dtype({"q": _FakeQuantWeight(), "b": torch.empty(2, 2, dtype=torch.bfloat16)}, torch.bfloat16)
        == torch.bfloat16
    )

    # Explicit fp16 or fp32 are preserved unchanged
    assert sdxl._denoiser_dtype(bf16_ckpt, torch.float16) == torch.float16
    assert sdxl._denoiser_dtype(bf16_ckpt, torch.float32) == torch.float32
    # ...and so is bf16 the user picked instead of "auto"
    monkeypatch.setattr(settings, "load", lambda: settings.SystemSettings(compute_dtype="bf16"))
    assert sdxl._denoiser_dtype(fp16_ckpt, torch.bfloat16) == torch.bfloat16

    vae = AutoencoderKL(block_out_channels=(8, 8), norm_num_groups=8, sample_size=16).to(torch.bfloat16).eval()
    sdxl._wrap_vae_decode_cast(vae)
    for dtype in (torch.bfloat16, torch.float32):  # diffusers upcasts an fp16 VAE after it is wrapped
        with torch.no_grad():
            out = vae.to(dtype).decode(torch.randn(1, 4, 4, 4, dtype=torch.float16), return_dict=False)[0]
        assert out.dtype == dtype
        assert torch.isfinite(out).all()


def test_sdxl_fp16_vae_decodes_after_a_failed_decode_left_it_in_fp32(monkeypatch, tmp_path):
    from diffusers import AutoencoderKL

    for name in ("StableDiffusionXLPipeline", "CLIPTokenizer", "_optimize_unet"):
        monkeypatch.setattr(sdxl, name, MagicMock())
    monkeypatch.setattr(sdxl.lora, "load", lambda *_a: None)
    monkeypatch.setattr(common, "apply_diffusion_pipeline_offload", lambda *_a: None)
    vae = AutoencoderKL(block_out_channels=(8, 8), norm_num_groups=8, sample_size=16).to(torch.float16).eval()
    unet = SimpleNamespace(dtype=torch.float16)
    sdxl._build_pipeline(unet, None, None, vae, tmp_path, "cpu", "model", False, [])

    vae.to(torch.float32)  # diffusers upcasts before decoding and only casts back when decoding succeeds
    with torch.no_grad():
        out = vae.decode(torch.randn(1, 4, 4, 4, dtype=torch.float16), return_dict=False)[0]
    assert torch.isfinite(out).all()
