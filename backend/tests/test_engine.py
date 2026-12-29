import asyncio
import contextlib
import inspect
import os
import re
import sys
import threading
from types import SimpleNamespace

import comfy_kitchen as ck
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
    architectures,
    engine,
    hf_downloads,
    jobs,
    kitchen,
    models,
    pipelines,
    prompt_syntax,
    schemas,
    settings,
    store,
    tunable_log,
)
from better_diffusion_ui.pipelines import anima, moss_image, offload, runtime, schedulers, sdxl
from better_diffusion_ui.vendor.pipeline_moss_image import MOSSImageScheduler


def _reporter(**overrides) -> SimpleNamespace:
    def noop(*_a, **_k) -> None:
        pass

    methods = dict.fromkeys(("step", "total_steps", "status", "progress", "previews", "timing", "model_hash"), noop)
    return SimpleNamespace(**(methods | {"cancelled": lambda: False} | overrides))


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
    assert engine._device_index(settings.SystemSettings(device_index=wanted)) == expected


@pytest.mark.parametrize(("backend", "field"), [("cuda", "is_integrated"), ("xpu", "is_integrated_gpu")])
def test_integrated_gpu_is_recognized(monkeypatch, backend, field):
    # each backend reports only its own field
    props = [SimpleNamespace(name="gpu", total_memory=8 << 30, major=8, **{field: flag}) for flag in (True, False)]
    monkeypatch.setattr(torch.cuda, "is_available", lambda: backend == "cuda")
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda **_: True)
    monkeypatch.setattr(torch.xpu, "is_available", lambda: backend == "xpu")
    monkeypatch.setattr(torch.accelerator, "device_index", lambda _idx: contextlib.nullcontext())
    accel = getattr(torch, backend)
    monkeypatch.setattr(accel, "device_count", lambda: 2)
    monkeypatch.setattr(accel, "get_device_properties", props.__getitem__)

    assert [g.integrated for g in engine._gpus.__wrapped__()] == [True, False]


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


def test_system_settings_persistence(tmp_path, monkeypatch, caplog):
    settings_path = tmp_path / "settings.json"
    monkeypatch.setattr(settings, "SETTINGS_PATH", settings_path)

    with caplog.at_level("INFO", logger=settings.log.name):
        assert settings.load() == settings.SystemSettings(cpu_offload="model")

        wanted = settings.SystemSettings(cpu_offload="off", vae_tiling=False, vae_tile_size=256)
        saved = settings.save(wanted)
        assert saved == wanted
        assert settings_path.is_file()
        assert not list(tmp_path.glob("*.tmp"))
        assert settings.load() == wanted
        settings.save(wanted)

        settings_path.write_text("{broken json", encoding="utf-8")
        assert settings.load() == settings.SystemSettings(cpu_offload="model")

        settings_path.write_text('{"cpu_offload": "auto", "vae_tile_size": 1, "vae_tiling": false}', encoding="utf-8")
        assert settings.load() == settings.SystemSettings(vae_tiling=False)  # only the invalid ones are reset

        settings_path.write_text('{"cpu_offload": "model"}', encoding="utf-8")
        assert settings.load().vae_tile_size == 512  # old settings files get the new default

    messages = [r.getMessage() for r in caplog.records]
    assert any(
        "System settings updated:" in m
        and "cpu_offload=model->off" in m
        and "vae_tiling=True->False" in m
        and "vae_tile_size=512->256" in m
        and "torch_compile=" not in m
        for m in messages
    )
    assert "System settings saved (no changes)" in messages
    assert any("Invalid" in m and "using default settings" in m for m in messages)
    assert any("cpu_offload" in m and "vae_tile_size" in m and "Ignoring invalid setting(s)" in m for m in messages)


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


@pytest.mark.skipif(not torch.accelerator.is_available(), reason="needs a GPU")
def test_streaming_offload_fp16_vae_upcast():
    from diffusers import AutoencoderKL

    device = torch.accelerator.current_accelerator()
    vae = AutoencoderKL(block_out_channels=(32, 32), norm_num_groups=32).to(torch.float16)
    offload.apply_streaming_offload(SimpleNamespace(components={"vae": vae}), device)
    vae.to(dtype=torch.float32)  # StableDiffusionXLPipeline.upcast_vae on fp16-only GPUs
    with torch.inference_mode():
        vae.decode(torch.randn(1, 4, 8, 8, device=device))


@pytest.mark.skipif(not torch.xpu.is_available(), reason="needs an Intel GPU")
def test_anima_transformer_avoids_rotary_cat_on_xpu(monkeypatch):
    with torch.device("xpu"):
        model = anima.CosmosTransformer3DModel(**anima.TRANSFORMER_CONFIG, num_layers=1).to(torch.bfloat16)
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
    step = anima.T5WeightsStep()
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
            self.scheduler = SimpleNamespace(
                order=1,
                set_timesteps=lambda _n: None,
                step=lambda _pred, _t, latents, **_kw: (latents + 1,),
            )
            self.t5_tokenizer = FakeT5Tokenizer()
            self.updated = None
            self.last_kwargs = None

        def update_components(self, **kwargs):
            self.updated = kwargs
            self.sampler_scheduler = kwargs["scheduler"]

        def __call__(self, **kwargs):
            self.last_kwargs = kwargs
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
    orig_step_func = dummy.scheduler.step
    t5_step = anima.T5WeightsStep()
    runner = anima.AnimaRunner(dummy, "cpu", fake_hooks, t5_step)
    params = engine.GenerateParams(
        architecture="anima",
        components={
            "diffusion_model": "a.safetensors",
            "text_encoder": "b.safetensors",
            "vae": "c.safetensors",
        },
        prompt="2",
        steps=2,
        cfg=4.5,
        seed=1,
        scheduler="Karras",
    )
    steps: list[int] = []
    _, meta = runner.generate(params, on_step=steps.append, cancelled=lambda: False)
    assert steps == [1, 2]
    assert meta == {}
    assert [h.offloads for h in fake_hooks] == [1, 1]
    assert dummy.updated["guider"].guidance_scale == 4.5
    assert (dummy.sampler_scheduler.grid.config.shift, dummy.sampler_scheduler.grid.config.use_karras_sigmas) == (
        3.0,
        True,
    )
    assert dummy.last_kwargs["output"] == "images"
    # a separately seeded step generator replays the initial latent noise on the first ancestral step
    assert dummy.sampler_scheduler.generator is dummy.generator
    assert dummy.scheduler.step is orig_step_func

    weighted = params.model_copy(update={"prompt": "(2:1.5) 3", "negative_prompt": "[4]", "a1111_prompt": True})
    runner.generate(weighted, on_step=lambda _: None, cancelled=lambda: False)
    assert dummy.prompts == ("2 3", "4")  # Qwen3 never sees the syntax
    assert t5_step.weighted.keys() == {"", "negative_"}
    runner.generate(params.model_copy(update={"prompt": "2 3"}), on_step=lambda _: None, cancelled=lambda: False)
    assert t5_step.weighted == {}  # the last job's T5 weights don't leak into the next

    cancel_steps: list[int] = []
    with pytest.raises(InterruptedError):
        runner.generate(params, on_step=cancel_steps.append, cancelled=lambda: len(cancel_steps) >= 1)
    assert cancel_steps == [1]
    assert dummy.scheduler.step is orig_step_func
    assert [h.offloads for h in fake_hooks] == [4, 4]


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
        hf_downloads,
        "ensure_components",
        lambda *_args, **_kwargs: {"checkpoint": ckpt},
    )
    monkeypatch.setattr(
        hf_downloads,
        "ensure_tokenizers",
        lambda *_args, **_kwargs: cfg,
    )

    loads: list[tuple[str, str]] = []

    dtypes: list[tuple[torch.dtype, torch.dtype]] = []

    def fake_load_pipeline(arch, spec):
        loads.append((arch, spec.offload))
        dtypes.append((spec.dtype, spec.vae_dtype))
        return object()

    monkeypatch.setattr(pipelines, "load_pipeline", fake_load_pipeline)

    params = engine.GenerateParams(
        architecture="sdxl",
        components={"checkpoint": "model.safetensors"},
        prompt="cat",
    )

    def load(p):
        return engine._load(p, _reporter(), settings.load())

    settings.save(settings.SystemSettings(cpu_offload="off"))
    first = load(params)
    second = load(params)
    assert second is first
    assert loads == [("sdxl", "off")]

    lora_dir = tmp_path / "sdxl" / "lora"
    lora_dir.mkdir(parents=True)
    (lora_dir / "style.safetensors").write_bytes(b"ok")
    with_lora = params.model_copy(update={"loras": [schemas.LoraRef(file="style.safetensors", weight=0.5)]})
    lora_pipe = load(with_lora)
    assert lora_pipe is not first and len(loads) == 2  # a new LoRA file reloads
    stronger = params.model_copy(update={"loras": [schemas.LoraRef(file="style.safetensors", weight=1.5)]})
    assert load(stronger) is lora_pipe and len(loads) == 2  # a strength change does not
    loads.pop()

    settings.save(settings.SystemSettings(compute_dtype="fp16", vae_dtype="fp32"))
    assert load(params) is not lora_pipe
    assert dtypes[0] == (torch.bfloat16, torch.bfloat16) and dtypes[-1] == (torch.float16, torch.float32)
    loads.pop()

    settings.save(settings.SystemSettings(cpu_offload="model"))
    third = load(params)
    assert third is not first
    assert loads == [("sdxl", "off"), ("sdxl", "model")]

    compiled: list[tuple[object, bool]] = []
    monkeypatch.setattr(pipelines, "compile_denoiser", lambda pipe, _device, qmm: compiled.append((pipe, qmm)))
    fused: list[object] = []
    monkeypatch.setattr(pipelines, "enable_fused_matmul", lambda pipe, _device: fused.append(pipe))
    monkeypatch.setattr(engine, "_fused_matmul", lambda _device: False)
    settings.save(settings.SystemSettings(cpu_offload="model", quant_matmul=True))
    assert load(params) is third  # without fused kernels, quant matmul alone is ignored
    settings.save(settings.SystemSettings(cpu_offload="model", torch_compile=True, quant_matmul=True))
    monkeypatch.setattr(engine, "_triton_available", lambda _s=None: False)
    assert load(params) is third and compiled == []  # no Triton: compile settings are ignored
    monkeypatch.setattr(engine, "_fused_matmul", lambda _device: True)
    matmul = load(params)
    assert matmul is not third and (fused, compiled) == ([matmul], [])
    monkeypatch.setattr(engine, "_triton_available", lambda _s=None: True)
    settings.save(settings.SystemSettings(cpu_offload="model", torch_compile=True))
    fourth = load(params)
    assert fourth is not matmul and fused == [matmul]
    assert compiled == [(fourth, False)]
    assert load(params) is fourth
    settings.save(settings.SystemSettings(cpu_offload="model", torch_compile=True, quant_matmul=True))
    fifth = load(params)
    assert compiled == [(fourth, False), (fifth, True)]
    settings.save(
        settings.SystemSettings(cpu_offload="model", torch_compile=True, quant_matmul=True, fast_safetensors=False)
    )
    assert load(params) is not fifth  # weights already in RAM do not become file-backed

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
            load(params)(torch.zeros(1))


def test_tunable_op_tunes_once_per_model_and_size(monkeypatch, tmp_path):
    calls: list[tuple[str, bool]] = []
    files: list[str] = []
    validators: list[tuple[tuple[str, str], ...]] = [(("PT_VERSION", "2.15.0"),)]
    tunable = torch.cuda.tunable
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    for name in ("enable", "tuning_enable", "wildcard_fallback_enable"):
        monkeypatch.setattr(tunable, name, lambda v, name=name: calls.append((name, v)))
    monkeypatch.setattr(tunable, "set_filename", lambda f, **_k: files.append(f))
    monkeypatch.setattr(tunable, "get_validators", lambda: validators[0])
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

    validators[0] = (("PT_VERSION", "2.16.0"),)
    run(p)
    assert files[0] == files[1] != files[-1]
    assert all(os.path.dirname(f) == str(tmp_path / "tunableop") for f in files)
    assert (tmp_path / "tunableop").is_dir()

    calls.clear()
    disabled_log = tmp_path / "disabled_logs" / "tunableop.log"
    monkeypatch.setenv("PYTORCH_TUNABLEOP_VERBOSE", "2")
    monkeypatch.setenv("PYTORCH_TUNABLEOP_VERBOSE_FILENAME", str(disabled_log))
    with engine._tunable_op(False, p, lambda: False):
        pass
    assert calls == [("enable", False)]
    assert disabled_log.parent.is_dir()


def test_step_tracker_first_order_dedup_and_higher_order():
    # Standard 1st-order scheduler
    steps: list[int] = []
    totals: list[int] = []
    statuses: list[str] = []
    tracker = runtime.StepTracker(3, steps.append, on_status=statuses.append, on_total_steps=totals.append)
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
    dedup_tracker = runtime.StepTracker(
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
    ho_tracker = runtime.StepTracker(3, ho_steps.append, on_status=ho_statuses.append, on_total_steps=ho_totals.append)
    ho_sched = HeunDiscreteScheduler()
    ho_sched.set_timesteps(3)
    for _ in ho_sched.timesteps:
        ho_tracker.step_end(ho_sched)
    assert ho_steps == [1, 2, 3]
    assert ho_totals == [3]
    assert ho_statuses == ["decoding"]


def test_sdxl_runner_progress_and_interrupt(monkeypatch):
    monkeypatch.setattr(sdxl, "_encode_chunked_prompts", lambda *a, **k: {})

    class DummySDXLPipe:
        def __init__(self):
            self.scheduler = None
            self._interrupt = False
            self.completed_iters = 0
            self.free_calls = 0
            self.should_fail = False

        def maybe_free_model_hooks(self):
            self.free_calls += 1

        def __call__(self, **kwargs):
            if self.should_fail:
                raise RuntimeError("boom")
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
    runner = sdxl.SDXLRunner(pipe, "cpu")
    runner.generate(
        params,
        on_step=steps.append,
        cancelled=lambda: False,
        on_status=statuses.append,
        on_total_steps=totals.append,
    )
    assert steps == [1, 2, 3]
    assert totals == [3]
    assert statuses == ["encoding_prompt", "preparing", "decoding"]
    assert pipe.free_calls == 0

    pipe.should_fail = True
    with pytest.raises(RuntimeError, match="boom"):
        runner.generate(params, on_step=lambda _: None, cancelled=lambda: False)
    assert pipe.free_calls == 1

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
    assert "encoding_prompt" in run(base.model_copy(update={"a1111_prompt": False}))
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
        _prompt_cache=runtime.PromptCache(),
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
            self.scheduler = None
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


def test_sdxl_clip_skip_selects_layer_and_rejects_nan():
    pipe = _make_tiny_sdxl_pipe()
    ids = torch.tensor([[61, 1, 2, 62] + [63] * 73])
    with torch.no_grad():
        out_l = pipe.text_encoder(ids, output_hidden_states=True)
    assert not torch.allclose(out_l.hidden_states[-1], out_l.last_hidden_state)
    for clip_skip, expected in ((1, out_l.hidden_states[-1]), (3, out_l.hidden_states[-3])):
        out = sdxl._encode_chunked_prompts(pipe, "1 2", "", do_cfg=False, clip_skip=clip_skip)
        assert torch.allclose(out["prompt_embeds"][..., :16], expected, atol=1e-6)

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
    assert run(runner) == {"prediction": "epsilon"}
    assert isinstance(pipe.scheduler, EulerAncestralDiscreteScheduler)
    # diffusers only passes the seeded generator to step() if its signature lists one
    assert "generator" in inspect.signature(pipe.scheduler.step).parameters
    assert pipe.scheduler.config.timestep_spacing == "leading"
    assert pipe.scheduler.config.prediction_type == "epsilon"
    assert (encode_kwargs["clip_skip"], pipe.last_kwargs["guidance_rescale"]) == (2, 0.0)

    assert run(runner, sampler="DPM++ 2M", scheduler="Karras", clip_skip=1, cfg_rescale=0.7) == {
        "prediction": "epsilon"
    }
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
    _, vpred_meta = vpred_runner.generate(auto, on_step=lambda _: None, cancelled=lambda: False)
    assert vpred_meta == {"prediction": "v_prediction"}
    assert auto.prediction == "auto"
    assert pipe.scheduler.config.prediction_type == "v_prediction"
    assert pipe.scheduler.config.rescale_betas_zero_snr is True
    assert run(vpred_runner, prediction="epsilon") == {"prediction": "epsilon"}
    assert pipe.scheduler.config.prediction_type == "epsilon"
    assert run(runner, prediction="v_prediction") == {"prediction": "v_prediction"}
    assert pipe.scheduler.config.prediction_type == "v_prediction"

    with pytest.raises(ValueError, match="does not support v-prediction"):
        run(vpred_runner, sampler="Heun")


def test_every_listed_sampler_and_schedule_runs():
    sample = torch.randn(1, 4, 8, 8)
    for name, schedules in architectures.SDXL_SAMPLERS.items():
        for schedule in schedules:
            if name in architectures.SDXL_NO_V_PRED_SAMPLERS or schedule in architectures.SDXL_NO_V_PRED_SCHEDULES:
                with pytest.raises(ValueError, match="does not support v-prediction"):
                    sdxl._make_scheduler(name, schedule, True)
                continue
            sched = sdxl._make_scheduler(name, schedule, True)
            sched.set_timesteps(4)
            latents = sample * sched.init_noise_sigma
            for t in sched.timesteps:
                latents = sched.step(torch.randn_like(latents), t, sched.scale_model_input(latents, t)).prev_sample
            assert torch.isfinite(latents).all(), (name, schedule)

    # diffusers' trailing spacing returns 62 timesteps for 61 steps, the last one -1; LCM / TCD cap steps at 50
    refused = {"Euler a", "LMS", "DPM2", "DPM2 a", "DPM++ SDE", "DEIS", "SA-Solver", "UniPC", "DDIM", "PLMS"}
    for name, schedules in architectures.SDXL_SAMPLERS.items():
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

    for name, schedules in architectures.SHIFTED_FLOW_SAMPLERS.items():
        for schedule in schedules:
            sched = schedulers.make_shifted_flow_scheduler(name, schedule, 3.0)
            # mirrors Anima's set-timesteps block, which always passes custom sigmas
            sched.set_timesteps(sigmas=np.linspace(1.0, 0.25, 4))
            sched.set_begin_index(0)  # as ZImagePipeline does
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

    ref = MOSSImageScheduler(shift=2.0)
    ref.set_timesteps(20)
    for name, schedules in architectures.MOSS_IMAGE_SAMPLERS.items():
        for schedule in schedules:
            sched = moss_image._make_scheduler(name, schedule, 2.0)
            sched.set_timesteps(4)
            latents = sample
            for t in sched.timesteps:
                latents = sched.step(torch.randn_like(latents), t, latents).prev_sample
            assert torch.isfinite(latents).all(), (name, schedule)
        default = schedules[0]
        sched = moss_image._make_scheduler(name, default, 2.0, torch.Generator().manual_seed(1))
        sched.set_timesteps(20)
        if default == "Automatic":
            # each step starts every `order` model calls (Heun / RES nS add stages); DEIS / SA-Solver stop above 0
            assert torch.allclose(sched.sigmas.cpu()[: -1 : sched.order], ref.sigmas[:-1], atol=1e-5), name
            assert torch.allclose(sched.timesteps.float()[:: sched.order], ref.timesteps, atol=1e-2), name
        twin = moss_image._make_scheduler(name, default, 2.0, torch.Generator().manual_seed(1))
        twin.set_timesteps(20)
        t = sched.timesteps[0]
        assert torch.equal(sched.step(sample, t, sample).prev_sample, twin.step(sample, t, sample).prev_sample), name
        simple = moss_image._make_scheduler(name, "Simple", 2.0)
        simple.set_timesteps(20)
        anima_simple = schedulers.make_shifted_flow_scheduler(name, "Simple", 2.0)
        anima_simple.set_timesteps(sigmas=np.linspace(1.0, 1 / 20, 20))
        assert torch.allclose(simple.sigmas, anima_simple.sigmas), name
        assert torch.allclose(simple.timesteps, anima_simple.timesteps), name

    # x0 ~ N(0, s^2) has an exact denoiser whose output changes every step, so the higher-order terms are exercised
    s = 0.5

    def flow_std_ratio(sampler: str, schedule: str, steps: int) -> float:
        sched = schedulers.make_shifted_flow_scheduler(sampler, schedule, 3.0, torch.Generator().manual_seed(1))
        retrieve_timesteps(sched, sigmas=np.linspace(1.0, 1 / steps, steps))
        latents = torch.randn(1, 1, 128, 128, generator=torch.Generator().manual_seed(0))
        for t in sched.timesteps:
            sigma = t.item() / 1000
            x0 = (1 - sigma) * s**2 / ((1 - sigma) ** 2 * s**2 + sigma**2) * latents
            latents = sched.step((latents - x0) / sigma, t, latents).prev_sample
        return latents.std().item() / s

    for name in architectures.FLOW_SAMPLERS:
        # LCM and the ancestral samplers end on a posterior mean, so allow some shrinkage
        assert flow_std_ratio(name, "Karras", 30) * s == pytest.approx(s, abs=0.2), name

    # diffusers' third-order SDE weight is alpha_t * D2 off, an error that grows with the steps (1.14 at 100)
    assert flow_std_ratio("DPM++ 3M SDE", "Simple", 100) == pytest.approx(1, abs=0.04)
    # a Beta grid ending at sigma 1/T makes the step into it too long for multistep extrapolation (1.29)
    assert flow_std_ratio("RES Multistep", "Beta", 20) == pytest.approx(1, abs=0.15)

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
    for name, schedules in architectures.SDXL_SAMPLERS.items():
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


def test_jobs_submit_and_worker_lifecycle(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "jobs", {})
    monkeypatch.setattr(store, "OUTPUTS", tmp_path)

    base_params = engine.GenerateParams(
        architecture="sdxl",
        components={"checkpoint": "sdxl.safetensors"},
        prompt="cat",
        steps=5,
        seed=1,
    )

    async def run() -> tuple[jobs.Job, jobs.Job, jobs.Job]:
        monkeypatch.setattr(jobs, "_queue", asyncio.Queue())
        job_ok = jobs.submit(base_params)
        assert job_ok.status == "queued"
        assert job_ok.total_steps == 5
        assert jobs.jobs[job_ok.id] is job_ok

        job_cancel = jobs.submit(base_params.model_copy(update={"seed": 2}))
        job_err = jobs.submit(base_params.model_copy(update={"seed": 3}))

        def _fake_generate(p, r, seeds=None):
            if p.seed == 1:
                r.status("preparing")
                assert job_ok.phase == "preparing"
                r.progress(0.5)
                assert job_ok.progress == 0.5
                r.progress(1.5)
                assert job_ok.progress == 1.0
                r.total_steps(3)
                assert job_ok.total_steps == 3
                r.step(1)
                assert job_ok.step_rate is None
                r.step(2)
                r.step(3)
                assert job_ok.step == 3
                assert job_ok.step_rate > 0
                r.step(1)
                assert job_ok.step_rate is None
                r.step(3)
                assert job_ok.phase is None
                assert job_ok.progress is None
                r.previews(["data:image/jpeg;base64,AA=="])
                assert job_ok.previews == ["data:image/jpeg;base64,AA=="]
                r.timing("compile", 1.25)
                r.timing("tunable_op", 0.75)
                r.timing("offload", 0.5)
                r.status("decoding")
                return [Image.new("RGB", (8, 8))], {"prediction": "v_prediction"}
            if p.seed == 2:
                r.progress(0.4)
                r.status("decoding")
                job_cancel.cancel = True
                return [Image.new("RGB", (8, 8))], {}
            r.progress(0.4)
            r.status("compiling", graphs=3)
            assert (job_err.activity, job_err.activity_args) == ("compiling", {"graphs": 3})
            assert job_err.phase is None
            raise RuntimeError("oom")

        monkeypatch.setattr(jobs.worker_process, "generate", _fake_generate)

        task = asyncio.create_task(jobs.worker())
        try:
            async with asyncio.timeout(5):
                while job_err.status not in jobs.FINAL:
                    await asyncio.sleep(0.01)
        finally:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        return job_ok, job_cancel, job_err

    job_ok, job_cancel, job_err = asyncio.run(run())

    saved = store.list_images()
    assert len(saved) == 1
    assert job_ok.status == "done", job_ok.error
    assert job_ok.phase is None and job_ok.phase_args == {} and job_ok.progress is None
    assert job_ok.activity is None and job_ok.activity_args == {}
    assert job_ok.stage_started_at is None
    assert job_ok.stage == "finishing"
    assert "generating" in job_ok.stage_durations
    assert "finishing" in job_ok.stage_durations
    assert job_ok.images == [saved[0]]
    assert saved[0].timings is not None
    assert saved[0].timings.generating is not None
    assert saved[0].timings.decoding is not None
    assert (saved[0].timings.compile, saved[0].timings.tunable_op, saved[0].timings.offload) == (1.25, 0.75, 0.5)
    assert (job_ok.images[0].sampler, job_ok.images[0].prediction, job_ok.images[0].steps, job_ok.images[0].model) == (
        "Euler a",
        "v_prediction",
        5,
        "sdxl: sdxl.safetensors",
    )
    assert job_ok.step == 3
    assert job_ok.total_steps == 3
    assert job_ok.previews == []

    assert job_cancel.status == "cancelled"
    assert job_cancel.phase is None and job_cancel.phase_args == {} and job_cancel.progress is None
    assert job_cancel.activity is None and job_cancel.activity_args == {}
    assert job_cancel.stage_started_at is None
    assert job_cancel.images == []

    assert job_err.status == "error"
    assert job_err.phase is None and job_err.phase_args == {} and job_err.progress is None
    assert job_err.activity is None and job_err.activity_args == {}
    assert job_err.stage_started_at is None
    assert job_err.error == "RuntimeError: oom"


def test_job_reporter_dynamic_stages_monotonic_and_activity() -> None:
    params = engine.GenerateParams(prompt="cat", steps=4, seed=1)
    job = jobs.Job(id="j-stages", params=params, total_steps=4, stage=None, stages=["queued"])
    r = jobs._JobReporter(job)

    r.status("downloading", name="VAE", index=1, count=2)
    r.progress(0.0)
    assert job.stages == ["queued", "downloading", "loading", "encoding", "generating", "finishing"]
    assert job.stage == "downloading"
    assert job.phase == "downloading"
    assert job.progress == 0.0
    assert job.stage_started_at is not None

    r.progress(0.5)
    r.status("loading_model", name="UNet")
    assert job.stage == "loading"
    assert job.progress is None
    assert "downloading" in job.stage_durations

    # Backward phase from a stale caller must be ignored
    r.status("downloading", name="stale")
    assert job.stage == "loading"
    assert job.phase == "loading_model"

    # Activity (compiling/tuning) must not overwrite stage, phase, step, or progress
    r.status("encoding_prompt")
    r.status("tuning", tuned=3)
    assert job.stage == "encoding"
    assert job.phase == "encoding_prompt"
    assert (job.activity, job.activity_args) == ("tuning", {"tuned": 3})

    r.step(1)
    assert job.stage == "generating"
    assert job.phase is None
    assert job.activity is None
    assert "encoding" in job.stage_durations

    r.status("compiling", graphs=2)
    assert job.stage == "generating"
    assert job.step == 1
    assert (job.activity, job.activity_args) == ("compiling", {"graphs": 2})

    r.step(2)
    assert job.activity is None and job.activity_args == {}

    r.status("decoding")
    assert job.stage == "finishing"
    assert "generating" in job.stage_durations

    r.timing("compile", 0.0)
    r.timing("offload", -1.0)
    assert job.overhead_durations == {}
    r.timing("compile", 2.345)
    r.timing("tunable_op", 1.234)
    r.timing("offload", 0.456)
    assert job.overhead_durations == {"compile": 2.35, "tunable_op": 1.23, "offload": 0.46}
    r.start_batch(1)
    assert job.overhead_durations == {}


def test_run_job_queue_threshold_records_only_real_wait(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(store, "OUTPUTS", tmp_path)
    monkeypatch.setattr(
        jobs.worker_process,
        "generate",
        lambda *_a, **_k: ([Image.new("RGB", (8, 8))], {}),
    )
    fast = jobs.Job(id="j-fast", params=engine.GenerateParams(prompt="a", steps=1, seed=1))
    fast.queued_at = jobs.time.perf_counter()
    asyncio.run(jobs._run_job(fast))
    assert fast.status == "done"
    assert "queued" not in fast.stages
    assert "queued" not in fast.stage_durations

    waited = jobs.Job(id="j-wait", params=engine.GenerateParams(prompt="b", steps=1, seed=2))
    waited.queued_at = jobs.time.perf_counter() - 2.0
    asyncio.run(jobs._run_job(waited))
    assert waited.status == "done"
    assert waited.stages[0] == "queued"
    assert waited.stage_durations["queued"] >= 2.0


def test_default_log_path_resolves_non_mbcs_windows_dir(monkeypatch, tmp_path) -> None:
    import hashlib
    import sys
    import tempfile

    plain = tmp_path / "plain"
    if sys.platform != "win32" or tunable_log._mbcs_ok(plain / "logs" / "tunableop.log"):
        assert tunable_log.default_log_path(plain) == plain / "logs" / "tunableop.log"
        assert not (plain / "logs").exists()

    unicode_data = tmp_path / "한글é"
    tag = hashlib.sha1(str(unicode_data).encode()).hexdigest()[:8]
    if sys.platform == "win32" and not tunable_log._mbcs_ok(unicode_data):
        resolved = tunable_log.default_log_path(unicode_data)
        assert tunable_log._mbcs_ok(resolved)

    short_dir = tmp_path / "SHORT"
    temp_dir = tmp_path / "TEMP"
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(tunable_log, "_mbcs_ok", lambda p: str(p).isascii())
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(temp_dir))

    monkeypatch.setattr(
        tunable_log,
        "_win_mbcs_dir",
        lambda d: short_dir if d == unicode_data / "logs" else None,
    )
    assert tunable_log.default_log_path(unicode_data) == short_dir / "tunableop.log"

    monkeypatch.setattr(
        tunable_log,
        "_win_mbcs_dir",
        lambda d: temp_dir if d == temp_dir else None,
    )
    assert tunable_log.default_log_path(unicode_data) == temp_dir / f"better-diffusion-ui-{tag}-tunableop.log"


def test_tunable_log_watcher_counts_complete_events(tmp_path) -> None:
    existing = tmp_path / "existing.log"
    existing.write_bytes(
        b"finding fastest for Gemm_old(1) out of 4 candidates\n" + "└──found fastest for Gemm_old(1) Default\n".encode()
    )
    watcher = tunable_log.TunableLogWatcher(existing)
    try:
        assert watcher.poll() == (0, 0)  # pre-existing lines skipped via EOF seek

        with existing.open("ab") as f:
            f.write(b"finding fastest for Gemm_a(1) out of 12 candidates\n")
        assert watcher.poll() == (1, 0)

        done_bytes = "└──found fastest for Gemm_a(1) Gemm_Hipblaslt_1\n".encode()
        with existing.open("ab") as f:
            # split mid-character inside UTF-8 "└──" before newline arrives
            f.write(done_bytes[:5])
        assert watcher.poll() == (1, 0)

        with existing.open("ab") as f:
            f.write(
                done_bytes[5:]
                + "└──top five solutions for Gemm_a(1) \n".encode()
                + b"   0.001000 Gemm_Hipblaslt_1\n"
                + b"Gemm_a(1) -> Gemm_Hipblaslt_1,0.001\n"
                + b"Gemm_a(*) -> Gemm_Hipblaslt_1,0.001\n"
                + b"ResultEntry found for Gemm_a,1\n"
            )
        assert watcher.poll() == (1, 1)

        # truncation resets read offset to byte 0
        existing.write_bytes(b"finding fastest for Gemm_b(2) out of 8 candidates\n")
        assert watcher.poll() == (2, 1)
    finally:
        watcher.close()

    late = tmp_path / "late.log"
    late_watcher = tunable_log.TunableLogWatcher(late)
    try:
        assert late_watcher.poll() == (0, 0)
        late.write_bytes(b"finding fastest for Gemm_late(1) out of 2 candidates\n")
        assert late_watcher.poll() == (1, 0)
    finally:
        late_watcher.close()


def test_tunable_status_tracker_transitions(tmp_path) -> None:
    log_file = tmp_path / "tunableop.log"
    log_file.touch()
    events: list[tuple[str, dict[str, int]]] = []
    on_status = lambda phase, /, **args: events.append((phase, args))
    tracker = tunable_log.TunableStatusTracker(log_file)
    try:
        # Outside compile: immediately report start, finish, and next start
        with log_file.open("ab") as f:
            f.write(b"finding fastest for Gemm_1(1) out of 12 candidates\n")
        tracker.poll(on_status)
        with log_file.open("ab") as f:
            f.write("└──found fastest for Gemm_1(1) Default\n".encode())
        tracker.poll(on_status)
        with log_file.open("ab") as f:
            f.write(b"finding fastest for Gemm_2(2) out of 12 candidates\n")
        tracker.poll(on_status)
        assert events == [("tuning", {"tuned": 0}), ("tuning", {"tuned": 1}), ("tuning", {"tuned": 1})]

        # Completed-within-tick tuning during compile stays suppressed until compile_end
        events.clear()
        tracker.compile_start(1)
        with log_file.open("ab") as f:
            f.write(
                "└──found fastest for Gemm_2(2) Default\n".encode()
                + b"finding fastest for Gemm_3(3) out of 12 candidates\n"
                + "└──found fastest for Gemm_3(3) Default\n".encode()
            )
        tracker.poll(on_status)
        assert events == []
        tracker.compile_end(on_status)
        assert events == [("tuning", {"tuned": 3})]

        # Active tuning during compile reports immediately, advances without flickering, and restores compiling
        events.clear()
        tracker.compile_start(2)
        with log_file.open("ab") as f:
            f.write(b"finding fastest for Gemm_4(4) out of 3032 candidates\n")
        tracker.poll(on_status)
        with log_file.open("ab") as f:
            f.write(
                "└──found fastest for Gemm_4(4) Default\n".encode()
                + b"finding fastest for Gemm_5(5) out of 3032 candidates\n"
            )
        tracker.poll(on_status)
        with log_file.open("ab") as f:
            f.write("└──found fastest for Gemm_5(5) Default\n".encode())
        tracker.poll(on_status)
        tracker.compile_end(on_status)
        assert events == [("tuning", {"tuned": 3}), ("tuning", {"tuned": 4}), ("compiling", {"graphs": 2})]
    finally:
        tracker.close()


def test_tunable_status_tracker_timing_and_compile_overlap(monkeypatch, tmp_path) -> None:
    log_file = tmp_path / "tunableop.log"
    log_file.touch()
    now = 1.0
    monkeypatch.setattr(tunable_log.time, "perf_counter", lambda: now)
    timings: list[tuple[str, float]] = []
    on_status = lambda _phase, /, **_args: None
    on_timing = lambda key, sec: timings.append((key, sec))
    tracker = tunable_log.TunableStatusTracker(log_file)
    try:
        # Outside compile: accumulate full span, no compile overlap
        with log_file.open("ab") as f:
            f.write(b"finding fastest for Gemm_1(1) out of 12 candidates\n")
        tracker.poll(on_status, on_timing)
        now = 2.5
        with log_file.open("ab") as f:
            f.write("└──found fastest for Gemm_1(1) Default\n".encode())
        tracker.poll(on_status, on_timing)
        assert timings == [("tunable_op", pytest.approx(1.5))]
        assert tracker.compile_overlap == pytest.approx(0.0)

        # During compile: span counts toward both tunable_op and compile_overlap
        now = 3.0
        tracker.compile_start(1)
        with log_file.open("ab") as f:
            f.write(b"finding fastest for Gemm_2(2) out of 12 candidates\n")
        tracker.poll(on_status, on_timing)
        now = 5.0
        with log_file.open("ab") as f:
            f.write("└──found fastest for Gemm_2(2) Default\n".encode())
        tracker.poll(on_status, on_timing)
        assert timings[-1] == ("tunable_op", pytest.approx(3.5))
        assert tracker.compile_overlap == pytest.approx(2.0)

        # Active span crossing compile_end splits cleanly at compile_end
        now = 6.0
        tracker.compile_start(2)
        with log_file.open("ab") as f:
            f.write(b"finding fastest for Gemm_3(3) out of 12 candidates\n")
        tracker.poll(on_status, on_timing)
        now = 7.0
        tracker.compile_end(on_status, on_timing)
        assert timings[-1] == ("tunable_op", pytest.approx(4.5))
        assert tracker.compile_overlap == pytest.approx(3.0)
        now = 9.0
        assert tracker.finish(on_timing) == pytest.approx(6.5)
        assert timings[-1] == ("tunable_op", pytest.approx(6.5))
        assert tracker.compile_overlap == pytest.approx(3.0)
    finally:
        tracker.close()


def test_compile_and_tuning_status_when_log_exists_only_cancels(monkeypatch, tmp_path) -> None:
    from torch._dynamo.callback import callback_handler

    log_file = tmp_path / "tunableop.log"
    log_file.touch()
    monkeypatch.setenv("PYTORCH_TUNABLEOP_VERBOSE", "2")
    monkeypatch.setenv("PYTORCH_TUNABLEOP_VERBOSE_FILENAME", str(log_file))
    monkeypatch.setattr(engine, "_TUNABLE_POLL_INTERVAL", 0.01)

    events: list[tuple[str, dict[str, int]]] = []
    compile_ends: list[bool] = []
    disabled: list[bool] = []
    cancelled = False
    tunable = torch.cuda.tunable
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(tunable, "is_enabled", lambda: True)
    monkeypatch.setattr(tunable, "tuning_is_enabled", lambda: True)
    monkeypatch.setattr(tunable, "tuning_enable", lambda v: disabled.append(v))

    with engine._compile_and_tuning_status(
        lambda phase, /, **args: events.append((phase, args)),
        lambda: cancelled,
        on_compile_end=lambda: compile_ends.append(True),
    ):
        with log_file.open("ab") as f:
            f.write(
                b"finding fastest for Gemm_1(1) out of 12 candidates\n"
                + "└──found fastest for Gemm_1(1) Default\n".encode()
            )
        callback_handler.run_start_callbacks(None)
        callback_handler.run_end_callbacks(None)
        threading.Event().wait(0.05)
        assert events == [("compiling", {"graphs": 1})]
        assert compile_ends == [True]
        cancelled = True
        deadline = jobs.time.monotonic() + 1.0
        while not disabled and jobs.time.monotonic() < deadline:
            threading.Event().wait(0.005)

    assert disabled == [False]


def test_compile_and_tuning_status_accumulates_compile_time(monkeypatch) -> None:
    from torch._dynamo.callback import callback_handler

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    now = 10.0
    monkeypatch.setattr(engine.time, "perf_counter", lambda: now)

    reported: list[float] = []
    with engine._compile_and_tuning_status(
        lambda _p, /, **_a: None,
        lambda: False,
        on_compile_time=reported.append,
    ):
        callback_handler.run_start_callbacks(None)
        now = 12.5
        callback_handler.run_end_callbacks(None)
        now = 20.0
        callback_handler.run_start_callbacks(None)
        now = 21.25
        callback_handler.run_end_callbacks(None)
    assert reported == [2.5, 3.75]

    reported.clear()
    with (
        pytest.raises(RuntimeError, match="boom"),
        engine._compile_and_tuning_status(
            lambda _p, /, **_a: None,
            lambda: False,
            on_compile_time=reported.append,
        ),
    ):
        now = 30.0
        callback_handler.run_start_callbacks(None)
        now = 31.5
        raise RuntimeError("boom")
    assert reported == [1.5]


def test_track_offload_no_double_count_and_excludes_compute_sync(monkeypatch) -> None:
    offload = engine.pipelines.offload
    now = 100.0
    monkeypatch.setattr(offload.time, "perf_counter", lambda: now)

    with offload.track_offload() as elapsed:
        with offload.time_offload:
            now += 1.0
            with offload.time_offload:
                now += 2.0
            now += 0.5
        assert elapsed() == pytest.approx(3.5)

    class _FakeStream:
        def __init__(self, _dev):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            pass

    def fake_sync(_dev):
        nonlocal now
        now += 10.0  # GPU compute wait, must not count toward offload time

    fake_backend = SimpleNamespace(
        Stream=_FakeStream, current_stream=lambda: None, stream=_FakeStream, synchronize=fake_sync
    )
    monkeypatch.setattr(torch, "get_device_module", lambda _dev: fake_backend)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda *_a: None)

    block = torch.nn.Linear(2, 2)
    offload.stream_blocks([block], torch.device("cpu"), prefetch=False)
    pre_hook = next(iter(block._forward_pre_hooks.values()))
    post_hook = next(iter(block._forward_hooks.values()))
    orig_to = torch.Tensor.to

    def slow_to(self, *args, **kwargs):
        nonlocal now
        now += 0.25
        return orig_to(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", slow_to)
    with offload.track_offload() as elapsed:
        pre_hook(block, ())
        assert elapsed() == pytest.approx(0.5)  # weight + bias copies
        post_hook(block, (), None)
        assert elapsed() == pytest.approx(0.5)  # fake_sync's 10.0s excluded


@pytest.mark.parametrize(("verbose", "filename"), [("0", "file"), ("2", "err"), ("2", "missing")])
def test_compile_and_tuning_status_falls_back_to_results(monkeypatch, tmp_path, verbose: str, filename: str) -> None:
    from torch._dynamo.callback import callback_handler

    if filename in ("file", "missing"):
        log_file = tmp_path / "tunableop.log"
        if filename == "file":
            log_file.touch()
        target = str(log_file)
    else:
        target = filename
    monkeypatch.setenv("PYTORCH_TUNABLEOP_VERBOSE", verbose)
    monkeypatch.setenv("PYTORCH_TUNABLEOP_VERBOSE_FILENAME", target)
    monkeypatch.setattr(engine, "_TUNABLE_POLL_INTERVAL", 0.01)
    monkeypatch.setattr(engine, "_TUNABLE_COMPILE_IDLE", 0.04)

    events: list[tuple[str, dict[str, int]]] = []
    results = [
        ("GemmTunableOp_float_NN", "nn_8_8_8_ld_8_8_8", "Default", 0.01),
        ("GemmTunableOp_float_NN", "nn_8_*_8_ld_8_8_8", "Default", 0.01),
    ]
    disabled: list[bool] = []
    cancelled = False
    tunable = torch.cuda.tunable
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(tunable, "is_enabled", lambda: True)
    monkeypatch.setattr(tunable, "tuning_is_enabled", lambda: True)
    monkeypatch.setattr(tunable, "get_results", lambda: results)
    monkeypatch.setattr(tunable, "tuning_enable", lambda v: disabled.append(v))

    with engine._compile_and_tuning_status(lambda phase, /, **args: events.append((phase, args)), lambda: cancelled):
        results.extend(
            [
                ("GemmTunableOp_float_NN", "nn_16_16_16_ld_16_16_16", "Default", 0.01),
                ("GemmTunableOp_float_NN", "nn_16_*_16_ld_16_16_16", "Default", 0.01),
            ]
        )
        deadline = jobs.time.monotonic() + 1.0
        while not events and jobs.time.monotonic() < deadline:
            threading.Event().wait(0.005)
        assert events == [("tuning", {"tuned": 1})]

        callback_handler.run_start_callbacks(None)
        results.extend(
            [
                ("GemmTunableOp_float_NN", "nn_32_32_32_ld_32_32_32", "Default", 0.01),
                ("GemmTunableOp_float_NN", "nn_32_*_32_ld_32_32_32", "Default", 0.01),
            ]
        )
        deadline = jobs.time.monotonic() + 1.0
        while len(events) < 3 and jobs.time.monotonic() < deadline:
            threading.Event().wait(0.005)
        assert events == [("tuning", {"tuned": 1}), ("compiling", {"graphs": 1}), ("tuning", {"tuned": 2})]
        deadline = jobs.time.monotonic() + 1.0
        while len(events) < 4 and jobs.time.monotonic() < deadline:
            threading.Event().wait(0.005)
        assert events == [
            ("tuning", {"tuned": 1}),
            ("compiling", {"graphs": 1}),
            ("tuning", {"tuned": 2}),
            ("compiling", {"graphs": 1}),
        ]
        callback_handler.run_end_callbacks(None)

        cancelled = True
        deadline = jobs.time.monotonic() + 1.0
        while not disabled and jobs.time.monotonic() < deadline:
            threading.Event().wait(0.005)

    assert disabled == [False]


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


def test_job_run_logs_params_models_prompts_and_outcome(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(store, "OUTPUTS", tmp_path)
    monkeypatch.setattr(
        jobs.worker_process,
        "generate",
        lambda _p, _r, _seeds=None: ([Image.new("RGB", (8, 8))], {"prediction": "v_prediction"}),
    )
    params = models.GenerateParams(
        architecture="sdxl",
        components={"checkpoint": "model.safetensors"},
        loras=[schemas.LoraRef(file="style.safetensors", weight=0.75)],
        prompt="貓咪\n陽光",
        negative_prompt="blurry",
        width=512,
        height=768,
        steps=12,
        cfg=5.5,
        sampler="Euler",
        scheduler="Karras",
        seed=42,
        clip_skip=2,
        prediction="auto",
    )
    job = jobs.Job(id="jlog", params=params, total_steps=12)
    with caplog.at_level("INFO", logger=jobs.log.name):
        asyncio.run(jobs._run_job(job))

    assert job.status == "done" and len(job.images) == 1
    messages = "\n".join(r.getMessage() for r in caplog.records)
    assert "arch=sdxl, size=512x768, steps=12, cfg=5.5, sampler=Euler, scheduler=Karras, seed=42" in messages
    assert "clip_skip=2" in messages and "prediction=auto" in messages
    assert "checkpoint=model.safetensors | loras: style.safetensors (0.75)" in messages
    assert "prompt: '貓咪\\n陽光'" in messages
    assert "negative_prompt: 'blurry'" in messages
    assert f"image {job.images[0].id}, prediction=v_prediction" in messages


@pytest.mark.parametrize(("shift", "steps"), [(5.0, 150), (10.0, 100)])
def test_flow_ersde_beta_high_shift_and_steps_stays_finite(shift: float, steps: int):
    sched = schedulers.make_shifted_flow_scheduler("ER SDE", "Beta", shift, torch.Generator().manual_seed(0))
    sched.set_timesteps(steps)
    latents = torch.randn(1, 4, 8, 8, generator=torch.Generator().manual_seed(0))
    for t in sched.timesteps:
        latents = sched.step(torch.randn_like(latents), t, latents).prev_sample
    assert torch.isfinite(latents).all()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("sampler", ["DEIS", "UniPC"])
def test_flow_samplers_keep_precision_on_half_latents(sampler: str, dtype: torch.dtype):
    def sample(dtype: torch.dtype) -> torch.Tensor:
        sched = schedulers.make_shifted_flow_scheduler(sampler, "Exponential", 3.16)
        retrieve_timesteps(sched, sigmas=np.linspace(1.0, 1 / 28, 28))
        latents = torch.randn(1, 4, 32, 32, generator=torch.Generator().manual_seed(0)).to(dtype)
        for t in sched.timesteps:
            sigma = t.item() / 1000
            x = latents.float()
            x0 = (1 - sigma) * 0.25 / ((1 - sigma) ** 2 * 0.25 + sigma**2) * x  # exact for x0 ~ N(0, 0.5^2)
            latents = sched.step(((x - x0) / sigma).to(dtype), t, latents, return_dict=False)[0]
            assert latents.dtype == dtype
        return latents.float()

    assert (sample(dtype) - sample(torch.float32)).square().mean().sqrt() < 0.01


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
    monkeypatch.setattr(torch.cuda.tunable, "is_enabled", lambda: False)
    monkeypatch.setattr(engine, "_triton_available", lambda _s=None: False)
    monkeypatch.setattr(
        settings,
        "load",
        lambda: settings.SystemSettings(
            device_index=(i := current_idx[0]),
            compute_dtype=precisions[i],
            vae_dtype=precisions[i],
            tunable_op=True,
            cpu_rng=False,
        ),
    )
    monkeypatch.setattr(torch.accelerator, "device_index", lambda _idx: contextlib.nullcontext())
    monkeypatch.setattr(
        engine,
        "_tunable_op",
        lambda enabled, p, _cancelled: seen.update({"tunable": enabled}) or contextlib.nullcontext(),
    )
    monkeypatch.setattr(engine, "free_memory", lambda: None)
    monkeypatch.setattr(engine, "_pipe", None)
    monkeypatch.setattr(engine, "_loaded_key", None)
    monkeypatch.setattr(models, "resolve_components", lambda *_a, **_k: {})
    monkeypatch.setattr(hf_downloads, "ensure_tokenizers", lambda *_a, **_k: None)

    def fake_ensure_components(*_a, **_k):
        current_idx[0] = 1  # user changes GPU and precision during model download
        return {}

    class FakeRunner:
        def __init__(self, device: str):
            self.pipe = SimpleNamespace()
            self.device = device

        def generate(self, p, on_step, cancelled, rng_device=None, **_kw):
            seen["rng_device"] = rng_device
            return [Image.new("RGB", (8, 8))], {}

    def fake_load_pipeline(_arch, spec):
        seen["load_dtype"] = spec.dtype
        seen["load_device"] = spec.device
        seen["load_inference_mode"] = torch.is_inference_mode_enabled()
        return FakeRunner(spec.device)

    monkeypatch.setattr(hf_downloads, "ensure_components", fake_ensure_components)
    monkeypatch.setattr(pipelines, "load_pipeline", fake_load_pipeline)
    monkeypatch.setattr(
        engine.preview,
        "decoder",
        lambda _arch, dev, dt, _status=None: seen.update({"preview_device": dev, "preview_dtype": dt}) or None,
    )

    p = engine.GenerateParams(architecture="sdxl", prompt="cat", steps=1, seed=1)
    _images, meta = engine.generate(p, _reporter(), settings.load())

    assert meta == {"cpu_offload": "model"}
    assert seen == {
        "load_dtype": torch.float16,
        "load_device": "cuda:0",
        "load_inference_mode": True,
        "preview_device": "cuda:0",
        "preview_dtype": torch.float16,
        "tunable": True,
        "rng_device": "cuda:0",
    }


def test_previews_are_the_predicted_clean_latents():
    """Decoding the stepped latents instead showed noise until the last steps."""
    gen = torch.Generator().manual_seed(0)
    x0 = torch.randn(1, 4, 16, 16, generator=gen)
    noise = torch.randn(1, 4, 16, 16, generator=gen)

    for name in architectures.FLOW_SAMPLERS:
        sched = schedulers.make_shifted_flow_scheduler(name, "Simple", 5.0, torch.Generator().manual_seed(1))
        previews: list[torch.Tensor] = []
        with runtime.track_scheduler_steps(sched, lambda _: None, lambda: False, on_latents=previews.append):
            retrieve_timesteps(sched, sigmas=np.linspace(1.0, 0.1, 10))
            latents = noise
            for t in sched.timesteps:
                latents = sched.step((latents - x0) / (t / 1000), t, latents, return_dict=False)[0]
        assert len(previews) == len(sched.timesteps), name
        assert all(torch.allclose(p, x0, atol=1e-3) for p in previews), name

    cases = [
        (name, schedule, False) for name, schedules in architectures.SDXL_SAMPLERS.items() for schedule in schedules
    ]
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
            return [Image.new("RGB", (8, 8))], {}

    monkeypatch.setattr(engine, "_load", lambda *_a, **_k: FakeRunner())
    monkeypatch.setattr(settings, "load", lambda: settings.SystemSettings())
    monkeypatch.setattr(
        engine.preview, "decoder", lambda *_a, **_k: lambda _latents: (_ for _ in ()).throw(RuntimeError("oom"))
    )

    imgs, meta = engine._generate(
        engine.GenerateParams(architecture="sdxl", prompt="cat", steps=1, seed=1),
        _reporter(),
        settings.SystemSettings(),
    )
    assert len(imgs) == 1 and imgs[0].size == (8, 8) and meta == {"cpu_offload": "model"}
    assert "preview failed" in caplog.text


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an NVIDIA or AMD GPU")
def test_int8_attention_setting_applies_to_the_next_image(monkeypatch):
    if not ck.int8_attention_is_available(torch.device("cuda")):
        pytest.skip("needs a GPU with INT8 attention")
    torch.manual_seed(0)
    q, k, v = torch.randn(3, 2, 4, 256, 64, device="cuda", dtype=torch.bfloat16)
    mask = torch.rand(2, 1, 1, 256, device="cuda") > 0.3
    exact = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    seen = []
    attention = lambda: kitchen.attention(q, k, v, mask)
    compiled = torch.compile(attention, backend="eager", fullgraph=True)

    class FakeRunner:
        pipe = SimpleNamespace()
        device = "cuda"

        def generate(self, *_a, **_k):
            seen.append(attention())
            assert torch.equal(compiled(), seen[-1])
            return [Image.new("RGB", (8, 8))], {}

    monkeypatch.setattr(engine, "_load", lambda *_a, **_k: FakeRunner())
    monkeypatch.setattr(engine.preview, "decoder", lambda *_a, **_k: None)
    for on in (True, False):
        engine._generate(
            engine.GenerateParams(architecture="sdxl", prompt="cat", steps=1, seed=1),
            _reporter(),
            settings.SystemSettings(int8_attention=on),
        )
    assert not torch.equal(seen[0], exact)
    torch.testing.assert_close(seen[0], exact, rtol=0, atol=0.1)
    torch.testing.assert_close(seen[1], exact)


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
            return [Image.new("RGB", (8, 8))], {}

    published: list[list[str]] = []
    monkeypatch.setattr(torch, "Event", FakeEvent)
    monkeypatch.setattr(engine, "_load", lambda *_a, **_k: FakeRunner())
    monkeypatch.setattr(settings, "load", lambda: settings.SystemSettings())
    monkeypatch.setattr(engine.preview, "decoder", lambda *_a, **_k: lambda latents: latents)
    monkeypatch.setattr(engine.preview, "to_data_urls", lambda _images: ["data:"])

    engine._generate(
        engine.GenerateParams(architecture="sdxl", prompt="cat", steps=1, seed=1),
        _reporter(cancelled=lambda: cancel[0], previews=published.append),
        settings.SystemSettings(),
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
            return [Image.new("RGB", (8, 8))], {}

    monkeypatch.setattr(engine, "_load", lambda *_a, **_k: FakeRunner())
    monkeypatch.setattr(settings, "load", lambda: settings.SystemSettings())
    monkeypatch.setattr(engine.preview, "decoder", lambda *_a, **_k: lambda latents: latents)

    engine._generate(
        engine.GenerateParams(architecture="sdxl", prompt="cat", steps=1, seed=1),
        _reporter(previews=lambda _urls: published.set()),
        settings.SystemSettings(),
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


def test_sdxl_kv_cache_zero_copy_folding_matches_repeated_kv():
    from diffusers.models.attention_processor import Attention

    torch.manual_seed(0)
    attn = Attention(query_dim=16, cross_attention_dim=12, heads=2, dim_head=8).eval()
    attn.set_processor(sdxl._SDXLAttnProcessor(0))
    # c=2 guidance branches, batch_size=3 images per branch -> 6 queries sharing 2 K/V entries
    hidden = torch.randn(6, 5, 16)
    kv_input = torch.randn(2, 4, 12)
    kv_cache = sdxl._precompute_cross_attn_kv((attn,), kv_input)
    with torch.no_grad():
        actual = attn(hidden, encoder_hidden_states=kv_input.repeat_interleave(3, dim=0), kv_cache=kv_cache)
        expected = attn(hidden, encoder_hidden_states=kv_input.repeat_interleave(3, dim=0), kv_cache=None)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def test_sdxl_dpmpp_sde_batch_seeds_match_single_runs():
    def run(seeds: list[int]) -> torch.Tensor:
        sched = sdxl._make_scheduler("DPM++ SDE", "Automatic", False, seeds)
        sched.set_timesteps(3)
        gens = pipelines.runtime.make_generators(seeds, "cpu")
        x = pipelines.runtime.async_randn_tensor((len(seeds), 4, 4, 4), gens, "cpu", torch.float32)
        for t in sched.timesteps:
            model_out = torch.zeros_like(x)
            x = sched.step(model_out, t, x).prev_sample
        return x

    batched = run([1, 2])
    single_1 = run([1])
    single_2 = run([2])
    torch.testing.assert_close(batched[0:1], single_1, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(batched[1:2], single_2, atol=1e-6, rtol=1e-6)


def test_sdxl_denoiser_dtype_and_mixed_vae_decode(monkeypatch, tmp_path):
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

    monkeypatch.setattr(sdxl.CLIPTokenizer, "from_pretrained", lambda *_a, **_k: None)
    vae = AutoencoderKL(block_out_channels=(8, 8), norm_num_groups=8, sample_size=16).to(torch.bfloat16).eval()
    unet = torch.nn.Module()
    unet.config = SimpleNamespace(sample_size=16)
    unet.dtype = torch.bfloat16
    unet.time_proj = unet.time_embedding = torch.nn.Identity()
    runner = sdxl._build_pipeline(unet, None, None, vae, pipelines.LoadSpec({}, tmp_path, None, None, "cpu"), False)
    for dtype in (torch.bfloat16, torch.float32):  # diffusers upcasts an fp16 VAE after it is wrapped
        with torch.no_grad():
            out = runner.pipe.vae.to(dtype).decode(torch.randn(1, 4, 4, 4, dtype=torch.float16), return_dict=False)[0]
        assert out.dtype == dtype
        assert torch.isfinite(out).all()
