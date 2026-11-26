import contextlib
import json
from types import SimpleNamespace

import pytest
import torch
from diffusers import EulerDiscreteScheduler, HeunDiscreteScheduler
from PIL import Image

from better_diffusion_ui import engine, jobs, main, model_downloads, model_loaders, settings, store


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

    settings_path.write_text('{"cpu_offload": "model"}', encoding="utf-8")
    assert settings.load().vae_tile_size == 512  # old settings files get the new default

    settings.save(settings.SystemSettings(vae_tiling=False, vae_tile_size=256))
    assert settings.load() == settings.SystemSettings(vae_tiling=False, vae_tile_size=256)


def test_set_vae_tiling():
    from diffusers import AutoencoderKL, AutoencoderKLQwenImage

    vae = AutoencoderKL(block_out_channels=(8, 8, 8, 8), norm_num_groups=8, sample_size=1024)
    model_loaders.set_vae_tiling(vae, 512)
    assert vae.use_tiling
    assert (vae.tile_sample_min_size, vae.tile_latent_min_size) == (512, 64)
    model_loaders.set_vae_tiling(vae, None)
    assert not vae.use_tiling

    qwen = AutoencoderKLQwenImage(base_dim=8, z_dim=4, dim_mult=[1, 1, 1, 1], num_res_blocks=1)
    model_loaders.set_vae_tiling(qwen, 512)
    assert qwen.use_tiling
    assert (qwen.tile_sample_min_height, qwen.tile_sample_stride_width) == (512, 384)

    with pytest.raises(ValueError):
        settings.SystemSettings(vae_tile_size=500)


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

    compiled: list[object] = []
    monkeypatch.setattr(model_loaders, "compile_denoiser", compiled.append)
    settings.save(settings.SystemSettings(cpu_offload="sequential", torch_compile=True))
    fifth = engine._load(params)
    assert fifth is not fourth
    assert compiled == [fifth]
    assert engine._load(params) is fifth


def test_tunable_op_tunes_once_per_model_and_size(monkeypatch):
    calls: list[tuple[str, bool]] = []
    tunable = torch.cuda.tunable
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    for name in ("enable", "tuning_enable", "wildcard_fallback_enable"):
        monkeypatch.setattr(tunable, name, lambda v, name=name: calls.append((name, v)))
    monkeypatch.setattr(tunable, "set_filename", lambda *_a, **_k: None)
    monkeypatch.setattr(tunable, "dynamic_dims_mask", lambda **kw: kw)
    monkeypatch.setattr(engine, "_tuned", set())
    monkeypatch.setattr(engine, "_loaded_key", ("sdxl",))

    p = engine.GenerateParams(prompt="cat")
    assert engine._tunable_op(True, p) == {"M": True}
    assert ("tuning_enable", True) in calls
    calls.clear()
    engine._tunable_op(True, p.model_copy(update={"prompt": "a much longer prompt"}))
    assert ("tuning_enable", False) in calls
    calls.clear()
    engine._tunable_op(True, p.model_copy(update={"width": 768}))
    assert ("tuning_enable", True) in calls
    calls.clear()
    assert isinstance(engine._tunable_op(False, p), contextlib.nullcontext)
    assert calls == [("enable", False)]


def test_compile_denoiser():
    class Runner:
        def __init__(self):
            self.pipe = type("Pipe", (), {})()
            self.pipe.transformer = torch.nn.Linear(2, 2)
            self.pipe.vae = torch.nn.Linear(2, 2)

    runner = Runner()
    model_loaders.compile_denoiser(runner)
    assert runner.pipe.transformer._compiled_call_impl is not None
    assert runner.pipe.vae._compiled_call_impl is None


def test_sync_device(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: calls.append("cuda"))
    monkeypatch.setattr(torch.xpu, "is_available", lambda: True)
    monkeypatch.setattr(torch.xpu, "synchronize", lambda: calls.append("xpu"), raising=False)

    model_loaders.sync_device(None)
    model_loaders.sync_device("cpu")
    model_loaders.sync_device(torch.device("cpu"))
    assert calls == []

    model_loaders.sync_device("cuda")
    model_loaders.sync_device("cuda:0")
    model_loaders.sync_device("xpu")
    assert calls == ["cuda", "cuda", "xpu"]

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.xpu, "is_available", lambda: False)
    model_loaders.sync_device("cuda")
    model_loaders.sync_device("xpu")
    assert calls == ["cuda", "cuda", "xpu"]


def test_step_tracker_first_order_dedup_and_higher_order():
    # Standard 1st-order scheduler
    steps: list[int] = []
    totals: list[int] = []
    statuses: list[str] = []
    tracker = model_loaders.StepTracker(
        3, steps.append, on_status=statuses.append, on_total_steps=totals.append
    )
    sched = EulerDiscreteScheduler()
    sched.set_timesteps(3)
    for _ in sched.timesteps:
        tracker.step_end(sched)
    assert steps == [1, 2, 3]
    assert totals == [3]
    assert statuses == ["Decoding image…"]

    # Deduplicated 1st-order scheduler (len(timesteps) < expected_steps, e.g. MOSSImageScheduler)
    dedup_steps: list[int] = []
    dedup_totals: list[int] = []
    dedup_statuses: list[str] = []
    dedup_tracker = model_loaders.StepTracker(
        5, dedup_steps.append, on_status=dedup_statuses.append, on_total_steps=dedup_totals.append
    )
    dedup_sched = SimpleNamespace(timesteps=[999, 700, 300], order=1)
    for _ in range(3):
        dedup_tracker.step_end(dedup_sched)
    assert dedup_steps == [1, 2, 3]
    assert dedup_totals == [3]
    assert dedup_statuses == ["Decoding image…"]

    # 2nd-order scheduler (e.g. Heun: 5 callbacks for 3 requested steps)
    ho_steps: list[int] = []
    ho_totals: list[int] = []
    ho_statuses: list[str] = []
    ho_tracker = model_loaders.StepTracker(
        3, ho_steps.append, on_status=ho_statuses.append, on_total_steps=ho_totals.append
    )
    ho_sched = HeunDiscreteScheduler()
    ho_sched.set_timesteps(3)
    for _ in ho_sched.timesteps:
        ho_tracker.step_end(ho_sched)
    assert ho_steps == [1, 2, 3]
    assert ho_totals == [3]
    assert ho_statuses == ["Decoding image…"]


def test_engine_generate_sdxl_syncs_and_interrupts(monkeypatch):
    events: list[tuple[str, object]] = []

    class DummyScheduler:
        order = 1
        timesteps = [1000, 500, 100]

    class DummySDXLPipe:
        def __init__(self):
            self.scheduler = DummyScheduler()
            self._interrupt = False
            self.completed_iters = 0

        def __call__(self, **kwargs):
            cb = kwargs["callback_on_step_end"]
            for i, t in enumerate(self.scheduler.timesteps):
                if self._interrupt:
                    break
                self.completed_iters += 1
                cb(self, i, t, {"latents": None})
            return SimpleNamespace(images=[Image.new("RGB", (8, 8))])

    pipe = DummySDXLPipe()
    monkeypatch.setattr(engine, "_load", lambda p, on_status=None, cancelled=None: pipe)
    monkeypatch.setattr(engine, "_device", lambda: "cpu")
    monkeypatch.setattr(
        model_loaders, "sync_device", lambda dev: events.append(("sync", dev))
    )

    params = engine.GenerateParams(
        architecture="sdxl",
        components={"checkpoint": "sdxl.safetensors"},
        prompt="cat",
        steps=3,
        seed=1,
    )
    engine.generate(
        params,
        on_step=lambda s: events.append(("step", s)),
        cancelled=lambda: False,
        on_status=lambda m: events.append(("status", m)),
        on_total_steps=lambda t: events.append(("total", t)),
    )
    assert events == [
        ("status", "Preparing…"),
        ("sync", "cpu"),
        ("total", 3),
        ("step", 1),
        ("sync", "cpu"),
        ("step", 2),
        ("sync", "cpu"),
        ("step", 3),
        ("status", "Decoding image…"),
    ]

    # Cancellation during step 2 sets _interrupt and skips step 2 reporting / decoding status
    pipe2 = DummySDXLPipe()
    cancel_events: list[tuple[str, object]] = []
    cancel_flag = False

    def on_step_cancel(s: int) -> None:
        nonlocal cancel_flag
        cancel_events.append(("step", s))
        if s == 1:
            cancel_flag = True

    monkeypatch.setattr(engine, "_load", lambda p, on_status=None, cancelled=None: pipe2)
    monkeypatch.setattr(
        model_loaders, "sync_device", lambda dev: cancel_events.append(("sync", dev))
    )
    engine.generate(
        params,
        on_step=on_step_cancel,
        cancelled=lambda: cancel_flag,
        on_status=lambda m: cancel_events.append(("status", m)),
    )
    assert pipe2._interrupt is True
    assert pipe2.completed_iters == 2
    assert cancel_events == [
        ("status", "Preparing…"),
        ("sync", "cpu"),
        ("step", 1),
        ("sync", "cpu"),
    ]


def _run_sync(coro):
    try:
        coro.send(None)
    except StopIteration as exc:
        return exc.value
    finally:
        coro.close()
    raise AssertionError("coroutine suspended unexpectedly")


def test_job_events_emits_final_status_during_yield(monkeypatch):
    params = engine.GenerateParams(
        architecture="sdxl",
        components={"checkpoint": "sdxl.safetensors"},
        prompt="cat",
        steps=3,
        seed=1,
    )
    job = jobs.Job(id="sse-race-test", params=params, status="running", step=1, total_steps=3)
    monkeypatch.setitem(jobs.jobs, job.id, job)

    async def _noop(_):
        return None

    monkeypatch.setattr(main.asyncio, "sleep", _noop)

    resp = _run_sync(main.job_events(job.id))
    it = resp.body_iterator

    first = _run_sync(it.__anext__())
    first_payload = json.loads(first.removeprefix("data: ").strip())
    assert first_payload["status"] == "running"
    assert first_payload["step"] == 1

    # Transition to a final status while stream() is suspended at `yield`
    job.step = 3
    job.message = None
    job.status = "done"

    second = _run_sync(it.__anext__())
    second_payload = json.loads(second.removeprefix("data: ").strip())
    assert second_payload["status"] == "done"
    assert second_payload["step"] == 3

    with pytest.raises(StopAsyncIteration):
        _run_sync(it.__anext__())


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
            assert self.message is None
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

    def _fake_generate(p, on_step, cancelled, on_status, on_total_steps, on_preview):
        if p.seed == 1:
            on_status("working…")
            assert job_ok.message == "working…"
            on_total_steps(3)
            assert job_ok.total_steps == 3
            on_step(3)
            assert job_ok.step == 3
            assert job_ok.message is None
            on_preview("data:image/jpeg;base64,AA==")
            assert job_ok.preview == "data:image/jpeg;base64,AA=="
            return Image.new("RGB", (8, 8)), "FakeSampler"
        if p.seed == 2:
            on_status("Decoding image…")
            job_cancel.cancel = True
            return Image.new("RGB", (8, 8)), "FakeSampler"
        on_status("working…")
        raise RuntimeError("oom")

    def _fake_save(image, fields):
        nonlocal saved_meta
        save_calls.append(fields)
        assert job_ok.message == "Saving image…"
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

    monkeypatch.setattr(jobs.engine, "generate", _fake_generate)
    monkeypatch.setattr(jobs.store, "save", _fake_save)

    with pytest.raises(_StopWorker):
        _run_sync(jobs.worker())

    assert len(save_calls) == 1
    assert job_ok.status == "done"
    assert job_ok.message is None
    assert job_ok.image == saved_meta
    assert job_ok.step == 3
    assert job_ok.total_steps == 3
    assert job_ok.preview is None

    assert job_cancel.status == "cancelled"
    assert job_cancel.message is None
    assert job_cancel.image is None

    assert job_err.status == "error"
    assert job_err.message is None
    assert job_err.error == "RuntimeError: oom"
