import contextlib
import json
from types import SimpleNamespace

import pytest
import torch
from diffusers import (
    DPMSolverMultistepScheduler,
    EulerAncestralDiscreteScheduler,
    EulerDiscreteScheduler,
    HeunDiscreteScheduler,
)
from PIL import Image

from better_diffusion_ui import engine, jobs, main, model_downloads, models, pipelines, settings, store
from better_diffusion_ui.pipelines import anima, common, moss_image, sdxl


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
    pipelines.set_vae_tiling(vae, 512)
    assert vae.use_tiling
    assert (vae.tile_sample_min_size, vae.tile_latent_min_size) == (512, 64)
    pipelines.set_vae_tiling(vae, None)
    assert not vae.use_tiling

    qwen = AutoencoderKLQwenImage(base_dim=8, z_dim=4, dim_mult=[1, 1, 1, 1], num_res_blocks=1)
    pipelines.set_vae_tiling(qwen, 512)
    assert qwen.use_tiling
    assert (qwen.tile_sample_min_height, qwen.tile_sample_stride_width) == (512, 384)


def test_anima_offload_and_runner_cleanup():
    class CompositeModule(torch.nn.Sequential):
        @property
        def dtype(self) -> torch.dtype:
            return next(self.parameters()).dtype

    def make_pipe():
        pipe = anima.AnimaAutoBlocks().init_pipeline()
        pipe.update_components(
            text_encoder=CompositeModule(torch.nn.Linear(2, 2)),
            text_conditioner=CompositeModule(torch.nn.Linear(2, 2)),
            transformer=CompositeModule(torch.nn.Linear(2, 2)),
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

    off_pipe = make_pipe()
    off_hooks = anima._apply_offload(off_pipe, "cpu", "off")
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
    runner = anima.AnimaRunner(DummyAnimaPipe(), "cpu", offload_hooks=fake_hooks)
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
    monkeypatch.setattr(sdxl, "_encode_chunked_prompts", lambda *a, **k: {})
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
    monkeypatch.setattr(engine, "_device", lambda: "cuda")
    monkeypatch.setattr(engine, "_dtype", lambda: torch.float16)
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

    def fake_load_pipeline(arch, _paths, _cfg, _dtype, _device, cpu_offload="off"):
        loads.append((arch, cpu_offload))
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

    settings.save(settings.SystemSettings(cpu_offload="model"))
    third = engine._load(params)
    assert third is not first
    assert loads == [("sdxl", "off"), ("sdxl", "model")]

    settings.save(settings.SystemSettings(cpu_offload="sequential"))
    fourth = engine._load(params)
    assert fourth is not third
    assert loads == [("sdxl", "off"), ("sdxl", "model"), ("sdxl", "sequential")]

    compiled: list[object] = []
    monkeypatch.setattr(pipelines, "compile_denoiser", compiled.append)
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


def test_step_tracker_first_order_dedup_and_higher_order():
    # Standard 1st-order scheduler
    steps: list[int] = []
    totals: list[int] = []
    statuses: list[str] = []
    tracker = common.StepTracker(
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
    dedup_tracker = common.StepTracker(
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
    ho_tracker = common.StepTracker(
        3, ho_steps.append, on_status=ho_statuses.append, on_total_steps=ho_totals.append
    )
    ho_sched = HeunDiscreteScheduler()
    ho_sched.set_timesteps(3)
    for _ in ho_sched.timesteps:
        ho_tracker.step_end(ho_sched)
    assert ho_steps == [1, 2, 3]
    assert ho_totals == [3]
    assert ho_statuses == ["Decoding image…"]


def test_sdxl_runner_progress_and_interrupt(monkeypatch):
    monkeypatch.setattr(sdxl, "_encode_chunked_prompts", lambda *a, **k: {})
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
    assert statuses == ["Decoding image…"]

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
    assert cancel_statuses == []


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
            self.unet = SimpleNamespace(config=SimpleNamespace(time_cond_proj_dim=None))
            self.scheduler = SimpleNamespace(order=1, timesteps=[1000])
            self.last_kwargs: dict[str, object] | None = None

        def __call__(self, **kwargs):
            self.last_kwargs = kwargs
            return SimpleNamespace(images=[Image.new("RGB", (8, 8))])

    return _DummySDXLEncoderPipe()


def test_sdxl_chunked_prompts_short_parity_and_long_chunks():
    pipe = _make_tiny_sdxl_pipe()
    recorded: list[tuple[str, torch.Tensor]] = []
    pipe.text_encoder.register_forward_pre_hook(
        lambda _m, args: recorded.append(("text_encoder", args[0].detach().clone()))
    )
    pipe.text_encoder_2.register_forward_pre_hook(
        lambda _m, args: recorded.append(("text_encoder_2", args[0].detach().clone()))
    )

    # 1. Short prompt parity with direct single-chunk CLIP encoding
    short_pos = "1 2 3 4 5"
    short_neg = "6 7 8"
    short_out = sdxl._encode_chunked_prompts(pipe, short_pos, short_neg, do_cfg=True)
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

    # Inspect the first long call's recorded token tensors (4 rows: 2 pos chunks + 2 neg chunks)
    first_l_ids = recorded[0][1]
    first_g_ids = recorded[1][1]
    assert recorded[0][0] == "text_encoder"
    assert recorded[1][0] == "text_encoder_2"
    assert first_l_ids.shape == (4, 77)
    assert first_g_ids.shape == (4, 77)
    # Chunk 2 of 100 tokens has 25 body tokens + BOS + EOS = 27 tokens -> padded from index 27 onward
    assert torch.all(first_l_ids[1, 27:] == 63)
    assert torch.all(first_g_ids[1, 27:] == 0)


def test_sdxl_chunked_prompts_alignment_zero_neg_and_cfg():
    pipe = _make_tiny_sdxl_pipe(force_zeros=True)
    recorded_batches: list[tuple[str, int]] = []
    pipe.text_encoder.register_forward_pre_hook(
        lambda _m, args: recorded_batches.append(("text_encoder", args[0].shape[0]))
    )
    pipe.text_encoder_2.register_forward_pre_hook(
        lambda _m, args: recorded_batches.append(("text_encoder_2", args[0].shape[0]))
    )

    long_text = " ".join(str((i % 50) + 1) for i in range(100))
    short_text = "1 2 3"

    # Long positive + short negative -> aligned to 2 chunks (154)
    out_lp_sn = sdxl._encode_chunked_prompts(pipe, long_text, short_text, do_cfg=True)
    assert out_lp_sn["prompt_embeds"].shape == out_lp_sn["negative_prompt_embeds"].shape == (1, 154, 40)

    # Short positive + long negative -> aligned to 2 chunks (154)
    out_sp_ln = sdxl._encode_chunked_prompts(pipe, short_text, long_text, do_cfg=True)
    assert out_sp_ln["prompt_embeds"].shape == out_sp_ln["negative_prompt_embeds"].shape == (1, 154, 40)

    # Empty negative with force_zeros_for_empty_prompt=True -> zero tensors without negative forward batch
    recorded_batches.clear()
    out_zero = sdxl._encode_chunked_prompts(pipe, long_text, "", do_cfg=True)
    assert recorded_batches == [("text_encoder", 2), ("text_encoder_2", 2)]
    assert out_zero["negative_prompt_embeds"].shape == (1, 154, 40)
    assert out_zero["negative_pooled_prompt_embeds"].shape == (1, 24)
    assert torch.count_nonzero(out_zero["negative_prompt_embeds"]) == 0
    assert torch.count_nonzero(out_zero["negative_pooled_prompt_embeds"]) == 0

    # Empty negative with force_zeros_for_empty_prompt=False encodes empty chunks instead of zeroing
    pipe_no_zero = _make_tiny_sdxl_pipe(force_zeros=False)
    out_no_zero = sdxl._encode_chunked_prompts(pipe_no_zero, short_text, "", do_cfg=True)
    assert torch.count_nonzero(out_no_zero["negative_prompt_embeds"]) > 0

    # do_cfg=False omits negative embeddings
    out_no_cfg = sdxl._encode_chunked_prompts(pipe, long_text, short_text, do_cfg=False)
    assert set(out_no_cfg.keys()) == {"prompt_embeds", "pooled_prompt_embeds"}


def test_sdxl_runner_uses_chunked_embeddings_in_offload_order():
    pipe = _make_tiny_sdxl_pipe()
    order: list[str] = []
    pipe.text_encoder.register_forward_pre_hook(lambda _m, _args: order.append("text_encoder"))
    pipe.text_encoder_2.register_forward_pre_hook(lambda _m, _args: order.append("text_encoder_2"))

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

    assert order == ["text_encoder", "text_encoder_2"]
    assert pipe.last_kwargs is not None
    assert "prompt" not in pipe.last_kwargs
    assert "negative_prompt" not in pipe.last_kwargs
    assert pipe.last_kwargs["prompt_embeds"].shape == (1, 154, 40)
    assert pipe.last_kwargs["negative_prompt_embeds"].shape == (1, 154, 40)
    assert pipe.last_kwargs["pooled_prompt_embeds"].shape == (1, 24)
    assert pipe.last_kwargs["negative_pooled_prompt_embeds"].shape == (1, 24)

    order.clear()
    params_nocfg = params_cfg.model_copy(update={"cfg": 1.0})
    runner.generate(params_nocfg, on_step=lambda _: None, cancelled=lambda: False)
    assert order == ["text_encoder", "text_encoder_2"]
    assert "prompt" not in pipe.last_kwargs
    assert "negative_prompt" not in pipe.last_kwargs
    assert "negative_prompt_embeds" not in pipe.last_kwargs
    assert "negative_pooled_prompt_embeds" not in pipe.last_kwargs


def test_sdxl_sampler_selection_and_switching(monkeypatch):
    monkeypatch.setattr(sdxl, "_encode_chunked_prompts", lambda *a, **k: {})

    assert isinstance(sdxl._make_scheduler("Euler a"), EulerAncestralDiscreteScheduler)
    assert isinstance(sdxl._make_scheduler("Euler"), EulerDiscreteScheduler)
    dpm = sdxl._make_scheduler("DPM++ 2M Karras")
    assert isinstance(dpm, DPMSolverMultistepScheduler)
    assert dpm.config.algorithm_type == "dpmsolver++"
    assert dpm.config.solver_order == 2
    assert dpm.config.use_karras_sigmas is True
    with pytest.raises(ValueError, match="Unsupported SDXL sampler"):
        sdxl._make_scheduler("DDIM")

    initial_scheduler = sdxl._make_scheduler("Euler a")

    class _DummyPipe:
        def __init__(self) -> None:
            self.unet = SimpleNamespace(config=SimpleNamespace(time_cond_proj_dim=None))
            self.scheduler = initial_scheduler

        def __call__(self, **kwargs):
            return SimpleNamespace(images=[Image.new("RGB", (8, 8))])

    pipe = _DummyPipe()
    runner = sdxl.SDXLRunner(pipe, "cpu")
    base = engine.GenerateParams(
        architecture="sdxl",
        components={"checkpoint": "sdxl.safetensors"},
        prompt="cat",
        steps=2,
        seed=1,
    )

    _, used = runner.generate(base, on_step=lambda _: None, cancelled=lambda: False)
    assert used == "Euler a"
    assert pipe.scheduler is initial_scheduler

    _, used = runner.generate(
        base.model_copy(update={"sampler": "Euler"}), on_step=lambda _: None, cancelled=lambda: False
    )
    assert used == "Euler"
    euler_sched = pipe.scheduler
    assert isinstance(euler_sched, EulerDiscreteScheduler)

    _, used = runner.generate(
        base.model_copy(update={"sampler": "Euler"}), on_step=lambda _: None, cancelled=lambda: False
    )
    assert used == "Euler"
    assert pipe.scheduler is euler_sched

    _, used = runner.generate(
        base.model_copy(update={"sampler": "DPM++ 2M Karras"}),
        on_step=lambda _: None,
        cancelled=lambda: False,
    )
    assert used == "DPM++ 2M Karras"
    assert isinstance(pipe.scheduler, DPMSolverMultistepScheduler)
    assert pipe.scheduler.config.use_karras_sigmas is True

    _, used = runner.generate(base, on_step=lambda _: None, cancelled=lambda: False)
    assert used == "Euler a"
    assert isinstance(pipe.scheduler, EulerAncestralDiscreteScheduler)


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


def test_cli_ignores_unknown_args(monkeypatch):
    from better_diffusion_ui import cli

    served: list[tuple[str, int]] = []
    monkeypatch.setattr(main, "serve", lambda host, port: served.append((host, port)))
    monkeypatch.setattr(
        main.engine,
        "device_info",
        lambda: engine.DeviceInfo(torch="2.15.0", cuda=None, hip=None, xpu=None, gpu=None),
    )

    cli.run(["--gpu", "amd", "--host", "0.0.0.0", "--port", "9000"])
    assert served == [("0.0.0.0", 9000)]
