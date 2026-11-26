import hashlib
from pathlib import Path

import pytest
import torch
from fastapi import HTTPException
from safetensors.torch import save_file
from transformers import CLIPTextConfig, CLIPTextModel, CLIPTextModelWithProjection

from better_diffusion_ui import engine, main, model_downloads, model_loaders, models


@pytest.fixture
def model_root(tmp_path, monkeypatch):
    monkeypatch.setattr(models, "MODELS", tmp_path)
    monkeypatch.setattr(models, "CONFIGS_DIR", tmp_path / "configs")
    return tmp_path


def test_catalog_layout_and_ignores_hidden_dirs(model_root):
    models.ensure_model_dirs()
    for folder in ("checkpoints", "diffusion_models", "text_encoders", "vae"):
        assert (model_root / folder).is_dir()
    for cfg in ("sdxl", "anima", "moss_image"):
        assert (model_root / "configs" / cfg).is_dir()

    (model_root / "checkpoints" / "sub").mkdir()
    (model_root / "checkpoints" / "sub" / "model_a.safetensors").write_bytes(b"ok")
    (model_root / "checkpoints" / ".hf_dl_partial").mkdir()
    (model_root / "checkpoints" / ".hf_dl_partial" / "temp.safetensors").write_bytes(b"tmp")
    (model_root / "checkpoints" / ".cache").mkdir()
    (model_root / "checkpoints" / ".cache" / "cached.safetensors").write_bytes(b"tmp")
    (model_root / "checkpoints" / "ignored.bin").write_bytes(b"no")
    (model_root / "checkpoints" / "ignored.ckpt").write_bytes(b"no")
    (model_root / "vae" / "my_vae.SAFETENSORS").write_bytes(b"ok")
    (model_root / "configs" / "custom_sdxl").mkdir()
    (model_root / "configs" / ".hidden").mkdir()

    cat = models.catalog()
    assert cat.files["checkpoints"] == ["sub/model_a.safetensors"]
    assert cat.files["vae"] == ["my_vae.SAFETENSORS"]
    assert cat.files["diffusion_models"] == []
    assert cat.configs == ["anima", "custom_sdxl", "moss_image", "sdxl"]


def test_rejects_unsafe_paths_and_invalid_params():
    for bad_path in (
        "",
        "   ",
        "/abs.safetensors",
        "C:\\abs.safetensors",
        "../escape.safetensors",
        "sub/../../escape.safetensors",
        "model.bin",
        "model.ckpt",
        "model.pt",
    ):
        with pytest.raises(ValueError):
            models.validate_safetensors_relpath(bad_path)

    for bad_cfg in ("", "..", ".", ".hidden", "../sdxl", "a/b", "a\\b", "C:sdxl"):
        with pytest.raises(ValueError):
            models.validate_config_name(bad_cfg)

    p = engine.GenerateParams(
        architecture="sdxl",
        components={"checkpoint": "sdxl.safetensors", "vae": "  "},
        prompt="cat",
    )
    assert p.components == {"checkpoint": "sdxl.safetensors"}
    assert p.model_summary() == "sdxl: sdxl.safetensors"

    with pytest.raises(ValueError, match="divisible by 16"):
        engine.GenerateParams(
            architecture="anima",
            components={
                "diffusion_model": "a.safetensors",
                "text_encoder": "b.safetensors",
                "vae": "c.safetensors",
            },
            width=1000,
            height=1024,
            prompt="cat",
        )


def test_resolve_components_and_create_job_validation(model_root):
    models.ensure_model_dirs()
    resolved = models.resolve_components(
        "sdxl",
        {"checkpoint": "sd_xl_base_1.0.safetensors"},
        allow_missing_defaults=True,
    )
    assert resolved["checkpoint"] == (model_root / "checkpoints" / "sd_xl_base_1.0.safetensors").resolve()

    for anima_model in (
        "anima-aesthetic-v1.1.safetensors",
        "anima-turbo-v1.1.safetensors",
        "anima-base-v1.0.safetensors",
    ):
        anima_resolved = models.resolve_components(
            "anima",
            {
                "diffusion_model": anima_model,
                "text_encoder": "qwen_3_06b_base.safetensors",
                "vae": "qwen_image_vae.safetensors",
            },
            allow_missing_defaults=True,
        )
        assert anima_resolved["diffusion_model"] == (
            model_root / "diffusion_models" / anima_model
        ).resolve()

    with pytest.raises(FileNotFoundError):
        models.resolve_components(
            "sdxl",
            {"checkpoint": "custom_missing.safetensors"},
            allow_missing_defaults=True,
        )

    for bad_components, pattern in (
        ({}, "missing required component"),
        ({"checkpoint": "a.safetensors", "text_encoder": "b.safetensors"}, "unknown component"),
    ):
        with pytest.raises(ValueError, match=pattern):
            models.resolve_components("sdxl", bad_components, allow_missing_defaults=True)
        bad_params = engine.GenerateParams(architecture="sdxl", components=bad_components, prompt="cat")
        with pytest.raises(HTTPException) as bad_exc:
            main.create_job(bad_params)
        assert bad_exc.value.status_code == 400

    params = engine.GenerateParams(
        architecture="sdxl",
        components={"checkpoint": "missing.safetensors"},
        prompt="a cat",
    )
    with pytest.raises(HTTPException) as exc:
        main.create_job(params)
    assert exc.value.status_code == 400
    assert "missing.safetensors" in exc.value.detail


def test_download_default_weight_staging_progress_and_cancel(model_root, monkeypatch):
    models.ensure_model_dirs()
    seen_calls: list[dict] = []

    def fake_hf_hub_download(**kwargs):
        seen_calls.append(kwargs)
        local_dir = Path(kwargs["local_dir"])
        cache_dir = local_dir / ".cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        (cache_dir / "download.incomplete").write_bytes(b"part")
        downloaded = local_dir / kwargs["filename"]
        downloaded.parent.mkdir(parents=True, exist_ok=True)
        payload = b"0123456789"
        bar = kwargs["tqdm_class"](unit="B", total=len(payload), initial=0)
        bar.update(4)
        bar.update(6)
        bar.close()
        downloaded.write_bytes(payload)
        return str(downloaded)

    monkeypatch.setattr(model_downloads, "hf_hub_download", fake_hf_hub_download)

    progress: list[tuple[int, int]] = []
    target = model_downloads.download_default_weight(
        "anima",
        "diffusion_model",
        filename="anima-aesthetic-v1.1.safetensors",
        on_progress=lambda done, total: progress.append((done, total)),
    )
    assert target == model_root / "diffusion_models" / "anima-aesthetic-v1.1.safetensors"
    assert target.read_bytes() == b"0123456789"
    assert progress == [(4, 10), (10, 10)]
    assert len(seen_calls) == 1
    assert seen_calls[0]["repo_id"] == "circlestone-labs/Anima"
    assert Path(seen_calls[0]["local_dir"]).name.startswith(".hf_dl_")
    assert not list((model_root / "diffusion_models").glob(".hf_dl_*"))

    # Existing target skips hf_hub_download completely
    model_downloads.download_default_weight(
        "anima", "diffusion_model", filename="anima-aesthetic-v1.1.safetensors"
    )
    assert len(seen_calls) == 1

    # Cancellation preserves hidden staging .incomplete cache for resume without exposing it in catalog
    checks = {"n": 0}

    def cancel_midway():
        checks["n"] += 1
        return checks["n"] >= 3

    with pytest.raises(InterruptedError):
        model_downloads.download_default_weight(
            "anima",
            "diffusion_model",
            filename="anima-turbo-v1.1.safetensors",
            cancelled=cancel_midway,
        )
    staging_dir = model_root / "diffusion_models" / ".hf_dl_anima-turbo-v1.1"
    turbo_target = model_root / "diffusion_models" / "anima-turbo-v1.1.safetensors"
    assert not turbo_target.exists()
    assert (staging_dir / ".cache" / "download.incomplete").is_file()
    assert models.catalog().files["diffusion_models"] == ["anima-aesthetic-v1.1.safetensors"]

    resumed = model_downloads.download_default_weight(
        "anima", "diffusion_model", filename="anima-turbo-v1.1.safetensors"
    )
    assert resumed == turbo_target
    assert resumed.read_bytes() == b"0123456789"
    assert not staging_dir.exists()


def test_ensure_config_pinned_revision_and_atomic_retry(model_root, monkeypatch):
    models.ensure_model_dirs()
    calls: list[dict] = []
    should_fail = {"flag": True}

    def fake_snapshot_download(**kwargs):
        calls.append(kwargs)
        local_dir = Path(kwargs["local_dir"])
        (local_dir / "model_index.json").write_text("{}")
        if should_fail["flag"]:
            raise RuntimeError("network drop before pipeline_moss_image.py")
        (local_dir / ".cache").mkdir()
        (local_dir / ".cache" / "lock").write_text("x")
        (local_dir / "pipeline_moss_image.py").write_text("# ok")

    monkeypatch.setattr(model_downloads, "snapshot_download", fake_snapshot_download)

    moss_arch = models.ARCHITECTURES["moss_image"]
    with pytest.raises(RuntimeError, match="network drop"):
        model_downloads.ensure_config(moss_arch, None)

    assert len(calls) == 1
    assert calls[0]["revision"] == models.MOSS_CONFIG_REVISION
    assert calls[0]["ignore_patterns"] == model_downloads.WEIGHT_IGNORE_PATTERNS
    assert not (model_root / "configs" / "moss_image" / "model_index.json").exists()
    assert not (model_root / "configs" / ".moss_image.part").exists()

    should_fail["flag"] = False
    cfg_dir = model_downloads.ensure_config(moss_arch, None)
    assert len(calls) == 2
    assert cfg_dir == model_root / "configs" / "moss_image"
    assert (cfg_dir / "pipeline_moss_image.py").is_file()
    assert not (cfg_dir / ".cache").exists()

    # Populated config folder is never overwritten or re-downloaded
    model_downloads.ensure_config(moss_arch, None)
    assert len(calls) == 2

    with pytest.raises(FileNotFoundError):
        model_downloads.ensure_config(moss_arch, "does_not_exist")


def test_import_moss_module_verifies_sha256_and_cleans_failed_import(tmp_path, monkeypatch):
    sentinel = tmp_path / "executed.txt"
    pipe_file = tmp_path / "pipeline_moss_image.py"
    pipe_file.write_text(f"from pathlib import Path\nPath({str(sentinel)!r}).write_text('ran')\n")

    with pytest.raises(ValueError, match="checksum mismatch"):
        model_loaders._import_moss_module(tmp_path)
    assert not sentinel.exists()

    pipe_file.write_text(
        f"from pathlib import Path\n"
        f"Path({str(sentinel)!r}).write_text('attempt')\n"
        f"raise RuntimeError('boom')\n"
    )
    digest = hashlib.sha256(pipe_file.read_bytes()).hexdigest()
    monkeypatch.setattr(models, "MOSS_PIPELINE_SHA256", digest)
    mod_name = f"better_diffusion_ui._dynamic_moss_{digest[:16]}"

    with pytest.raises(RuntimeError, match="boom"):
        model_loaders._import_moss_module(tmp_path)
    assert mod_name not in model_loaders.sys.modules
    assert sentinel.read_text() == "attempt"


def test_state_dict_adapters():
    raw_anima = {
        "model.diffusion_model.llm_adapter.embed.weight": torch.zeros(2, 2),
        "model.diffusion_model.llm_adapter.blocks.0.norm_self_attn.weight": torch.ones(2),
        "model.diffusion_model.blocks.0.self_attn.q_proj.weight": torch.zeros(2, 2),
        "model.diffusion_model.x_embedder.proj.1.weight": torch.zeros(2, 2),
        "model.diffusion_model.pos_embedder.seq": torch.zeros(2),
    }
    tx_sd, cond_sd = model_loaders.split_anima_diffusion_state_dict(raw_anima)
    assert "embed.weight" in cond_sd
    assert "transformer_blocks.0.attn1.to_q.weight" in tx_sd
    assert "patch_embed.proj.weight" in tx_sd
    assert "pos_embedder.seq" not in tx_sd

    with pytest.raises(ValueError, match="llm_adapter"):
        model_loaders.split_anima_diffusion_state_dict(
            {"blocks.0.self_attn.q_proj.weight": torch.zeros(2, 2)}
        )

    flux_cfg = {
        "down_block_types": ["DownEncoderBlock2D", "DownEncoderBlock2D"],
        "up_block_types": ["UpDecoderBlock2D", "UpDecoderBlock2D"],
        "block_out_channels": [8, 16],
        "latent_channels": 4,
        "norm_num_groups": 4,
    }
    raw_ldm = {
        "first_stage_model.encoder.conv_in.weight": torch.zeros(8, 3, 3, 3),
        "first_stage_model.bn.running_mean": torch.ones(16),
        "first_stage_model.bn.running_var": torch.full((16,), 2.0),
        "first_stage_model.bn.num_batches_tracked": torch.tensor(5),
    }
    flux_sd = model_loaders.adapt_flux2_vae_state_dict(raw_ldm, flux_cfg)
    assert "encoder.conv_in.weight" in flux_sd
    assert torch.equal(flux_sd["bn.running_mean"], torch.ones(16))
    assert torch.equal(flux_sd["bn.running_var"], torch.full((16,), 2.0))
    assert torch.equal(flux_sd["bn.num_batches_tracked"], torch.tensor(5))

    fused_sd = {
        "diffusion_model.layers.0.proj.qkv.weight": torch.arange(12, dtype=torch.float32).reshape(6, 2),
        "diffusion_model.layers.0.proj.out.weight": torch.zeros(2, 2),
    }
    split_expected = {
        "layers.0.proj.q.weight",
        "layers.0.proj.k.weight",
        "layers.0.proj.v.weight",
        "layers.0.proj.out.weight",
    }
    split_sd = model_loaders.adapt_moss_transformer_state_dict(fused_sd, split_expected)
    assert set(split_sd) == split_expected
    assert torch.equal(split_sd["layers.0.proj.k.weight"], fused_sd["diffusion_model.layers.0.proj.qkv.weight"][2:4])

    refused = model_loaders.adapt_moss_transformer_state_dict(
        split_sd, {"layers.0.proj.qkv.weight", "layers.0.proj.out.weight"}
    )
    assert torch.equal(refused["layers.0.proj.qkv.weight"], fused_sd["diffusion_model.layers.0.proj.qkv.weight"])


def test_clear_unused_vlm_heads_drops_vision_tower_even_when_checkpoint_has_it():
    model = torch.nn.Module()
    model.visual = torch.nn.Linear(2, 2)
    model.language_model = torch.nn.Linear(2, 2)
    model_loaders._clear_unused_vlm_heads(model, {"model.visual.weight": torch.zeros(2, 2)})
    assert list(model.visual.parameters()) == []
    assert len(list(model.language_model.parameters())) == 2


def test_load_sdxl_clip_l_and_clip_g_formats(tmp_path):
    cfg = CLIPTextConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        max_position_embeddings=8,
        projection_dim=16,
        bos_token_id=0,
        eos_token_id=1,
        pad_token_id=1,
    )
    cfg_dir = tmp_path / "cfg"
    cfg.save_pretrained(cfg_dir)

    clip_l_ref = CLIPTextModel(cfg).state_dict()
    clip_l_path = tmp_path / "clip_l.safetensors"
    save_file({f"cond_stage_model.transformer.text_model.{k}": v for k, v in clip_l_ref.items()}, clip_l_path)
    loaded_l = model_loaders._load_sdxl_clip_l(clip_l_path, cfg_dir, torch.float32)
    assert [n for n, p in loaded_l.named_parameters() if p.device.type == "meta"] == []

    with pytest.raises(ValueError, match="missing"):
        model_loaders._instantiate_and_load(
            lambda: CLIPTextModel(cfg),
            {"embeddings.token_embedding.weight": clip_l_ref["embeddings.token_embedding.weight"]},
            torch.float32,
            "Tiny CLIP-L",
        )

    clip_g_ref = CLIPTextModelWithProjection(cfg).state_dict()
    for name, sd in (
        ("hf", {f"text_encoder_2.{k}": v for k, v in clip_g_ref.items()}),
        ("bare", {k.removeprefix("text_model."): v for k, v in clip_g_ref.items()}),
        (
            "openclip",
            {
                "clip_g.token_embedding.weight": torch.zeros(32, 16),
                "clip_g.positional_embedding": torch.zeros(8, 16),
                "clip_g.text_projection": torch.zeros(16, 16),
                "clip_g.ln_final.weight": torch.ones(16),
                "clip_g.ln_final.bias": torch.zeros(16),
                "clip_g.transformer.resblocks.0.ln_1.weight": torch.ones(16),
                "clip_g.transformer.resblocks.0.ln_1.bias": torch.zeros(16),
                "clip_g.transformer.resblocks.0.ln_2.weight": torch.ones(16),
                "clip_g.transformer.resblocks.0.ln_2.bias": torch.zeros(16),
                "clip_g.transformer.resblocks.0.attn.in_proj_weight": torch.zeros(48, 16),
                "clip_g.transformer.resblocks.0.attn.in_proj_bias": torch.zeros(48),
                "clip_g.transformer.resblocks.0.attn.out_proj.weight": torch.zeros(16, 16),
                "clip_g.transformer.resblocks.0.attn.out_proj.bias": torch.zeros(16),
                "clip_g.transformer.resblocks.0.mlp.c_fc.weight": torch.zeros(32, 16),
                "clip_g.transformer.resblocks.0.mlp.c_fc.bias": torch.zeros(32),
                "clip_g.transformer.resblocks.0.mlp.c_proj.weight": torch.zeros(16, 32),
                "clip_g.transformer.resblocks.0.mlp.c_proj.bias": torch.zeros(16),
            },
        ),
    ):
        path = tmp_path / f"clip_g_{name}.safetensors"
        save_file(sd, path)
        loaded_g = model_loaders._load_sdxl_clip_g(path, cfg_dir, torch.float32)
        assert [n for n, p in loaded_g.named_parameters() if p.device.type == "meta"] == []


class _DummyScheduler:
    order = 1

    def __init__(self, actual_steps: int | None = None):
        if actual_steps is not None:
            self.timesteps = list(range(actual_steps))

    def step(self, pred, t, latents, return_dict=False):
        return (latents + 1,)


class _DummyMossPipe:
    def __init__(self, actual_steps: int | None = None):
        self.scheduler = _DummyScheduler(actual_steps)
        self.last_kwargs = None

    def __call__(self, **kwargs):
        self.last_kwargs = kwargs
        latents = torch.zeros(1)
        for t in getattr(self.scheduler, "timesteps", range(kwargs["num_inference_steps"])):
            latents = self.scheduler.step(latents, t, latents, return_dict=False)[0]
        return type("Out", (), {"images": [latents]})()


class _DummyAnimaPipe:
    def __init__(self, actual_steps: int | None = None):
        self.scheduler = _DummyScheduler(actual_steps)
        self.updated = None
        self.last_kwargs = None

    def update_components(self, **kwargs):
        self.updated = kwargs

    def __call__(self, **kwargs):
        self.last_kwargs = kwargs
        latents = torch.zeros(1)
        for t in getattr(self.scheduler, "timesteps", range(kwargs["num_inference_steps"])):
            latents = self.scheduler.step(latents, t, latents, return_dict=False)[0]
        return [latents]


def _runner_params(arch: str, **overrides) -> engine.GenerateParams:
    return engine.GenerateParams(
        architecture=arch,
        components={
            "diffusion_model": "a.safetensors",
            "text_encoder": "b.safetensors",
            "vae": "c.safetensors",
        },
        prompt="cat",
        **overrides,
    )


def test_scheduler_tracked_runners_progress_cancel_and_restore():
    orig_step_func = _DummyScheduler.step

    pipe = _DummyMossPipe()
    runner = model_loaders._MossImageRunner(pipe, "cpu")
    params = _runner_params("moss_image", negative_prompt="blurry", steps=3, seed=42)
    steps: list[int] = []
    _, sampler = runner.generate(params, on_step=steps.append, cancelled=lambda: False)
    assert steps == [1, 2, 3]
    assert sampler == "_DummyScheduler"
    assert pipe.last_kwargs is not None
    assert pipe.last_kwargs["negative_prompt"] == "blurry"
    assert pipe.scheduler.step.__func__ is orig_step_func

    cancel_steps: list[int] = []
    with pytest.raises(InterruptedError):
        runner.generate(params, on_step=cancel_steps.append, cancelled=lambda: len(cancel_steps) >= 2)
    assert cancel_steps == [1, 2]
    assert pipe.scheduler.step.__func__ is orig_step_func

    anima_pipe = _DummyAnimaPipe()
    anima_runner = model_loaders._AnimaRunner(anima_pipe, "cpu")
    anima_params = _runner_params("anima", steps=2, cfg=4.5, seed=7)
    anima_steps: list[int] = []
    _, anima_sampler = anima_runner.generate(
        anima_params, on_step=anima_steps.append, cancelled=lambda: False
    )
    assert anima_steps == [1, 2]
    assert anima_sampler == "_DummyScheduler"
    assert anima_pipe.updated["guider"].guidance_scale == 4.5
    assert anima_pipe.last_kwargs["output"] == "images"
    assert anima_pipe.scheduler.step.__func__ is orig_step_func

    anima_cancel_steps: list[int] = []
    with pytest.raises(InterruptedError):
        anima_runner.generate(
            anima_params,
            on_step=anima_cancel_steps.append,
            cancelled=lambda: len(anima_cancel_steps) >= 1,
        )
    assert anima_cancel_steps == [1]
    assert anima_pipe.scheduler.step.__func__ is orig_step_func

    # Confirm real diffusers AnimaAutoBlocks accepts update_components(guider=...)
    real_pipe = model_loaders.AnimaAutoBlocks().init_pipeline()
    real_pipe.update_components(guider=model_loaders.ClassifierFreeGuidance(guidance_scale=4.5))
    assert real_pipe.guider.guidance_scale == 4.5


def test_scheduler_tracked_runners_sync_and_report_actual_total_steps(monkeypatch):
    events: list[tuple[str, object]] = []
    monkeypatch.setattr(model_loaders, "sync_device", lambda dev: events.append(("sync", dev)))

    for runner, arch, requested, actual in (
        (model_loaders._MossImageRunner(_DummyMossPipe(actual_steps=3), "cpu"), "moss_image", 5, 3),
        (model_loaders._AnimaRunner(_DummyAnimaPipe(actual_steps=2), "cpu"), "anima", 4, 2),
    ):
        events.clear()
        runner.generate(
            _runner_params(arch, steps=requested, seed=42),
            on_step=lambda s: events.append(("step", s)),
            cancelled=lambda: False,
            on_status=lambda m: events.append(("status", m)),
            on_total_steps=lambda t: events.append(("total", t)),
        )
        expected: list[tuple[str, object]] = [("sync", "cpu"), ("total", actual), ("step", 1)]
        for step in range(2, actual + 1):
            expected.extend([("sync", "cpu"), ("step", step)])
        expected.append(("status", "Decoding image…"))
        assert events == expected
