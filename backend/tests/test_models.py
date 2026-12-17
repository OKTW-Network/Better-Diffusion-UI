import json
import logging
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from accelerate import init_empty_weights
from fastapi import HTTPException
from huggingface_hub.utils._xet_progress_reporting import XetDownloadProgressReporter
from safetensors.torch import save_file
from transformers import CLIPTextConfig, CLIPTextModel, CLIPTextModelWithProjection

from better_diffusion_ui import engine, model_downloads, models, pipelines, server
from better_diffusion_ui.pipelines import anima, anima_3_8b, common, moss_image, quant, sdxl


@pytest.fixture
def model_root(tmp_path, monkeypatch):
    monkeypatch.setattr(models, "MODELS", tmp_path)
    return tmp_path


def test_catalog_lists_only_visible_safetensors(model_root):
    models.ensure_model_dirs()
    ckpt = model_root / "sdxl" / "checkpoint"
    (ckpt / ".hf_dl_partial").mkdir()
    (ckpt / ".hf_dl_partial" / "temp.safetensors").write_bytes(b"tmp")
    (ckpt / ".cache").mkdir()
    (ckpt / ".cache" / "cached.safetensors").write_bytes(b"tmp")
    (ckpt / "ignored.bin").write_bytes(b"no")
    (ckpt / "ignored.ckpt").write_bytes(b"no")
    (model_root / "sdxl" / "vae" / "my_vae.SAFETENSORS").write_bytes(b"ok")
    (model_root / "sdxl" / "vae" / "config.json").write_text("{}")
    (model_root / "anima" / "text_encoder" / "t5_tokenizer").mkdir()
    (model_root / "anima" / "text_encoder" / "t5_tokenizer" / "tokenizer.json").write_text("{}")
    (ckpt / "sharded").mkdir()
    for k in (1, 2):
        (ckpt / "sharded" / f"model-{k:05d}-of-00002.safetensors").write_bytes(b"ok")

    cat = models.catalog()
    assert cat.files["sdxl/checkpoint"] == ["sharded"]
    assert cat.files["sdxl/vae"] == ["my_vae.SAFETENSORS"]
    assert cat.files["anima/transformer"] == []
    assert cat.files["anima/text_encoder"] == []

    # Uppercase .SAFETENSORS shards preserve their suffix, and 00000 shard counts never report ready
    upper = ckpt / "upper"
    upper.mkdir()
    for k in (1, 2):
        (upper / f"model-{k:05d}-of-00002.SAFETENSORS").write_bytes(b"ok")
    assert models.component_ready(upper)
    assert "upper" in models.catalog().files["sdxl/checkpoint"]
    bad_count = ckpt / "model-00001-of-00000.safetensors"
    assert models.shard_paths(bad_count) == [bad_count]
    assert not models.component_ready(bad_count)


def test_rejects_unsafe_paths_and_invalid_params():
    for bad_path in (
        "",
        "   ",
        "/abs.safetensors",
        "C:\\abs.safetensors",
        "../escape.safetensors",
        "sub/../../escape.safetensors",
        "sub/model.safetensors",
        "model.bin",
        "model.ckpt",
        "model.pt",
    ):
        with pytest.raises(ValueError):
            models.validate_safetensors_relpath(bad_path)
    for escape in ("..", ".", "../escape.safetensors", "sub/../../escape.safetensors"):
        with pytest.raises(ValueError):
            models.model_path("sdxl/checkpoint", escape)
    assert models.model_path("sdxl/checkpoint", "a.safetensors") == models.MODELS / "sdxl/checkpoint/a.safetensors"

    p = engine.GenerateParams(
        architecture="sdxl",
        components={"checkpoint": "sdxl.safetensors", "vae": "  "},
        prompt="cat",
    )
    assert p.components == {"checkpoint": "sdxl.safetensors"}
    assert p.model_summary() == "sdxl: sdxl.safetensors"

    assert engine.GenerateParams(architecture="sdxl", prompt="cat", sampler="  DDIM  ").sampler == "DDIM"
    sdxl_default = engine.GenerateParams(architecture="sdxl", prompt="cat", sampler="   ", shift=2.0)
    assert (sdxl_default.sampler, sdxl_default.scheduler) == ("Euler a", "Automatic")
    assert (sdxl_default.clip_skip, sdxl_default.prediction, sdxl_default.shift) == (2, "auto", None)

    moss = engine.GenerateParams(architecture="moss_image", prompt="cat", clip_skip=1, slg_layers=[24])
    assert (moss.shift, moss.skip_layers, moss.slg_layers, moss.clip_skip) == (5.0, [22], [24], None)
    assert (moss.sampler, moss.scheduler) == ("Euler", "Simple")

    with pytest.raises(ValueError, match="does not support sampler"):
        engine.GenerateParams(architecture="sdxl", prompt="cat", sampler="DPM++ 2M Karras")

    with pytest.raises(ValueError, match="does not support schedule type"):
        engine.GenerateParams(architecture="sdxl", prompt="cat", sampler="Euler a", scheduler="Karras")

    with pytest.raises(ValueError, match="does not support sampler"):
        engine.GenerateParams(architecture="moss_image", prompt="cat", sampler="LMS")

    with pytest.raises(ValueError, match="skip_layer_start"):
        engine.GenerateParams(architecture="moss_image", prompt="cat", skip_layer_start=0.8, skip_layer_stop=0.2)

    with pytest.raises(ValueError, match="does not support v-prediction"):
        engine.GenerateParams(architecture="sdxl", prompt="cat", sampler="Heun", prediction="v_prediction")

    assert engine.GenerateParams(architecture="moss_image", prompt="cat", slg_layers=[41]).slg_layers == [41]
    with pytest.raises(ValueError, match="must be 0-41"):
        engine.GenerateParams(architecture="moss_image", prompt="cat", slg_layers=[42])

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


def test_size_limits_and_fixed_sampling_follow_the_architecture(monkeypatch):
    with pytest.raises(ValueError, match="at most 2048 pixels per side"):
        engine.GenerateParams(architecture="sdxl", prompt="cat", width=2304, height=1024)

    big = models.ARCHITECTURES["sdxl"].model_copy(
        update={"max_dimension": 4096, "max_area": 4096 * 2048, "fixed_sampling": True, "default_steps": 6}
    )
    monkeypatch.setitem(models.ARCHITECTURES, "sdxl", big)
    p = engine.GenerateParams(architecture="sdxl", prompt="cat", width=4096, height=2048, steps=30, cfg=5.0)
    assert (p.width, p.height, p.steps, p.cfg) == (4096, 2048, 6, big.default_cfg)
    with pytest.raises(ValueError, match="pixels per image"):
        engine.GenerateParams(architecture="sdxl", prompt="cat", width=4096, height=4096)


def test_resolve_components_and_create_job_validation(model_root):
    models.ensure_model_dirs()
    resolved = models.resolve_components(
        "sdxl",
        {"checkpoint": "sd_xl_base_1.0.safetensors"},
        allow_missing_defaults=True,
    )
    assert resolved["checkpoint"] == (model_root / "sdxl" / "checkpoint" / "sd_xl_base_1.0.safetensors")

    anima_resolved = models.resolve_components(
        "anima",
        {
            "diffusion_model": "anima-turbo-v1.2.safetensors",
            "text_encoder": "qwen_3_06b_base.safetensors",
            "vae": "qwen_image_vae.safetensors",
        },
        allow_missing_defaults=True,
    )
    assert anima_resolved["diffusion_model"].name == "anima-turbo-v1.2.safetensors"

    with pytest.raises(FileNotFoundError):
        models.resolve_components(
            "sdxl",
            {"checkpoint": "custom_missing.safetensors"},
            allow_missing_defaults=True,
        )

    (model_root / "sdxl" / "checkpoint" / "notes.txt").write_text("x")
    for bad_components, pattern in (
        ({}, "missing required component"),
        ({"checkpoint": "notes.txt"}, "only .safetensors"),
        ({"checkpoint": "a.safetensors", "text_encoder": "b.safetensors"}, "unknown component"),
    ):
        with pytest.raises(ValueError, match=pattern):
            models.resolve_components("sdxl", bad_components, allow_missing_defaults=True)

    bad_params = engine.GenerateParams(architecture="sdxl", components={}, prompt="cat")
    with pytest.raises(HTTPException) as bad_exc:
        server.create_job(bad_params)
    assert bad_exc.value.status_code == 400

    params = engine.GenerateParams(
        architecture="sdxl",
        components={"checkpoint": "missing.safetensors"},
        prompt="a cat",
    )
    with pytest.raises(HTTPException) as exc:
        server.create_job(params)
    assert exc.value.status_code == 400
    assert "missing.safetensors" in exc.value.detail


def test_download_default_weight_staging_progress_and_cancel(model_root, monkeypatch):
    models.ensure_model_dirs()
    seen_calls: list[dict] = []

    def fake_hf_hub_download(**kwargs):
        seen_calls.append(kwargs)
        downloaded = Path(kwargs["local_dir"]) / kwargs["filename"]
        if downloaded.is_file():  # local_dir downloads skip files that already finished
            return str(downloaded)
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
    anima_dir = model_root / "anima" / "transformer"
    assert target == anima_dir / "anima-aesthetic-v1.1.safetensors"
    assert target.read_bytes() == b"0123456789"
    assert progress == [(4, 10), (10, 10)]
    assert len(seen_calls) == 1
    assert seen_calls[0]["repo_id"] == "circlestone-labs/Anima"
    assert Path(seen_calls[0]["local_dir"]).name.startswith(".hf_dl_")
    assert not list(anima_dir.glob(".hf_dl_*"))

    # Existing target skips hf_hub_download completely
    model_downloads.download_default_weight("anima", "diffusion_model", filename="anima-aesthetic-v1.1.safetensors")
    assert len(seen_calls) == 1

    # Cancel mid-transfer leaves no target; the partial file belongs to huggingface_hub, which deletes it
    def cancel_after(n: int):
        checks = {"n": 0}

        def cancelled():
            checks["n"] += 1
            return checks["n"] >= n

        return cancelled

    turbo = {"architecture": "anima", "slot_key": "diffusion_model", "filename": "anima-turbo-v1.2.safetensors"}
    with pytest.raises(InterruptedError):
        model_downloads.download_default_weight(**turbo, cancelled=cancel_after(3))
    turbo_target = anima_dir / "anima-turbo-v1.2.safetensors"
    assert not turbo_target.exists()

    # Cancel after the transfer finished keeps the file hidden in staging and reuses it on retry
    staging_dir = anima_dir / ".hf_dl_anima-turbo-v1.2"
    with pytest.raises(InterruptedError):
        model_downloads.download_default_weight(**turbo, cancelled=cancel_after(5))
    assert not turbo_target.exists()
    assert len(list(staging_dir.rglob("*.safetensors"))) == 1
    assert models.catalog().files["anima/transformer"] == ["anima-aesthetic-v1.1.safetensors"]

    calls_before = len(seen_calls)
    progress.clear()
    resumed = model_downloads.download_default_weight(**turbo, on_progress=lambda d, t: progress.append((d, t)))
    assert resumed == turbo_target
    assert resumed.read_bytes() == b"0123456789"
    assert len(seen_calls) == calls_before + 1 and progress == []
    assert not staging_dir.exists()


def test_progress_tqdm_tracks_xet_transfer_bar_only():
    progress: list[tuple[int, int]] = []
    tqdm_cls = model_downloads._make_progress_tqdm(lambda d, t: progress.append((d, t)), None)
    with XetDownloadProgressReporter(
        reconstruction_desc="model.safetensors: reconstructing file",
        transfer_desc="model.safetensors: downloading bytes",
        total=1000,
        log_level=logging.INFO,
        name="huggingface_hub.xet_get",
        tqdm_class=tqdm_cls,
    ) as reporter:
        for done, transfer in ((0, 200), (300, 600), (1000, 950)):
            reporter.update_progress(
                SimpleNamespace(
                    total_bytes_completed=done,
                    total_transfer_bytes_completed=transfer,
                    total_bytes_completion_rate=100.0,
                    total_transfer_bytes_completion_rate=100.0,
                    total_bytes=1000,
                )
            )
    assert progress == [(200, 1000), (600, 1000), (950, 1000)]


def test_ensure_config_fetches_missing_files_only(model_root, monkeypatch):
    models.ensure_model_dirs()
    calls: list[dict] = []
    fail_at = {"call": 2}

    def fake_hf_hub_download(**kwargs):
        calls.append(kwargs)
        if len(calls) == fail_at["call"]:
            raise RuntimeError("network drop")
        dst = Path(kwargs["local_dir"]) / kwargs["filename"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(kwargs["filename"])
        return str(dst)

    monkeypatch.setattr(model_downloads, "hf_hub_download", fake_hf_hub_download)

    moss = models.ARCHITECTURES["moss_image"]
    arch_dir = model_root / "moss_image"

    cfg_progress: list[float | None] = []
    with pytest.raises(RuntimeError, match="network drop"):
        model_downloads.ensure_config(moss, on_progress=cfg_progress.append)
    assert cfg_progress[0] == 0.0
    assert cfg_progress[-1] is None
    assert not (arch_dir / ".hf_cfg").exists()
    assert {c["repo_id"] for c in calls} == {"OpenMOSS-Team/MOSS-Image-SFT"}
    assert {c["revision"] for c in calls} == {models.MOSS_CONFIG_REVISION}
    assert (arch_dir / "text_encoder" / "tokenizer.json").read_text() == "tokenizer/tokenizer.json"
    (arch_dir / "text_encoder" / "tokenizer.json").write_text("edited")

    fail_at["call"] = None
    calls.clear()
    cfg_progress.clear()
    assert model_downloads.ensure_config(moss, on_progress=cfg_progress.append) == arch_dir
    assert cfg_progress == [0.0, 1.0, None]
    assert [c["filename"] for c in calls] == ["tokenizer/chat_template.jinja"]
    assert (arch_dir / "text_encoder" / "tokenizer.json").read_text() == "edited"
    assert sorted(p.relative_to(arch_dir).as_posix() for p in arch_dir.rglob("*") if p.is_file()) == sorted(
        dst for src in models.CONFIG_SOURCES["moss_image"] for dst in src.files
    )

    calls.clear()
    model_downloads.ensure_config(moss)
    assert calls == []


def test_sharded_default_weight_downloads_lists_and_loads_shards(model_root, monkeypatch):
    models.ensure_model_dirs()
    repo = model_root / "fake_repo"
    (repo / "transformer").mkdir(parents=True)
    (repo / "text_encoder").mkdir(parents=True)
    shards = [
        {"a.weight": torch.arange(3, dtype=torch.bfloat16)},
        {"b.weight": torch.arange(4, dtype=torch.float32)},
        {"c.bias": torch.ones(2, 2, dtype=torch.float16)},
    ]
    weight_map: dict[str, str] = {}
    for k, shard in enumerate(shards, start=1):
        name = f"diffusion_pytorch_model-{k:05d}-of-00003.safetensors"
        save_file(shard, repo / "transformer" / name)
        weight_map.update(dict.fromkeys(shard, name))
    total_size = sum((repo / "transformer" / n).stat().st_size for n in set(weight_map.values())) - 1
    (repo / "transformer" / "diffusion_pytorch_model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_size}, "weight_map": weight_map})
    )
    (repo / "text_encoder" / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"x": "../escape.safetensors"}})
    )
    calls: list[tuple[str, str]] = []

    def fake_hf_hub_download(**kwargs):
        calls.append((kwargs["repo_id"], kwargs["filename"]))
        src = repo / kwargs["filename"]
        dst = Path(kwargs["local_dir"]) / kwargs["filename"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        bar = kwargs["tqdm_class"](unit="B", total=src.stat().st_size, initial=0)
        bar.update(src.stat().st_size)
        bar.close()
        return str(dst)

    monkeypatch.setattr(model_downloads, "hf_hub_download", fake_hf_hub_download)

    sft = "moss_image_sft_bf16"
    (model_root / "moss_image" / "text_encoder" / "te.safetensors").write_bytes(b"x")
    (model_root / "moss_image" / "vae" / "vae.safetensors").write_bytes(b"x")
    shard_folder = model_root / "moss_image" / "transformer" / sft
    with pytest.raises(InterruptedError):
        model_downloads.download_default_weight(
            "moss_image", "diffusion_model", filename=sft, cancelled=lambda: len(calls) >= 3
        )
    assert not shard_folder.exists()
    assert models.catalog().files["moss_image/transformer"] == []
    calls.clear()

    statuses: list[tuple[str, dict]] = []
    comp_progress: list[float | None] = []
    paths = model_downloads.ensure_components(
        "moss_image",
        {"diffusion_model": sft, "text_encoder": "te.safetensors", "vae": "vae.safetensors"},
        on_status=lambda phase, **args: statuses.append((phase, args)),
        on_progress=comp_progress.append,
    )
    assert comp_progress[0] == 0.0
    assert comp_progress[-1] is None
    comp_nums = [p for p in comp_progress if p is not None]
    assert comp_nums[-1] == 1.0
    assert any(0.0 < p < 1.0 for p in comp_nums)
    assert all(0.0 <= p <= 1.0 for p in comp_nums)
    assert paths["diffusion_model"] == shard_folder
    assert calls == [
        ("OpenMOSS-Team/MOSS-Image-SFT", "transformer/diffusion_pytorch_model.safetensors.index.json"),
        *[("OpenMOSS-Team/MOSS-Image-SFT", f"transformer/{name}") for name in sorted(set(weight_map.values()))],
    ]
    phase, args = statuses[-1]
    assert (phase, args["name"]) == ("downloading", "Diffusion Model")
    assert sorted(p.name for p in shard_folder.iterdir()) == sorted(set(weight_map.values()))
    assert models.catalog().files["moss_image/transformer"] == [sft]
    loaded = common.load_safetensors(paths["diffusion_model"])
    expected = {k: v for shard in shards for k, v in shard.items()}
    assert loaded.keys() == expected.keys()
    assert all(torch.equal(loaded[k], v) for k, v in expected.items())

    (shard_folder / "diffusion_pytorch_model-00003-of-00003.safetensors").unlink()
    assert models.catalog().files["moss_image/transformer"] == []
    with pytest.raises(FileNotFoundError, match="missing"):
        common.load_safetensors(shard_folder)
    calls.clear()
    model_downloads.ensure_components(
        "moss_image", {"diffusion_model": sft, "text_encoder": "te.safetensors", "vae": "vae.safetensors"}
    )
    assert calls == [
        ("OpenMOSS-Team/MOSS-Image-SFT", "transformer/diffusion_pytorch_model.safetensors.index.json"),
        ("OpenMOSS-Team/MOSS-Image-SFT", "transformer/diffusion_pytorch_model-00003-of-00003.safetensors"),
    ]
    assert models.catalog().files["moss_image/transformer"] == [sft]

    progress: list[tuple[int, int]] = []
    model_downloads.download_default_weight(
        "moss_image",
        "diffusion_model",
        filename="moss_image_base_bf16",
        on_progress=lambda done, total: progress.append((done, total)),
    )
    assert {total for _, total in progress} == {total_size}
    assert [done for done, _ in progress] == sorted(done for done, _ in progress)

    with pytest.raises(ValueError, match="do not match"):
        model_downloads.download_default_weight("moss_image", "text_encoder")
    assert not (model_root / "escape.safetensors").exists()


def test_anima_3_8b_pairs_semantic_states_with_the_positive_prompt():
    from diffusers.modular_pipelines import PipelineState

    fake = SimpleNamespace(prompts=[], _prompt_slots=[], dtype=torch.float32)
    fake.add_prompt = lambda **native: anima_3_8b.AnimaV2Transformer.add_prompt(fake, **native)
    fake.semantic = ["positive"]
    components = SimpleNamespace(
        transformer=fake, text_conditioner=anima_3_8b.PromptSlot(fake), _execution_device=torch.device("cpu")
    )
    state = PipelineState()
    for prefix, length in (("", 3), ("negative_", 5)):
        state.set(f"{prefix}qwen_prompt_embeds", torch.zeros(1, length, 4))
        state.set(f"{prefix}qwen_attention_mask", torch.ones(1, length))
        state.set(f"{prefix}t5_input_ids", torch.zeros(1, 2, dtype=torch.long))
        state.set(f"{prefix}t5_attention_mask", torch.ones(1, 2))

    step = anima_3_8b._BindSemanticStep()
    weights = torch.tensor([2.0, 1.0])
    step.weighted = {"negative_": (torch.tensor([[7, 1]]), weights)}
    step(components, state)

    positive, negative = (fake.prompts[int(state.get(f"{p}prompt_embeds")[0, 0, 0])] for p in ("", "negative_"))
    assert positive["source"].shape[1] == 3 and positive["semantic"] is fake.semantic
    assert "weights" not in positive and negative["weights"] is weights
    assert negative["target_ids"].tolist() == [[7, 1]]
    # the negative prompt keeps native Anima conditioning, as in the reference workflow
    assert negative["source"].shape[1] == 5 and "semantic" not in negative


def test_state_dict_adapters():
    raw_anima = {
        "model.diffusion_model.llm_adapter.embed.weight": torch.zeros(2, 2),
        "model.diffusion_model.llm_adapter.blocks.0.norm_self_attn.weight": torch.ones(2),
        "model.diffusion_model.blocks.0.self_attn.q_proj.weight": torch.zeros(2, 2),
        "model.diffusion_model.blocks.39.self_attn.q_proj.weight": torch.zeros(2, 2),
        "model.diffusion_model.x_embedder.proj.1.weight": torch.zeros(2, 2),
        "model.diffusion_model.pos_embedder.seq": torch.zeros(2),
    }
    tx_sd, cond_sd = anima.split_diffusion_state_dict(raw_anima)
    assert "embed.weight" in cond_sd
    assert "transformer_blocks.0.attn1.to_q.weight" in tx_sd
    assert "patch_embed.proj.weight" in tx_sd
    assert "pos_embedder.seq" not in tx_sd
    assert anima.num_transformer_blocks(tx_sd) == 40

    assert sdxl._adapt_clip_l_state_dict(
        {
            "conditioner.embedders.0.transformer.text_model.embeddings.position_ids": torch.zeros(1),
            "conditioner.embedders.1.model.ln_final.weight": torch.zeros(1),
            "model.diffusion_model.out.0.weight": torch.zeros(1),
        }
    ).keys() == {"embeddings.position_ids"}

    with pytest.raises(ValueError, match="llm_adapter"):
        anima.split_diffusion_state_dict({"blocks.0.self_attn.q_proj.weight": torch.zeros(2, 2)})

    with pytest.raises(ValueError, match="Semantic Connector"):
        anima_3_8b.split_bundle(dict(raw_anima))
    bundle = anima_3_8b.split_bundle(raw_anima | {"net.anima_v2_connector.v2_query_norms.0.weight": torch.ones(2)})
    assert {
        "anima_v2_connector.v2_query_norms.0.weight",
        "llm_adapter.embed.weight",
        "transformer_blocks.0.attn1.to_q.weight",
    } <= bundle.keys()

    with init_empty_weights():
        qwen35_keys = set(anima_3_8b.build_qwen35_encoder().state_dict())
    fp8 = torch.zeros(2, 2, dtype=torch.float8_e4m3fn)
    qwen35 = anima_3_8b.adapt_qwen35_state_dict(
        {
            **{k: fp8 if k.endswith("proj.weight") else torch.zeros(1) for k in qwen35_keys},
            # the shipped file's v1 projection head; a full model also has layer 31's MLP
            "norm.0.weight": fp8,
            "layers.31.mlp.up_proj.weight": fp8,
            "layers.31.post_attention_layernorm.weight": torch.zeros(1),
        }
    )
    assert qwen35.keys() == qwen35_keys
    assert isinstance(qwen35["layers.0.mlp.up_proj.weight"], quant.QuantWeight)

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
    flux_sd = moss_image.adapt_flux2_vae_state_dict(raw_ldm, flux_cfg)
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
    split_sd = moss_image.adapt_transformer_state_dict(fused_sd)
    assert set(split_sd) == split_expected
    assert torch.equal(split_sd["layers.0.proj.k.weight"], fused_sd["diffusion_model.layers.0.proj.qkv.weight"][2:4])

    passthrough = moss_image.adapt_transformer_state_dict(split_sd)
    assert passthrough.keys() == split_sd.keys()
    assert all(torch.equal(passthrough[k], split_sd[k]) for k in split_sd)


def test_load_sdxl_clip_l_and_clip_g_formats():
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

    def holds(model, expected):
        sd = model.state_dict()
        return all(torch.equal(sd[k], v) for k, v in expected.items())

    clip_l_ref = CLIPTextModel(cfg).state_dict()
    clip_l_sd = {f"cond_stage_model.transformer.text_model.{k}": v for k, v in clip_l_ref.items()}
    assert holds(sdxl._load_clip_l(clip_l_sd, cfg, torch.float32), clip_l_ref)

    with pytest.raises(ValueError, match="missing"):
        common.instantiate_and_load(
            lambda: CLIPTextModel(cfg),
            {"embeddings.token_embedding.weight": clip_l_ref["embeddings.token_embedding.weight"]},
            torch.float32,
            "Tiny CLIP-L",
        )

    clip_g_ref = CLIPTextModelWithProjection(cfg).state_dict()
    for sd in (
        {f"text_encoder_2.{k}": v for k, v in clip_g_ref.items()},
        {k.removeprefix("text_model."): v for k, v in clip_g_ref.items()},
    ):
        assert holds(sdxl._load_clip_g(sd, cfg, torch.float32), clip_g_ref)

    shapes = {
        "token_embedding.weight": (32, 16),
        "positional_embedding": (8, 16),
        "text_projection": (16, 16),
        "ln_final.weight": (16,),
        "ln_final.bias": (16,),
        "transformer.resblocks.0.ln_1.weight": (16,),
        "transformer.resblocks.0.ln_1.bias": (16,),
        "transformer.resblocks.0.ln_2.weight": (16,),
        "transformer.resblocks.0.ln_2.bias": (16,),
        "transformer.resblocks.0.attn.in_proj_weight": (48, 16),
        "transformer.resblocks.0.attn.in_proj_bias": (48,),
        "transformer.resblocks.0.attn.out_proj.weight": (16, 16),
        "transformer.resblocks.0.attn.out_proj.bias": (16,),
        "transformer.resblocks.0.mlp.c_fc.weight": (32, 16),
        "transformer.resblocks.0.mlp.c_fc.bias": (32,),
        "transformer.resblocks.0.mlp.c_proj.weight": (16, 32),
        "transformer.resblocks.0.mlp.c_proj.bias": (16,),
    }
    openclip = {k: torch.randn(shape) for k, shape in shapes.items()}
    in_proj = openclip["transformer.resblocks.0.attn.in_proj_weight"]
    openclip_expected = {
        "text_model.embeddings.token_embedding.weight": openclip["token_embedding.weight"],
        "text_model.encoder.layers.0.self_attn.q_proj.weight": in_proj[:16],
        "text_model.encoder.layers.0.self_attn.v_proj.weight": in_proj[32:],
        "text_projection.weight": openclip["text_projection"].T,
    }
    clip_g = sdxl._load_clip_g({f"clip_g.{k}": v for k, v in openclip.items()}, cfg, torch.float32)
    assert holds(clip_g, openclip_expected)
    assert [n for n, p in clip_g.named_parameters() if p.device.type == "meta"] == []

    full_checkpoint = {
        **{f"conditioner.embedders.0.transformer.text_model.{k}": v for k, v in clip_l_ref.items()},
        **{f"conditioner.embedders.1.model.{k}": v for k, v in openclip.items()},
        "model.diffusion_model.input_blocks.0.0.weight": torch.zeros(1),
        "first_stage_model.encoder.conv_in.weight": torch.zeros(1),
    }
    assert holds(sdxl._load_clip_l(full_checkpoint, cfg, torch.float32), clip_l_ref)
    assert holds(sdxl._load_clip_g(full_checkpoint, cfg, torch.float32), openclip_expected)


class _DummyScheduler:
    order = 1

    def set_timesteps(self, num_inference_steps):
        pass

    def step(self, pred, t, latents, return_dict=False):
        return (latents + 1,)

    def register_to_config(self, **kwargs):
        self.config = kwargs


class _DummyMossPipe:
    def __init__(self):
        self.scheduler = None
        self.last_kwargs = None

    def __call__(self, **kwargs):
        self.last_kwargs = kwargs
        latents = torch.zeros(1)
        self.scheduler.set_timesteps(kwargs["num_inference_steps"])
        for t in self.scheduler.timesteps:
            latents = self.scheduler.step(latents, t, latents, return_dict=False)[0]
        return type("Out", (), {"images": [latents]})()


class _DummyAnimaPipe:
    def __init__(self):
        self.scheduler = _DummyScheduler()
        self.updated = None
        self.last_kwargs = None

    def update_components(self, **kwargs):
        self.updated = kwargs

    def __call__(self, **kwargs):
        self.last_kwargs = kwargs
        latents = torch.zeros(1)
        for t in range(kwargs["num_inference_steps"]):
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
    runner = moss_image.MossImageRunner(pipe, "cpu")
    params = _runner_params("moss_image", negative_prompt="blurry", steps=3, seed=42, shift=2.5, slg_layers=[24])
    events: list[int | str] = []
    _, sampler = runner.generate(params, on_step=events.append, cancelled=lambda: False, on_status=events.append)
    assert events == ["preparing", 1, 2, 3, "decoding"]
    assert sampler == "Euler"
    assert pipe.last_kwargs is not None
    assert pipe.last_kwargs["negative_prompt"] == "blurry"
    assert pipe.scheduler.grid.config.shift == 2.5
    assert pipe.scheduler.generator is pipe.last_kwargs["generator"]
    assert (pipe.last_kwargs["uncond_skip_layers"], pipe.last_kwargs["slg_layers"]) == ([22], [24])
    assert pipe.scheduler.step.__func__ is type(pipe.scheduler).step

    cancel_steps: list[int] = []
    with pytest.raises(InterruptedError):
        runner.generate(params, on_step=cancel_steps.append, cancelled=lambda: len(cancel_steps) >= 2)
    assert cancel_steps == [1, 2]
    assert pipe.scheduler.step.__func__ is type(pipe.scheduler).step

    anima_pipe = _DummyAnimaPipe()
    anima_runner = anima.AnimaRunner(anima_pipe, "cpu", [], anima._T5WeightsStep())
    anima_params = _runner_params("anima", steps=2, cfg=4.5, seed=7, scheduler="Karras")
    anima_steps: list[int] = []
    _, anima_sampler = anima_runner.generate(anima_params, on_step=anima_steps.append, cancelled=lambda: False)
    assert anima_steps == [1, 2]
    assert anima_sampler == "ER SDE"
    assert anima_pipe.updated["guider"].guidance_scale == 4.5
    anima_sched = anima_pipe.updated["scheduler"]
    assert (anima_sched.grid.config.shift, anima_sched.grid.config.use_karras_sigmas) == (3.0, True)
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
    real_pipe = anima.AnimaAutoBlocks().init_pipeline()
    real_pipe.update_components(guider=anima.ClassifierFreeGuidance(guidance_scale=4.5))
    assert real_pipe.guider.guidance_scale == 4.5


def test_pipeline_registry_matches_architectures():
    assert set(pipelines._LOADERS) == set(models.ARCHITECTURES)
