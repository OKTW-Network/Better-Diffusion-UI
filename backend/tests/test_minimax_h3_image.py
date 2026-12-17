import json
from types import SimpleNamespace

import pytest
import torch
from diffusers import AutoencoderKLMiniMaxH3Image, MiniMaxH3ImageTransformer2DModel, MiniMaxH3Scheduler
from diffusers.modular_pipelines.minimax_h3_image.before_denoise import build_image_packed_sequence
from safetensors.torch import save_file
from transformers import Qwen3VLTextConfig, Qwen3VLTextModel

from better_diffusion_ui import engine
from better_diffusion_ui.pipelines import common, lora, minimax_h3_image, quant
from better_diffusion_ui.pipelines.quant import QuantLinear, QuantWeight

_CONFIG = {
    "num_attention_heads": 2,
    "attention_head_dim": 16,
    "hidden_size": 32,
    "num_layers": 2,
    "num_refiner_layers": 1,
    "ffn_dim": 48,
    "text_dim": 16,
    "freq_dim": 32,
    "time_embed_hidden_dim": 32,
    "time_embed_dim": 16,
    "rope_freq_dim": 2,
}
_F = _CONFIG["ffn_dim"]


def _transformer(**overrides) -> MiniMaxH3ImageTransformer2DModel:
    torch.manual_seed(0)
    model = minimax_h3_image.Transformer(**(_CONFIG | overrides))
    with torch.no_grad():  # the default init zeroes some projections, which would hide wrong mappings
        for p in model.parameters():
            p.normal_(0, 0.2)
    return model.eval()


def _forward(model, t: float = 0.3, step: int = 2) -> torch.Tensor:
    position_ids, token_tags, image_indices, text_indices, _ = build_image_packed_sequence(
        torch.ones(3, dtype=torch.long), [], 4, 4, (1, 2, 2), 0
    )
    torch.manual_seed(1)
    with torch.inference_mode():
        return model(
            hidden_states=torch.randn(1, 4, 96),
            encoder_hidden_states=torch.randn(1, 3, 16),
            timestep=torch.tensor([t]),
            timestep_indices=torch.zeros(7, dtype=torch.long),
            token_tags=token_tags,
            position_ids=position_ids.float(),
            image_indices=image_indices,
            text_indices=text_indices,
            pdd_step_index=step,
            return_dict=False,
        )[0]


def _marker(conf: dict) -> torch.Tensor:
    return torch.tensor(list(json.dumps(conf).encode()), dtype=torch.uint8)


def _fp8(w: torch.Tensor) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    scale = w.abs().max() / 448
    q = (w / scale).to(torch.float8_e4m3fn)
    return {"weight": q, "weight_scale": scale, "comfy_quant": _marker({"format": "float8_e4m3fn"})}, q.float() * scale


def _int8(w: torch.Tensor) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    scale = w.abs().amax(1, keepdim=True) / 127
    q = (w / scale).round().to(torch.int8)
    return {
        "weight": q,
        "weight_scale": scale,
        "comfy_quant": _marker({"format": "int8_tensorwise"}),
    }, q.float() * scale


def _to_comfy(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The inverse of the loader's mapping: a diffusers state dict laid out as a ComfyUI single file."""
    # undone last rename first, so a key renamed early (time_embedder.proj_in) is not renamed again (proj_in)
    renames = [(new, old) for old, new in reversed(minimax_h3_image._KEY_RENAMES) if old != "adaln_t_table"]
    out: dict[str, torch.Tensor] = {}
    for key, tensor in sd.items():
        if ".attn.to_k." in key or ".attn.to_v." in key or key.startswith("pdd_proj_out."):
            continue
        if ".attn.to_q." in key:
            key, tensor = (
                key.replace("to_q", "qkv_proj"),
                torch.cat([sd[key.replace("to_q", n)] for n in ("to_q", "to_k", "to_v")]),
            )
        if key.endswith(".ff.net.0.proj.weight"):
            tensor = torch.cat([tensor[_F:], tensor[:_F]])  # [value; gate] -> [gate; value]
        for new, old in renames:
            key = key.replace(new, old)
        out["model.diffusion_model." + key.replace("transformer_blocks.", "blocks.", 1)] = tensor
    for suffix in ("weight", "bias"):
        heads = [sd[f"pdd_proj_out.{i}.{suffix}"] for i in range(6)]
        out[f"model.diffusion_model.final_layer.video_out.{suffix}"] = torch.cat(
            [heads[0]] + [h - heads[0] for h in heads[1:]]
        )
    out["model.diffusion_model.blocks.0.attn.comfy_attention.config"] = _marker([{"attention": "sdpa"}])
    out["model.diffusion_model.rope.inv_freq"] = torch.zeros(2)
    return out


def test_comfy_checkpoint_loads_quantized_and_matches_the_model(tmp_path) -> None:
    reference = _transformer()
    sd = {k: v.clone() for k, v in reference.state_dict().items()}
    comfy = _to_comfy(sd)
    quantized = {
        "model.diffusion_model.condition_proj": _fp8,
        "model.diffusion_model.blocks.0.attn.qkv_proj": _int8,
        "model.diffusion_model.blocks.0.mlp.fc1": _int8,
        "model.diffusion_model.blocks.1.adaln_proj.linear": _fp8,
    }
    for layer, quantize in quantized.items():
        tensors, dense = quantize(comfy.pop(f"{layer}.weight"))
        comfy |= {f"{layer}.{k}": v for k, v in tensors.items()}
        if layer.endswith("qkv_proj"):
            for name, part in zip(("to_q", "to_k", "to_v"), dense.chunk(3), strict=True):
                sd[f"transformer_blocks.0.attn.{name}.weight"] = part
        elif layer.endswith("fc1"):
            sd["transformer_blocks.0.ff.net.0.proj.weight"] = torch.cat([dense[_F:], dense[:_F]])
        else:
            key = layer.removeprefix("model.diffusion_model.").replace("condition_proj", "context_embedder")
            sd[key.replace("blocks.", "transformer_blocks.", 1) + ".weight"] = dense
    reference.load_state_dict(sd)
    save_file(comfy, tmp_path / "comfy.safetensors")

    adapted = minimax_h3_image.adapt_transformer_state_dict(common.load_safetensors(tmp_path / "comfy.safetensors"))
    model = common.instantiate_and_load(
        lambda: minimax_h3_image.make_transformer(None, torch.float32, **_CONFIG), adapted, torch.float32, "t"
    )

    block = model.transformer_blocks[0]
    assert isinstance(block.attn.to_q, QuantLinear) and isinstance(block.ff.net[0].proj, QuantLinear)
    assert isinstance(model.context_embedder, QuantLinear)
    for step in (0, 5):
        torch.testing.assert_close(_forward(model, step=step), _forward(reference, step=step))


def test_original_folder_with_its_heads_file_matches_the_model(tmp_path) -> None:
    reference = _transformer()
    sd = reference.state_dict()
    original = _to_comfy(sd)
    heads, dim = _CONFIG["num_attention_heads"], _CONFIG["attention_head_dim"]
    for key in [k for k in original if k.endswith(".attn.qkv_proj.weight")]:  # [q; k; v] -> per head [q k v]
        original[key] = original[key].unflatten(0, (3, heads, dim)).transpose(0, 1).flatten(0, 2).contiguous()
    original["model.diffusion_model.final_layer.video_out.weight"] = torch.randn(96, 32)  # not one of the heads
    original["model.diffusion_model.final_layer.video_out.bias"] = torch.randn(96)
    folder = tmp_path / "transformer"
    folder.mkdir()
    save_file(original, folder / "model-00001-of-00001.safetensors")
    pdd_heads = {
        f"video_out.{s}": torch.stack([sd[f"pdd_proj_out.{i}.{s}"] for i in range(6)]) for s in ("weight", "bias")
    }
    save_file(pdd_heads, folder / minimax_h3_image.PDD_HEADS_FILE)

    for picked in (folder, folder / "model-00001-of-00001.safetensors"):  # a flat set is listed by its first shard
        adapted = minimax_h3_image.read_transformer_state_dict(picked)
        model = common.instantiate_and_load(
            lambda: minimax_h3_image.make_transformer(None, torch.float32, **_CONFIG), adapted, torch.float32, "t"
        )

        for step in (0, 5):
            torch.testing.assert_close(_forward(model, step=step), _forward(reference, step=step))


def test_original_transformer_format_without_its_heads_file_is_rejected() -> None:
    sd = {"blocks.0.attn.qkv_proj.weight": torch.zeros(96, 32), "final_layer.video_out.weight": torch.zeros(96, 32)}

    with pytest.raises(ValueError, match=minimax_h3_image.PDD_HEADS_FILE):
        minimax_h3_image.adapt_transformer_state_dict(sd)


def _nvfp4(rows: int, cols: int) -> QuantWeight:
    """Random nvfp4 weight, its block scales in cuBLAS's tiled layout (128-row x 4-column tiles of 32x16 rows)."""
    blocks = cols // 16
    padded = -(-blocks // 4) * 4
    r, c = torch.arange(rows)[:, None], torch.arange(blocks)[None, :]
    index = (r // 128) * 128 * padded + (c // 4) * 512 + (r % 32) * 16 + (r % 128) // 32 * 4 + c % 4
    tiled = torch.zeros(rows * padded)
    tiled[index.flatten()] = (torch.rand(rows, blocks) + 0.5).flatten()
    tensors = {
        "weight": torch.randint(0, 256, (rows, cols // 2), dtype=torch.uint8),
        "weight_scale": tiled.view(rows, padded).to(torch.float8_e4m3fn),
        "weight_scale_2": torch.tensor(0.01),
    }
    return QuantWeight("w", {"format": "nvfp4"}, tensors)


def test_nvfp4_qkv_and_swiglu_halves_stay_quantized_at_whole_scale_tiles() -> None:
    torch.manual_seed(0)
    qkv, fc1, small = _nvfp4(3 * 128, 64), _nvfp4(2 * 128, 64), _nvfp4(2 * 64, 64)
    sd = {
        "blocks.0.attn.qkv_proj.weight": qkv,
        "blocks.0.mlp.fc1.weight": fc1,
        "blocks.1.mlp.fc1.weight": small,
    }

    out = minimax_h3_image.adapt_transformer_state_dict(sd)

    for i, name in enumerate(("to_q", "to_k", "to_v")):
        part = out[f"transformer_blocks.0.attn.{name}.weight"]
        assert isinstance(part, QuantWeight)
        torch.testing.assert_close(part.dequantize(), qkv.dequantize()[i * 128 : (i + 1) * 128])
    swapped = out["transformer_blocks.0.ff.net.0.proj.weight"]
    assert isinstance(swapped, QuantWeight)
    dense = fc1.dequantize()
    torch.testing.assert_close(swapped.dequantize(), torch.cat([dense[128:], dense[:128]]))
    dense = small.dequantize()  # 64-row halves would cut a scale tile, so they go dense
    torch.testing.assert_close(out["transformer_blocks.1.ff.net.0.proj.weight"], torch.cat([dense[64:], dense[:64]]))


def test_pruned_curve_matches_the_dense_model_on_its_grid() -> None:
    dense = _transformer()
    points = 9
    grid = torch.linspace(0, 1, points)
    with torch.inference_mode():  # an identity basis: the table holds the activated embedding itself
        table = torch.nn.functional.silu(dense.time_embedder(dense.time_proj(grid)))
    sd = {k: v for k, v in dense.state_dict().items() if not k.startswith("time_embedder.")}
    sd["time_embedder.table"] = table

    curve = minimax_h3_image.curve_shape(sd)
    pruned = common.instantiate_and_load(
        lambda: minimax_h3_image.make_transformer(curve, torch.float32, **_CONFIG), sd, torch.float32, "t"
    )

    for t in (0.0, 0.375, 1.0):
        torch.testing.assert_close(_forward(pruned, t), _forward(dense, t))
    torch.testing.assert_close(_forward(pruned, 1.5), _forward(dense, 1.0))  # clamped to the grid


def test_text_encoder_truncated_without_final_norm_gives_the_layer_output() -> None:
    small = {"hidden_size": 32, "intermediate_size": 64, "num_attention_heads": 2, "num_key_value_heads": 1}
    small |= {"head_dim": 16, "vocab_size": 64}
    torch.manual_seed(0)
    full = Qwen3VLTextModel(
        Qwen3VLTextConfig(**(minimax_h3_image._TEXT_ENCODER_CONFIG | small | {"num_hidden_layers": 4}))
    )
    ids = torch.tensor([[1, 5, 9, 3]])

    truncated = common.instantiate_and_load(
        lambda: minimax_h3_image.make_text_encoder(**small, num_hidden_layers=2),
        lambda m: common.adapt_llm_text_encoder_state_dict(
            {f"model.language_model.{k}": v for k, v in full.state_dict().items()}, set(m.state_dict())
        ),
        torch.float32,
        "te",
    )

    with torch.inference_mode():
        expected = full(input_ids=ids, output_hidden_states=True).hidden_states[2]
        torch.testing.assert_close(truncated(input_ids=ids).last_hidden_state, expected)


class _Tokenizer:
    def __call__(self, text: str, add_special_tokens: bool = True) -> dict[str, list[int]]:
        return {"input_ids": [ord(c) % 64 for c in text]}


def _pipe() -> minimax_h3_image.MiniMaxH3ImagePipeline:
    vae = AutoencoderKLMiniMaxH3Image(
        block_out_channels=(8,) * 6,
        norm_num_groups=4,
        decoder_num_layers=1,
        decoder_num_attention_heads=2,
        decoder_attention_head_dim=8,
    )
    text = {"hidden_size": 16, "intermediate_size": 32, "num_attention_heads": 2, "num_key_value_heads": 1}
    text_encoder = minimax_h3_image.make_text_encoder(**text, head_dim=8, vocab_size=64, num_hidden_layers=1)
    return minimax_h3_image.MiniMaxH3ImagePipeline(
        transformer=_transformer(),
        vae=vae.eval(),
        text_encoder=text_encoder.eval(),
        tokenizer=_Tokenizer(),
        scheduler=MiniMaxH3Scheduler(shift_provided_sigmas=False, euler_update_form="velocity"),
    )


def test_runner_generates_on_the_minimum_canvas_and_resizes_back(monkeypatch) -> None:
    monkeypatch.setattr(minimax_h3_image, "MIN_GENERATION_AREA", 512 * 512)
    params = engine.GenerateParams(architecture="minimax_h3_image", prompt="cat", width=256, height=256, seed=1)
    steps: list[int] = []
    calls: list[tuple[int, ...]] = []
    pipe = _pipe()
    forward = pipe.transformer.forward
    pipe.transformer.forward = lambda **kw: calls.append(tuple(kw["hidden_states"].shape)) or forward(**kw)

    with torch.inference_mode():
        image, sampler = minimax_h3_image.MiniMaxH3ImageRunner(pipe, "cpu").generate(
            params, on_step=steps.append, cancelled=lambda: False
        )

    assert image.size == (256, 256)
    assert calls == [(1, 256, 96)] * 6  # a 512x512 canvas: 32x32 latents in 2x2 patches, once per distilled step
    assert steps == [1, 2, 3, 4, 5, 6]
    assert sampler == "Euler"


def test_decoded_pixels_are_denormalized_and_truncated_to_8_bits() -> None:
    pipe = _pipe()
    mean = torch.tensor(minimax_h3_image._PIXEL_MEAN).view(1, -1, 1, 1)
    std = torch.tensor(minimax_h3_image._PIXEL_STD).view(1, -1, 1, 1)
    # mid-gray to the left, 0.999 white to the right, in the VAE's ImageNet-normalized output space
    gray = torch.full((1, 3, 2048, 2048), 0.5).index_fill_(3, torch.arange(1024, 2048), 0.999)
    pipe.vae.decode = lambda z, return_dict=False: ((gray - mean) / std,)

    with torch.inference_mode():
        image = pipe(prompt="cat", width=2048, height=2048, generator=torch.Generator().manual_seed(1))

    assert image.getpixel((0, 0)) == (127, 127, 127)  # truncated, as the release does, not rounded to 128
    assert image.getpixel((2047, 0)) == (254, 254, 254)


def test_previews_show_each_step_x0_ending_at_the_decoded_latents(monkeypatch) -> None:
    monkeypatch.setattr(minimax_h3_image, "MIN_GENERATION_AREA", 256 * 256)
    pipe = _pipe()
    decoded, previews = [], []
    decode = pipe.vae.decode
    monkeypatch.setattr(pipe.vae, "decode", lambda z, **kw: decoded.append(z) or decode(z, **kw))

    with torch.inference_mode():
        pipe(
            prompt="cat", width=256, height=256, generator=torch.Generator().manual_seed(1), on_latents=previews.append
        )

    assert len(previews) == minimax_h3_image.STEPS
    assert all(x.shape == (1, 24, 1, 16, 16) for x in previews)
    mean = torch.tensor(pipe.vae.config.latents_mean).view(1, -1, 1, 1)
    std = torch.tensor(pipe.vae.config.latents_std).view(1, -1, 1, 1)
    assert torch.equal(previews[-1][:, :, 0] * std + mean, decoded[0])  # the last step lands on x0 exactly


def test_runner_stops_when_cancelled() -> None:
    params = engine.GenerateParams(architecture="minimax_h3_image", prompt="cat", width=256, height=256, seed=1)
    steps: list[int] = []

    with torch.inference_mode(), pytest.raises(InterruptedError):
        minimax_h3_image.MiniMaxH3ImageRunner(_pipe(), "cpu").generate(
            params, on_step=steps.append, cancelled=lambda: len(steps) >= 2
        )
    assert len(steps) == 2


def test_fused_qkv_lora_matches_the_delta_on_the_fused_weight(tmp_path) -> None:
    pipe = _pipe()
    qkv = torch.cat(
        [pipe.transformer.transformer_blocks[0].attn.get_submodule(n).weight for n in ("to_q", "to_k", "to_v")]
    )
    down, up = torch.randn(4, 32), torch.randn(96, 4)
    save_file(
        {
            "diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight": down,
            "diffusion_model.blocks.0.attn.qkv_proj.lora_B.weight": up,
        },
        tmp_path / "style.safetensors",
    )

    lora.load(pipe, [(tmp_path / "style.safetensors", 1.0)], "cpu", minimax_h3_image.adapt_lora_state_dict)

    attn = pipe.transformer.transformer_blocks[0].attn
    merged = torch.cat([attn.get_submodule(n).weight for n in ("to_q", "to_k", "to_v")])
    torch.testing.assert_close(merged, qkv + up @ down)


def test_adapter_injection_leaves_quantized_layers_quantized(tmp_path, monkeypatch) -> None:
    model = _transformer()
    dense = model.transformer_blocks[0].attn.to_q
    q = (dense.weight / 0.01).round().clamp(-127, 127).to(torch.int8)
    qw = QuantWeight("to_q", {"format": "int8_tensorwise"}, {"weight": q, "weight_scale": torch.full((32, 1), 0.01)})
    model.transformer_blocks[0].attn.to_q = QuantLinear(qw, torch.float32, dense.bias)
    down, up = torch.randn(2, 32), torch.randn(32, 2)
    save_file(
        {
            "transformer_blocks.0.attn.to_q.lora_A.weight": down,
            "transformer_blocks.0.attn.to_q.lora_B.weight": up,
        },
        tmp_path / "style.safetensors",
    )
    x = torch.randn(3, 32)
    base = model.transformer_blocks[0].attn.to_q(x)
    decodes = []
    real = quant.dequantize
    monkeypatch.setattr(quant, "dequantize", lambda *a: decodes.append(1) or real(*a))
    pipe = SimpleNamespace(components={"transformer": model}, transformer=model)

    lora.load(pipe, [(tmp_path / "style.safetensors", None)], "cpu", minimax_h3_image.adapt_lora_state_dict)

    assert decodes == []  # peft only inspects the base weight; on the 33B DiT every decode costs seconds
    lora.set_weights(pipe, [1.0])
    torch.testing.assert_close(model.transformer_blocks[0].attn.to_q(x) - base, x @ (up @ down).T)


def test_original_vae_keys_convert_to_the_diffusers_layout() -> None:
    vae = _pipe().vae
    heads, sd = vae.config.decoder_num_attention_heads, vae.state_dict()
    original: dict[str, torch.Tensor] = {"decoder.mask_token": torch.zeros(1, 1, 16)}
    for key, tensor in sd.items():  # MiniMax's original layout, as in its vae/ folder and the ComfyUI file
        if ".attn.to_k." in key or ".attn.to_v." in key:
            continue
        if ".attn.to_q." in key:  # [q k v] per head
            q, k, v = (sd[key.replace("to_q", n)].unflatten(0, (heads, -1)) for n in ("to_q", "to_k", "to_v"))
            key, tensor = key.replace("to_q", "to_qkv"), torch.stack([q, k, v], 1).flatten(0, 2)
        elif ".ff.net.0.proj." in key:
            value, gate = tensor.chunk(2)
            key, tensor = key.replace("ff.net.0.proj", "ff.w1"), torch.cat([gate, value])
        key = key.replace("decoder.proj_in.", "decoder.x_embedder.").replace(".conv_shortcut.", ".nin_shortcut.")
        key = key.replace(".attn.to_out.0.", ".attn.to_out.").replace(".ff.net.2.", ".ff.w2.")
        key = key.replace(".downsamplers.0.", ".downsample.").replace(".resnets.", ".block.")
        original[key.replace("encoder.down_blocks.", "encoder.down.")] = tensor

    adapted = minimax_h3_image.adapt_vae_state_dict(original, heads)

    assert adapted.keys() == sd.keys()
    for key, tensor in sd.items():
        assert torch.equal(adapted[key], tensor), key


def test_the_vae_tile_setting_keeps_the_released_tiling() -> None:
    vae = minimax_h3_image.Vae(block_out_channels=(8,) * 6, norm_num_groups=4, decoder_num_layers=1)

    for tile in (512, None):
        common.set_vae_tiling(vae, tile)

        assert vae.use_tiling
        assert (vae.tile_sample_min_height, vae.tile_sample_min_overlap_height) == (256, 64)


@pytest.mark.skipif(not torch.accelerator.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("offload", ["sequential", "group"])
def test_per_layer_offload_moves_the_vae_in_whole_for_the_tiled_decode(offload) -> None:
    device = str(torch.accelerator.current_accelerator())
    pipe = _pipe()
    minimax_h3_image.apply_offload(pipe, device, offload)

    decoder_layers = [m for m in pipe.vae.decoder.modules() if not list(m.children())]
    assert not any(hasattr(m, "_hf_hook") or hasattr(m, "_diffusers_hook") for m in decoder_layers)
    with torch.inference_mode():
        image = pipe(prompt="cat", width=2048, height=2048, generator=torch.Generator().manual_seed(1))

    assert image.size == (2048, 2048)
    assert all(p.device.type == "cpu" for p in pipe.vae.parameters())  # back in RAM once decoded


@pytest.mark.skipif(not torch.accelerator.is_available(), reason="needs a GPU")
def test_lora_on_the_text_refiner_runs_under_sequential_offload(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(minimax_h3_image, "MIN_GENERATION_AREA", 512 * 512)
    pipe = _pipe()
    save_file(
        {
            "diffusion_model.token_refiner.blocks.0.attn.qkv_proj.lora_A.weight": torch.randn(4, 32),
            "diffusion_model.token_refiner.blocks.0.attn.qkv_proj.lora_B.weight": torch.randn(96, 4),
        },
        tmp_path / "style.safetensors",
    )
    device = str(torch.accelerator.current_accelerator())
    lora.load(pipe, [(tmp_path / "style.safetensors", None)], device, minimax_h3_image.adapt_lora_state_dict)
    minimax_h3_image.apply_offload(pipe, device, "sequential")

    with torch.inference_mode():
        image = pipe(prompt="cat", width=512, height=512, generator=torch.Generator().manual_seed(1))

    assert image.size == (512, 512)
