import math
from types import SimpleNamespace

import pytest
import torch
from diffusers import AutoencoderKLQwenImage, FlowMatchEulerDiscreteScheduler, Krea2Pipeline, Krea2Transformer2DModel
from safetensors.torch import save_file

from better_diffusion_ui import engine
from better_diffusion_ui.pipelines import krea2, loading, lora


def _pipe(vae=None) -> Krea2Pipeline:
    transformer = Krea2Transformer2DModel(
        num_layers=1,
        attention_head_dim=16,
        num_attention_heads=2,
        num_key_value_heads=1,
        intermediate_size=32,
        timestep_embed_dim=8,
        text_hidden_dim=16,
        num_text_layers=3,
        text_num_attention_heads=2,
        text_num_key_value_heads=2,
        text_intermediate_size=32,
        num_layerwise_text_blocks=1,
        num_refiner_text_blocks=1,
        axes_dims_rope=(4, 6, 6),
    )
    return Krea2Pipeline(FlowMatchEulerDiscreteScheduler(), vae, None, None, transformer)


@pytest.mark.skipif(not torch.xpu.is_available(), reason="needs an Intel GPU")
def test_rotary_table_on_xpu_matches_cpu() -> None:
    rope = _pipe().transformer.rotary_emb
    for height, width in ((4, 6), (6, 4)):  # same token count, so a stale table would go unnoticed by shape
        ids = Krea2Pipeline.prepare_position_ids(5, height, width, torch.device("xpu"))
        for actual, expected in zip(rope(ids), rope(ids.cpu()), strict=True):
            assert torch.equal(actual.cpu(), expected)


def test_unscaled_fp8_checkpoint_keeps_fp8_storage() -> None:
    config = _pipe().transformer.config
    sd = {k: v.to(torch.float8_e4m3fn) if v.dim() == 2 else v for k, v in _pipe().transformer.state_dict().items()}
    expected = sd["transformer_blocks.0.attn.to_q.weight"].to(torch.bfloat16)

    model = loading.instantiate_and_load(
        lambda: Krea2Transformer2DModel.from_config(config), krea2.adapt_transformer_state_dict(sd), torch.bfloat16, "t"
    )

    to_q = model.transformer_blocks[0].attn.to_q
    assert to_q.qweight.element_size() == 1
    torch.testing.assert_close(to_q.weight, expected, rtol=0, atol=0)


@pytest.mark.parametrize("fused", [None, 0.5])
def test_lora_maps_original_names_and_applies_diff_b(tmp_path, fused) -> None:
    pipe = _pipe()
    model = pipe.transformer
    down, up, bias = torch.randn(2, 64), torch.randn(32, 2), torch.randn(32)
    q_down, q_up = torch.randn(2, 32), torch.randn(32, 2)
    save_file(
        {
            "diffusion_model.first.lora_down.weight": down,
            "diffusion_model.first.lora_up.weight": up,
            "diffusion_model.first.alpha": torch.tensor(1.0),
            "diffusion_model.first.diff_b": bias,
            "diffusion_model.blocks.0.attn.wq.lora_down.weight": q_down,
            "diffusion_model.blocks.0.attn.wq.lora_up.weight": q_up,
        },
        tmp_path / "turbo.safetensors",
    )
    x, h = torch.randn(3, 64), torch.randn(3, 32)
    base_in, base_q = model.img_in(x), model.transformer_blocks[0].attn.to_q(h)

    paths = ["first", "blocks.0.attn.wq"]
    lora.load(pipe, [(tmp_path / "turbo.safetensors", fused)], "cpu", lambda sd: krea2.adapt_lora_state_dict(sd, paths))
    lora.set_weights(pipe, [0.5])

    # alpha 1 / rank 2 scales the low-rank part only: diff_b is a plain bias difference
    torch.testing.assert_close(model.img_in(x) - base_in, (x @ (up @ down).T * 0.5 + bias) * 0.5)
    torch.testing.assert_close(model.transformer_blocks[0].attn.to_q(h) - base_q, h @ (q_up @ q_down).T * 0.5)


def test_lora_bias_on_a_layer_without_lora_weights_is_rejected(tmp_path) -> None:
    save_file(
        {
            "diffusion_model.first.lora_down.weight": torch.randn(2, 64),
            "diffusion_model.first.lora_up.weight": torch.randn(32, 2),
            "diffusion_model.last.linear.diff_b": torch.randn(64),
        },
        tmp_path / "bias.safetensors",
    )
    with pytest.raises(ValueError, match="final_layer.linear"):
        lora.load(
            _pipe(), [(tmp_path / "bias.safetensors", None)], "cpu", lambda sd: krea2.adapt_lora_state_dict(sd, [])
        )


@pytest.mark.parametrize(
    ("variant", "cfg", "sampler", "shift", "text_length"),
    [
        ("raw", 5.5, "DPM++ 2M", math.exp(0.5 + 0.65 * (512 - 256) / (6400 - 256)), len("blurry") + 5),
        ("turbo", 1.0, "Euler", math.exp(1.15), len("cat") + 5),
    ],
)
def test_runner_maps_cfg_shift_text_length_and_previews(variant, cfg, sampler, shift, text_length) -> None:
    pipe = _pipe(AutoencoderKLQwenImage(base_dim=8, dim_mult=[1, 1, 1, 1]))
    # one token per prompt character after the template's 34 prefix tokens
    pipe.tokenizer = lambda texts: SimpleNamespace(
        input_ids=[[0] * (34 + len(text.removeprefix(pipe.prompt_template_encode_prefix))) for text in texts]
    )
    branches: list[torch.Tensor] = []
    encode_calls = 0
    forward = pipe.transformer.forward
    pipe.transformer.forward = lambda **kw: branches.append(kw["encoder_hidden_states"]) or forward(**kw)

    def fake_encode(prompt, max_len, device):
        nonlocal encode_calls
        encode_calls += 1
        return (
            torch.full((1, max_len, 3, 16), float(prompt not in ("cat", ["cat"]))),
            torch.ones(1, max_len, dtype=torch.bool),
        )

    # the negative prompt's states are ones, so a nonzero branch is the CFG one
    pipe.get_text_hidden_states = fake_encode
    params = engine.GenerateParams(
        architecture="krea2",
        variant=variant,
        prompt="cat",
        negative_prompt="blurry",
        width=512,
        height=256,
        steps=3,
        cfg=cfg,
        sampler=sampler,
        seed=1,
    )
    previews: list[torch.Tensor] = []
    runner = krea2.Krea2Runner(pipe, "cpu")

    images, _ = runner.generate(params, on_step=lambda _: None, cancelled=lambda: False, on_latents=previews.append)

    assert len(images) == 1 and images[0].size == (512, 256)
    assert [p.shape for p in previews] == [(1, 16, 1, 32, 64)] * 3  # unpacked for the Qwen-Image preview decoder
    assert math.isclose(pipe.scheduler.grid.config.shift, shift)
    # Krea's guidance_scale is the usual CFG scale minus one, so CFG 1 runs the positive branch only
    assert len(branches) == (6 if cfg > 1 else 3)
    assert any(b.any() for b in branches) == (cfg > 1)
    assert {b.shape[1] for b in branches} == {text_length}
    assert runner._text_length(["a" * 600]) == 512

    calls_after_first = encode_calls
    runner.generate(params.model_copy(update={"seed": 2}), on_step=lambda _: None, cancelled=lambda: False)
    assert encode_calls == calls_after_first

    batch_previews: list[torch.Tensor] = []
    batch_images, _ = runner.generate(
        params.model_copy(update={"steps": 1}),
        on_step=lambda _: None,
        cancelled=lambda: False,
        on_latents=batch_previews.append,
        seeds=[1, 2],
    )
    assert len(batch_images) == 2 and all(im.size == (512, 256) for im in batch_images)
    assert [p.shape for p in batch_previews] == [(2, 16, 1, 32, 64)]
