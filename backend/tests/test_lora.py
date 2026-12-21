from types import SimpleNamespace

import pytest
import torch
from peft import LoraConfig, inject_adapter_in_model
from safetensors.torch import save_file

from better_diffusion_ui.pipelines import anima, lora, moss_image, quant
from better_diffusion_ui.vendor.pipeline_moss_image import MOSSImageTransformer


def test_moss_lora_splits_fused_qkv_into_the_transformer(tmp_path) -> None:
    model = MOSSImageTransformer(
        dim=16, ffn_dim=32, num_heads=2, num_layers=1, text_dim=8, freq_dim=4, latent_channels=4
    )
    down, up, o_down, o_up = torch.randn(4, 16), torch.randn(48, 4), torch.randn(2, 16), torch.randn(16, 2)
    save_file(
        {
            "lora_unet_layers_0_proj_qkv.lora_down.weight": down,
            "lora_unet_layers_0_proj_qkv.lora_up.weight": up,
            "lora_unet_layers_0_proj_qkv.alpha": torch.tensor(2.0),
            "diffusion_model.layers.0.proj.o.lora_A.weight": o_down,
            "diffusion_model.layers.0.proj.o.lora_B.weight": o_up,
        },
        tmp_path / "style.safetensors",
    )
    pipe = SimpleNamespace(components={"transformer": model}, transformer=model)
    x = torch.randn(3, 16)
    base_k, base_o = model.layers[0].proj["k"](x), model.layers[0].proj["o"](x)

    paths = [n for n, _ in model.named_modules()]
    lora.load(
        pipe, [(tmp_path / "style.safetensors", None)], "cpu", lambda sd: moss_image.adapt_lora_state_dict(sd, paths)
    )
    lora.set_weights(pipe, [1.5])

    k, o = model.layers[0].proj["k"], model.layers[0].proj["o"]
    torch.testing.assert_close(k(x) - base_k, x @ (up[16:32] @ down).T * 0.5 * 1.5)  # alpha 2 / rank 4
    torch.testing.assert_close(o(x) - base_o, x @ (o_up @ o_down).T * 1.5)  # no alpha: unscaled


def test_anima_kohya_and_dotted_lora_keys_become_lora_a_b() -> None:
    down, up = torch.ones(4, 8), torch.ones(8, 4)
    paths = ["blocks.3.adaln_modulation_self_attn.1", "blocks.10.cross_attn.output_proj"]
    out = anima.adapt_lora_state_dict(
        {
            "lora_unet_blocks_3_adaln_modulation_self_attn_1.lora_down.weight": down,
            "lora_unet_blocks_3_adaln_modulation_self_attn_1.lora_up.weight": up,
            "lora_unet_blocks_3_adaln_modulation_self_attn_1.alpha": torch.tensor(2.0),
            "model.diffusion_model.blocks.10.cross_attn.output_proj.lora_down.weight": down,
            "model.diffusion_model.blocks.10.cross_attn.output_proj.lora_up.weight": up,
            "model.diffusion_model.blocks.10.cross_attn.output_proj.alpha": torch.tensor(8.0),
        },
        paths,
    )
    assert set(out) == {
        "diffusion_model.blocks.3.adaln_modulation_self_attn.1.lora_A.weight",
        "diffusion_model.blocks.3.adaln_modulation_self_attn.1.lora_B.weight",
        "diffusion_model.blocks.10.cross_attn.output_proj.lora_A.weight",
        "diffusion_model.blocks.10.cross_attn.output_proj.lora_B.weight",
    }
    torch.testing.assert_close(out["diffusion_model.blocks.3.adaln_modulation_self_attn.1.lora_B.weight"], up * 0.5)
    torch.testing.assert_close(out["diffusion_model.blocks.10.cross_attn.output_proj.lora_B.weight"], up * 2.0)
    with pytest.raises(ValueError, match="lora_unet_blocks_99_mlp_layer1"):
        anima.adapt_lora_state_dict(
            {
                "lora_unet_blocks_99_mlp_layer1.lora_down.weight": down,
                "lora_unet_blocks_99_mlp_layer1.lora_up.weight": up,
            },
            paths,
        )


def test_lora_rejects_dora_instead_of_dropping_its_scale(tmp_path) -> None:
    save_file(
        {
            "transformer.blocks.0.attn.lora_A.weight": torch.zeros(2, 16),
            "transformer.blocks.0.attn.lora_B.weight": torch.zeros(16, 2),
            "transformer.blocks.0.attn.dora_scale": torch.ones(16, 1),
        },
        tmp_path / "dora.safetensors",
    )
    pipe = SimpleNamespace(load_lora_weights=lambda *a, **k: pytest.fail("reached diffusers"))
    with pytest.raises(ValueError, match="DoRA"):
        lora.load(pipe, [(tmp_path / "dora.safetensors", None)], "cpu")


def test_lora_wraps_quantized_linear_without_touching_its_storage() -> None:
    qw = quant.QuantWeight(
        "0",
        {"format": "int8_tensorwise"},
        {"weight": torch.randint(-127, 128, (16, 16), dtype=torch.int8), "weight_scale": torch.tensor(0.01)},
    )
    model = torch.nn.Sequential(quant.QuantLinear(qw, torch.float32, None))
    qweight = model[0].qweight
    inject_adapter_in_model(
        LoraConfig(r=2, lora_alpha=2, target_modules=["0"], init_lora_weights=False), model, adapter_name="lora0"
    )
    x = torch.randn(32, 16)  # above _int_mm's minimum of 16 rows
    delta = model[0].lora_B["lora0"](model[0].lora_A["lora0"](x))
    pipe = SimpleNamespace(components={"transformer": model})
    lora.unwrap_peft(pipe)
    lora.set_weights(pipe, [0.5])

    expected = x @ qw.dequantize().T + 0.5 * delta
    assert model[0].qweight is qweight
    torch.testing.assert_close(model[0](x), expected)
    quant.enable_quant_matmul(model, "cpu", compiled=True)
    assert model[0].quant_matmul  # INT8 matmul never reads the weight, so LoRA must still apply
    assert (model[0](x) - expected).norm() / expected.norm() < 0.02


def test_conv_lora_folds_into_the_kernel() -> None:
    model = torch.nn.Sequential(torch.nn.Conv2d(4, 6, 3, padding=1))
    inject_adapter_in_model(
        LoraConfig(r=2, lora_alpha=2, target_modules=["0"], init_lora_weights=False), model, adapter_name="lora0"
    )
    x = torch.randn(1, 4, 8, 8)
    expected = model[0](x)
    pipe = SimpleNamespace(components={"unet": model})
    lora.unwrap_peft(pipe)
    lora.set_weights(pipe, [1.0])
    torch.testing.assert_close(model[0](x), expected)


def test_set_weights_scales_each_adapter_in_place() -> None:
    model = torch.nn.Sequential(torch.nn.Linear(4, 4, bias=False))
    for i in range(2):
        cfg = LoraConfig(r=2, lora_alpha=4, target_modules=["0"], init_lora_weights=False)
        inject_adapter_in_model(cfg, model, adapter_name=lora.adapter_name(i))
    layer = model[0]
    pipe = SimpleNamespace(components={"transformer": model, "tokenizer": object()})
    x = torch.randn(3, 4)
    base = layer.base_layer(x)
    delta = [layer.lora_B[n](layer.lora_A[n](x)) * 2 for n in ("lora0", "lora1")]  # alpha / r = 2
    lora.unwrap_peft(pipe)
    layer = model[0]

    lora.set_weights(pipe, [0.5, -1.0])
    scaling = layer.lora_adapters[0][2]
    torch.testing.assert_close(layer(x), base + 0.5 * delta[0] - delta[1])

    lora.set_weights(pipe, [0.0, 2.0])
    assert layer.lora_adapters[0][2] is scaling  # same tensor, so torch.compile does not recompile
    torch.testing.assert_close(layer(x), base + 2.0 * delta[1])


@pytest.mark.parametrize("fused", [[0.5, -1.0], [0.5, None]])
def test_fused_adapters_are_added_into_the_weight(fused) -> None:
    model = torch.nn.Sequential(torch.nn.Linear(4, 4, bias=False))
    for i in range(2):
        cfg = LoraConfig(r=2, lora_alpha=4, target_modules=["0"], init_lora_weights=False)
        inject_adapter_in_model(cfg, model, adapter_name=lora.adapter_name(i))
    x = torch.randn(3, 4)
    base = model[0].base_layer(x)
    delta = [model[0].lora_B[n](model[0].lora_A[n](x)) * 2 for n in ("lora0", "lora1")]
    pipe = SimpleNamespace(components={"transformer": model})
    lora.unwrap_peft(pipe, fused, str(torch.accelerator.current_accelerator() or "cpu"))
    lora.set_weights(pipe, [0.5, -1.0])

    torch.testing.assert_close(model[0](x), base + 0.5 * delta[0] - delta[1])
    if None in fused:  # the unfused adapter keeps buffers, renumbered from 0
        assert [a[0] for a in model[0].lora_adapters] == [1]
    else:
        assert type(model[0]) is torch.nn.Linear  # no per-forward LoRA work left
