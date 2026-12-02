from types import SimpleNamespace

import pytest
import torch
from peft import LoraConfig, inject_adapter_in_model
from safetensors.torch import save_file

from better_diffusion_ui.pipelines import anima, lora, moss_image, quant
from better_diffusion_ui.vendor.pipeline_moss_image import MOSSImageTransformer


def test_moss_lora_splits_fused_qkv_into_the_transformer(tmp_path) -> None:
    model = MOSSImageTransformer(dim=16, ffn_dim=32, num_heads=2, num_layers=1, text_dim=8, freq_dim=4, latent_channels=4)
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

    paths = [n for n, _ in model.named_modules()]
    lora.load(pipe, [tmp_path / "style.safetensors"], lambda sd: moss_image.adapt_lora_state_dict(sd, paths))
    lora.set_weights(pipe, [1.5])

    x = torch.randn(3, 16)
    k, o = model.layers[0].proj["k"], model.layers[0].proj["o"]
    torch.testing.assert_close(k(x) - k.base_layer(x), x @ (up[16:32] @ down).T * 0.5 * 1.5)  # alpha 2 / rank 4
    torch.testing.assert_close(o(x) - o.base_layer(x), x @ (o_up @ o_down).T * 1.5)  # no alpha: unscaled


def test_anima_kohya_and_comfy_lora_keys_become_dotted_lora_a_b() -> None:
    down, up = torch.ones(4, 8), torch.ones(8, 4)
    paths = ["blocks.3.adaln_modulation_self_attn.1", "blocks.10.cross_attn.output_proj"]
    out = anima.adapt_lora_state_dict({
        "lora_unet_blocks_3_adaln_modulation_self_attn_1.lora_down.weight": down,
        "lora_unet_blocks_3_adaln_modulation_self_attn_1.lora_up.weight": up,
        "lora_unet_blocks_3_adaln_modulation_self_attn_1.alpha": torch.tensor(2.0),
        "model.diffusion_model.blocks.10.cross_attn.output_proj.lora_down.weight": down,
        "model.diffusion_model.blocks.10.cross_attn.output_proj.lora_up.weight": up,
        "model.diffusion_model.blocks.10.cross_attn.output_proj.alpha": torch.tensor(8.0),
    }, paths)
    assert set(out) == {
        "diffusion_model.blocks.3.adaln_modulation_self_attn.1.lora_A.weight",
        "diffusion_model.blocks.3.adaln_modulation_self_attn.1.lora_B.weight",
        "diffusion_model.blocks.10.cross_attn.output_proj.lora_A.weight",
        "diffusion_model.blocks.10.cross_attn.output_proj.lora_B.weight",
    }
    torch.testing.assert_close(out["diffusion_model.blocks.3.adaln_modulation_self_attn.1.lora_B.weight"], up * 0.5)
    torch.testing.assert_close(out["diffusion_model.blocks.10.cross_attn.output_proj.lora_B.weight"], up * 2.0)
    with pytest.raises(ValueError, match="lora_unet_blocks_99_mlp_layer1"):
        anima.adapt_lora_state_dict({
            "lora_unet_blocks_99_mlp_layer1.lora_down.weight": down,
            "lora_unet_blocks_99_mlp_layer1.lora_up.weight": up,
        }, paths)


def test_lora_rejects_dora_instead_of_dropping_its_scale(tmp_path) -> None:
    save_file({
        "transformer.blocks.0.attn.lora_A.weight": torch.zeros(2, 16),
        "transformer.blocks.0.attn.lora_B.weight": torch.zeros(16, 2),
        "transformer.blocks.0.attn.dora_scale": torch.ones(16, 1),
    }, tmp_path / "dora.safetensors")
    pipe = SimpleNamespace(load_lora_weights=lambda *a, **k: pytest.fail("reached diffusers"))
    with pytest.raises(ValueError, match="DoRA"):
        lora.load(pipe, [tmp_path / "dora.safetensors"])


def test_lora_wraps_quantized_linear_without_touching_its_storage() -> None:
    qw = quant.QuantWeight(
        "0", {"format": "int8_tensorwise"},
        {"weight": torch.randint(-127, 128, (8, 16), dtype=torch.int8), "weight_scale": torch.tensor(0.01)},
    )
    model = torch.nn.Sequential(quant.QuantLinear(qw, torch.float32, None))
    qweight = model[0].qweight
    inject_adapter_in_model(
        LoraConfig(r=2, lora_alpha=2, target_modules=["0"], init_lora_weights=False), model, adapter_name="lora0"
    )
    layer = model[0]
    lora.set_weights(SimpleNamespace(components={"transformer": model}), [0.5])

    x = torch.randn(3, 16)
    assert layer.base_layer.qweight is qweight
    delta = layer.lora_B["lora0"](layer.lora_A["lora0"](x))
    torch.testing.assert_close(layer(x), x @ qw.dequantize().T + 0.5 * delta)


def test_set_weights_scales_each_adapter_in_place() -> None:
    model = torch.nn.Sequential(torch.nn.Linear(4, 4, bias=False))
    for i in range(2):
        cfg = LoraConfig(r=2, lora_alpha=4, target_modules=["0"], init_lora_weights=False)
        inject_adapter_in_model(cfg, model, adapter_name=lora.adapter_name(i))
    layer = model[0]
    layer.set_adapter(["lora0", "lora1"])
    pipe = SimpleNamespace(components={"transformer": model, "tokenizer": object()})
    x = torch.randn(3, 4)
    base = layer.base_layer(x)
    delta = [layer.lora_B[n](layer.lora_A[n](x)) * 2 for n in ("lora0", "lora1")]  # alpha / r = 2

    lora.set_weights(pipe, [0.5, -1.0])
    scaling = layer.scaling["lora0"]
    torch.testing.assert_close(layer(x), base + 0.5 * delta[0] - delta[1])

    lora.set_weights(pipe, [0.0, 2.0])
    assert layer.scaling["lora0"] is scaling  # same tensor, so torch.compile does not recompile
    torch.testing.assert_close(layer(x), base + 2.0 * delta[1])
