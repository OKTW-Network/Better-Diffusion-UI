import copy
import weakref
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from torch._dynamo.utils import counters

from better_diffusion_ui import settings
from better_diffusion_ui.pipelines.common import (
    apply_group_offload,
    compile_denoiser,
    instantiate_and_load,
    load_safetensors,
    pin_packed,
    reset_streamed_blocks,
    stream_blocks,
    vae_image_channels,
)
from better_diffusion_ui.pipelines.quant import QuantLinear, QuantWeight


@pytest.mark.parametrize("fast", [True, False])
def test_load_safetensors_reads_every_shard_and_metadata(tmp_path, monkeypatch, fast) -> None:
    monkeypatch.setattr(settings, "SETTINGS_PATH", tmp_path / "settings.json")
    settings.save(settings.SystemSettings(fast_safetensors=fast))
    plain = {"a": torch.randn(3, 5, dtype=torch.bfloat16), "b": torch.arange(7, dtype=torch.uint8), "d": torch.randn(2)}
    save_file(plain, tmp_path / "m-00001-of-00002.safetensors")
    save_file(
        {"x.weight": torch.randn(4, 4).to(torch.float8_e4m3fn), "x.weight_scale": torch.ones(())},
        tmp_path / "m-00002-of-00002.safetensors",
        metadata={"_quantization_metadata": '{"layers": {"x": {"format": "float8_e4m3fn"}}}'},
    )

    loaded = load_safetensors(tmp_path / "m-00001-of-00002.safetensors")

    assert loaded.keys() == {*plain, "x.weight"}
    assert all(loaded[k].dtype == v.dtype and torch.equal(loaded[k], v) for k, v in plain.items())
    assert isinstance(loaded["x.weight"], QuantWeight)  # shard 2's header metadata was read


class _Block(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.norm = torch.nn.LayerNorm(4)
        self.proj = torch.nn.Linear(4, 4)


class _Model(torch.nn.Module):
    _keep_in_fp32_modules = ("norm",)

    def __init__(self) -> None:
        super().__init__()
        self.blocks = torch.nn.ModuleList([_Block()])
        self.norm_out = torch.nn.Linear(4, 4)


def test_instantiate_and_load_keeps_fp32_modules() -> None:
    not_bf16_representable = 1 + 2**-10
    model = instantiate_and_load(
        _Model,
        lambda m: {k: torch.full_like(v, not_bf16_representable, device="cpu") for k, v in m.state_dict().items()},
        torch.bfloat16,
        "test",
    )

    dtypes = {name: p.dtype for name, p in model.named_parameters()}
    assert dtypes["blocks.0.norm.weight"] == torch.float32
    assert (model.blocks[0].norm.weight == not_bf16_representable).all()
    assert dtypes["blocks.0.proj.weight"] == torch.bfloat16
    assert dtypes["norm_out.weight"] == torch.bfloat16


def test_vae_image_channels_finds_rgba_in_any_key_format_and_defaults_to_rgb() -> None:
    full_checkpoint = {
        "model.diffusion_model.input_blocks.0.0.weight": torch.empty(320, 4, 3, 3),
        "first_stage_model.encoder.conv_in.weight": torch.empty(128, 4, 3, 3),
        "first_stage_model.decoder.conv_in.weight": torch.empty(512, 4, 3, 3),
        "first_stage_model.decoder.conv_out.weight": torch.empty(4, 128, 3, 3),
    }
    assert vae_image_channels(full_checkpoint) == {"in_channels": 4, "out_channels": 4}
    decoder_only_alpha = {
        "encoder.conv_in.weight": torch.empty(96, 3, 3, 3),
        "decoder.conv_out.weight": torch.empty(4, 96, 3, 3),
    }
    assert vae_image_channels(decoder_only_alpha) == {"in_channels": 3, "out_channels": 4}
    assert vae_image_channels({}) == {"in_channels": 3, "out_channels": 3}


def test_instantiate_and_load_warns_on_unused_weights(caplog) -> None:
    instantiate_and_load(
        _Model,
        lambda m: {
            **{k: torch.zeros_like(v, device="cpu") for k, v in m.state_dict().items()},
            "blocks.1.proj.weight": torch.zeros(4, 4),
        },
        torch.float32,
        "test",
    )
    assert "blocks.1.proj.weight" in caplog.text


class _ConvReadingLayer(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1d = torch.nn.Conv1d(4, 4, 3, groups=4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.conv1d(x, self.conv1d.weight, groups=4)  # like Qwen3.5 linear attention


class _TextEncoder(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = torch.nn.ModuleList([_ConvReadingLayer()])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers[0](x)


@pytest.mark.skipif(not torch.accelerator.is_available(), reason="needs a GPU")
def test_group_offload_onloads_text_encoder_weights_read_without_calling_module() -> None:
    device = torch.accelerator.current_accelerator()
    encoder = _TextEncoder()
    apply_group_offload(SimpleNamespace(components={"text_encoder": encoder}), device)
    with torch.inference_mode():
        assert encoder(torch.ones(1, 4, 5, device=device)).device.type == device.type


@pytest.mark.skipif(not torch.accelerator.is_available(), reason="needs a GPU")
def test_pin_packed_keeps_values_in_less_pinned_memory_than_pinning_each() -> None:
    tensors = [torch.randn(n) for n in (300_000, 5, 130_000, 70_000)]  # pinned one by one: 3.5 MiB
    expected = [t.clone() for t in tensors]
    pin_packed(tensors)
    assert all(t.is_pinned() and torch.equal(t, e) for t, e in zip(tensors, expected))
    storages = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for t in tensors}
    assert sum(storages.values()) == 2 << 20


@pytest.mark.skipif(not torch.accelerator.is_available(), reason="needs a GPU")
def test_pin_packed_frees_the_loaded_file_behind_a_view_buffer() -> None:
    loaded = torch.arange(1000.0)  # stands in for a whole safetensors file, as fastsafetensors loads it
    layer = torch.nn.Module()
    layer.register_buffer("weight_scale", loaded[10:20])
    file_alive = weakref.ref(loaded)
    del loaded
    pin_packed(layer.buffers())
    assert layer.weight_scale.is_pinned() and torch.equal(layer.weight_scale, torch.arange(10.0, 20.0))
    assert file_alive() is None


@pytest.mark.skipif(not torch.accelerator.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("prefetch", [True, False])
def test_stream_blocks_matches_resident_model_on_every_forward(prefetch: bool) -> None:
    device = torch.accelerator.current_accelerator()
    torch.manual_seed(0)
    model = torch.nn.Sequential(*[torch.nn.Linear(8, 8) for _ in range(4)])
    x = torch.randn(2, 8, device=device)
    with torch.inference_mode():
        expected = copy.deepcopy(model).to(device)(x)
        stream_blocks(list(model), device, prefetch)
        for _ in range(2):
            torch.testing.assert_close(model(x), expected)
    assert all(p.device.type == "cpu" and p.is_pinned() == prefetch for p in model.parameters())


@pytest.mark.skipif(not torch.accelerator.is_available(), reason="needs a GPU")
def test_compiled_denoiser_keeps_stream_blocks_hooks_out_of_the_graph() -> None:
    device = torch.accelerator.current_accelerator()
    torch.manual_seed(0)
    model = torch.nn.Sequential(
        *[torch.nn.Sequential(torch.nn.Linear(8 + i, 9 + i), torch.nn.GELU()) for i in range(10)]
    )
    x = torch.randn(2, 8, device=device)
    # Not monkeypatch: its undo deletes the option, which hides it from every later test
    with torch._dynamo.config.patch(recompile_limit=8, fail_on_recompile_limit_hit=True), torch.inference_mode():
        expected = copy.deepcopy(model).to(device)(x)
        stream_blocks(list(model), device)
        compile_denoiser(SimpleNamespace(pipe=SimpleNamespace(transformer=model)), str(device), False)
        torch._dynamo.reset()
        counters.clear()
        torch.testing.assert_close(model(x), expected)
    assert not counters["graph_break"]


def test_quant_matmul_only_on_compiled_streamed_blocks() -> None:
    def layer() -> QuantLinear:
        weight = {"weight": torch.ones(16, 16, dtype=torch.int8), "weight_scale": torch.ones(())}
        return QuantLinear(QuantWeight("l", {"format": "int8_tensorwise"}, weight), torch.float32, None)

    model = torch.nn.Sequential(torch.nn.Sequential(layer()), layer())
    stream_blocks([model[0]], torch.device("cpu"), prefetch=False)
    compile_denoiser(SimpleNamespace(pipe=SimpleNamespace(transformer=model)), "cpu", True)
    assert model[0][0].quant_matmul and not model[1].quant_matmul  # model[1] runs eager under offload


@pytest.mark.skipif(not torch.accelerator.is_available(), reason="needs a GPU")
def test_group_offload_leaves_streamed_blocks_to_stream_blocks_in_order() -> None:
    device = torch.accelerator.current_accelerator()
    torch.manual_seed(0)
    inner = torch.nn.Sequential(*[torch.nn.Linear(8, 8) for _ in range(3)])
    model = torch.nn.Sequential(torch.nn.Linear(8, 8), inner, torch.nn.Linear(8, 8))
    blocks = list(inner)
    x = torch.randn(2, 8, device=device)
    with torch.inference_mode():
        expected = copy.deepcopy(model).to(device)(x)
        apply_group_offload(SimpleNamespace(components={"transformer": model}), device, blocks)
        assert list(inner) == blocks
        assert not any(hasattr(b, "_diffusers_hook") for b in blocks)
        torch.testing.assert_close(model(x), expected)


@pytest.mark.parametrize("fast", [True, False])
def test_load_safetensors_merges_sharded_quant_metadata(tmp_path, monkeypatch, fast) -> None:
    import json

    monkeypatch.setattr(settings, "SETTINGS_PATH", tmp_path / "settings.json")
    settings.save(settings.SystemSettings(fast_safetensors=fast))
    save_file(
        {
            "a._weight_qdata": torch.randint(-127, 128, (4, 16), dtype=torch.int8),
            "a._weight_scale": torch.ones(4, 1),
        },
        tmp_path / "m-00001-of-00002.safetensors",
        metadata={
            "a.weight": json.dumps({"_type": "Int8Tensor"}),
            "unsloth_metadata": json.dumps(
                {
                    "activation_rotation": "convrot_hadamard_v1",
                    "activation_rotation_group": 16,
                    "activation_rotation_fqns": ["a"],
                }
            ),
            "_quantization_metadata": json.dumps({"layers": {"p": {"format": "float8_e4m3fn"}}}),
        },
    )
    save_file(
        {
            "p.weight": torch.randn(4, 4).to(torch.float8_e4m3fn),
            "p.weight_scale": torch.ones(()),
            "q.weight": torch.randn(4, 4).to(torch.float8_e4m3fn),
            "q.weight_scale": torch.ones(()),
            "b._weight_qdata": torch.randint(-127, 128, (4, 16), dtype=torch.int8),
            "b._weight_scale": torch.ones(4, 1),
        },
        tmp_path / "m-00002-of-00002.safetensors",
        metadata={
            "b.weight": json.dumps({"_type": "Int8Tensor"}),
            "unsloth_metadata": json.dumps(
                {
                    "activation_rotation": "convrot_hadamard_v1",
                    "activation_rotation_group": 16,
                    "activation_rotation_fqns": ["b"],
                }
            ),
            "_quantization_metadata": json.dumps({"layers": {"q": {"format": "float8_e4m3fn"}}}),
        },
    )

    loaded = load_safetensors(tmp_path / "m-00001-of-00002.safetensors")
    for key in ("a.weight", "b.weight", "p.weight", "q.weight"):
        assert isinstance(loaded[key], QuantWeight), key
    assert loaded["a.weight"].conf.get("convrot") is True
    assert loaded["b.weight"].conf.get("convrot") is True


def test_reset_streamed_blocks_restores_cpu_weights_after_error(monkeypatch) -> None:
    class _BoomBlock(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear = torch.nn.Linear(4, 4)
            self.fail = True

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if self.fail:
                self.linear.weight.data = torch.ones_like(self.linear.weight)
                raise RuntimeError("oom")
            return self.linear(x)

    monkeypatch.setattr(torch.Tensor, "record_stream", lambda self, _stream: None)
    block = _BoomBlock()
    orig_ptr = block.linear.weight.untyped_storage().data_ptr()
    orig_values = block.linear.weight.detach().clone()
    stream_blocks([block], torch.device("cpu"), prefetch=False)

    with pytest.raises(RuntimeError, match="oom"):
        block(torch.zeros(1, 4))
    assert block.linear.weight.untyped_storage().data_ptr() != orig_ptr

    reset_streamed_blocks()
    assert block.linear.weight.untyped_storage().data_ptr() == orig_ptr
    assert torch.equal(block.linear.weight, orig_values)

    block.fail = False
    assert block(torch.zeros(1, 4)).shape == (1, 4)
