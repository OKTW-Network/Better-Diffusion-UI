import copy
import hashlib
import inspect
import time
import weakref
from collections.abc import Callable
from types import SimpleNamespace

import pytest
import torch
from accelerate import cpu_offload_with_hook
from diffusers import AutoencoderKLQwenImage, Krea2Transformer2DModel
from diffusers.models.attention_processor import Attention
from diffusers.models.autoencoders.autoencoder_kl_qwenimage import QwenImageCausalConv3d
from diffusers.models.transformers.transformer_cosmos import CosmosAdaLayerNormZero, CosmosAttnProcessor2_0
from diffusers.models.transformers.transformer_krea2 import Krea2AttnProcessor
from safetensors import SafetensorError
from safetensors.torch import save_file
from torch._dynamo.utils import counters

from better_diffusion_ui import architectures, kitchen, settings
from better_diffusion_ui.pipelines import anima, krea2, loading, runtime
from better_diffusion_ui.pipelines.loading import (
    instantiate_and_load,
    load_weights,
    report_load,
    report_phase,
    vae_image_channels,
)
from better_diffusion_ui.pipelines.offload import (
    apply_streaming_offload,
    compile_denoiser,
    pin_packed,
    reset_streamed_blocks,
    stream_blocks,
)
from better_diffusion_ui.pipelines.quant import QuantLinear, QuantWeight
from better_diffusion_ui.pipelines.runtime import (
    StepPacer,
    async_randn_tensor,
    prepare_async_scheduler,
    side_stream,
)
from better_diffusion_ui.vendor.pipeline_moss_image import _Block as MossBlock


@pytest.mark.parametrize("fast", [True, False])
def test_load_weights_reads_every_shard_and_metadata(tmp_path, monkeypatch, fast) -> None:
    monkeypatch.setattr(settings, "SETTINGS_PATH", tmp_path / "settings.json")
    settings.save(settings.SystemSettings(fast_safetensors=fast))
    monkeypatch.setattr(loading, "_READ_PIECE", 8)  # tensors split across reads, reads batched across tensors
    plain = {
        "a": torch.randn(3, 5, dtype=torch.bfloat16),
        "b": torch.arange(7, dtype=torch.uint8),
        "d": torch.randn(2),
        "e": torch.empty(0, 3),
    }
    save_file(plain, tmp_path / "m-00001-of-00002.safetensors")
    save_file(
        {"x.weight": torch.randn(4, 4).to(torch.float8_e4m3fn), "x.weight_scale": torch.ones(())},
        tmp_path / "m-00002-of-00002.safetensors",
        metadata={"_quantization_metadata": '{"layers": {"x": {"format": "float8_e4m3fn"}}}'},
    )

    loaded = load_weights(tmp_path / "m-00001-of-00002.safetensors")

    assert loaded.keys() == {*plain, "x.weight"}
    assert all(loaded[k].dtype == v.dtype and torch.equal(loaded[k], v) for k, v in plain.items())
    assert isinstance(loaded["x.weight"], QuantWeight)  # shard 2's header metadata was read


@pytest.mark.parametrize("fast", [True, False])
def test_load_weights_hashes_the_file_it_reads(tmp_path, monkeypatch, fast) -> None:
    monkeypatch.setattr(settings, "SETTINGS_PATH", tmp_path / "settings.json")
    settings.save(settings.SystemSettings(fast_safetensors=fast))
    monkeypatch.setattr(loading, "_READ_PIECE", 64)
    path, known = tmp_path / "m.safetensors", tmp_path / "known.safetensors"
    save_file({"a": torch.randn(99), "b": torch.randn(5, 3), "c": torch.empty(0), "d": torch.randn(1)}, path)
    save_file({"a": torch.randn(9)}, known)
    model, st = tmp_path / "link target", path.stat()
    hashed, progress = [], []

    def load(cancelled: bool) -> None:
        with report_load(
            [path, known],
            lambda phase, /, **args: None,
            progress.append,
            cancelled=lambda: cancelled and len(progress) > 2,
            unhashed={path: model},
            on_hash=lambda *args: hashed.append(args),
        ):
            load_weights(path)
            load_weights(known)

    with pytest.raises(InterruptedError):
        load(cancelled=True)
    assert hashed == []
    progress.clear()
    load(cancelled=False)
    digest = hashlib.sha256(path.read_bytes()).hexdigest().upper()
    assert hashed == [(model, digest, st.st_size, st.st_mtime_ns)]
    assert max(p for p in progress if p is not None) <= 1


@pytest.mark.parametrize("fast", [True, False])
def test_load_weights_reads_e8m0_and_fp4(tmp_path, monkeypatch, fast) -> None:
    monkeypatch.setattr(settings, "SETTINGS_PATH", tmp_path / "settings.json")
    settings.save(settings.SystemSettings(fast_safetensors=fast))
    header = (  # save_file can write neither
        b'{"s":{"dtype":"F8_E8M0","shape":[2],"data_offsets":[0,2]},'
        b'"q":{"dtype":"F4","shape":[2,4],"data_offsets":[2,6]}}'
    )
    path = tmp_path / "m.safetensors"
    path.write_bytes(len(header).to_bytes(8, "little") + header + bytes([127, 130, 0x21, 0x43, 0x65, 0x87]))

    loaded = load_weights(path)

    assert loaded["s"].dtype == torch.float8_e8m0fnu and loaded["s"].view(torch.uint8).tolist() == [127, 130]
    assert loaded["q"].dtype == torch.float4_e2m1fn_x2 and loaded["q"].shape == (2, 2)
    assert loaded["q"].view(torch.uint8).tolist() == [[0x21, 0x43], [0x65, 0x87]]


def test_read_pieces_checks_cancellation_between_pieces(tmp_path) -> None:
    data = b"abcdefgh"
    path = tmp_path / "f.bin"
    path.write_bytes(data)
    first, second = bytearray(4), bytearray(4)
    checks = 0

    def cancelled() -> bool:
        nonlocal checks
        checks += 1
        return checks > 1  # the first piece reads, the second is cancelled

    with pytest.raises(InterruptedError, match="cancelled"):
        loading._read_pieces(str(path), [(0, memoryview(first)), (4, memoryview(second))], cancelled)
    assert bytes(first) == data[:4] and bytes(second) == bytes(4)


@pytest.mark.parametrize("fast", [True, False])
def test_load_weights_cancels_while_reading(tmp_path, monkeypatch, fast) -> None:
    monkeypatch.setattr(settings, "SETTINGS_PATH", tmp_path / "settings.json")
    settings.save(settings.SystemSettings(fast_safetensors=fast))
    path = tmp_path / "m.safetensors"
    save_file({"a": torch.zeros(1024), "b": torch.zeros(1024), "c": torch.zeros(1024)}, path)
    cancelled = False
    if fast:
        monkeypatch.setattr(loading, "_READ_THREADS", 1)
        monkeypatch.setattr(loading, "_READ_PIECE", 64)
        original_read = loading._read_pieces
        reads: list[int] = []

        def cancel_after_first_read(shard, pieces, check=None):
            nonlocal cancelled
            assert check is not None
            reads.append(1)
            result = original_read(shard, pieces, check)
            cancelled = True
            return result

        monkeypatch.setattr(loading, "_read_pieces", cancel_after_first_read)
    else:
        original_safe_open = loading.safe_open
        reads = []

        class _CancelAfterFirstTensor:
            def __init__(self, inner) -> None:
                self.inner = inner

            def __enter__(self):
                self.ctx = self.inner.__enter__()
                return self

            def __exit__(self, *exc):
                return self.inner.__exit__(*exc)

            def metadata(self):
                return self.ctx.metadata()

            def keys(self):
                return self.ctx.keys()

            def get_tensor(self, key):
                nonlocal cancelled
                tensor = self.ctx.get_tensor(key)
                reads.append(1)
                cancelled = True
                return tensor

        monkeypatch.setattr(
            loading, "safe_open", lambda *a, **kw: _CancelAfterFirstTensor(original_safe_open(*a, **kw))
        )

    with (
        report_load([path], lambda phase, /, **args: None, None, cancelled=lambda: cancelled),
        pytest.raises(InterruptedError, match="cancelled"),
    ):
        load_weights(path)
    assert reads and cancelled


@pytest.mark.parametrize("broken", ["lfs pointer", "truncated"])
def test_load_weights_rejects_a_broken_file(tmp_path, monkeypatch, broken) -> None:
    monkeypatch.setattr(settings, "SETTINGS_PATH", tmp_path / "settings.json")
    path = tmp_path / "m.safetensors"
    save_file({"a": torch.arange(64)}, path)
    if broken == "lfs pointer":  # its text would read as a header of several petabytes
        path.write_bytes(b"version https://git-lfs.github.com/spec/v1\noid sha256:0\nsize 512\n")
    else:
        path.write_bytes(path.read_bytes()[:-8])

    with pytest.raises(SafetensorError):
        load_weights(path)


def test_load_weights_stops_reading_after_a_failed_read(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(settings, "SETTINGS_PATH", tmp_path / "settings.json")
    monkeypatch.setattr(loading, "_READ_THREADS", 1)
    monkeypatch.setattr(loading, "_READ_PIECE", 64)
    save_file({"a": torch.zeros(1024)}, tmp_path / "m.safetensors")
    reads = []

    def fail(*_args) -> int:
        reads.append(1)
        if len(reads) == 1:
            raise OSError("drive disconnected")
        time.sleep(0.01)
        return 64

    monkeypatch.setattr(loading, "_read_pieces", fail)
    with pytest.raises(OSError, match="drive disconnected"):
        load_weights(tmp_path / "m.safetensors")
    assert len(reads) < 4  # of 64 batches


def test_load_progress_spans_every_file_and_clears_after_the_reads(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(settings, "SETTINGS_PATH", tmp_path / "settings.json")
    monkeypatch.setattr(loading, "_READ_PIECE", 4096 * 4)  # one read per tensor
    paths = [tmp_path / "a.safetensors", tmp_path / "b.safetensors"]
    for path in paths:
        save_file({"x": torch.zeros(4096), "y": torch.zeros(4096)}, path)
    events: list[object] = []

    with report_load(
        paths,
        lambda phase, /, **args: events.append((phase, args)),
        events.append,
        cancelled=lambda: False,
        components={paths[0]: "unet", paths[1]: "vae"},
        name="SDXL",
    ):
        load_weights(paths[0])
        report_phase("converting_weights", component="unet")
        load_weights(paths[1])
        report_phase("moving_to_gpu")

    assert [e if isinstance(e, tuple) or e is None else round(e, 1) for e in events] == [
        *(("loading_model", {"name": "SDXL", "component": "unet"}), 0.2, 0.5),
        ("converting_weights", {"component": "unet"}),
        *(("loading_model", {"name": "SDXL", "component": "vae"}), 0.7, 1.0),
        *(None, ("moving_to_gpu", {}), None),
    ]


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


def test_instantiate_and_load_frees_each_source_tensor_as_it_converts(monkeypatch) -> None:
    sources, alive = [], []

    def state_dict(m):
        sd = {k: torch.zeros(v.shape) for k, v in m.state_dict().items()}
        sources.extend(weakref.ref(t) for t in sd.values())
        return sd

    count = lambda *_a, **_k: alive.append(sum(ref() is not None for ref in sources))
    monkeypatch.setattr(loading, "report_phase", count)  # called right before the first conversion
    instantiate_and_load(_Model, state_dict, torch.bfloat16, "test")
    assert alive == [0]  # the model's parameters hold the storage now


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


@pytest.mark.parametrize("frames", [1, 5])
def test_qwen_image_vae_matches_diffusers_for_images_and_cached_frames(monkeypatch, frames) -> None:
    torch.manual_seed(0)
    vae = AutoencoderKLQwenImage(base_dim=8, z_dim=4, dim_mult=[1, 1, 1, 1], num_res_blocks=1).eval()
    video = torch.randn(1, 3, frames, 32, 48)

    def round_trip() -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            latents = vae.encode(video).latent_dist.mode()
            return latents, vae.decode(latents).sample

    actual = round_trip()
    monkeypatch.setattr(QwenImageCausalConv3d, "forward", loading._orig_causal_conv3d)
    for got, expected in zip(actual, round_trip()):
        torch.testing.assert_close(got, expected, atol=1e-5, rtol=1e-4)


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
def test_streaming_offload_onloads_text_encoder_weights_read_without_calling_module() -> None:
    device = torch.accelerator.current_accelerator()
    encoder = _TextEncoder()
    apply_streaming_offload(SimpleNamespace(components={"text_encoder": encoder}), device)
    with torch.inference_mode():
        assert encoder(torch.ones(1, 4, 5, device=device)).device.type == device.type


@pytest.mark.skipif(not torch.accelerator.is_available(), reason="needs a GPU")
def test_model_offload_puts_cpu_weights_back() -> None:
    device = torch.device(torch.accelerator.current_accelerator().type, 0)
    models = [torch.nn.Linear(4, 4), torch.nn.Linear(4, 4)]
    loaded = [m.weight.data_ptr() for m in models]
    with torch.inference_mode():
        _, first = cpu_offload_with_hook(models[0], device)
        _, second = cpu_offload_with_hook(models[1], device, prev_module_hook=first)
        for _ in range(2):
            models[1](models[0](torch.ones(1, 4)))
            assert models[0].weight.data_ptr() == loaded[0]  # offloaded by the second model's forward
            assert models[1].weight.device == device
            second.offload()
            assert models[1].weight.data_ptr() == loaded[1]
        models[1](torch.ones(1, 4))
        second.remove()  # how diffusers ends every generation
        assert models[1].weight.data_ptr() == loaded[1]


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
    loaded = torch.arange(1000.0)  # stands in for a buffer other weights are views of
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
    busy = torch.randn(4096, 4096, device=device)

    class _SlowBlock(torch.nn.Module):  # still queued when the next block's weight is copied in
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.randn(1024, 1024))

        def forward(self, y: torch.Tensor) -> torch.Tensor:
            for _ in range(5):
                _ = busy @ busy
            return y * self.weight

    model = torch.nn.Sequential(*[_SlowBlock() for _ in range(4)])
    x = torch.randn(1024, 1024, device=device)
    with torch.inference_mode():
        expected = copy.deepcopy(model).to(device)(x)
        stream_blocks(list(model), device, prefetch)
        for _ in range(2):
            torch.testing.assert_close(model(x), expected)
    assert all(p.device.type == "cpu" and p.is_pinned() == prefetch for p in model.parameters())


@pytest.mark.skipif(not torch.accelerator.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("prefetch", [True, False])
def test_stream_blocks_keeps_the_cpu_at_most_two_blocks_ahead(prefetch: bool) -> None:
    device = torch.accelerator.current_accelerator()
    x = torch.rand(2048, 2048, device=device)
    events: list[torch.Event] = []
    two_back_done: list[bool] = []

    class _SlowBlock(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(8))

        def forward(self, y: torch.Tensor) -> torch.Tensor:
            if len(events) > 1:
                two_back_done.append(events[-2].query())
            for _ in range(50):
                _ = x @ x
            event = torch.Event(device)
            event.record()
            events.append(event)
            return y * self.weight

    model = torch.nn.Sequential(*[_SlowBlock() for _ in range(5)])
    stream_blocks(list(model), device, prefetch)
    with torch.inference_mode():
        model(torch.ones(8, device=device))
    assert two_back_done == [True] * 3


@pytest.mark.skipif(not torch.accelerator.is_available(), reason="needs a GPU")
def test_compiled_denoiser_keeps_stream_blocks_hooks_out_of_the_graph() -> None:
    from better_diffusion_ui import engine

    if not engine._triton_available(settings.load()):
        pytest.skip("needs a working Triton installation")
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
    with torch._dynamo.config.patch(recompile_limit=torch._dynamo.config.recompile_limit):
        compile_denoiser(SimpleNamespace(pipe=SimpleNamespace(transformer=model)), "cpu", True)
    assert model[0][0].quant_matmul and not model[1].quant_matmul  # model[1] runs eager under offload


@pytest.mark.parametrize("arch", ["anima", "krea2", "moss"])
def test_fused_norms_and_rope_match_the_plain_path(monkeypatch, arch) -> None:
    torch.manual_seed(0)
    x, angles = torch.randn(2, 12, 32), torch.randn(12, 4)
    if arch == "anima":
        attn = Attention(32, heads=4, dim_head=8, qk_norm="rms_norm", processor=CosmosAttnProcessor2_0())
        adaln, time, lora = CosmosAdaLayerNormZero(32, 16), torch.randn(2, 32), torch.randn(2, 96)
        rope = torch.cat((angles, angles), -1)

        def run():
            y, gate = adaln(x, time, lora)
            return gate * attn(y, image_rotary_emb=(rope.cos(), rope.sin()))
    elif arch == "krea2":
        attn = Krea2Transformer2DModel(
            in_channels=32,
            num_layers=1,
            attention_head_dim=16,
            num_attention_heads=4,
            num_key_value_heads=2,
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
        text, ids = torch.randn(2, 5, 3, 16), torch.randint(0, 8, (17, 3))
        mask = torch.arange(5) < torch.tensor([[5], [3]])
        run = lambda: attn(x, text, torch.tensor([0.7, 0.7]), ids, mask).sample
    else:
        attn, modulation = MossBlock(32, 64, 4), torch.randn(2, 6, 32)
        run = lambda: attn([x], [torch.cat((angles.sin(), angles.cos()), -1)[None]], [modulation])[0]
    for name, p in attn.named_parameters():
        if "norm" in name or name.endswith("scale_shift_table"):
            torch.nn.init.uniform_(p, 0.5, 2)
    with torch.no_grad():
        monkeypatch.setattr(kitchen, "accelerates", lambda *_: False)
        with monkeypatch.context() as diffusers:
            diffusers.setattr(CosmosAttnProcessor2_0, "__call__", anima._orig_cosmos_attention)
            diffusers.setattr(Krea2AttnProcessor, "__call__", krea2._orig_attention)
            expected = run()
        torch.testing.assert_close(run(), expected, rtol=1e-4, atol=1e-5)
        monkeypatch.setattr(kitchen, "accelerates", lambda *_: True)  # comfy-kitchen has CPU versions of its kernels
        torch.testing.assert_close(run(), expected, rtol=1e-4, atol=1e-5)


def test_fused_rms_adaln_keeps_small_gains_in_bf16() -> None:
    torch.manual_seed(0)
    x, weight = torch.randn(4, 64, dtype=torch.bfloat16), torch.logspace(-4, 1, 64, dtype=torch.bfloat16)
    zero = torch.zeros(64, dtype=torch.bfloat16)
    expected = torch.nn.functional.rms_norm(x.float(), (64,), weight.float(), 1e-6)
    torch.testing.assert_close(kitchen.rms_adaln(x, weight, zero, zero, 1e-6).float(), expected, rtol=0.01, atol=0)


@pytest.mark.skipif(not torch.accelerator.is_available(), reason="needs a GPU")
def test_streaming_offload_leaves_streamed_blocks_to_stream_blocks_in_order() -> None:
    device = torch.accelerator.current_accelerator()
    torch.manual_seed(0)
    inner = torch.nn.Sequential(*[torch.nn.Linear(8, 8) for _ in range(3)])
    model = torch.nn.Sequential(torch.nn.Linear(8, 8), inner, torch.nn.Linear(8, 8))
    blocks = list(inner)
    x = torch.randn(2, 8, device=device)
    with torch.inference_mode():
        expected = copy.deepcopy(model).to(device)(x)
        apply_streaming_offload(SimpleNamespace(components={"transformer": model}), device, blocks)
        assert list(inner) == blocks
        assert not any(hasattr(b, "_diffusers_hook") for b in blocks)
        torch.testing.assert_close(model(x), expected)


@pytest.mark.parametrize("fast", [True, False])
def test_load_weights_merges_sharded_quant_metadata(tmp_path, monkeypatch, fast) -> None:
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

    loaded = load_weights(tmp_path / "m-00001-of-00002.safetensors")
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


def test_step_pacer_reports_steps_when_gpu_finishes_and_cancels_while_waiting(monkeypatch) -> None:
    created: list[object] = []
    auto_ready = False

    class _FakeEvent:
        def __init__(self, device) -> None:
            self.ready = auto_ready
            created.append(self)

        def record(self) -> None:
            pass

        def query(self) -> bool:
            return self.ready

    def settles(cond: Callable[[], bool]) -> bool:
        deadline = time.monotonic() + 5
        while not cond() and time.monotonic() < deadline:
            time.sleep(0.001)
        return cond()

    monkeypatch.setattr(torch, "Event", _FakeEvent)
    sched = SimpleNamespace(timesteps=[1000, 500, 100], order=1)
    reported: list[int] = []
    statuses: list[str] = []
    pacer = StepPacer(3, reported.append, lambda: False, device="cuda:0", on_status=statuses.append)

    assert pacer.step_end(sched) is True
    assert reported == []
    created[0].ready = True
    # offload hooks can block the CPU for the whole next step, so the report must not wait for the next step_end
    assert settles(lambda: reported == [1])

    assert pacer.step_end(sched) is True
    created[1].ready = True
    auto_ready = True
    assert pacer.step_end(sched) is True
    assert reported == [1, 2, 3]
    assert statuses == ["decoding"]
    assert pacer.flush() is True

    reported.clear()
    auto_ready = False
    failed = StepPacer(3, reported.append, lambda: False, device="cuda:0")
    assert failed.step_end(sched) is True
    failed.close()
    assert reported == []

    before = len(created)
    cancel_flag = False
    orig_sleep = time.sleep

    def flip_cancel(_s: float) -> None:
        nonlocal cancel_flag
        if len(created) >= before + 2:
            cancel_flag = True
        else:
            orig_sleep(0.001)

    monkeypatch.setattr("better_diffusion_ui.pipelines.runtime.time.sleep", flip_cancel)
    pacer2 = StepPacer(3, reported.append, lambda: cancel_flag, device="cuda:0")
    try:
        assert pacer2.step_end(sched) is True
        assert pacer2.step_end(sched) is False
        assert reported == []
    finally:
        pacer2.close()


@pytest.mark.skipif(not torch.accelerator.is_available(), reason="needs a GPU")
def test_side_stream_never_shares_a_queue_with_offload_streams() -> None:
    device = torch.accelerator.current_accelerator()
    device = torch.device(device.type, torch.accelerator.current_device_index())
    stream = side_stream(device)
    # offload makes new default-priority copy streams on every model load, cycling through the whole pool
    offload_ids = {torch.get_device_module(device).Stream(device).stream_id for _ in range(64)}
    assert side_stream(device) is stream
    assert stream.stream_id not in offload_ids


@pytest.mark.skipif(not torch.accelerator.is_available(), reason="needs a GPU")
def test_async_randn_tensor_matches_diffusers_bit_for_bit(monkeypatch) -> None:
    import diffusers.schedulers.scheduling_dpmsolver_multistep as dpm_mod
    import diffusers.schedulers.scheduling_euler_ancestral_discrete as eul_a_mod
    from diffusers import DPMSolverMultistepScheduler, EulerAncestralDiscreteScheduler
    from diffusers.utils.torch_utils import randn_tensor

    device = torch.accelerator.current_accelerator()
    for make_gen in (
        lambda s: torch.Generator("cpu").manual_seed(s),
        lambda s: [torch.Generator("cpu").manual_seed(s), torch.Generator("cpu").manual_seed(s + 1)],
    ):
        expected = randn_tensor((2, 4, 8, 8), generator=make_gen(42), device=device, dtype=torch.float32)
        actual = async_randn_tensor((2, 4, 8, 8), generator=make_gen(42), device=device, dtype=torch.float32)
        assert actual.device == expected.device
        assert torch.equal(actual, expected)

    init = torch.randn(
        1, 4, 32, 32, device=device, dtype=torch.float16, generator=torch.Generator(device).manual_seed(9)
    )
    outs = [
        torch.randn(1, 4, 32, 32, device=device, dtype=torch.float16, generator=torch.Generator(device).manual_seed(i))
        for i in range(8)
    ]
    cases = (
        (eul_a_mod, lambda: EulerAncestralDiscreteScheduler()),
        (dpm_mod, lambda: DPMSolverMultistepScheduler(algorithm_type="sde-dpmsolver++", solver_type="heun")),
    )
    for mod, make_sched in cases:
        monkeypatch.setattr(mod, "randn_tensor", randn_tensor)
        ref, opt = make_sched(), make_sched()
        ref.set_timesteps(8, device=device)
        opt.set_timesteps(8, device=device)
        ref_lat, opt_lat = init.clone(), init.clone()
        g_ref, g_opt = torch.Generator("cpu").manual_seed(42), torch.Generator("cpu").manual_seed(42)
        for i, t in enumerate(ref.timesteps):
            ref_lat = ref.step(outs[i], t, ref_lat, generator=g_ref)[0]
        prepare_async_scheduler(opt, device)
        for i, t in enumerate(opt.timesteps):
            opt_lat = opt.step(outs[i], t, opt_lat, generator=g_opt)[0]
        torch.accelerator.synchronize()
        assert torch.equal(opt_lat, ref_lat)


@pytest.mark.skipif(not torch.accelerator.is_available(), reason="needs a GPU")
def test_prepare_async_scheduler_matches_all_app_schedulers_bit_for_bit() -> None:
    from diffusers import UniPCMultistepScheduler

    from better_diffusion_ui.pipelines import schedulers, sdxl

    device = torch.accelerator.current_accelerator()
    steps = 6
    init_fp16 = torch.randn(
        1, 4, 8, 8, device=device, dtype=torch.float16, generator=torch.Generator(device).manual_seed(7)
    )
    init_bf16 = init_fp16.to(torch.bfloat16)
    outs_fp16 = [
        torch.randn(1, 4, 8, 8, device=device, dtype=torch.float16, generator=torch.Generator(device).manual_seed(i))
        for i in range(24)
    ]
    outs_bf16 = [o.to(torch.bfloat16) for o in outs_fp16]

    def run_pair(
        ref: object,
        opt: object,
        init: torch.Tensor,
        outs: list[torch.Tensor],
        *,
        scale: bool,
        step_gen: bool,
        label: object,
    ) -> None:
        prepare_async_scheduler(opt, device)
        ref.set_timesteps(steps, device=device)  # type: ignore[attr-defined]
        opt.set_timesteps(steps, device=device)  # type: ignore[attr-defined]
        assert opt.timesteps.device.type == device.type  # type: ignore[attr-defined]
        ref_lat, opt_lat = init.clone(), init.clone()
        kw_ref = {"generator": torch.Generator("cpu").manual_seed(11)} if step_gen else {}
        kw_opt = {"generator": torch.Generator("cpu").manual_seed(11)} if step_gen else {}
        for i, t in enumerate(ref.timesteps):  # type: ignore[attr-defined]
            x = ref.scale_model_input(ref_lat, t) if scale else ref_lat  # type: ignore[attr-defined]
            ref_lat = ref.step(outs[i], t, x, **kw_ref)[0]  # type: ignore[attr-defined]
        for i, t in enumerate(opt.timesteps):  # type: ignore[attr-defined]
            x = opt.scale_model_input(opt_lat, t) if scale else opt_lat  # type: ignore[attr-defined]
            opt_lat = opt.step(outs[i], t, x, **kw_opt)[0]  # type: ignore[attr-defined]
            assert opt.timesteps.device.type == device.type  # type: ignore[attr-defined]
        torch.accelerator.synchronize()
        assert torch.equal(opt_lat, ref_lat), label

    for name, schedules in architectures.SDXL_SAMPLERS.items():
        for schedule in schedules:
            ref = sdxl._make_scheduler(name, schedule, seed=11)
            opt = sdxl._make_scheduler(name, schedule, seed=11)
            has_gen = "generator" in inspect.signature(ref.step).parameters
            run_pair(
                ref,
                opt,
                init_fp16 * ref.init_noise_sigma,
                outs_fp16,
                scale=True,
                step_gen=has_gen,
                label=("SDXL", name, schedule),
            )

    for name, schedules in architectures.SHIFTED_FLOW_SAMPLERS.items():
        for schedule in schedules:
            ref = schedulers.make_shifted_flow_scheduler(name, schedule, 3.0, torch.Generator("cpu").manual_seed(11))
            opt = schedulers.make_shifted_flow_scheduler(name, schedule, 3.0, torch.Generator("cpu").manual_seed(11))
            run_pair(
                ref,
                opt,
                init_bf16,
                outs_bf16,
                scale=False,
                step_gen=False,
                label=("Flow", name, schedule),
            )

    for order in (2, 3):
        run_pair(
            UniPCMultistepScheduler(solver_order=order),
            schedulers.AsyncUniPCMultistepScheduler(solver_order=order),
            init_fp16,
            outs_fp16,
            scale=False,
            step_gen=False,
            label=("AsyncUniPCMultistepScheduler", order),
        )


def test_prompt_cache_hits_evicts_lru_and_skips_errors() -> None:
    cache = runtime.PromptCache()
    calls: list[str] = []
    statuses: list[str] = []

    def encode(tag: str, val: float):
        calls.append(tag)
        return {"t": torch.full((1, 2), val), "pair": (torch.tensor([val]), "keep"), "lst": [torch.tensor([val])]}

    with cache.status(statuses.append):
        first = cache.get("A", lambda: encode("A", 1.0), "cpu")
        second = cache.get("A", lambda: encode("A", 9.0), "cpu")
        assert calls == ["A"] and statuses == ["encoding_prompt"]
        assert torch.equal(second["t"], first["t"])
        assert second["pair"][1] == "keep"
        assert torch.equal(second["lst"][0], first["lst"][0])

        # 3-entry LRU: fill [A, N, C], inserting B evicts A, refreshing N lets M evict C while keeping N and B
        cache.get("N", lambda: encode("N", 2.0), "cpu")
        cache.get("C", lambda: encode("C", 3.0), "cpu")
        cache.get("B", lambda: encode("B", 4.0), "cpu")  # evicts A -> [N, C, B]
        n_hit = cache.get("N", lambda: encode("N", 9.0), "cpu")  # refreshes N -> [C, B, N]
        assert torch.equal(n_hit["t"], torch.full((1, 2), 2.0))
        cache.get("M", lambda: encode("M", 5.0), "cpu")  # evicts C -> [B, N, M]
        assert torch.equal(cache.get("N", lambda: encode("N", 9.0), "cpu")["t"], torch.full((1, 2), 2.0))
        assert torch.equal(cache.get("B", lambda: encode("B", 9.0), "cpu")["t"], torch.full((1, 2), 4.0))
        assert calls == ["A", "N", "C", "B", "M"]
        assert statuses == ["encoding_prompt"] * 5

        # Errors must not populate the cache
        def boom():
            calls.append("err")
            raise RuntimeError("boom")

        with pytest.raises(RuntimeError, match="boom"):
            cache.get("E", boom, "cpu")
        with pytest.raises(RuntimeError, match="boom"):
            cache.get("E", boom, "cpu")
        assert calls.count("err") == 2 and statuses == ["encoding_prompt"] * 7


def test_prompt_cache_wrap_and_status() -> None:
    from peft import LoraConfig, inject_adapter_in_model

    from better_diffusion_ui.pipelines import lora

    te = torch.nn.Sequential(torch.nn.Linear(4, 4, bias=False))
    inject_adapter_in_model(
        LoraConfig(r=2, lora_alpha=2, target_modules=["0"], init_lora_weights=False),
        te,
        adapter_name=lora.adapter_name(0),
    )
    pipe = SimpleNamespace(components={"text_encoder": te})
    lora.unwrap_peft(pipe)
    lora.set_weights(pipe, [1.0])

    cache = runtime.PromptCache()
    calls: list[tuple] = []

    def raw_encode(prompt, max_len=512, device=None):
        calls.append((prompt, max_len, device))
        val = float(len(calls))
        return torch.full((1, 2), val), torch.ones(1, 2, dtype=torch.bool)

    wrapped = cache.wrap(raw_encode, lambda: te, lambda: "cpu")
    statuses: list[str] = []

    with cache.status(statuses.append):
        emb1, _ = wrapped("cat", 512, torch.device("cpu"))
        emb2, _ = wrapped(["cat"], 512, torch.device("cpu"))  # str and single-item list share the entry
        assert torch.equal(emb2, emb1)
        assert calls == [("cat", 512, torch.device("cpu"))]
        assert statuses == ["encoding_prompt"]

        # Extra arg or TE LoRA scale change invalidates
        wrapped("cat", 256, torch.device("cpu"))
        lora.set_weights(pipe, [0.5])
        wrapped("cat", 512, torch.device("cpu"))
        assert len(calls) == 3 and statuses == ["encoding_prompt"] * 3

    # Exiting cache.status resets the callback
    wrapped("dog", 512, torch.device("cpu"))
    assert len(calls) == 4 and statuses == ["encoding_prompt"] * 3
