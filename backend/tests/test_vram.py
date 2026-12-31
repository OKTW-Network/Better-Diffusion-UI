import json
import math

import pytest

from better_diffusion_ui import models, server, vram
from better_diffusion_ui.settings import SystemSettings

_BYTES = {"F32": 4, "BF16": 2, "I8": 1, "U8": 1, "F8_E4M3": 1}
PLAIN = SystemSettings(cpu_offload="model")


@pytest.fixture
def model_root(tmp_path, monkeypatch):
    monkeypatch.setattr(models, "MODELS", tmp_path)
    return tmp_path


def _save(path, tensors, metadata=None):
    """A safetensors file with only a header: the estimate must never read the weights."""
    header, offset = {"__metadata__": metadata or {}}, 0
    for name, (dtype, *shape) in tensors.items():
        end = offset + math.prod(shape) * _BYTES[dtype]
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, end]}
        offset = end
    raw = json.dumps(header).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(len(raw).to_bytes(8, "little") + raw)


def _estimate(arch, components, s=PLAIN, **params):
    params = {"width": 1024, "height": 1024, "cfg": 1.0} | params
    return vram.estimate(vram.VramRequest(architecture=arch, components=components, **params), s)


def _moss(root, dit=None, te=None):
    _save(root / "moss_image/transformer/dit.safetensors", dit or {"layers.0.proj.q.weight": ("BF16", 1000, 1000)})
    _save(root / "moss_image/text_encoder/te.safetensors", te or {"model.layers.0.w.weight": ("BF16", 1000, 1000)})
    _save(root / "moss_image/vae/vae.safetensors", {"decoder.conv_in.weight": ("F32", 100, 100)})
    return {"diffusion_model": "dit.safetensors", "text_encoder": "te.safetensors", "vae": "vae.safetensors"}


def _sdxl(root):
    _save(
        root / "sdxl/checkpoint/ckpt.safetensors",
        {
            "model.diffusion_model.input_blocks.1.0.w.weight": ("BF16", 4000, 1000),
            "conditioner.embedders.0.transformer.w.weight": ("BF16", 1000, 1000),
            "conditioner.embedders.1.model.w.weight": ("BF16", 2000, 1000),
            "first_stage_model.decoder.w.weight": ("BF16", 3000, 1000),
            "model_ema.w.weight": ("BF16", 9000, 9000),
        },
    )
    return {"checkpoint": "ckpt.safetensors"}


def test_weights_count_in_the_dtype_they_run_in(model_root):
    one = {"layers.0.proj.q.weight": ("F32", 1000, 1000)}
    as_fp32 = _estimate("moss_image", _moss(model_root, one)).generating
    as_bf16 = _estimate("moss_image", _moss(model_root)).generating
    assert as_fp32 == as_bf16
    full = _estimate("moss_image", _moss(model_root), PLAIN.model_copy(update={"compute_dtype": "fp32"}))
    assert full.generating == 2 * as_bf16


def test_quantized_weights_keep_their_size_and_unscaled_fp8_is_cast(model_root):
    fp8 = {"layers.0.proj.q.weight": ("F8_E4M3", 1000, 1000)}
    scale = {"layers.0.proj.q.weight_scale": ("F32", 1)}
    matmul = PLAIN.model_copy(update={"quant_matmul": True})
    dense = _estimate("moss_image", _moss(model_root), matmul).generating
    assert _estimate("moss_image", _moss(model_root, fp8), matmul).generating == dense
    assert dense - _estimate("moss_image", _moss(model_root, fp8 | scale), matmul).generating == 1_000_000 - 2
    metadata = {"_quantization_metadata": json.dumps({"layers": {"layers.0.proj.q": {"format": "float8_e4m3fn"}}})}
    components = _moss(model_root)
    _save(model_root / "moss_image/transformer/dit.safetensors", fp8, metadata)
    assert dense - _estimate("moss_image", components, matmul).generating == 1_000_000


@pytest.mark.parametrize("shape", [(2, 2, 32, 128), (256, 64)])
@pytest.mark.parametrize("dtype", ["I8", "U8"])
def test_packed_int4_weight_counts_logical_workspace(model_root, shape, dtype):
    packed = {"layers.0.proj.q.weight": (dtype, *shape)}
    metadata = {"_quantization_metadata": json.dumps({"layers": {"layers.0.proj.q": {"format": "svdquant_w4a4"}}})}
    components = _moss(model_root)
    _save(model_root / "moss_image/transformer/dit.safetensors", packed, metadata)
    no_mm = _estimate("moss_image", components, PLAIN.model_copy(update={"quant_matmul": False})).generating
    with_mm = _estimate("moss_image", components, PLAIN.model_copy(update={"quant_matmul": True})).generating
    assert no_mm - with_mm == 8 * 256 * 128


def test_weights_the_loader_drops_are_not_counted(model_root):
    built_in = {
        "layers.0.proj.q.weight": ("BF16", 1000, 1000),
        "text_encoders.qwen.model.w.weight": ("BF16", 5000, 5000),
        "vae.decoder.w.weight": ("BF16", 5000, 5000),
    }
    dit_only = _estimate("moss_image", _moss(model_root)).generating
    assert _estimate("moss_image", _moss(model_root, built_in)).generating == dit_only

    plain = _estimate("moss_image", _moss(model_root)).encoding
    te = {
        "model.language_model.layers.0.w.weight": ("BF16", 1000, 1000),
        "model.visual.blocks.0.w.weight": ("BF16", 5000, 5000),
        "lm_head.weight": ("BF16", 5000, 5000),
    }
    assert _estimate("moss_image", _moss(model_root, te=te)).encoding == plain


def test_separate_vae_replaces_the_checkpoints_own(model_root):
    components = _sdxl(model_root)
    built_in = _estimate("sdxl", components).finishing
    _save(model_root / "sdxl/vae/small.safetensors", {"decoder.w.weight": ("F32", 1000, 1000)})
    assert built_in - _estimate("sdxl", components | {"vae": "small.safetensors"}).finishing == 2 * 2_000_000


def test_offload_modes_hold_different_weights(model_root):
    components = _sdxl(model_root)
    peak = {m: _estimate("sdxl", components, PLAIN.model_copy(update={"cpu_offload": m})) for m in ("off", "model")}
    assert peak["off"].encoding - peak["model"].encoding == 2 * 8_000_000  # all 10M weights, not CLIP-G's 2M alone
    assert peak["off"].generating - peak["model"].generating == 2 * 6_000_000

    dit = {f"layers.{i}.w.weight": ("BF16", 1000, 1000) for i in range(10)} | {"head.weight": ("BF16", 500, 1000)}
    components = _moss(model_root, dit)
    held = {
        m: _estimate("moss_image", components, PLAIN.model_copy(update={"cpu_offload": m})).generating
        for m in ("model", "streaming", "sequential")
    }
    assert held["model"] - held["streaming"] == 2 * 7_000_000  # three of ten blocks and the head stay
    assert held["streaming"] - held["sequential"] == 2 * 2_500_000


def test_offload_keeps_every_weight_in_ram(model_root):
    components = _sdxl(model_root)
    ram = lambda mode, **p: _estimate("sdxl", components, PLAIN.model_copy(update={"cpu_offload": mode}), **p).ram
    assert ram("off") == 0
    assert ram("model") == ram("streaming") == ram("sequential") == 2 * 10_000_000  # model_ema is never loaded
    _save(model_root / "sdxl/lora/a.safetensors", {"lora_unet_x.lora_down.weight": ("BF16", 8, 1000)})
    assert ram("model", loras=["a.safetensors"]) - ram("model") == 2 * 8_000


@pytest.mark.parametrize(
    ("arch", "params", "grows"),
    [
        ("sdxl", {"cfg": 7.0}, True),
        ("sdxl", {"cfg": 0.5}, False),
        ("moss_image", {"cfg": 3.0}, True),
        ("moss_image", {"slg_layers": [9], "slg_scale": 2.0}, True),
        ("moss_image", {"slg_layers": [9], "slg_scale": 0.0}, False),
    ],
)
def test_batched_guidance_branches_add_activations(model_root, arch, params, grows):
    components = _sdxl(model_root) if arch == "sdxl" else _moss(model_root)
    assert (_estimate(arch, components, **params).generating > _estimate(arch, components).generating) == grows


def test_cached_features_grow_with_copies_branches_and_batch(model_root):
    components = _krea2(model_root)

    def extra(cache, **params):
        on, off = (_estimate("krea2", components, cache=c, **params).generating for c in (cache, None))
        return on - off

    one = extra({"method": "teacache"})
    assert one == 1024 * 1024 // 256 * 6144 * 2  # one bf16 hidden state per image token
    assert extra({"method": "taylorseer", "order": 3}) == 4 * one
    assert extra({"method": "speckcast"}) == 0
    # Krea 2 runs its guidance branches one after another, but each keeps its own features
    assert extra({"method": "teacache"}, cfg=5.5, batch_size=2) == 4 * one


def test_decoding_depends_on_the_tile_and_not_the_image_when_tiled(model_root):
    components = _moss(model_root)
    decode = lambda size, **s: (
        _estimate("moss_image", components, PLAIN.model_copy(update=s), width=size, height=size).finishing
    )
    assert decode(1024) == decode(2048) < decode(1024, vae_tiling=False) < decode(2048, vae_tiling=False)
    assert decode(256) == decode(256, vae_tiling=False)


def _krea2(root):
    _save(root / "krea2/transformer/dit.safetensors", {"layers.0.proj.q.weight": ("BF16", 1000, 1000)})
    _save(root / "krea2/text_encoder/te.safetensors", {"model.layers.0.w.weight": ("BF16", 1000, 1000)})
    _save(root / "krea2/vae/vae.safetensors", {"decoder.conv_in.weight": ("F32", 100, 100)})
    return {"diffusion_model": "dit.safetensors", "text_encoder": "te.safetensors", "vae": "vae.safetensors"}


def test_batch_size_scales_generating_and_keeps_finishing_sliced(model_root):
    moss = _moss(model_root)
    one = _estimate("moss_image", moss, batch_size=1)
    two = _estimate("moss_image", moss, batch_size=2)
    four = _estimate("moss_image", moss, batch_size=4)
    guided = _estimate("moss_image", moss, cfg=3.0, batch_size=1)
    # moss_image scales per extra guidance/sample branch rather than duplicating fixed single-sample overhead
    assert two.generating - one.generating == guided.generating - one.generating > 0
    assert four.generating - one.generating == 3 * (two.generating - one.generating)
    untiled_one = _estimate("moss_image", moss, PLAIN.model_copy(update={"vae_tiling": False}), batch_size=1)
    untiled_four = _estimate("moss_image", moss, PLAIN.model_copy(update={"vae_tiling": False}), batch_size=4)
    assert 0 < four.finishing - one.finishing < one.finishing
    assert four.finishing - one.finishing == untiled_four.finishing - untiled_one.finishing

    # Small tiles + large batch hit torch.cat(decoded_slices) peak (2 * B * rgb)
    small_tile = PLAIN.model_copy(update={"vae_tiling": True, "vae_tile_size": 256})
    st_one = _estimate("moss_image", moss, small_tile, width=2048, height=2048, batch_size=1)
    st_two = _estimate("moss_image", moss, small_tile, width=2048, height=2048, batch_size=2)
    st_sixteen = _estimate("moss_image", moss, small_tile, width=2048, height=2048, batch_size=16)
    assert st_sixteen.finishing - st_one.finishing > 15 * (st_two.finishing - st_one.finishing)

    sdxl = _sdxl(model_root)
    sdxl_one = _estimate("sdxl", sdxl, batch_size=1)
    sdxl_two = _estimate("sdxl", sdxl, batch_size=2)
    sdxl_four = _estimate("sdxl", sdxl, batch_size=4)
    assert sdxl_two.generating - sdxl_one.generating > 0
    assert sdxl_four.generating - sdxl_one.generating == 3 * (sdxl_two.generating - sdxl_one.generating)

    # Krea 2's fixed text-stream activations scale per sample with batch_size
    krea = _krea2(model_root)
    k_1024_d = _estimate("krea2", krea, batch_size=2).generating - _estimate("krea2", krea, batch_size=1).generating
    k_1024_4 = _estimate("krea2", krea, batch_size=4).generating - _estimate("krea2", krea, batch_size=1).generating
    k_512_d = (
        _estimate("krea2", krea, width=512, height=512, batch_size=2).generating
        - _estimate("krea2", krea, width=512, height=512, batch_size=1).generating
    )
    assert k_1024_4 == 3 * k_1024_d > 0
    assert k_512_d > k_1024_d / 4


def test_lora_adds_its_weights_unless_fused_into_dense_ones(model_root):
    components = _moss(model_root)
    _save(model_root / "moss_image/lora/a.safetensors", {"layers.0.proj.q.lora_down.weight": ("F32", 8, 1000)})
    base = _estimate("moss_image", components).generating
    assert _estimate("moss_image", components, loras=["a.safetensors"]).generating - base == 2 * 8_000
    fused = PLAIN.model_copy(update={"lora_fuse": True})
    assert _estimate("moss_image", components, fused, loras=["a.safetensors"]).generating == base


def test_endpoint_returns_null_without_a_usable_model(model_root):
    components = _moss(model_root)
    request = lambda c: vram.VramRequest(architecture="moss_image", components=c, width=1024, height=1024, cfg=1)
    assert server.estimate_vram(request(components)) is not None
    assert server.estimate_vram(request({})) is None
    for broken in (b"", b"\xff" * 64, (2).to_bytes(8, "little") + b"[]", (8).to_bytes(8, "little") + b'{"a": 1}'):
        (model_root / "moss_image/transformer/dit.safetensors").write_bytes(broken)
        assert server.estimate_vram(request(components)) is None


def test_endpoint_uses_settings_override_when_provided(model_root, monkeypatch):
    components = _sdxl(model_root)
    saved = SystemSettings(cpu_offload="model")
    monkeypatch.setattr(server.settings, "load", lambda: saved)

    base = server.estimate_vram(
        vram.VramRequest(architecture="sdxl", components=components, width=1024, height=1024, cfg=1)
    )
    overridden = server.estimate_vram(
        vram.VramRequest(
            architecture="sdxl",
            components=components,
            width=1024,
            height=1024,
            cfg=1,
            settings=saved.model_copy(update={"cpu_offload": "off"}),
        )
    )
    assert base is not None and overridden is not None
    assert base.ram > 0 and overridden.ram == 0
    assert overridden.generating > base.generating
