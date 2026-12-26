import hashlib

import numpy as np
import pytest
import torch
from gguf import GGML_QUANT_SIZES, MODEL_ARCH, GGMLQuantizationType, GGUFWriter, get_tensor_name_map
from gguf.quants import dequantize, quantize
from transformers import Qwen3_5TextConfig, Qwen3_5TextModel

from better_diffusion_ui import models, settings, vram
from better_diffusion_ui.pipelines import gguf_blocks
from better_diffusion_ui.pipelines.loading import instantiate_and_load, load_weights, report_load
from better_diffusion_ui.pipelines.quant import QuantLinear, enable_quant_matmul

F16, F32, Q4, Q8 = (GGMLQuantizationType[name] for name in ("F16", "F32", "Q4_0", "Q8_0"))


@pytest.fixture(params=[True, False], ids=["fast", "mmap"])
def fast(tmp_path, monkeypatch, request):
    monkeypatch.setattr(settings, "SETTINGS_PATH", tmp_path / "settings.json")
    settings.save(settings.SystemSettings(fast_safetensors=request.param))


def _write(path, tensors, arch="test", fields=None):
    """A .gguf file of {name: (tensor or raw blocks, type)}; rows of partial blocks are flattened like ComfyUI's."""
    writer = GGUFWriter(path, arch)
    writer.add_array("tokenizer.ggml.tokens", ["a", "bc", ""])  # a string array to skip
    for key, value in (fields or {}).items():
        writer.add_uint32(key, value)
    for name, (tensor, kind) in tensors.items():
        if isinstance(tensor, np.ndarray):
            writer.add_tensor(name, tensor, raw_dtype=kind)
            continue
        data = tensor.float().numpy()
        if kind in (Q4, Q8) and (data.ndim != 2 or data.shape[-1] % 32):
            writer.add_array(f"comfy.gguf.orig_shape.{name}", list(data.shape))
            data = data.reshape(-1, 32)
        writer.add_tensor(name, quantize(data, kind), raw_dtype=kind)
    path.parent.mkdir(parents=True, exist_ok=True)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


class _Model(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q8 = torch.nn.Linear(64, 32)
        self.q4 = torch.nn.Linear(64, 32, bias=False)
        self.reshaped = torch.nn.Linear(40, 32, bias=False)
        self.conv = torch.nn.Conv2d(4, 8, 3, bias=False)


def test_gguf_layers_load_quantized_and_match_dense(tmp_path, fast) -> None:
    torch.manual_seed(0)
    dense = {k: torch.randn_like(v) for k, v in _Model().state_dict().items()}
    kinds = {"q8.weight": Q8, "q8.bias": F16, "q4.weight": Q4, "reshaped.weight": Q8, "conv.weight": Q8}
    _write(tmp_path / "m.gguf", {k: (v, kinds[k]) for k, v in dense.items()})

    sd = load_weights(tmp_path / "m.gguf")
    for name in ("q8.weight", "reshaped.weight"):  # rows of whole blocks and rows that share blocks
        parts = sd[name].chunk(2)
        torch.testing.assert_close(torch.cat([p.dequantize() for p in parts]), sd[name].dequantize())
    model = instantiate_and_load(_Model, sd, torch.float32, "test")
    enable_quant_matmul(model, "cpu", compiled=True)  # must leave GGUF's packed blocks alone

    for name, tol in (("q8", 0.01), ("q4", 0.12), ("reshaped", 0.01)):
        layer = getattr(model, name)
        weight = dense[f"{name}.weight"]
        assert isinstance(layer, QuantLinear) and layer.qweight.numel() < weight.numel() * 1.1
        x = torch.randn(32, layer.in_features)
        want = torch.nn.functional.linear(x, weight, dense.get(f"{name}.bias"))
        assert (layer(x) - want).norm() / want.norm() < tol, name
    torch.testing.assert_close(model.conv.weight.data, dense["conv.weight"], atol=0.03, rtol=0)


@pytest.mark.parametrize("overlap", [False, True])
def test_gguf_hash_covers_padding_and_shared_bytes_once(tmp_path, fast, overlap) -> None:
    path = tmp_path / "m.gguf"
    _write(path, {f"{name}.bias": (torch.randn(21), F32) for name in "abc"})  # 84 bytes each, aligned to 32
    if overlap:
        data = bytearray(path.read_bytes())
        offset = data.index(b"b.bias") + 6 + 4 + 8 + 4  # after the name, dimension count, dimension and type
        data[offset : offset + 8] = (32).to_bytes(8, "little")
        path.write_bytes(data)
    digests = []

    with report_load(
        [path],
        lambda *_a, **_k: None,
        None,
        lambda: False,
        unhashed={path: path},
        on_hash=lambda *a: digests.append(a[1]),
    ):
        load_weights(path)

    assert digests == [hashlib.sha256(path.read_bytes()).hexdigest().upper()]


@pytest.mark.parametrize("kind", gguf_blocks.DECODERS, ids=lambda k: k.name)
def test_block_decoders_match_the_reference(tmp_path, kind) -> None:
    raw = np.random.default_rng(0).integers(0, 256, (64, 4 * GGML_QUANT_SIZES[kind][1]), dtype=np.uint8)
    _write(tmp_path / "m.gguf", {"a.weight": (raw, kind)})

    got = load_weights(tmp_path / "m.gguf")["a.weight"].dequantize().numpy()
    with np.errstate(invalid="ignore"):  # random scales include inf and nan
        want = dequantize(raw, kind)
    valid = np.isfinite(want).reshape(-1, GGML_QUANT_SIZES[kind][0]).all(1)
    assert got.shape == want.shape and valid.mean() > 0.8
    pick = lambda a: a.reshape(len(valid), -1)[valid]
    np.testing.assert_allclose(pick(got), pick(want), rtol=1e-5)


@pytest.mark.parametrize("names", [("Q4_0", "Q4_K"), ("Q5_0", "Q5_K")])
def test_compiled_blocks_of_equally_sized_types_use_their_own_decoder(tmp_path, names) -> None:
    kinds = [GGMLQuantizationType[name] for name in names]
    rng = np.random.default_rng(0)
    raw = [
        rng.integers(0, 60, (8, 256 // block * size), dtype=np.uint8)
        for block, size in map(GGML_QUANT_SIZES.get, kinds)
    ]
    _write(tmp_path / "m.gguf", {f"{i}.weight": blocks for i, blocks in enumerate(zip(raw, kinds))})
    layers = instantiate_and_load(
        lambda: torch.nn.ModuleList(torch.nn.Linear(256, 8, bias=False) for _ in kinds),
        load_weights(tmp_path / "m.gguf"),
        torch.float32,
        "test",
    )

    x = torch.randn(4, 256)
    want = [layer(x) for layer in layers]
    for layer in layers:
        layer.compile(backend="aot_eager")
    for layer, y in zip(layers, want):
        torch.testing.assert_close(layer(x), y)


_QWEN = {
    "vocab_size": 64,
    "hidden_size": 64,
    "intermediate_size": 96,
    "num_hidden_layers": 4,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 32,
    "linear_num_key_heads": 2,
    "linear_num_value_heads": 4,
    "linear_key_head_dim": 16,
    "linear_value_head_dim": 16,
}
_LLAMA_CPP_NAMES = get_tensor_name_map(MODEL_ARCH.QWEN35, _QWEN["num_hidden_layers"])


def _to_llama_cpp(key: str, t: torch.Tensor) -> tuple[str, torch.Tensor]:
    """What llama.cpp's converter does to one Qwen3.5 tensor: V heads go from (K head, V) to (V, K head) order."""
    swap = lambda v: v.unflatten(0, (2, 2, -1)).transpose(0, 1).flatten(0, 2)
    if "in_proj_qkv" in key or "conv1d" in key:
        t = torch.cat((t[:64], swap(t[64:]))).squeeze()
    elif any(name in key for name in ("in_proj_z", "in_proj_a", "in_proj_b", "dt_bias")):
        t = swap(t)
    elif "A_log" in key:
        t = -swap(t).exp()
    elif "out_proj" in key:
        t = swap(t.T).T
    elif key.endswith("norm.weight") and "linear_attn" not in key:
        t = t + 1
    name = _LLAMA_CPP_NAMES.get_name(f"model.{key}", try_suffixes=(".weight",))
    return name or f"blk.{key.split('.')[1]}.ssm_dt.bias", t.contiguous()  # the map lacks dt_bias


@pytest.mark.parametrize("out_proj", [F32, Q8])
def test_qwen35_gguf_encodes_like_the_original(tmp_path, fast, out_proj) -> None:
    torch.manual_seed(0)
    original = Qwen3_5TextModel(Qwen3_5TextConfig(**_QWEN)).eval()
    sd = {k: torch.randn_like(v) * 0.3 for k, v in original.state_dict().items()}
    original.load_state_dict(sd)
    converted = dict(_to_llama_cpp(k, v) for k, v in sd.items())
    _write(
        tmp_path / "te.gguf",
        {k: (v, out_proj if ".ssm_out." in k else F32) for k, v in converted.items()},
        "qwen35",
        {"qwen35.ssm.group_count": 2, "qwen35.ssm.state_size": 16, "qwen35.ssm.inner_size": 64},
    )

    loaded = instantiate_and_load(
        lambda: Qwen3_5TextModel(Qwen3_5TextConfig(**_QWEN)),
        load_weights(tmp_path / "te.gguf"),
        torch.float32,
        "te",
    ).eval()

    ids = torch.arange(20)[None]
    with torch.no_grad():
        got, want = loaded(ids).last_hidden_state, original(ids).last_hidden_state
    assert (got - want).norm() / want.norm() < (1e-5 if out_proj == F32 else 0.05)
    # streaming repoints a buffer's .data at the next layer's unfinished copy, so layers must not share one
    buffers = [id(b) for layer in loaded.layers for b in layer.buffers()]
    assert len(buffers) == len(set(buffers))


def test_unusable_gguf_files_are_rejected_with_a_reason(tmp_path) -> None:
    path = tmp_path / "m.gguf"
    _write(path, {"a.weight": (np.zeros((2, 66), dtype=np.uint8), GGMLQuantizationType.IQ2_XXS)})
    with pytest.raises(ValueError, match="IQ2_XXS"):
        load_weights(path)

    weight = {"a.weight": (torch.zeros(4, 64), Q8)}
    for key, reason in (("prism.hadamard.block_size", "Hadamard"), ("split.count", "split")):
        _write(path, weight, fields={key: 256})
        with pytest.raises(ValueError, match=f"m.gguf.*{reason}"):
            load_weights(path)

    _write(path, weight)
    data = path.read_bytes()
    for size in (0, 6, 60, len(data) - 100):
        path.write_bytes(data[:size])
        with pytest.raises(ValueError, match="m.gguf"):
            load_weights(path)


def test_vram_estimate_counts_gguf_layers_quantized_and_the_rest_dense(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(models, "MODELS", tmp_path)
    layer, embedding = torch.zeros(64, 64), torch.zeros(1024, 64)
    _write(tmp_path / "moss_image/transformer/dit.gguf", {"layers.0.proj.q.weight": (layer, Q8)})
    _write(
        tmp_path / "moss_image/text_encoder/te.gguf",
        {"token_embd.weight": (embedding, Q8), "blk.0.ffn_up.weight": (layer, Q8), "output.weight": (embedding, Q8)},
    )
    _write(tmp_path / "moss_image/vae/ignored.gguf", {"a.weight": (layer, Q8)})
    (tmp_path / "moss_image/vae/vae.safetensors").write_bytes((2).to_bytes(8, "little") + b"{}")

    assert [list(models.model_files(f"moss_image/{f}")) for f in ("transformer", "text_encoder", "vae")] == [
        ["dit.gguf"],
        ["te.gguf"],
        ["vae.safetensors"],
    ]
    request = vram.VramRequest(
        architecture="moss_image",
        components={"diffusion_model": "dit.gguf", "text_encoder": "te.gguf", "vae": "vae.safetensors"},
        width=1024,
        height=1024,
        cfg=1.0,
    )
    q8_bytes = 64 * 64 * 34 // 32
    assert vram.estimate(request, settings.SystemSettings(cpu_offload="model")).ram == 2 * q8_bytes + 1024 * 64 * 2
