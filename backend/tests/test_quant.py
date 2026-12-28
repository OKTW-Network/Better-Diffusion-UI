import json

import pytest
import torch
from safetensors.torch import save_file

from better_diffusion_ui import kitchen
from better_diffusion_ui.pipelines import quant
from better_diffusion_ui.pipelines.loading import instantiate_and_load, load_weights
from better_diffusion_ui.pipelines.quant import QuantLinear, QuantWeight, enable_quant_matmul

N, K, ROT = 32, 256, 16


def _hadamard(size: int) -> torch.Tensor:
    h4 = torch.tensor([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]], dtype=torch.float32)
    h = h4
    while h.shape[0] < size:
        h = torch.kron(h, h4)
    return h / size**0.5


def _rotate(w: torch.Tensor) -> torch.Tensor:
    return (w.view(N, K // ROT, ROT) @ _hadamard(ROT).T).view(N, K)


def _plane(codes: torch.Tensor, width: int) -> torch.Tensor:
    per_byte = 8 // width
    out = torch.zeros(N, K // per_byte, dtype=torch.int32)
    for j in range(per_byte):
        out |= (codes[:, j::per_byte] & ((1 << width) - 1)) << (width * j)
    return out.to(torch.uint8).view(torch.int8)


def _marker(conf: dict) -> torch.Tensor:
    return torch.tensor(list(json.dumps(conf).encode()), dtype=torch.uint8)


def _grouped(w: torch.Tensor, bits: int, fmt: str) -> dict[str, torch.Tensor]:
    wr = _rotate(w)
    half = 1 << (bits - 1)
    s_channel = wr.abs().amax(1) / 127
    s_rel = (wr.view(N, -1, 16).abs().amax(-1) / s_channel[:, None] / (half - 1)).to(torch.float8_e4m3fn)
    values = (wr.view(N, -1, 16) / (s_channel[:, None, None] * s_rel.float()[..., None])).round()
    values = values.clamp(-half, half - 1).to(torch.int32).view(N, K)
    extra = {}
    if bits == 3:  # reversed codebook, so a decoder that skips the lookup fails
        codes = half - 1 - values
        extra["weight_codebook"] = torch.arange(half - 1, -half - 1, -1, dtype=torch.float32)
        planes = [_plane(codes, 2), _plane(codes >> 2, 1)]
    else:
        codes = values + half
        planes = [_plane(codes, 4)] + ([_plane(codes >> 4, bits - 4)] if bits > 4 else [])
    return {
        "weight": torch.cat(planes, 1),
        "weight_s_rel": s_rel,
        "weight_s_channel": s_channel,
        "comfy_quant": _marker({"format": fmt, "convrot_groupsize": ROT}),
        **extra,
    }


def _w4a4(w: torch.Tensor) -> dict[str, torch.Tensor]:
    wr = _rotate(w)
    scale = wr.abs().amax(1) / 7
    nibbles = (wr / scale[:, None]).round().clamp(-8, 7).to(torch.int32) & 0xF
    return {
        "weight": (nibbles[:, 0::2] | (nibbles[:, 1::2] << 4)).to(torch.uint8).view(torch.int8),
        "weight_scale": scale,
        "comfy_quant": _marker({"format": "convrot_w4a4", "convrot_groupsize": ROT}),
    }


_LAYERS = ("fp8", "int8", "w3", "w4", "w5", "w6", "w4a4")


class _Model(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        for name in _LAYERS:
            setattr(self, name, torch.nn.Linear(K, N))


@pytest.mark.parametrize("rotation", [16, 256])
def test_comfy_quant_layers_load_quantized_and_match_dense(tmp_path, monkeypatch, rotation) -> None:
    monkeypatch.setitem(globals(), "ROT", rotation)
    torch.manual_seed(0)
    dense = {
        f"{n}.{p}": torch.randn(N, K) if p == "weight" else torch.randn(N) for n in _LAYERS for p in ("weight", "bias")
    }

    fp8_scale = dense["fp8.weight"].abs().amax() / 448
    wr = _rotate(dense["int8.weight"])
    int8_scale = wr.abs().amax(1, keepdim=True) / 127
    sd = {k: v for k, v in dense.items() if k.endswith(".bias")}
    sd |= {
        "scaled_fp8": torch.empty(0, dtype=torch.float8_e4m3fn),  # legacy marker
        "fp8.weight": (dense["fp8.weight"] / fp8_scale).to(torch.float8_e4m3fn),
        "fp8.scale_weight": fp8_scale,
        "int8.weight": (wr / int8_scale).round().to(torch.int8),
        "int8.weight_scale": int8_scale,
        "int8.comfy_quant": _marker({"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": ROT}),
    }
    for name, bits, fmt in (
        ("w3", 3, "w3a8_int8"),
        ("w4", 4, "asym_w4a8_int8"),
        ("w5", 5, "w5a8_int8"),
        ("w6", 6, "w6a8_int8"),
    ):
        sd |= {f"{name}.{k}": v for k, v in _grouped(dense[f"{name}.weight"], bits, fmt).items()}
    sd |= {f"w4a4.{k}": v for k, v in _w4a4(dense["w4a4.weight"]).items()}
    save_file(sd, tmp_path / "q.safetensors")

    model = instantiate_and_load(_Model, load_weights(tmp_path / "q.safetensors"), torch.float32, "test")

    x = torch.randn(3, K)
    tols = {"fp8": 0.07, "int8": 0.02, "w3": 0.4, "w4": 0.2, "w5": 0.1, "w6": 0.05, "w4a4": 0.2}
    for name, tol in tols.items():
        layer = getattr(model, name)
        assert isinstance(layer, QuantLinear) and not layer.qweight.is_floating_point()
        w = dense[f"{name}.weight"]
        assert (layer.weight - w).norm() / w.norm() < tol, name
        torch.testing.assert_close(layer(x), x @ layer.weight.T + dense[f"{name}.bias"])
        plain = layer.weight
        with monkeypatch.context() as m:
            m.setattr(torch.compiler, "is_compiling", lambda: True)  # torch.compile uses other decoders
            torch.testing.assert_close(layer.weight, plain)

    rows = torch.randn(2, 16, K)  # 32 rows: above _int_mm's minimum
    expected = {name: getattr(model, name)(rows) for name in _LAYERS}
    enable_quant_matmul(model, "cpu", compiled=True)
    for name in _LAYERS:
        layer = getattr(model, name)
        assert layer.quant_matmul, name
        y = layer(rows)
        tol = 0.05 if name == "fp8" else 0.02  # e4m3 activations keep 3 mantissa bits vs int8's 7
        assert y.shape == expected[name].shape and (y - expected[name]).norm() / expected[name].norm() < tol, name
        layer.quant_matmul = False

    monkeypatch.setattr(kitchen, "accelerates", lambda *_: True)  # comfy-kitchen has CPU versions of its kernels
    enable_quant_matmul(model, "cpu", compiled=False)
    fused = {n for n in _LAYERS if getattr(model, n).quant_matmul}
    assert fused == ({"int8", "w3", "w4", "w5", "w6"} if rotation == 256 else {"int8"})
    for name in fused:
        y = getattr(model, name)(rows)
        assert y.shape == expected[name].shape and (y - expected[name]).norm() / expected[name].norm() < 0.02, name


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an NVIDIA or AMD GPU")
def test_fused_int8_matmul_gives_the_same_output_every_time() -> None:
    weight = {"weight": torch.randint(-127, 128, (16384, 3072), dtype=torch.int8), "weight_scale": torch.tensor(0.001)}
    layer = QuantLinear(quant.QuantWeight("l", {"format": "int8_tensorwise"}, weight), torch.bfloat16, None).to("cuda")
    enable_quant_matmul(layer, "cuda", compiled=False)
    if not layer.quant_matmul:
        pytest.skip("no fused kernel for this GPU")
    x = torch.randn(4608, 3072, device="cuda", dtype=torch.bfloat16)
    with torch.inference_mode():
        expected = layer(x)
        changed = torch.stack([(layer(x) != expected).any() for _ in range(500)])
    assert not changed.any()


def test_unsloth_torchao_layers_load_quantized_and_match_dense(tmp_path, monkeypatch) -> None:
    torch.manual_seed(0)
    w_int8, w_fp8 = torch.randn(N, K), torch.randn(N, K)
    wr = _rotate(w_int8)
    int8_scale = wr.abs().amax(1, keepdim=True) / 126
    fp8_scale = w_fp8.abs().amax(1, keepdim=True) / 448
    sd = {
        "int8._weight_qdata": ((wr / int8_scale).round() + 1).to(torch.int8),
        "int8._weight_scale": int8_scale,
        "int8._weight_zero_point": torch.ones(N, 1, dtype=torch.int8),
        "fp8._weight_qdata": (w_fp8 / fp8_scale).to(torch.float8_e4m3fn),
        "fp8._weight_scale": fp8_scale,
        **{f"{n}.bias": torch.zeros(N) for n in _LAYERS},
        **{f"{n}.weight": torch.randn(N, K) for n in _LAYERS if n not in ("int8", "fp8")},
    }
    metadata = {
        "int8.weight": json.dumps({"_type": "Int8Tensor"}),
        "fp8.weight": json.dumps({"_type": "Float8Tensor"}),
        "unsloth_metadata": json.dumps({"activation_rotation_group": ROT, "activation_rotation_fqns": ["int8"]}),
    }
    save_file(sd, tmp_path / "u.safetensors", metadata=metadata)

    model = instantiate_and_load(_Model, load_weights(tmp_path / "u.safetensors"), torch.float32, "test")

    for name, w, tol in (("int8", w_int8, 0.02), ("fp8", w_fp8, 0.07)):
        layer = getattr(model, name)
        assert isinstance(layer, QuantLinear)
        assert (layer.weight - w).norm() / w.norm() < tol, name

    def no_fp8(*_):
        raise RuntimeError("no FP8 on this GPU")

    monkeypatch.setattr(quant, "_fp8_mm", no_fp8)
    enable_quant_matmul(model, "cpu", compiled=True)
    assert not model.int8.quant_matmul and not model.fp8.quant_matmul  # zero point and missing FP8 keep the dense path


def _tiled(scales: torch.Tensor) -> torch.Tensor:
    """Block scales in cuBLAS's tiled layout, placed by its documented offset formula."""
    n, cols = scales.shape
    padded_rows, padded_cols = -(-n // 128) * 128, -(-cols // 4) * 4
    out = torch.zeros(padded_rows * padded_cols)
    for r in range(n):
        for c in range(cols):
            out[(r // 128) * 128 * padded_cols + (c // 4) * 512 + (r % 32) * 16 + (r % 128) // 32 * 4 + c % 4] = scales[
                r, c
            ]
    return out.view(padded_rows, padded_cols)


def test_mxfp8_and_nvfp4_layers_load_quantized_and_match_dense(tmp_path, monkeypatch) -> None:
    torch.manual_seed(0)
    w_mx, w_nv, w_fp8 = torch.randn(N, K), torch.randn(N, K), torch.randn(N, K)
    pre_scale = torch.linspace(0.25, 4, K)  # inputs are multiplied by it, so stored weights are divided by it
    exp = torch.ceil(torch.log2(w_mx.view(N, -1, 32).abs().amax(-1) / 448))
    smoothed = (w_nv / pre_scale).view(N, -1, 16)
    scale_2 = smoothed.abs().amax() / (448 * 6)
    block_scales = (smoothed.abs().amax(-1) / 6 / scale_2).to(torch.float8_e4m3fn)
    values = smoothed / (block_scales.float() * scale_2)[..., None]
    grid = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
    codes = ((values.abs()[..., None] - grid).abs().argmin(-1) | ((values < 0).long() << 3)).view(N, K)
    sd = {
        "mx.weight": (w_mx.view(N, -1, 32) / 2 ** exp[..., None]).view(N, K).to(torch.float8_e4m3fn),
        "mx.weight_scale": _tiled(exp + 127).to(torch.uint8),
        "nv.weight": ((codes[:, 0::2] << 4) | codes[:, 1::2]).to(torch.uint8),
        "nv.weight_scale": _tiled(block_scales.float()).to(torch.float8_e4m3fn),
        "nv.weight_scale_2": scale_2,
        "nv.pre_quant_scale": pre_scale,
        **{f"{n}.bias": torch.zeros(N) for n in (*_LAYERS, "mx", "nv")},
        **{f"{n}.weight": torch.randn(N, K) for n in _LAYERS},
        "fp8.weight": (w_fp8 / pre_scale).to(torch.float8_e4m3fn),
        "fp8.pre_quant_scale": pre_scale.clone(),
    }
    formats = {"mx": "mxfp8", "nv": "nvfp4", "fp8": "float8_e4m3fn"}
    metadata = {"_quantization_metadata": json.dumps({"layers": {n: {"format": f} for n, f in formats.items()}})}
    save_file(sd, tmp_path / "b.safetensors", metadata=metadata)

    class Model(_Model):
        def __init__(self) -> None:
            super().__init__()
            self.mx, self.nv = torch.nn.Linear(K, N), torch.nn.Linear(K, N)

    model = instantiate_and_load(Model, load_weights(tmp_path / "b.safetensors"), torch.float32, "test")

    for name, w, tol in (("mx", w_mx, 0.04), ("nv", w_nv, 0.12), ("fp8", w_fp8, 0.07)):
        layer = getattr(model, name)
        assert isinstance(layer, QuantLinear)
        assert (layer.weight - w).norm() / w.norm() < tol, name
    monkeypatch.setattr(quant, "_fp8_mm", lambda *_: None)
    enable_quant_matmul(model, "cpu", compiled=True)
    for name in formats:  # the FP8 / INT8 paths ignore block scales and pre_quant_scale
        assert not getattr(model, name).quant_matmul, name

    save_file(sd | {"nv.pre_quant_scale": pre_scale[:-1].clone()}, tmp_path / "b.safetensors", metadata=metadata)
    with pytest.raises(ValueError, match="pre_quant_scale"):
        load_weights(tmp_path / "b.safetensors")


def test_asymmetric_w4a8_correction_is_applied(tmp_path) -> None:
    torch.manual_seed(0)
    groups = K // 16
    wr = torch.randn(N, groups, 16) + 3 * torch.randn(N, groups, 1)
    low = wr.amin(-1)
    step = (wr.amax(-1) - low) / 15
    s_channel = 8 * step.amax(1) / 127
    codes = ((wr - low[..., None]) / step[..., None]).round().clamp(0, 15).to(torch.int32).view(N, K)
    sd = {
        "a.weight": _plane(codes, 4),
        "a.weight_s_rel": step / s_channel[:, None],
        "a.weight_s_channel": s_channel,
        "a.weight_correction": (8 * step + low).T.contiguous(),
        "a.comfy_quant": _marker({"format": "asym_w4a8_int8", "convrot_groupsize": ROT}),
    }
    save_file(sd, tmp_path / "a.safetensors")
    dense = _rotate(wr.view(N, K))

    def load():
        return load_weights(tmp_path / "a.safetensors")

    model = instantiate_and_load(
        lambda: torch.nn.ModuleDict({"a": torch.nn.Linear(K, N, bias=False)}), load(), torch.float32, "test"
    )
    assert (model["a"].weight - dense).norm() / dense.norm() < 0.05

    x = torch.randn(32, K)
    expected = model["a"](x)
    enable_quant_matmul(model, "cpu", compiled=True)
    assert (model["a"](x) - expected).norm() / expected.norm() < 0.02

    parts = load()["a.weight"].chunk(2, dim=0)
    torch.testing.assert_close(torch.cat([p.dequantize() for p in parts]), model["a"].weight)

    save_file(sd | {"a.weight_correction": sd["a.weight_correction"][:, :-1].contiguous()}, tmp_path / "a.safetensors")
    with pytest.raises(ValueError, match="weight_correction"):
        load()


def test_scaled_weights_without_a_known_marker_are_rejected(tmp_path) -> None:
    sd = {"a.weight": torch.randn(N, K).to(torch.float8_e4m3fn), "a.weight_scale": torch.rand(N, 1)}
    save_file(sd, tmp_path / "ct.safetensors")

    with pytest.raises(ValueError, match="a.weight_scale"):
        load_weights(tmp_path / "ct.safetensors")


def test_quant_weight_chunk_splits_rows_without_dequantizing(tmp_path) -> None:
    torch.manual_seed(0)
    save_file(
        {f"qkv.{k}": v for k, v in _grouped(torch.randn(N, K), 4, "asym_w4a8_int8").items()}, tmp_path / "q.safetensors"
    )
    grouped = load_weights(tmp_path / "q.safetensors")["qkv.weight"]
    tiled = {
        "weight": torch.randint(256, (256, K // 2), dtype=torch.uint8),
        "weight_scale": torch.rand(256, K // 16).to(torch.float8_e4m3fn),
        "weight_scale_2": torch.tensor(0.5),
    }
    flat = tiled | {"weight_scale": tiled["weight_scale"].flatten()}

    for qw in (grouped, *(QuantWeight("qkv", {"format": "nvfp4"}, dict(t)) for t in (tiled, flat))):
        parts = qw.chunk(2, dim=0)
        assert all(isinstance(p, QuantWeight) for p in parts)
        assert [p.shape for p in parts] == [torch.Size((qw.shape[0] // 2, K))] * 2
        torch.testing.assert_close(torch.cat([p.dequantize() for p in parts]), qw.dequantize())
