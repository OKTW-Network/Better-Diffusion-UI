import json

import pytest
import torch
from safetensors.torch import save_file

from better_diffusion_ui.pipelines import quant
from better_diffusion_ui.pipelines.common import instantiate_and_load, load_safetensors
from better_diffusion_ui.pipelines.quant import QuantLinear, enable_quant_matmul

N, K, ROT = 32, 64, 16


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


def test_comfy_quant_layers_load_quantized_and_match_dense(tmp_path) -> None:
    torch.manual_seed(0)
    dense = {f"{n}.{p}": torch.randn(N, K) if p == "weight" else torch.randn(N) for n in _LAYERS for p in ("weight", "bias")}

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
    for name, bits, fmt in (("w3", 3, "w3a8_int8"), ("w4", 4, "asym_w4a8_int8"), ("w5", 5, "w5a8_int8"), ("w6", 6, "w6a8_int8")):
        sd |= {f"{name}.{k}": v for k, v in _grouped(dense[f"{name}.weight"], bits, fmt).items()}
    sd |= {f"w4a4.{k}": v for k, v in _w4a4(dense["w4a4.weight"]).items()}
    save_file(sd, tmp_path / "q.safetensors")

    model = instantiate_and_load(_Model, load_safetensors(tmp_path / "q.safetensors"), torch.float32, "test")

    x = torch.randn(3, K)
    tols = {"fp8": 0.07, "int8": 0.02, "w3": 0.4, "w4": 0.2, "w5": 0.1, "w6": 0.05, "w4a4": 0.2}
    for name, tol in tols.items():
        layer = getattr(model, name)
        assert isinstance(layer, QuantLinear) and not layer.qweight.is_floating_point()
        w = dense[f"{name}.weight"]
        assert (layer.weight - w).norm() / w.norm() < tol, name
        torch.testing.assert_close(layer(x), x @ layer.weight.T + dense[f"{name}.bias"])

    rows = torch.randn(2, 16, K)  # 32 rows: above _int_mm's minimum
    expected = {name: getattr(model, name)(rows) for name in _LAYERS}
    enable_quant_matmul(model, "cpu")
    for name in _LAYERS:
        layer = getattr(model, name)
        assert layer.quant_matmul, name
        y = layer(rows)
        tol = 0.05 if name == "fp8" else 0.02  # e4m3 activations keep 3 mantissa bits vs int8's 7
        assert y.shape == expected[name].shape and (y - expected[name]).norm() / expected[name].norm() < tol, name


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

    model = instantiate_and_load(_Model, load_safetensors(tmp_path / "u.safetensors"), torch.float32, "test")

    for name, w, tol in (("int8", w_int8, 0.02), ("fp8", w_fp8, 0.07)):
        layer = getattr(model, name)
        assert isinstance(layer, QuantLinear)
        assert (layer.weight - w).norm() / w.norm() < tol, name

    def no_fp8(*_):
        raise RuntimeError("no FP8 on this GPU")

    monkeypatch.setattr(quant, "_fp8_mm", no_fp8)
    enable_quant_matmul(model, "cpu")
    assert not model.int8.quant_matmul and not model.fp8.quant_matmul  # zero point and missing FP8 keep the dense path


def test_scaled_weights_without_a_known_marker_are_rejected(tmp_path) -> None:
    sd = {"a.weight": torch.randn(N, K).to(torch.float8_e4m3fn), "a.weight_scale": torch.rand(N, 1)}
    save_file(sd, tmp_path / "ct.safetensors")

    with pytest.raises(ValueError, match="a.weight_scale"):
        load_safetensors(tmp_path / "ct.safetensors")


def test_quant_weight_chunk_splits_rows_without_dequantizing(tmp_path) -> None:
    torch.manual_seed(0)
    save_file({f"qkv.{k}": v for k, v in _grouped(torch.randn(N, K), 4, "asym_w4a8_int8").items()}, tmp_path / "q.safetensors")
    qw = load_safetensors(tmp_path / "q.safetensors")["qkv.weight"]

    parts = qw.chunk(2, dim=0)

    assert [p.shape for p in parts] == [torch.Size((N // 2, K))] * 2
    torch.testing.assert_close(torch.cat([p.dequantize() for p in parts]), qw.dequantize())
