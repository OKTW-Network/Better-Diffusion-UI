import json

import pytest
import torch
from comfy_kitchen.backends.eager.svdquant import _GELU_UNSIGNED_SHIFT
from peft import LoraConfig, inject_adapter_in_model
from safetensors.torch import save_file

from better_diffusion_ui import kitchen
from better_diffusion_ui.pipelines import lora, quant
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


def _nvfp4(w: torch.Tensor, pre_scale: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
    n, k = w.shape
    smoothed = (w if pre_scale is None else w / pre_scale).view(n, -1, 16)
    scale_2 = smoothed.abs().amax() / (448 * 6)
    block_scales = (smoothed.abs().amax(-1) / 6 / scale_2).to(torch.float8_e4m3fn)
    values = smoothed / (block_scales.float() * scale_2).clamp_min(1e-12)[..., None]
    grid = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
    codes = ((values.abs()[..., None] - grid).abs().argmin(-1) | ((values < 0).long() << 3)).view(n, k)
    out = {
        "weight": ((codes[:, 0::2] << 4) | codes[:, 1::2]).to(torch.uint8),
        "weight_scale": _tiled(block_scales.float()).to(torch.float8_e4m3fn),
        "weight_scale_2": scale_2,
    }
    if pre_scale is not None:
        out["pre_quant_scale"] = pre_scale
    return out


def _mxfp8(w: torch.Tensor) -> dict[str, torch.Tensor]:
    n, k = w.shape
    exp = torch.ceil(torch.log2(w.view(n, -1, 32).abs().amax(-1).clamp_min(1e-12) / 448))
    return {
        "weight": (w.view(n, -1, 32) / 2 ** exp[..., None]).view(n, k).to(torch.float8_e4m3fn),
        "weight_scale": _tiled(exp + 127).to(torch.uint8),
    }


def _attach_lora(model: torch.nn.Module, name: str, x: torch.Tensor) -> torch.Tensor:
    inject_adapter_in_model(
        LoraConfig(r=4, lora_alpha=4, target_modules=[name], init_lora_weights=False), model, adapter_name="lora0"
    )
    delta = model[name].lora_B["lora0"](model[name].lora_A["lora0"](x))
    pipe = type("P", (), {"components": {"transformer": model}})()
    lora.unwrap_peft(pipe)
    lora.set_weights(pipe, [0.5])
    return delta


def test_mxfp8_and_nvfp4_layers_load_quantized_and_match_dense(tmp_path, monkeypatch) -> None:
    torch.manual_seed(0)
    w_mx, w_nv, w_fp8 = torch.randn(N, K), torch.randn(N, K), torch.randn(N, K)
    pre_scale = torch.linspace(0.25, 4, K)  # inputs are multiplied by it, so stored weights are divided by it
    sd = {
        **{f"mx.{key}": v for key, v in _mxfp8(w_mx).items()},
        **{f"nv.{key}": v for key, v in _nvfp4(w_nv, pre_scale).items()},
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


def _awq(w: torch.Tensor, group: int = 64, *, alias: bool = False) -> dict[str, torch.Tensor]:
    n, k = w.shape
    wg = w.view(n, k // group, group)
    low = wg.amin(-1)
    scale = ((wg.amax(-1) - low) / 15).clamp_min(1e-6)
    codes = ((wg - low[..., None]) / scale[..., None]).round().clamp(0, 15).to(torch.int32).view(n, k)
    zeros = (low + 8 * scale).t().contiguous()
    return {
        "weight": (codes[:, 0::2] | (codes[:, 1::2] << 4)).to(torch.uint8).view(torch.int8),
        "weight_scale": scale.t().contiguous(),
        "weight_zeros" if alias else "weight_zero": zeros,
        "comfy_quant": _marker({"format": "awq_w4a16", "group_size": group}),
    }


def _pack_tile_w4a4(qweight: torch.Tensor, wscales: torch.Tensor, proj_up: torch.Tensor):
    n, k_half = qweight.shape
    k_groups = k_half // 32
    n_tiles = n // 128
    q_tile = qweight.view(n_tiles, 32, 4, k_groups, 32).permute(0, 3, 1, 2, 4).reshape(n_tiles, k_groups, 32, 128)
    s_tile = wscales.view(k_groups, n_tiles, 128).permute(1, 0, 2).contiguous()
    u_tile = proj_up.view(n_tiles, 128, proj_up.shape[1]).permute(0, 2, 1).contiguous()
    return q_tile.contiguous(), s_tile, u_tile


def _svdquant(
    w_res: torch.Tensor,
    proj_down: torch.Tensor,
    proj_up: torch.Tensor,
    smooth: torch.Tensor,
    *,
    tile_packed: bool = False,
    act_unsigned: bool = False,
    alias: bool = False,
) -> dict[str, torch.Tensor]:
    n, k = w_res.shape
    wg = w_res.view(n, k // 64, 64)
    scale = (wg.abs().amax(-1) / 7).clamp_min(1e-6)
    codes = ((wg / scale[..., None]).round().clamp(-7, 7).to(torch.int32) & 0xF).view(n, k)
    qweight = (codes[:, 0::2] | (codes[:, 1::2] << 4)).to(torch.uint8).view(torch.int8)
    wscales = scale.t().contiguous()
    if tile_packed:
        qweight, wscales, proj_up = _pack_tile_w4a4(qweight, wscales, proj_up)
    down_key, up_key, smooth_key = (
        ("weight_proj_down", "weight_proj_up", "weight_smooth_factor")
        if alias
        else ("proj_down", "proj_up", "smooth_factor")
    )
    return {
        "weight": qweight,
        "weight_scale": wscales,
        down_key: proj_down,
        up_key: proj_up,
        smooth_key: smooth,
        "comfy_quant": _marker({"format": "svdquant_w4a4", "act_unsigned": act_unsigned}),
    }


def test_awq_w4a16_loads_chunks_runs_fused_and_with_lora(tmp_path, monkeypatch) -> None:
    torch.manual_seed(0)
    n, k = 64, 128
    w_a, w_b = torch.randn(n, k), torch.randn(n, k)
    bias = torch.randn(n)
    sd = {
        **{f"a.{key}": v for key, v in _awq(w_a, alias=False).items()},
        **{f"b.{key}": v for key, v in _awq(w_b, alias=True).items()},
        "a.bias": bias,
        "b.bias": bias.clone(),
    }
    save_file(sd, tmp_path / "awq.safetensors")

    def factory():
        return torch.nn.ModuleDict({"a": torch.nn.Linear(k, n), "b": torch.nn.Linear(k, n)})

    loaded = load_weights(tmp_path / "awq.safetensors")
    model = instantiate_and_load(factory, dict(loaded), torch.bfloat16, "test")
    for name, w in (("a", w_a), ("b", w_b)):
        layer = model[name]
        assert isinstance(layer, QuantLinear)
        assert (layer.weight.float() - w).norm() / w.norm() < 0.15

    parts = loaded["a.weight"].chunk(2, dim=0)
    assert all(isinstance(p, QuantWeight) for p in parts)
    torch.testing.assert_close(torch.cat([p.dequantize() for p in parts]), loaded["a.weight"].dequantize())

    x_small = torch.randn(2, k, dtype=torch.bfloat16)
    x_big = torch.randn(32, k, dtype=torch.bfloat16)
    exp_small, exp_big = model["a"](x_small), model["a"](x_big)

    monkeypatch.setattr(kitchen, "accelerates", lambda *_: True)
    enable_quant_matmul(model, "cpu", compiled=True)
    assert not model["a"].quant_matmul
    enable_quant_matmul(model, "cpu", compiled=False)
    assert model["a"].quant_matmul

    torch.testing.assert_close(model["a"](x_small), exp_small, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(model["a"](x_big), exp_big, atol=2e-2, rtol=2e-2)
    # fp32 inputs stay on the dense path even when quant_matmul is enabled
    fp32_layer = QuantLinear(loaded["a.weight"], torch.float32, bias.float())
    enable_quant_matmul(fp32_layer, "cpu", compiled=False)
    assert fp32_layer.quant_matmul
    x_fp32 = x_small.float()
    torch.testing.assert_close(fp32_layer(x_fp32), x_fp32 @ fp32_layer.weight.T + bias.float())

    # LoRA works on both fused and dense paths
    delta = _attach_lora(model, "a", x_small)
    torch.testing.assert_close(model["a"](x_small), exp_small + 0.5 * delta, atol=2e-2, rtol=2e-2)
    model["a"].quant_matmul = False
    torch.testing.assert_close(model["a"](x_small), exp_small + 0.5 * delta, atol=2e-2, rtol=2e-2)

    bad = dict(sd)
    del bad["a.weight_zero"]
    save_file(bad, tmp_path / "awq_missing.safetensors")
    with pytest.raises(ValueError, match="weight_zero"):
        load_weights(tmp_path / "awq_missing.safetensors")


@pytest.mark.parametrize("tile_packed,act_unsigned", [(False, False), (False, True), (True, False), (True, True)])
def test_svdquant_w4a4_loads_chunks_runs_fused_and_with_lora(
    tmp_path, monkeypatch, tile_packed: bool, act_unsigned: bool
) -> None:
    monkeypatch.setattr(torch.version, "hip", None)
    torch.manual_seed(0)
    n, k, r = 256, 128, 8
    w_res = torch.randn(n, k)
    proj_down = torch.randn(k, r) * 0.1
    proj_up = torch.randn(n, r) * 0.1
    smooth = torch.linspace(0.5, 2.0, k)
    bias = torch.randn(n)
    sd = {
        **{
            f"s.{key}": v
            for key, v in _svdquant(
                w_res, proj_down, proj_up, smooth, tile_packed=tile_packed, act_unsigned=act_unsigned, alias=tile_packed
            ).items()
        },
        "s.bias": bias,
    }
    save_file(sd, tmp_path / "svdq.safetensors")

    def factory():
        return torch.nn.ModuleDict({"s": torch.nn.Linear(k, n)})

    loaded = load_weights(tmp_path / "svdq.safetensors")
    model = instantiate_and_load(factory, dict(loaded), torch.bfloat16, "test")
    layer = model["s"]
    assert isinstance(layer, QuantLinear)
    assert layer.qweight.dim() == (4 if tile_packed else 2)

    parts = loaded["s.weight"].chunk(2, dim=0)
    assert all(isinstance(p, QuantWeight) for p in parts)
    torch.testing.assert_close(torch.cat([p.dequantize() for p in parts]), loaded["s.weight"].dequantize())

    x = torch.randn(4, k, dtype=torch.bfloat16)
    if act_unsigned:
        x = x.abs()
    x_main = (x + _GELU_UNSIGNED_SHIFT) if act_unsigned else x
    ref = (x_main.float() / smooth) @ w_res.T + (x.float() @ proj_down) @ proj_up.T + bias
    dense_out = layer(x)
    assert (dense_out.float() - ref).norm() / ref.norm() < 0.15
    if act_unsigned:
        nobias_layer = QuantLinear(loaded["s.weight"], torch.bfloat16, None)
        torch.testing.assert_close(nobias_layer(x), dense_out - bias.to(torch.bfloat16), atol=0.1, rtol=0.05)

    # Non-tile-aligned chunk and HIP 4D-to-2D unpack on tile-packed weights
    if tile_packed:
        with monkeypatch.context() as m:
            m.setattr(torch.version, "hip", "6.0")
            hip_layer = QuantLinear(loaded["s.weight"], torch.bfloat16, bias.to(torch.bfloat16))
        assert hip_layer.qweight.dim() == 2
        torch.testing.assert_close(hip_layer(x), dense_out)

        small_data = _svdquant(
            w_res[:128], proj_down, proj_up[:128], smooth, tile_packed=True, act_unsigned=act_unsigned
        )
        small_qw = QuantWeight("s", {"format": "svdquant_w4a4", "act_unsigned": act_unsigned}, small_data)
        small_parts = small_qw.chunk(2, dim=0)
        assert all(isinstance(p, QuantWeight) and p.tensors["weight"].dim() == 2 for p in small_parts)
        torch.testing.assert_close(torch.cat([p.dequantize() for p in small_parts]), small_qw.dequantize())

    monkeypatch.setattr(kitchen, "accelerates", lambda *_: True)
    enable_quant_matmul(model, "cpu", compiled=True)
    assert not layer.quant_matmul
    enable_quant_matmul(model, "cpu", compiled=False)
    assert layer.quant_matmul

    fused_out = layer(x)
    assert (fused_out.float() - dense_out.float()).norm() / dense_out.float().norm() < 0.2

    # LoRA must see unshifted x even when act_unsigned=True
    delta = _attach_lora(model, "s", x)
    torch.testing.assert_close(layer(x), fused_out + 0.5 * delta, atol=0.1, rtol=0.05)
    layer.quant_matmul = False
    torch.testing.assert_close(layer(x), dense_out + 0.5 * delta, atol=0.1, rtol=0.05)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an NVIDIA or AMD GPU")
def test_fused_awq_on_gpu() -> None:
    torch.manual_seed(0)
    n, k = 256, 256
    awq_qw = QuantWeight("awq", {"format": "awq_w4a16", "group_size": 64}, _awq(torch.randn(n, k)))
    awq_layer = QuantLinear(awq_qw, torch.bfloat16, None).to("cuda")
    x_awq = torch.randn(4, k, device="cuda", dtype=torch.bfloat16)
    with torch.inference_mode():
        awq_dense = awq_layer(x_awq)
        enable_quant_matmul(awq_layer, "cuda", compiled=False)
        if not awq_layer.quant_matmul:
            pytest.skip("no fused kernel for this GPU")
        awq_fused = awq_layer(x_awq)
        assert (awq_fused.float() - awq_dense.float()).norm() / awq_dense.float().norm() < 0.02


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an NVIDIA or AMD GPU")
@pytest.mark.parametrize("tile_packed,act_unsigned", [(False, False), (True, False), (False, True)])
def test_fused_svdquant_on_gpu(tile_packed: bool, act_unsigned: bool) -> None:
    torch.manual_seed(0)
    n, k, r = 256, 256, 16
    svdq_data = _svdquant(
        torch.randn(n, k),
        torch.randn(k, r) * 0.1,
        torch.randn(n, r) * 0.1,
        torch.linspace(0.5, 2.0, k),
        tile_packed=tile_packed,
        act_unsigned=act_unsigned,
    )
    svdq_qw = QuantWeight("svdq", {"format": "svdquant_w4a4", "act_unsigned": act_unsigned}, svdq_data)
    svdq_layer = QuantLinear(svdq_qw, torch.bfloat16, None).to("cuda")
    x = torch.randn(32, k, device="cuda", dtype=torch.bfloat16)
    if act_unsigned:
        x = x.abs()
    with torch.inference_mode():
        svdq_dense = svdq_layer(x)
        enable_quant_matmul(svdq_layer, "cuda", compiled=False)
        if not svdq_layer.quant_matmul:
            pytest.skip("no fused kernel for this GPU")
        svdq_fused = svdq_layer(x)
        assert (svdq_fused.float() - svdq_dense.float()).norm() / svdq_dense.float().norm() < 0.2


def test_padded_nvfp4_and_mxfp8_layers_slice_to_model_shape(tmp_path) -> None:
    torch.manual_seed(0)
    out_f, in_f = 20, 136
    nv_n, nv_k = 32, 144  # 16-aligned
    mx_n, mx_k = 32, 160  # 32-aligned
    w_nv = torch.zeros(nv_n, nv_k)
    w_nv[:out_f, :in_f] = torch.randn(out_f, in_f)
    w_mx = torch.zeros(mx_n, mx_k)
    w_mx[:out_f, :in_f] = torch.randn(out_f, in_f)

    sd = {
        **{f"nv.{key}": v for key, v in _nvfp4(w_nv).items()},
        **{f"mx.{key}": v for key, v in _mxfp8(w_mx).items()},
    }
    metadata = {
        "_quantization_metadata": json.dumps({"layers": {"nv": {"format": "nvfp4"}, "mx": {"format": "mxfp8"}}})
    }
    save_file(sd, tmp_path / "pad.safetensors", metadata=metadata)

    def factory():
        return torch.nn.ModuleDict(
            {"nv": torch.nn.Linear(in_f, out_f, bias=False), "mx": torch.nn.Linear(in_f, out_f, bias=False)}
        )

    model = instantiate_and_load(factory, load_weights(tmp_path / "pad.safetensors"), torch.float32, "test")
    x = torch.randn(3, in_f)
    for name, w, tol in (("nv", w_nv[:out_f, :in_f], 0.15), ("mx", w_mx[:out_f, :in_f], 0.05)):
        layer = model[name]
        assert isinstance(layer, QuantLinear)
        assert (layer.out_features, layer.in_features) == (out_f, in_f)
        assert layer.weight.shape == (out_f, in_f)
        assert (layer.weight - w).norm() / w.norm() < tol
        torch.testing.assert_close(layer(x), x @ layer.weight.T)

    # Non-padded mismatch is still rejected
    def bad_factory():
        return torch.nn.ModuleDict(
            {"nv": torch.nn.Linear(in_f, 10, bias=False), "mx": torch.nn.Linear(in_f, out_f, bias=False)}
        )

    with pytest.raises(ValueError, match="expects"):
        instantiate_and_load(bad_factory, load_weights(tmp_path / "pad.safetensors"), torch.float32, "test")

    # Non-Linear module with padded 2D nvfp4 weight slices cleanly; mismatch is rejected
    def _param_mod(rows: int) -> torch.nn.Module:
        mod = torch.nn.Module()
        mod.nv = torch.nn.Module()
        mod.nv.weight = torch.nn.Parameter(torch.empty(rows, in_f))
        mod.mx = torch.nn.Linear(in_f, out_f, bias=False)
        return mod

    non_linear = instantiate_and_load(
        lambda: _param_mod(out_f), load_weights(tmp_path / "pad.safetensors"), torch.float32, "test"
    )
    assert non_linear.nv.weight.shape == (out_f, in_f)

    with pytest.raises(ValueError, match="expects"):
        instantiate_and_load(lambda: _param_mod(10), load_weights(tmp_path / "pad.safetensors"), torch.float32, "test")
