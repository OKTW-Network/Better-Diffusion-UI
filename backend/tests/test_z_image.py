import importlib.util
from functools import partial
from types import SimpleNamespace

import pytest
import torch
from diffusers import AutoencoderKL, FlowMatchEulerDiscreteScheduler, ZImagePipeline, ZImageTransformer2DModel
from safetensors.torch import save_file

from better_diffusion_ui import engine, kitchen, vram
from better_diffusion_ui.pipelines import loading, lora, offload, z_image

_CONFIG = {
    "dim": 32,
    "n_layers": 1,
    "n_refiner_layers": 1,
    "n_heads": 2,
    "n_kv_heads": 2,
    "cap_feat_dim": 16,
    "axes_dims": [4, 6, 6],
    "axes_lens": [128, 64, 64],
}


def _pipe(vae=None) -> ZImagePipeline:
    torch.manual_seed(0)
    transformer = ZImageTransformer2DModel(**_CONFIG)
    for name, p in transformer.named_parameters():
        if "norm" in name or "pad_token" in name:
            torch.nn.init.uniform_(p, 0.5, 2)
    return ZImagePipeline(FlowMatchEulerDiscreteScheduler(), vae, None, None, transformer)


def _original_names(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    out = {}
    for key, tensor in sd.items():
        if ".to_k." in key or ".to_v." in key:
            continue
        if ".to_q." in key:
            tensor = torch.cat([sd[key.replace("to_q", name)] for name in ("to_q", "to_k", "to_v")])
        module, _, attr = key.rpartition(".")
        module = z_image._original_module(module).replace("norm_q", "q_norm").replace("norm_k", "k_norm")
        out[f"model.diffusion_model.{module}.{attr}" if module else f"model.diffusion_model.{attr}"] = tensor
    return out


@pytest.mark.parametrize("original", [True, False])
def test_checkpoints_load_and_keep_fp8_storage(tmp_path, original) -> None:
    sd = _pipe().transformer.state_dict()
    sd = {k: v.to(torch.float8_e4m3fn) if v.dim() == 2 else v for k, v in sd.items()}
    expected = {k: v.to(torch.bfloat16) for k, v in sd.items()}

    raw = dict(sd)
    if original:
        raw = _original_names(sd)
        raw["unsloth_root::x_pad_token"] = raw.pop("model.diffusion_model.x_pad_token")  # as in Unsloth's files
        raw["model.diffusion_model.cap_pad_token"] = sd["cap_pad_token"][0]  # as in some GGUF files
    model = loading.instantiate_and_load(
        lambda: ZImageTransformer2DModel(**_CONFIG), z_image.adapt_transformer_state_dict(raw), torch.bfloat16, "t"
    )

    for key, tensor in expected.items():
        module, _, attr = key.rpartition(".")
        torch.testing.assert_close(getattr(model.get_submodule(module), attr), tensor, rtol=0, atol=0)
    assert model.layers[0].attention.to_k.qweight.element_size() == 1

    save_file(raw, tmp_path / "m.safetensors")
    header = vram._read_header(tmp_path / "m.safetensors")
    estimate = vram.summarize("z_image", "diffusion_model", [header])["denoiser"]
    size = lambda *modules: sum(p.nbytes for module in modules for p in module.parameters())
    blocks = size(*model.noise_refiner, *model.context_refiner, *model.layers)
    assert estimate.total.bytes(2) == pytest.approx(size(model), rel=0.01)
    assert estimate.rest.bytes(2) == pytest.approx(size(model) - blocks, rel=0.01)


def test_compiled_graphs_do_not_grow_with_prompt_lengths(monkeypatch) -> None:
    graphs = []

    def backend(graph, _inputs):
        graphs.append(graph)
        return graph.forward

    monkeypatch.setattr(torch, "compile", partial(torch.compile, backend=backend))
    pipe = _pipe()
    latents, timestep = list(torch.randn(2, 16, 1, 6, 10)), torch.tensor([0.3, 0.3])
    with torch._dynamo.config.patch(recompile_limit=8), torch.inference_mode():
        offload.compile_denoiser(SimpleNamespace(pipe=pipe), "cpu", False)
        for i, lengths in enumerate([(40, 7), (7, 70), (40, 35), (64, 70), (70, 64), (32, 32), (5, 96)]):
            if i == 3:  # every kind of block input was seen
                warm = len(graphs)
            pipe.transformer(latents, timestep, [torch.randn(n, 16) for n in lengths], return_dict=False)
    assert len(graphs) == warm > 0


def test_patched_rope_and_attention_match_diffusers(monkeypatch) -> None:
    spec = importlib.util.find_spec("diffusers.models.transformers.transformer_z_image")
    diffusers = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(diffusers)
    ours = _pipe().transformer
    reference = diffusers.ZImageTransformer2DModel(**_CONFIG)
    reference.load_state_dict(ours.state_dict())
    latents = list(torch.randn(2, 16, 1, 6, 10))
    captions = [torch.randn(40, 16), torch.randn(7, 16)]
    run = lambda model: torch.stack(model(latents, torch.tensor([0.3, 0.3]), captions, return_dict=False)[0])

    with torch.no_grad():
        expected = run(reference)
        for fused in (False, True):  # comfy-kitchen has CPU versions of its kernels
            monkeypatch.setattr(kitchen, "accelerates", lambda *_, fused=fused: fused)
            torch.testing.assert_close(run(ours), expected, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize(
    ("prefix", "suffixes", "fused"),
    [
        ("diffusion_model.", ("lora_A.weight", "lora_B.weight"), True),
        ("lora_unet_", ("lora_down.weight", "lora_up.weight"), True),
        ("lora_unet_", ("lora_down.weight", "lora_up.weight"), False),
        ("transformer.", ("lora_A.default.weight", "lora_B.default.weight"), False),
    ],
)
def test_lora_names_map_to_diffusers_modules(tmp_path, prefix, suffixes, fused) -> None:
    pipe = _pipe()
    dit = pipe.transformer
    down, up = torch.randn(2, 32), torch.randn(96, 2)
    out_down, out_up = torch.randn(2, 32), torch.randn(32, 2)
    in_down, in_up = torch.randn(2, 64), torch.randn(32, 2)
    if fused:
        targets = {"attention.qkv": (down, up), "attention.out": (out_down, out_up)}
        embedder = "x_embedder"
    else:
        targets = {f"attention.to_{n}": (down, part) for n, part in zip("qkv", up.chunk(3))}
        targets["attention.to_out.0"] = (out_down, out_up)
        embedder = "all_x_embedder.2-1"
    sd = {}
    for module, pair in ({f"layers.0.{k}": v for k, v in targets.items()} | {embedder: (in_down, in_up)}).items():
        name = module.replace(".", "_") if prefix == "lora_unet_" else module
        for suffix, tensor in zip(suffixes, pair):
            sd[f"{prefix}{name}.{suffix}"] = tensor.clone()
        if prefix == "lora_unet_":
            sd[f"{prefix}{name}.alpha"] = torch.tensor(1.0)
    save_file(sd, tmp_path / "l.safetensors")
    scale = 0.5 if prefix == "lora_unet_" else 1.0  # alpha 1 / rank 2

    attention = dit.layers[0].attention
    layers = {
        "to_q": (attention.to_q, up[:32] @ down),
        "to_k": (attention.to_k, up[32:64] @ down),
        "to_v": (attention.to_v, up[64:] @ down),
        "to_out": (attention.to_out[0], out_up @ out_down),
        "embedder": (dit.all_x_embedder["2-1"], in_up @ in_down),
    }
    before = {name: layer.weight.clone() for name, (layer, _) in layers.items()}
    paths = [name for name, _ in dit.named_modules()]
    lora.load(pipe, [(tmp_path / "l.safetensors", None)], "cpu", lambda sd: z_image.adapt_lora_state_dict(sd, paths))

    for name, (layer, delta) in layers.items():
        torch.testing.assert_close(layer.weight - before[name], delta * scale, msg=name)


def _runner():
    vae = AutoencoderKL(
        down_block_types=("DownEncoderBlock2D",) * 4,
        up_block_types=("UpDecoderBlock2D",) * 4,
        block_out_channels=(8,) * 4,
        latent_channels=16,
        shift_factor=0.1,
        norm_num_groups=8,
    )
    pipe = _pipe(vae)
    encoded: list[str] = []

    def fake_encode(prompt, device=None, prompt_embeds=None, max_sequence_length=512):
        (text,) = [prompt] if isinstance(prompt, str) else prompt
        encoded.append(text)
        return [torch.full((len(text), 16), float(text != "cat"))]

    pipe._encode_prompt = fake_encode
    return z_image.ZImageRunner(pipe, "cpu"), encoded


@pytest.mark.parametrize(("variant", "cfg"), [("base", 5.0), ("turbo", 1.0)])
def test_runner_maps_sampling_options_and_reuses_prompts(variant, cfg) -> None:
    runner, encoded = _runner()
    branches: list[int] = []
    forward = runner.pipe.transformer.forward
    runner.pipe.transformer.forward = lambda x, *a, **kw: branches.append(len(x)) or forward(x, *a, **kw)
    params = engine.GenerateParams(
        architecture="z_image",
        variant=variant,
        prompt="cat",
        negative_prompt="blurry",
        width=512,
        height=256,
        steps=3,
        cfg=cfg,
        seed=1,
    )
    noop = {"on_step": lambda _: None, "cancelled": lambda: False}
    previews: list[torch.Tensor] = []

    images, _ = runner.generate(params, **noop, on_latents=previews.append)

    assert [im.size for im in images] == [(512, 256)]
    assert [p.shape for p in previews] == [(1, 16, 32, 64)] * 3
    assert runner.pipe.scheduler.grid.config.shift == params.shift
    assert runner.pipe.guidance_scale == cfg - 1
    assert branches == [2 if cfg > 1 else 1] * 3
    assert encoded == (["cat", "blurry"] if cfg > 1 else ["cat"])

    images, _ = runner.generate(params.model_copy(update={"seed": 2, "sampler": "Heun"}), **noop, seeds=[1, 2])
    assert len(images) == 2 and len(encoded) == (2 if cfg > 1 else 1)
    assert len(branches) == 3 + 5  # Heun evaluates every step but the last twice
