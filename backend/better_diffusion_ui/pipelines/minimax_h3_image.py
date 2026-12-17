"""MiniMax H3 Image (text-to-image): state-dict adapters, the pruned-adaLN variant, pipeline, runner and loader.

The sampling steps follow diffusers' modular_pipelines/minimax_h3_image, the checkpoint key renames and the original
shards' per-head qkv follow diffusers' convert_minimax_h3_transformer_checkpoint_to_diffusers, and the timestep curve
of pruned checkpoints follows diffusers PR #15299 (all Apache-2.0, The MiniMax and HuggingFace Teams).
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import accelerate
import torch
from diffusers import (
    AutoencoderKLMiniMaxH3Image,
    DiffusionPipeline,
    MiniMaxH3ImageTransformer2DModel,
    MiniMaxH3Scheduler,
)
from diffusers.image_processor import VaeImageProcessor
from diffusers.loaders import PeftAdapterMixin
from diffusers.loaders.lora_conversion_utils import _convert_non_diffusers_minimax_h3_lora_to_diffusers
from diffusers.models.modeling_utils import get_parameter_dtype
from diffusers.models.transformers.transformer_minimax_h3_image import (
    MiniMaxH3ImageAdaLayerNormModulation,
    MiniMaxH3ImageAdaLayerNormOut,
)
from diffusers.modular_pipelines.minimax_h3_image.before_denoise import (
    build_image_packed_sequence,
    get_image_canvas_size,
    patchify_video_latents,
)
from diffusers.modular_pipelines.minimax_h3_image.modular_pipeline import MINIMAX_H3_IMAGE_TAG, MINIMAX_H3_TEXT_TAG
from PIL import Image
from torch import nn
from transformers import Qwen2Tokenizer, Qwen3VLTextConfig, Qwen3VLTextModel

from .. import models
from . import common, lora, quant

# The grid the checkpoint's six per-step output heads were distilled on (pdd_config.json)
SAMPLE_SIGMAS = (1.0, 0.9675236940383911, 0.8875485062599182, 0.75, 0.5327739119529724, 0.23200887441635132, 0.0)
STEPS = len(SAMPLE_SIGMAS) - 1
# Smaller requests are generated on a canvas of this area and resized back, as the release does
MIN_GENERATION_AREA = 2048 * 2048
_MAX_PROMPT_TOKENS = 4096
_PIXEL_MEAN, _PIXEL_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)  # the VAE's pixels are ImageNet-normalized

_CHECKPOINT_PREFIXES = ("model.diffusion_model.", "diffusion_model.")
_KEY_RENAMES = (
    ("token_refiner.blocks.", "token_refiner.refiner_blocks."),
    ("time_embedder.proj_in.", "time_embedder.linear_1."),
    ("time_embedder.proj_out.", "time_embedder.linear_2."),
    ("adaln_t_table", "time_embedder.table"),
    ("video_patch_proj.", "proj_in."),
    ("condition_proj.", "context_embedder."),
    ("final_layer.norm.", "norm_out.norm."),
    ("final_layer.adaln_proj.linear.", "norm_out.linear."),
    ("final_layer.video_out.", "proj_out."),
    (".attn.q_norm.", ".attn.norm_q."),
    (".attn.k_norm.", ".attn.norm_k."),
    (".attn.out_proj.", ".attn.to_out.0."),
    (".mlp.fc1.", ".ff.net.0.proj."),
    (".mlp.fc2.", ".ff.net.2."),
)
_PATCH_DIM = 24 * 2 * 2  # latent channels x patch rows per output head
# The per-step output heads of MiniMax's original transformer/ shards, at the root of its repository
PDD_HEADS_FILE = "pdd_fused_heads.safetensors"

# Qwen3-VL-32B's text model up to the 50th of its 64 decoder layers, whose unnormalized output conditions the DiT;
# text-only prompts give M-RoPE identical t/h/w positions, so mrope_section does not change the output
_TEXT_ENCODER_CONFIG = {
    "hidden_size": 5120,
    "intermediate_size": 25600,
    "num_hidden_layers": 50,
    "num_attention_heads": 64,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "rms_norm_eps": 1e-6,
    "rope_parameters": {"rope_theta": 5000000, "rope_type": "default", "mrope_section": [24, 20, 20]},
}
# vae_diffusers/config.json of MiniMaxAI/MiniMax-H3-Image; the other settings are the class defaults
_VAE_LATENTS_MEAN = (
    0.858090341091156, -0.9606591463088989, 1.0661640167236328, -0.5090325474739075, -0.2727581858634949,
    -1.3675414323806763, -0.2553254961967468, -0.26907554268836975, -0.5376840829849243, -0.0464097298681736,
    0.6657370328903198, 0.19690127670764923, -0.5460608005523682, -0.4035342037677765, -0.23683024942874908,
    0.25928452610969543, -0.30133944749832153, 0.211341992020607, -1.1206848621368408, 0.3581933379173279,
    -0.04225143790245056, 0.2604829967021942, 0.22864092886447906, 0.7056031823158264,
)  # fmt: skip
_VAE_LATENTS_STD = (
    1.2223774194717407, 1.2767263650894165, 1.6831774711608887, 1.7549455165863037, 1.5636216402053833,
    2.194143533706665, 0.9653137922286987, 1.0569885969161987, 0.841948926448822, 0.7729952931404114,
    1.8955937623977661, 0.946841835975647, 0.7996809482574463, 0.44988900423049927, 0.7197399735450745,
    0.6936293244361877, 2.961095094680786, 2.7694199085235596, 3.0496184825897217, 2.1088054180145264,
    3.276226282119751, 3.1627357006073, 2.2816812992095947, 2.6127843856811523,
)  # fmt: skip


class _TimestepCurve(nn.Module):
    """A pruned checkpoint's timestep conditioning: silu(time_embedder(t)) sampled on a uniform grid over [0, 1].

    Comfy-Org's pruned files project that activated curve onto an 8-dimensional basis folded into every AdaLN
    projection, and ship the coordinates as a [1025, 8] table, interpolated linearly between neighbouring rows.
    """

    def __init__(self, num_points: int, dim: int) -> None:
        super().__init__()
        self.table = nn.Parameter(torch.zeros(num_points, dim), requires_grad=False)

    def forward(self, timestep: torch.Tensor) -> torch.Tensor:
        points = self.table.shape[0]
        position = timestep.to(self.table.dtype).clamp(0.0, 1.0) * (points - 1)
        lower = position.floor().long().clamp(max=points - 2)  # t = 1 lands on the last interval
        return torch.lerp(self.table[lower], self.table[lower + 1], (position - lower).unsqueeze(-1))


class _CurveModulation(MiniMaxH3ImageAdaLayerNormModulation):
    """Block AdaLN of a pruned checkpoint: the curve is already activated, so no SiLU. The 8-input projection runs in
    fp32 and its output is cast to the block stack's dtype, which the dense projection outputs."""

    out_dtype: torch.dtype

    def forward(self, temb: torch.Tensor) -> tuple[torch.Tensor, ...]:
        temb = self.linear(temb.to(get_parameter_dtype(self.linear))).to(self.out_dtype)
        return temb.view(-1, 6 * self.hidden_size).chunk(6, dim=-1)


class _CurveNormOut(MiniMaxH3ImageAdaLayerNormOut):
    """Final AdaLN of a pruned checkpoint, without SiLU for the same reason as _CurveModulation."""

    def forward(self, hidden_states: torch.Tensor, temb: torch.Tensor, timestep_indices: torch.Tensor) -> torch.Tensor:
        shift, scale = self.linear(temb.to(get_parameter_dtype(self.linear))).to(hidden_states.dtype).chunk(2, dim=-1)
        hidden_states = self.norm(hidden_states)
        return hidden_states * (1.0 + scale.index_select(0, timestep_indices)) + shift.index_select(0, timestep_indices)


class Transformer(MiniMaxH3ImageTransformer2DModel, PeftAdapterMixin):
    """diffusers' transformer with peft adapter loading, which it does not inherit."""

    def load_lora_adapter(self, *args: Any, **kwargs: Any) -> Any:
        """peft's adapter injection, with QuantLinear.weight a zero-strided stand-in of the layer's shape and dtype.

        peft reads base_layer.weight several times per layer while it injects an adapter, only for its device and
        dtype; on QuantLinear every read dequantizes (and unrotates) the layer, over 15 minutes on the 33B DiT.
        """
        # shortcut: swaps the shared QuantLinear.weight property for the call; drop once lora.load gives every model
        # such a stand-in
        real = quant.QuantLinear.weight
        quant.QuantLinear.weight = property(
            lambda layer: torch.zeros((), dtype=layer.dtype, device=layer.qweight.device).expand(
                layer.out_features, layer.in_features
            )
        )
        try:
            return super().load_lora_adapter(*args, **kwargs)
        finally:
            quant.QuantLinear.weight = real


class Vae(AutoencoderKLMiniMaxH3Image):
    """The VAE with the tiling it was released with (256-pixel tiles, 64-pixel overlap) left on.

    The app's VAE tile setting calls enable_tiling / disable_tiling on every VAE, but this decoder is only right on
    256-pixel tiles: re-decoding a 2048x2048 image, PSNR against it fell from 32.3 dB (256/64) to 22.6 (512/128) and
    19.1 (untiled), with a visible grid, so the setting changes nothing here.
    """

    def enable_tiling(self, *args: Any, **kwargs: Any) -> None:
        pass

    def disable_tiling(self) -> None:
        pass


def make_transformer(curve: tuple[int, int] | None, dtype: torch.dtype, **config: Any) -> Transformer:
    """The released transformer, or with curve = (grid points, basis size) the pruned variant those files need."""
    if curve is None:
        return Transformer(**config)
    points, dim = curve
    model = Transformer(**(config | {"time_embed_dim": dim}))
    model.time_proj = nn.Identity()  # the model's forward then hands the curve the raw timestep
    model.time_embedder = _TimestepCurve(points, dim)
    for block in model.transformer_blocks:
        block.adaln_proj.__class__ = _CurveModulation
        block.adaln_proj.out_dtype = dtype
    model.norm_out.__class__ = _CurveNormOut
    # The 8-input projections are tiny; the files store them in fp16, which a bf16 cast would round further.
    # "linear" names exactly the AdaLN projections (adaln_proj.linear, norm_out.linear) in this model.
    model._keep_in_fp32_modules = [*model._keep_in_fp32_modules, "linear"]
    return model


def curve_shape(sd: dict[str, Any]) -> tuple[int, int] | None:
    table = sd.get("time_embedder.table")
    return None if table is None else (table.shape[0], table.shape[1])


def _splits_by_rows(w: quant.QuantWeight, rows: int) -> bool:
    """Whether `w` stays quantized in pieces of `rows` output rows.

    nvfp4 / mxfp8 block scales are stored in cuBLAS's tiled layout, row-tile-major, so they split by rows only at
    whole 128-row tiles; QuantWeight.chunk turns them dense instead.
    """
    if w.format not in quant._BLOCK_SCALED:
        return True
    scale = w.tensors["weight_scale"]
    return rows % 128 == 0 and scale.dim() == 2 and scale.shape[0] == w.shape[0]


def _row_keys(w: quant.QuantWeight) -> list[str]:
    """The tensors holding one row per output row, which a row split slices; scalars and codebooks are shared."""
    return [k for k in quant._ROW_KEYS if (t := w.tensors.get(k)) is not None and t.dim() and t.shape[0] == w.shape[0]]


def _chunk_rows(w: Any, chunks: int) -> tuple[Any, ...]:
    """Tensor.chunk over output rows, keeping a quantized weight quantized where its scales allow."""
    if not isinstance(w, quant.QuantWeight):
        return w.chunk(chunks)
    if not _splits_by_rows(w, w.shape[0] // chunks):
        return w.dequantize().chunk(chunks)
    parts = [dict(w.tensors) for _ in range(chunks)]
    for key in _row_keys(w):
        for part, piece in zip(parts, w.tensors[key].chunk(chunks), strict=True):
            part[key] = piece
    return tuple(quant.QuantWeight(w.layer, w.conf, p) for p in parts)


def _cat_rows(parts: list[Any]) -> Any:
    """torch.cat over output rows of pieces of one layer, keeping them quantized when they share everything else."""
    first = parts[0]
    if not all(isinstance(p, quant.QuantWeight) for p in parts):
        return torch.cat([p.dequantize() if isinstance(p, quant.QuantWeight) else p for p in parts])
    rows = _row_keys(first)
    same = all(
        p.conf == first.conf
        and p.tensors.keys() == first.tensors.keys()
        and _row_keys(p) == rows
        and _splits_by_rows(p, p.shape[0])
        for p in parts
    )
    shared = [k for k in first.tensors if k not in rows]  # per-tensor scales and codebooks must match
    if not same or not all(torch.equal(p.tensors[k], first.tensors[k]) for p in parts for k in shared):
        return torch.cat([p.dequantize() for p in parts])
    joined = {k: torch.cat([p.tensors[k] for p in parts]) if k in rows else t for k, t in first.tensors.items()}
    return quant.QuantWeight(first.layer, first.conf, joined)


def adapt_transformer_state_dict(raw_sd: dict[str, Any], pdd_heads: dict[str, Any] | None = None) -> dict[str, Any]:
    """ComfyUI single files and MiniMax's original transformer/ shards to MiniMaxH3ImageTransformer2DModel keys;
    diffusers-format dicts pass through.

    Fused qkv splits and SwiGLU halves swap per output row, so quantized layers stay quantized. The original shards
    (`pdd_heads` given, from PDD_HEADS_FILE) interleave qkv rows per head and keep the per-step output heads in that
    separate file; their own final_layer.video_out is not one of them.
    """
    sd = {
        common.strip_any_prefix(k, _CHECKPOINT_PREFIXES): quant.wrap_unscaled_fp8(k, v) if k.endswith(".weight") else v
        for k, v in raw_sd.items()
    }
    if "context_embedder.weight" in sd:
        return sd
    head_dim = next((v.shape[0] for k, v in sd.items() if k.endswith(".attn.q_norm.weight")), None)
    out: dict[str, Any] = {}
    for key, tensor in sd.items():
        if key.endswith(".comfy_attention.config") or key == "rope.inv_freq":  # attention backend hint; recomputed
            continue
        if key.startswith("blocks."):
            key = "transformer_blocks." + key.removeprefix("blocks.")
        for old, new in _KEY_RENAMES:
            key = key.replace(old, new)
        if key.endswith(".attn.qkv_proj.weight") and pdd_heads is not None:  # per head [q k v]
            # shortcut: dequantizes a quantized layer; no quantized release of this layout exists
            w = tensor.dequantize() if isinstance(tensor, quant.QuantWeight) else tensor
            for name, part in zip(("to_q", "to_k", "to_v"), w.unflatten(0, (-1, 3, head_dim)).unbind(1), strict=True):
                out[key.replace("qkv_proj", name)] = part.flatten(0, 1)
        elif key.endswith(".attn.qkv_proj.weight"):  # stacked [q; k; v] in every single-file release
            for name, part in zip(("to_q", "to_k", "to_v"), _chunk_rows(tensor, 3), strict=True):
                out[key.replace("qkv_proj", name)] = part
        elif key.endswith(".ff.net.0.proj.weight"):  # [gate; value], diffusers' SwiGLU reads [value; gate]
            gate, value = _chunk_rows(tensor, 2)
            out[key] = _cat_rows([value, gate])
        else:
            out[key] = tensor
    for suffix in ("weight", "bias"):
        bank = out.pop(f"proj_out.{suffix}", None)
        if pdd_heads is not None:
            for step, head in enumerate(pdd_heads[f"video_out.{suffix}"].float().unbind(0)):
                out[f"pdd_proj_out.{step}.{suffix}"] = head
            continue
        if bank is None:
            continue
        bank = (bank.dequantize() if isinstance(bank, quant.QuantWeight) else bank).float()
        if bank.shape[0] == _PATCH_DIM:
            raise ValueError(
                f"this is MiniMax's original transformer/ folder, whose per-step output heads live in {PDD_HEADS_FILE} "
                "at the root of its repository: copy that file into the folder, next to the shards"
            )
        # One head per step, head-major: the first step's head, then every later head minus the first
        heads = bank.unflatten(0, (-1, _PATCH_DIM))
        for step in range(heads.shape[0]):
            out[f"pdd_proj_out.{step}.{suffix}"] = heads[0] if step == 0 else heads[0] + heads[step]
    return out


def read_transformer_state_dict(path: Path) -> dict[str, Any]:
    """The transformer's weights from a file or shard folder, with an original folder's PDD_HEADS_FILE."""
    # A shard set is picked by its first file, as a folder is; a lone single file never reads a neighbour's heads
    folder = path if path.is_dir() else path.parent if models._SHARD_RE.match(path.name) else None
    heads = folder / PDD_HEADS_FILE if folder is not None else None
    pdd_heads = common.load_safetensors(heads) if heads is not None and heads.is_file() else None
    return adapt_transformer_state_dict(common.load_safetensors(path), pdd_heads)


def adapt_vae_state_dict(raw_sd: dict[str, Any], heads: int) -> dict[str, Any]:
    """Original / ComfyUI MiniMax H3 Image VAE keys to AutoencoderKLMiniMaxH3Image; diffusers dicts pass through."""
    sd = {common.strip_any_prefix(k, ("vae.", "first_stage_model.")): v for k, v in raw_sd.items()}
    if "decoder.proj_in.weight" in sd:
        return sd
    out: dict[str, Any] = {}
    for key, tensor in sd.items():
        if key == "decoder.mask_token":  # used only to train the decoder
            continue
        key = key.replace("decoder.x_embedder.", "decoder.proj_in.").replace(".nin_shortcut.", ".conv_shortcut.")
        key = key.replace(".attn.to_out.", ".attn.to_out.0.").replace(".ff.w2.", ".ff.net.2.")
        key = key.replace(".downsample.", ".downsamplers.0.").replace(".block.", ".resnets.")
        if key.startswith("encoder.down."):
            key = "encoder.down_blocks." + key.removeprefix("encoder.down.")
        if ".attn.to_qkv." in key:  # per head [q k v]
            q, k, v = tensor.unflatten(0, (heads, 3, -1)).unbind(1)
            for name, part in (("to_q", q), ("to_k", k), ("to_v", v)):
                out[key.replace("to_qkv", name)] = part.flatten(0, 1)
        elif ".ff.w1." in key:  # [gate; value] -> [value; gate]
            gate, value = tensor.chunk(2, dim=0)
            out[key.replace(".ff.w1.", ".ff.net.0.proj.")] = torch.cat([value, gate])
        else:
            out[key] = tensor
    return out


def make_text_encoder(**config: Any) -> Qwen3VLTextModel:
    model = Qwen3VLTextModel(Qwen3VLTextConfig(**(_TEXT_ENCODER_CONFIG | config)))
    model.norm = nn.Identity()  # the DiT reads the 50th layer's output before any final norm
    return model


def adapt_lora_state_dict(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """ai-toolkit / kohya / musubi / DiffSynth LoRAs on the original module names, or diffusers PEFT ones, to peft
    keys for the transformer."""
    if not any(k.startswith(("transformer.", "transformer_blocks.", "token_refiner.refiner_blocks.")) for k in sd):
        sd = _convert_non_diffusers_minimax_h3_lora_to_diffusers(dict(sd))
    return {k.removeprefix("transformer."): v for k, v in sd.items()}


class MiniMaxH3ImagePipeline(DiffusionPipeline):
    """Text-to-image with MiniMax H3 Image's fixed six-step, guidance-distilled sampling."""

    model_cpu_offload_seq = "text_encoder->transformer->vae"
    vae_offload: Any = None  # whole-VAE offload hook under per-layer offload, see load()

    @property
    def components(self) -> dict[str, Any]:
        """Without the components left out of offload: the app's group offload walks this to add its hooks."""
        return {k: v for k, v in super().components.items() if k not in self._exclude_from_cpu_offload}

    def __init__(
        self,
        transformer: MiniMaxH3ImageTransformer2DModel,
        vae: AutoencoderKLMiniMaxH3Image,
        text_encoder: Qwen3VLTextModel,
        tokenizer: Qwen2Tokenizer,
        scheduler: MiniMaxH3Scheduler,
    ) -> None:
        super().__init__()
        self.register_modules(
            transformer=transformer, vae=vae, text_encoder=text_encoder, tokenizer=tokenizer, scheduler=scheduler
        )
        self.image_processor = VaeImageProcessor(vae_scale_factor=16, do_normalize=False)

    def _unpack(self, latents: torch.Tensor, latent_h: int, latent_w: int) -> torch.Tensor:
        """Packed patch rows -> [1, C, H, W] latents."""
        _, patch_h, patch_w = self.transformer.config.patch_size
        channels = self.vae.config.latent_channels
        latents = latents.reshape(1, latent_h // patch_h, latent_w // patch_w, channels, patch_h, patch_w)
        return latents.permute(0, 3, 1, 4, 2, 5).reshape(1, channels, latent_h, latent_w)

    @torch.no_grad()
    def __call__(
        self,
        prompt: str,
        width: int,
        height: int,
        generator: torch.Generator,
        on_latents: Callable[[torch.Tensor], None] | None = None,
    ) -> Image.Image:
        """on_latents gets each step's x0 estimate as one latent frame [1, C, 1, H, W] for the live preview."""
        device = self._execution_device
        patch_w = self.transformer.config.patch_size[2]
        ratio = self.vae.spatial_compression_ratio
        canvas_h, canvas_w = get_image_canvas_size(height, width, MIN_GENERATION_AREA, ratio * patch_w)

        # The prompt goes in verbatim, without chat template or special tokens
        ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"][:_MAX_PROMPT_TOKENS]
        input_ids = torch.tensor([ids], dtype=torch.long, device=device)
        prompt_embeds = self.text_encoder(
            input_ids=input_ids, attention_mask=torch.ones_like(input_ids), use_cache=False
        ).last_hidden_state

        latent_h, latent_w = canvas_h // ratio, canvas_w // ratio
        text_tags = torch.full((len(ids),), MINIMAX_H3_TEXT_TAG, dtype=torch.long)
        position_ids, token_tags, image_indices, text_indices, _ = build_image_packed_sequence(
            text_tags, [], latent_h, latent_w, self.transformer.config.patch_size, MINIMAX_H3_IMAGE_TAG
        )
        # Built in fp64 to reproduce the released grid; the rope casts to fp32 first, so cast here, where it is free
        # (Arc A-series GPUs have no fp64)
        layout = {
            "position_ids": position_ids.float().to(device),
            "token_tags": token_tags.to(device),
            "image_indices": image_indices.to(device),
            "text_indices": text_indices.to(device),
        }
        # Every row is at the same noise level, so each step has one distinct timestep
        timestep_indices = torch.zeros(position_ids.shape[0], dtype=torch.long, device=device)

        shape = (1, self.vae.config.latent_channels, 1, latent_h, latent_w)
        latents = patchify_video_latents(
            common.async_randn_tensor(shape, generator=generator, device=device, dtype=torch.float32),
            self.transformer.config.patch_size,
        )

        # The released sampler rounds every sigma through its fp32 timestep 1 - sigma and back
        timesteps = torch.tensor([1.0 - s for s in SAMPLE_SIGMAS[:-1]], dtype=torch.float32)
        self.scheduler.set_timesteps(sigmas=torch.cat([1.0 - timesteps, torch.zeros(1)]), device=device)
        for i, t in enumerate(self.scheduler.timesteps):
            noise_pred = self.transformer(
                hidden_states=latents[None],
                encoder_hidden_states=prompt_embeds,
                timestep=t.reshape(1),
                timestep_indices=timestep_indices,
                pdd_step_index=i,
                return_dict=False,
                **layout,
            )[0]
            velocity = noise_pred[0].float()
            if on_latents is not None:
                # diffusers' MiniMaxH3Scheduler: the velocity points data-ward, x0 = x_t + sigma * v
                x0 = latents + self.scheduler.sigmas[i] * velocity
                on_latents(self._unpack(x0, latent_h, latent_w)[:, :, None])
            latents = self.scheduler.step(velocity, t, latents, return_dict=False)[0]

        latents = self._unpack(latents, latent_h, latent_w)
        mean = torch.tensor(self.vae.config.latents_mean, device=device).view(1, -1, 1, 1)
        std = torch.tensor(self.vae.config.latents_std, device=device).view(1, -1, 1, 1)
        image = self.vae.decode(latents * std + mean, return_dict=False)[0]
        image = image.float() * torch.tensor(_PIXEL_STD, device=device).view(1, -1, 1, 1)
        image = (image + torch.tensor(_PIXEL_MEAN, device=device).view(1, -1, 1, 1)).clamp(0, 1)
        # The release truncates to 8 bits, then resizes the 8-bit image
        pil = Image.fromarray((image[0] * 255).to(torch.uint8).permute(1, 2, 0).cpu().numpy())
        self.maybe_free_model_hooks()
        if self.vae_offload is not None:
            self.vae_offload.offload()
        if (canvas_w, canvas_h) != (width, height):
            pil = self.image_processor.resize(pil, height, width)
        return pil


class MiniMaxH3ImageRunner:
    """Adapter around MiniMaxH3ImagePipeline adding step progress/cancel via scheduler.step."""

    def __init__(self, pipe: MiniMaxH3ImagePipeline, device: str) -> None:
        self.pipe = pipe
        self.device = device

    def generate(
        self,
        p: Any,
        on_step: Callable[[int], None],
        cancelled: Callable[[], bool],
        on_status: models.OnStatus | None = None,
        on_total_steps: Callable[[int], None] | None = None,
        on_latents: Callable[[torch.Tensor], None] | None = None,
        rng_device: str | None = None,
    ) -> tuple[Image.Image, str]:
        generator = torch.Generator(rng_device or self.device).manual_seed(p.seed)
        try:
            with common.track_scheduler_steps(
                self.pipe.scheduler,
                on_step,
                cancelled,
                device=self.device,
                expected_steps=STEPS,
                on_status=on_status,
                on_total_steps=on_total_steps,
            ):
                image = self.pipe(
                    prompt=p.prompt, width=p.width, height=p.height, generator=generator, on_latents=on_latents
                )
        except BaseException:
            self.pipe.maybe_free_model_hooks()
            if self.pipe.vae_offload is not None:
                self.pipe.vae_offload.offload()
            raise
        return image, "Euler"


def load(
    paths: dict[str, Path],
    config_dir: Path,
    dtype: torch.dtype,
    vae_dtype: torch.dtype,
    device: str,
    offload: models.CpuOffloadMode,
    loras: list[tuple[Path, float | None]],
) -> MiniMaxH3ImageRunner:
    """Load MiniMax H3 Image component safetensors into a MiniMaxH3ImageRunner."""
    sd = read_transformer_state_dict(paths["diffusion_model"])
    curve = curve_shape(sd)
    transformer = common.instantiate_and_load(
        lambda: make_transformer(curve, dtype), sd, dtype, "MiniMax H3 Image Transformer"
    )
    del sd

    # Prompts are text-only, so the vision tower in the checkpoint is never built
    text_encoder = common.instantiate_and_load(
        make_text_encoder,
        lambda m: common.adapt_llm_text_encoder_state_dict(
            common.load_safetensors(paths["text_encoder"]), set(m.state_dict())
        ),
        dtype,
        "MiniMax H3 Image Qwen3-VL Text Encoder",
    )

    vae = common.instantiate_and_load(
        lambda: Vae(latents_mean=_VAE_LATENTS_MEAN, latents_std=_VAE_LATENTS_STD),
        lambda m: adapt_vae_state_dict(common.load_safetensors(paths["vae"]), m.config.decoder_num_attention_heads),
        vae_dtype,
        "MiniMax H3 Image VAE",
    )

    pipe = MiniMaxH3ImagePipeline(
        transformer=transformer,
        vae=vae,
        text_encoder=text_encoder,
        tokenizer=common.load_qwen_tokenizer(config_dir / "text_encoder"),
        scheduler=MiniMaxH3Scheduler(shift_provided_sigmas=False, euler_update_form="velocity"),
    )
    if offload == "off":  # LoRAs then fuse in place on the GPU instead of a round trip per layer
        common.report_phase("moving_to_gpu")
        pipe.to(device)
    lora.load(pipe, loras, device, adapt_lora_state_dict)
    apply_offload(pipe, device, offload)
    return MiniMaxH3ImageRunner(pipe, device)


def apply_offload(pipe: MiniMaxH3ImagePipeline, device: str, offload: models.CpuOffloadMode) -> None:
    """The pipeline offload: DiT and text refiner blocks streamed whole, the VAE moved in whole under per-layer offload.

    The tiled decode runs the decoder once per 256-pixel tile, so per-layer offload would copy every VAE weight in
    again for each tile (minutes at 4 MP).
    """
    # The text refiner blocks too: under accelerate's per-layer hooks a LoRA'd layer's weight would be read while its
    # LoRA buffers are still offloaded
    transformer = pipe.transformer
    streamed = [*transformer.token_refiner.refiner_blocks, *transformer.transformer_blocks]
    streamed = streamed if offload in ("group", "sequential") else []
    if streamed:
        pipe._exclude_from_cpu_offload = ["vae"]
    common.apply_diffusion_pipeline_offload(pipe, device, offload, streamed)
    if streamed:
        pipe.vae_offload = accelerate.cpu_offload_with_hook(pipe.vae, device)[1]
