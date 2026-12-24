"""SDXL and SDXL (Split) state-dict adapters, component loaders, and runner."""

from __future__ import annotations

import functools
import inspect
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import scipy.stats
import torch
import torch.nn.functional as F
from diffusers import (
    AutoencoderKL,
    DDIMScheduler,
    DDPMScheduler,
    DEISMultistepScheduler,
    DPMSolverMultistepScheduler,
    DPMSolverSDEScheduler,
    DPMSolverSinglestepScheduler,
    EulerAncestralDiscreteScheduler,
    EulerDiscreteScheduler,
    HeunDiscreteScheduler,
    KDPM2AncestralDiscreteScheduler,
    KDPM2DiscreteScheduler,
    LCMScheduler,
    LMSDiscreteScheduler,
    PNDMScheduler,
    SASolverScheduler,
    StableDiffusionXLPipeline,
    TCDScheduler,
    UNet2DConditionModel,
)
from diffusers.loaders.single_file_utils import (
    convert_ldm_unet_checkpoint,
    convert_ldm_vae_checkpoint,
    convert_open_clip_checkpoint,
)
from diffusers.models.attention_processor import Attention
from diffusers.utils.torch_utils import get_module_execution_device
from PIL import Image
from transformers import (
    CLIPTextConfig,
    CLIPTextModel,
    CLIPTextModelWithProjection,
    CLIPTokenizer,
)

from .. import architectures, kitchen, prompt_syntax, schemas, settings
from ..models import GenerateParams
from . import cache, loading, lora, runtime
from . import offload as offload_mod
from .schedulers import (
    AsyncUniPCMultistepScheduler,
    DPMPP3MSDEScheduler,
    ERSDEScheduler,
    RESScheduler,
    res_schedulers,
)

# Non-default values from stabilityai/stable-diffusion-xl-base-1.0 config.json files
_UNET_CONFIG = {
    "sample_size": 128,
    "down_block_types": ("DownBlock2D", "CrossAttnDownBlock2D", "CrossAttnDownBlock2D"),
    "up_block_types": ("CrossAttnUpBlock2D", "CrossAttnUpBlock2D", "UpBlock2D"),
    "block_out_channels": (320, 640, 1280),
    "cross_attention_dim": 2048,
    "transformer_layers_per_block": (1, 2, 10),
    "attention_head_dim": (5, 10, 20),
    "use_linear_projection": True,
    "addition_embed_type": "text_time",
    "addition_time_embed_dim": 256,
    "upcast_attention": None,
    "projection_class_embeddings_input_dim": 2816,
}
_VAE_CONFIG = {
    "down_block_types": ("DownEncoderBlock2D",) * 4,
    "up_block_types": ("UpDecoderBlock2D",) * 4,
    "block_out_channels": (128, 256, 512, 512),
    "layers_per_block": 2,
    "sample_size": 1024,
    "scaling_factor": 0.13025,
}
_CLIP_L_CONFIG = {
    "hidden_size": 768,
    "intermediate_size": 3072,
    "projection_dim": 768,
    "num_attention_heads": 12,
    "bos_token_id": 0,
    "eos_token_id": 2,
}
_CLIP_G_CONFIG = {
    "hidden_size": 1280,
    "intermediate_size": 5120,
    "projection_dim": 1280,
    "num_hidden_layers": 32,
    "num_attention_heads": 20,
    "hidden_act": "gelu",
    "bos_token_id": 0,
    "eos_token_id": 2,
}


def _load_vae(raw_sd: dict[str, torch.Tensor], dtype: torch.dtype) -> AutoencoderKL:
    is_diffusers = "encoder.down_blocks.0.resnets.0.conv1.weight" in raw_sd
    return loading.instantiate_and_load(
        lambda: AutoencoderKL(**_VAE_CONFIG, **loading.vae_image_channels(raw_sd)),
        lambda m: raw_sd if is_diffusers else convert_ldm_vae_checkpoint(raw_sd, m.config),
        dtype,
        "SDXL VAE",
    )


def _adapt_clip_l_state_dict(
    raw_sd: dict[str, torch.Tensor], expected_keys: set[str] | None = None
) -> dict[str, torch.Tensor]:
    prefixes = (
        "cond_stage_model.transformer.",
        "conditioner.embedders.0.transformer.",
        "text_encoder.",
        "clip_l.",
    )
    if any(k.startswith(prefixes) for k in raw_sd):  # full checkpoint: drop the UNet / VAE / CLIP-G tensors
        raw_sd = {k: v for k, v in raw_sd.items() if k.startswith(prefixes)}
    needs_prefix = expected_keys is not None and any(k.startswith("text_model.") for k in expected_keys)
    adapted: dict[str, torch.Tensor] = {}
    for raw_key, tensor in raw_sd.items():
        key = loading.strip_any_prefix(raw_key, prefixes)
        if needs_prefix:
            if not key.startswith("text_model."):
                key = f"text_model.{key}"
        elif key.startswith("text_model."):
            key = key.removeprefix("text_model.")
        adapted[key] = tensor
    return adapted


def _load_clip_l(raw_sd: dict[str, torch.Tensor], cfg: CLIPTextConfig, dtype: torch.dtype) -> CLIPTextModel:
    return loading.instantiate_and_load(
        lambda: CLIPTextModel(cfg),
        lambda model: _adapt_clip_l_state_dict(raw_sd, set(model.state_dict().keys())),
        dtype,
        "SDXL CLIP-L",
    )


def _adapt_clip_g_state_dict(
    raw_sd: dict[str, torch.Tensor], model: CLIPTextModelWithProjection
) -> dict[str, torch.Tensor]:
    hf_prefixes = ("conditioner.embedders.1.transformer.", "text_encoder_2.", "clip_g.")
    stripped_hf = {loading.strip_any_prefix(k, hf_prefixes): v for k, v in raw_sd.items()}
    if any(k.startswith("text_model.encoder.layers.") for k in stripped_hf):
        return stripped_hf
    if any(k.startswith("encoder.layers.") for k in stripped_hf):
        return {
            k if k.startswith(("text_model.", "text_projection.")) else f"text_model.{k}": v
            for k, v in stripped_hf.items()
        }

    openclip_prefixes = ("", "conditioner.embedders.1.model.", "cond_stage_model.model.", "clip_g.")
    normalized = {}
    for k, v in raw_sd.items():
        nk = k
        for pfx in openclip_prefixes:
            if nk.startswith(f"{pfx}resblocks."):
                nk = f"{pfx}transformer.{nk.removeprefix(pfx)}"
                break
        normalized[nk] = v
    prefix = next(
        (
            pfx
            for pfx in openclip_prefixes
            if f"{pfx}transformer.resblocks.0.attn.in_proj_weight" in normalized
            or f"{pfx}token_embedding.weight" in normalized
        ),
        "",
    )
    return convert_open_clip_checkpoint(model, normalized, prefix=prefix)


def _load_clip_g(
    raw_sd: dict[str, torch.Tensor], cfg: CLIPTextConfig, dtype: torch.dtype
) -> CLIPTextModelWithProjection:
    return loading.instantiate_and_load(
        lambda: CLIPTextModelWithProjection(cfg),
        lambda model: _adapt_clip_g_state_dict(raw_sd, model),
        dtype,
        "SDXL CLIP-G",
    )


def _load_unet(raw_sd: dict[str, torch.Tensor], dtype: torch.dtype) -> UNet2DConditionModel:
    def adapt(model: UNet2DConditionModel) -> dict[str, torch.Tensor]:
        if "down_blocks.0.resnets.0.conv1.weight" in raw_sd:
            return raw_sd
        sd = raw_sd
        if not any(k.startswith("model.diffusion_model.") for k in sd):
            sd = {
                f"model.diffusion_model.{loading.strip_any_prefix(k, ('diffusion_model.',))}": v for k, v in sd.items()
            }
        return convert_ldm_unet_checkpoint(sd, model.config)

    return loading.instantiate_and_load(lambda: UNet2DConditionModel(**_UNET_CONFIG), adapt, dtype, "SDXL UNet")


_TokenChunk = tuple[list[int], list[float]]


def _tokenize_chunks(tok: Any, chunks: list[prompt_syntax.Chunk]) -> list[_TokenChunk]:
    """Token ids and weights of each CLIP chunk body; a BREAK chunk starts a new CLIP chunk."""
    size = tok.model_max_length - 2
    out: list[_TokenChunk] = []
    for chunk in chunks:
        ids: list[int] = []
        weights: list[float] = []
        for text, weight in chunk:
            piece = tok(text, add_special_tokens=False, truncation=False, verbose=False)["input_ids"]
            ids += piece
            weights += [weight] * len(piece)
        out += [(ids[i : i + size], weights[i : i + size]) for i in range(0, len(ids), size)]
    return out or [([], [])]


def _chunk_tensors(
    chunks: list[_TokenChunk], num_chunks: int, max_len: int, bos_id: int, eos_id: int, pad_id: int
) -> tuple[torch.Tensor, torch.Tensor]:
    ids: list[list[int]] = []
    weights: list[list[float]] = []
    for body, body_weights in chunks + [([], [])] * (num_chunks - len(chunks)):
        pad = max_len - len(body) - 2
        ids.append([bos_id, *body, eos_id, *[pad_id] * pad])
        weights.append([1.0, *body_weights, *[1.0] * (pad + 1)])
    return torch.tensor(ids, dtype=torch.long), torch.tensor(weights)


def _apply_weights(embeds: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Scale each token's embedding by its weight."""
    return embeds * weights.reshape(1, -1, 1).to(embeds)


def _encode_chunked_prompts(
    pipe: Any,
    prompt: str,
    negative_prompt: str,
    *,
    do_cfg: bool,
    clip_skip: int = 2,
    a1111_prompt: bool | None = False,
) -> dict[str, torch.Tensor]:
    """Encode positive/negative SDXL prompts in 77-token CLIP chunks without truncation.

    clip_skip counts CLIP layers from the end (1 = last, 2 = penultimate), without the final layer norm.
    """
    force_zeros = getattr(getattr(pipe, "config", None), "force_zeros_for_empty_prompt", True)
    zero_neg = do_cfg and not negative_prompt and force_zeros
    encode_neg = do_cfg and not zero_neg

    pairs = ((pipe.tokenizer, pipe.text_encoder), (pipe.tokenizer_2, pipe.text_encoder_2))
    pos_chunks = prompt_syntax.chunks_of(prompt, a1111_prompt)
    neg_chunks = prompt_syntax.chunks_of(negative_prompt, a1111_prompt)
    pos_tokens = [_tokenize_chunks(tok, pos_chunks) for tok, _ in pairs]
    neg_tokens = [_tokenize_chunks(tok, neg_chunks) for tok, _ in pairs] if encode_neg else []
    num_chunks = max(len(chunks) for chunks in pos_tokens + neg_tokens)

    pos_embeds_list: list[torch.Tensor] = []
    neg_embeds_list: list[torch.Tensor] = []
    pooled_pos: torch.Tensor | None = None
    pooled_neg: torch.Tensor | None = None

    # Encode text_encoder then text_encoder_2 in one batched call each to match model_cpu_offload_seq.
    with torch.no_grad():
        for idx, (tok, encoder) in enumerate(pairs):
            max_len = tok.model_max_length
            bos_id = tok.bos_token_id
            eos_id = tok.eos_token_id
            pad_id = eos_id if tok.pad_token_id is None else tok.pad_token_id

            pos_ids, pos_weights = _chunk_tensors(pos_tokens[idx], num_chunks, max_len, bos_id, eos_id, pad_id)
            if encode_neg:
                neg_ids, neg_weights = _chunk_tensors(neg_tokens[idx], num_chunks, max_len, bos_id, eos_id, pad_id)
                batch_ids = torch.cat([pos_ids, neg_ids], dim=0)
            else:
                batch_ids = pos_ids

            out = encoder(batch_ids.to(get_module_execution_device(encoder)), output_hidden_states=True)
            hidden = out.hidden_states[-clip_skip]
            if hidden.isnan().any():  # some checkpoints ship NaN weights in layers SDXL normally never reads
                raise ValueError(
                    f"{'CLIP-G' if idx else 'CLIP-L'} output at clip skip {clip_skip} is NaN; "
                    "this checkpoint's text encoder weights are broken there, try another clip skip"
                )
            pos_embeds_list.append(
                _apply_weights(hidden[:num_chunks].reshape(1, num_chunks * max_len, -1), pos_weights)
            )
            if encode_neg:
                neg_embeds_list.append(
                    _apply_weights(hidden[num_chunks:].reshape(1, num_chunks * max_len, -1), neg_weights)
                )
            if idx == 1:
                pooled_pos = out[0][:1]
                if encode_neg:
                    pooled_neg = out[0][num_chunks : num_chunks + 1]

    target_device = pos_embeds_list[-1].device
    target_dtype = pos_embeds_list[-1].dtype
    prompt_embeds = torch.cat([e.to(device=target_device, dtype=target_dtype) for e in pos_embeds_list], dim=-1)
    result: dict[str, torch.Tensor] = {
        "prompt_embeds": prompt_embeds,
        "pooled_prompt_embeds": pooled_pos,
    }
    if zero_neg:
        result["negative_prompt_embeds"] = torch.zeros_like(prompt_embeds)
        result["negative_pooled_prompt_embeds"] = torch.zeros_like(pooled_pos)
    elif encode_neg:
        result["negative_prompt_embeds"] = torch.cat(
            [e.to(device=target_device, dtype=target_dtype) for e in neg_embeds_list], dim=-1
        )
        result["negative_pooled_prompt_embeds"] = pooled_neg
    return result


_BASE_SCHEDULER_CONFIG = {
    "beta_start": 0.00085,
    "beta_end": 0.012,
    "beta_schedule": "scaled_linear",
    "timestep_spacing": "leading",
    "steps_offset": 1,
    "clip_sample": False,
    "set_alpha_to_one": False,
}


_SAMPLERS: dict[str, tuple[type, dict[str, Any]]] = {
    "Euler a": (EulerAncestralDiscreteScheduler, {}),
    "Euler": (EulerDiscreteScheduler, {}),
    "LMS": (LMSDiscreteScheduler, {}),
    "Heun": (HeunDiscreteScheduler, {}),
    "DPM2": (KDPM2DiscreteScheduler, {}),
    "DPM2 a": (KDPM2AncestralDiscreteScheduler, {}),
    "DPM++ 2S": (DPMSolverSinglestepScheduler, {"algorithm_type": "dpmsolver++", "solver_order": 2}),
    "DPM++ SDE": (DPMSolverSDEScheduler, {}),
    "DPM++ 2M": (DPMSolverMultistepScheduler, {"algorithm_type": "dpmsolver++", "solver_order": 2}),
    "DPM++ 2M SDE": (DPMSolverMultistepScheduler, {"algorithm_type": "sde-dpmsolver++", "solver_order": 2}),
    "DPM++ 2M SDE Heun": (
        DPMSolverMultistepScheduler,
        {"algorithm_type": "sde-dpmsolver++", "solver_order": 2, "solver_type": "heun"},
    ),
    "DPM++ 3M SDE": (DPMPP3MSDEScheduler, {"algorithm_type": "sde-dpmsolver++", "solver_order": 3}),
    "DEIS": (DEISMultistepScheduler, {}),
    "SA-Solver": (SASolverScheduler, {}),
    "ER SDE": (ERSDEScheduler, {}),
    **{name: (cls, {}) for name, cls in res_schedulers(RESScheduler).items()},
    "UniPC": (AsyncUniPCMultistepScheduler, {}),
    "DDIM": (DDIMScheduler, {}),
    "DDPM": (DDPMScheduler, {}),
    "PLMS": (PNDMScheduler, {"skip_prk_steps": True}),
    "LCM": (LCMScheduler, {}),
    "TCD": (TCDScheduler, {}),
}
_SCHEDULES: dict[str, dict[str, Any]] = {
    "Automatic": {},
    "Karras": {"use_karras_sigmas": True},
    "Exponential": {"use_exponential_sigmas": True},
    "Beta": {"use_beta_sigmas": True},
    "SGM Uniform": {"timestep_spacing": "trailing"},
}


class _TimestepBetaMixin:
    """Beta spacing (arXiv 2407.12173) over the full training timestep range, mapped through the noise schedule.

    diffusers' `use_beta_sigmas` spaces the sigma values themselves, crowding most steps into high noise, and keeps
    the endpoints of the sampler's timestep spacing ("leading" never reaches t=999, "trailing" stops short of t=0).
    """

    def _convert_to_beta(self, in_sigmas: Any, num_inference_steps: int, alpha: float = 0.6, beta: float = 0.6):
        sigmas = (((1 - self.alphas_cumprod) / self.alphas_cumprod) ** 0.5).cpu().numpy()
        t = scipy.stats.beta.ppf(1 - np.linspace(0, 1, num_inference_steps), alpha, beta) * (len(sigmas) - 1)
        return np.interp(t, np.arange(len(sigmas)), sigmas)


class _TrailingFixMixin:
    """diffusers' "trailing" spacing, `np.arange(T, 0, -T / N)`, returns N + 1 timesteps, the last one -1, when float
    error lengthens the arange (N = 61, 103, 121, 122). Passes the N right ones where custom timesteps are accepted."""

    def set_timesteps(self, num_inference_steps: int | None = None, *args: Any, **kwargs: Any) -> None:
        n, t = num_inference_steps, self.config.num_train_timesteps  # type: ignore[attr-defined]
        if n is None or len(np.arange(t, 0, -t / n)) == n:
            return super().set_timesteps(n, *args, **kwargs)  # type: ignore[misc]
        if "timesteps" not in inspect.signature(super().set_timesteps).parameters:  # type: ignore[misc]
            raise ValueError(f"{n} steps hit a diffusers bug with this sampler and schedule; use {n - 1} or {n + 1}")
        trailing = np.round(t - np.arange(n) * t / n) - 1
        super().set_timesteps(None, *args, **kwargs, timesteps=trailing.astype(np.int64).tolist())  # type: ignore[misc]


def _make_scheduler(sampler: str, schedule: str = "Automatic", v_pred: bool = False, seed: int | Sequence[int] = 0):
    cls, sampler_kwargs = _SAMPLERS[sampler]
    if schedule == "Beta":
        cls = type(f"TimestepBeta{cls.__name__}", (_TimestepBetaMixin, cls), {})
    # Beta, LCM and TCD space their own timesteps, so only these keep diffusers' trailing ones
    if (schedule == "SGM Uniform" or (v_pred and schedule == "Automatic")) and sampler not in ("LCM", "TCD"):
        cls = type(f"Trailing{cls.__name__}", (_TrailingFixMixin, cls), {})
    params = inspect.signature(cls.__init__).parameters
    base = {k: v for k, v in _BASE_SCHEDULER_CONFIG.items() if k in params}
    kwargs = {**base, **sampler_kwargs, **_SCHEDULES[schedule]}
    if "noise_sampler_seed" in params:
        if isinstance(seed, Sequence):
            kwargs["noise_sampler_seed"] = list(seed) if len(seed) > 1 else seed[0]
        else:
            kwargs["noise_sampler_seed"] = seed
    if v_pred:
        if "rescale_betas_zero_snr" not in params:
            raise ValueError(f"{sampler} does not support v-prediction models")
        if schedule in architectures.SDXL_NO_V_PRED_SCHEDULES:
            raise ValueError(f"The {schedule} schedule does not support v-prediction models")
        # shortcut: assumes v-prediction SDXL models use zero terminal SNR (NoobAI, Illustrious);
        # read the checkpoint's "ztsnr" key separately if a v-pred model without it shows up
        kwargs |= {"prediction_type": "v_prediction", "rescale_betas_zero_snr": True, "timestep_spacing": "trailing"}
    return cls(**kwargs)


def _latent_space(scheduler: Any) -> cache.Space:
    alphas_cumprod = scheduler.alphas_cumprod.double().numpy()

    def levels(t: float) -> tuple[float, float]:
        alpha = float(np.interp(t, np.arange(len(alphas_cumprod)), alphas_cumprod))
        return alpha**0.5, (1 - alpha) ** 0.5

    # scaled to what the UNet saw, every sampler's latents are sqrt(alpha) * x0 + sqrt(1 - alpha) * noise
    return cache.Space(levels, scheduler.scale_model_input, scheduler.config.prediction_type)


def _preview_x0(scheduler: Any, on_latents: Callable[[torch.Tensor], None]) -> None:
    """Report the clean latents predicted at each step; the stepped ones stay mostly noise until the last steps."""
    orig_step = scheduler.step
    space = _latent_space(scheduler)

    @functools.wraps(orig_step)  # the pipeline inspects the signature for `eta` and `generator`
    def step(model_output, timestep, sample, *args, **kwargs):
        on_latents(space.clean(model_output, space.scale(sample, timestep), float(timestep)))
        return orig_step(model_output, timestep, sample, *args, **kwargs)

    scheduler.step = step


def _tap_unet(unet: UNet2DConditionModel, tap: cache.Tap) -> list[Any]:
    """Record the hidden state entering the last 1 + branch resnets, without the skip connection joined to it."""
    skip_channels = unet.config.block_out_channels[0]

    def record(_resnet: torch.nn.Module, args: Any) -> None:
        tap.recorded.append(args[0][:, :-skip_channels].clone())

    return [unet.up_blocks[-1].resnets[-1 - tap.branch].register_forward_pre_hook(record)]


def _shallow_unet(
    unet: UNet2DConditionModel,
    tap: cache.Tap,
    sample: torch.Tensor,
    timestep: Any,
    encoder_hidden_states: torch.Tensor,
    timestep_cond: torch.Tensor | None = None,
    added_cond_kwargs: dict[str, torch.Tensor] | None = None,
    **_: Any,
) -> torch.Tensor:
    """Only the UNet's shallowest layers, on the cached or forecast hidden state from below them.

    Follows branches 0-2 of horseee/DeepCache (Apache-2.0, see THIRD_PARTY_NOTICES.md).
    """
    emb = unet.time_embedding(unet.get_time_embed(sample, timestep), timestep_cond)
    emb = emb + unet.get_aug_embed(emb, encoder_hidden_states, added_cond_kwargs)
    skips = [unet.conv_in(sample)]
    for resnet in unet.down_blocks[0].resnets[: tap.branch]:
        skips.append(resnet(skips[-1], emb))
    hidden = tap.forecast.pop().to(sample.dtype)
    for resnet in unet.up_blocks[-1].resnets[-1 - tap.branch :]:
        hidden = resnet(torch.cat([hidden, skips.pop()], 1), emb)
    return unet.conv_out(unet.conv_act(unet.conv_norm_out(hidden)))


_SEAM = cache.Seam(
    tap=_tap_unet,
    shallow=_shallow_unet,
    time_module=lambda unet: torch.nn.ModuleList([unet.time_proj, unet.time_embedding]),
    time_embedding=lambda embed, t: embed[1](embed[0](t)),
)


_UNET_PREFIXES = ("model.diffusion_model.", "diffusion_model.")


def _denoiser_dtype(raw_sd: dict[str, Any], dtype: torch.dtype) -> torch.dtype:
    """Pick fp16 vs bf16 for SDXL UNet and CLIP encoders from UNet weights, unless the user chose a precision."""
    if dtype != torch.bfloat16 or settings.load().compute_dtype != "auto":
        return dtype
    has_prefix = any(k.startswith(_UNET_PREFIXES) for k in raw_sd)
    bf16 = 0
    fp16 = 0
    for key, val in raw_sd.items():
        if has_prefix and not key.startswith(_UNET_PREFIXES):
            continue
        if not isinstance(val, torch.Tensor):
            continue
        if val.dtype == torch.bfloat16:
            bf16 += val.numel()
        elif val.dtype == torch.float16:
            fp16 += val.numel()
    return torch.bfloat16 if bf16 > fp16 else torch.float16


def _wrap_vae_decode_cast(vae: AutoencoderKL) -> None:
    """Cast latents to the VAE's dtype (e.g. fp16 UNet -> bf16 VAE) while keeping @apply_forward_hook intact."""
    orig_decode = vae._decode

    @functools.wraps(orig_decode)
    def cast_decode(z: torch.Tensor, *args: Any, **kwargs: Any):
        return orig_decode(z.to(vae.dtype), *args, **kwargs)  # read per call: diffusers upcasts an fp16 VAE to fp32

    vae._decode = cast_decode  # type: ignore[method-assign]


class _SDXLAttnProcessor:
    """SDXL attention processor using fused self-attention QKV and optional precomputed cross-attention K/V."""

    def __init__(self, kv_index: int | None = None) -> None:
        self.kv_index = kv_index

    def __call__(
        self,
        attn: Attention,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        temb: torch.Tensor | None = None,
        kv_cache: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> torch.Tensor:
        assert attention_mask is None
        batch_size = hidden_states.shape[0]
        heads = attn.heads

        if encoder_hidden_states is None and (to_qkv := getattr(attn, "to_qkv", None)) is not None:
            qkv = to_qkv(hidden_states)
            head_dim = qkv.shape[-1] // (3 * heads)
            query, key, value = qkv.view(batch_size, -1, 3, heads, head_dim).permute(2, 0, 3, 1, 4).unbind(0)
        else:
            query = attn.to_q(hidden_states)
            head_dim = query.shape[-1] // heads
            if kv_cache is not None and self.kv_index is not None:
                key, value = kv_cache[self.kv_index]
                # Fold per-prompt batch images into Q sequence dim so standard 4D SDPA shares K/V with zero copy.
                query = query.reshape(key.shape[0], -1, heads, head_dim).transpose(1, 2)
            else:
                query = query.view(batch_size, -1, heads, head_dim).transpose(1, 2)
                src = hidden_states if encoder_hidden_states is None else encoder_hidden_states
                key = attn.to_k(src).view(batch_size, -1, heads, head_dim).transpose(1, 2)
                value = attn.to_v(src).view(batch_size, -1, heads, head_dim).transpose(1, 2)

        attention = kitchen.attention if encoder_hidden_states is None else F.scaled_dot_product_attention
        hidden_states = attention(query, key, value)
        hidden_states = hidden_states.transpose(1, 2).reshape(batch_size, -1, heads * head_dim)
        return attn.to_out[0](hidden_states)


def _optimize_unet(unet: UNet2DConditionModel) -> tuple[Attention, ...]:
    """Fuse eligible SDXL self-attn QKV layers and install the cross-attn KV processor."""
    cross_attns: list[Attention] = []
    for mod in unet.modules():
        if not isinstance(mod, Attention):
            continue
        if not mod.is_cross_attention:
            q, k, v = mod.to_q, mod.to_k, mod.to_v
            # Only fuse plain nn.Linear (keep unfused LoraLinear / QuantLinear intact)
            if (
                type(q) is torch.nn.Linear
                and type(k) is torch.nn.Linear
                and type(v) is torch.nn.Linear
                and (q.bias is None) == (k.bias is None) == (v.bias is None)
            ):
                has_bias = q.bias is not None
                in_features = q.in_features
                out_features = q.out_features + k.out_features + v.out_features
                to_qkv = torch.nn.Linear(
                    in_features, out_features, bias=has_bias, device=q.weight.device, dtype=q.weight.dtype
                )
                with torch.no_grad():
                    to_qkv.weight.copy_(torch.cat([q.weight, k.weight, v.weight], dim=0))
                    if has_bias:
                        to_qkv.bias.copy_(torch.cat([q.bias, k.bias, v.bias], dim=0))
                mod.to_qkv = to_qkv
                del mod.to_q, mod.to_k, mod.to_v
            mod.set_processor(_SDXLAttnProcessor())
        else:
            kv_index = len(cross_attns)
            cross_attns.append(mod)
            mod.set_processor(_SDXLAttnProcessor(kv_index))
    return tuple(cross_attns)


def _precompute_cross_attn_kv(
    cross_attns: tuple[Attention, ...], kv_input: torch.Tensor
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Precompute cross-attention K/V projections once per generation across all denoising steps."""
    batch_size = kv_input.shape[0]
    cache: list[tuple[torch.Tensor, torch.Tensor]] = []
    with torch.no_grad():
        for attn in cross_attns:
            heads = attn.heads
            k = attn.to_k(kv_input)
            head_dim = k.shape[-1] // heads
            v = attn.to_v(kv_input)
            cache.append(
                (
                    k.view(batch_size, -1, heads, head_dim).transpose(1, 2),
                    v.view(batch_size, -1, heads, head_dim).transpose(1, 2),
                )
            )
    return cache


class SDXLRunner:
    """Adapter around StableDiffusionXLPipeline adding step tracking, cancellation, and cleanup."""

    def __init__(
        self,
        pipe: Any,
        device: str,
        v_pred: bool = False,
        *,
        cross_attns: tuple[Attention, ...] = (),
        denoiser_cache: cache.DenoiserCache | None = None,
    ) -> None:
        self.denoiser_cache = denoiser_cache
        self.pipe = pipe
        self.device = device
        self.v_pred = v_pred  # detected from the checkpoint, used when prediction is "auto"
        self._cross_attns = cross_attns
        self._prompt_cache = runtime.PromptCache()

    def generate(
        self,
        p: GenerateParams,
        on_step: Callable[[int], None],
        cancelled: Callable[[], bool],
        on_status: schemas.OnStatus | None = None,
        on_total_steps: Callable[[int], None] | None = None,
        on_latents: Callable[[torch.Tensor], None] | None = None,
        rng_device: str | None = None,
        seeds: list[int] | None = None,
    ) -> tuple[list[Image.Image], dict[str, Any]]:
        batch_seeds = seeds or [p.seed]
        v_pred = self.v_pred if p.prediction in (None, "auto") else p.prediction == "v_prediction"
        actual_prediction = "v_prediction" if v_pred else "epsilon"
        self.pipe.scheduler = scheduler = _make_scheduler(p.sampler, p.scheduler, v_pred, batch_seeds)
        if on_latents is not None:
            _preview_x0(scheduler, on_latents)  # before prepare_async_scheduler, which hands step() a CPU timestep
        runtime.prepare_async_scheduler(scheduler, self.device)

        pacer = runtime.StepPacer(
            p.steps,
            on_step,
            cancelled,
            device=self.device,
            on_status=on_status,
            on_total_steps=on_total_steps,
        )

        def callback(pipe, i, t, kwargs):
            if cancelled():
                pipe._interrupt = True  # diffusers' built-in interrupt flag
                return kwargs
            if not pacer.step_end(pipe.scheduler):
                pipe._interrupt = True
            return kwargs

        try:
            unet_cfg = getattr(getattr(self.pipe, "unet", None), "config", None)
            do_cfg = p.cfg > 1.0 and getattr(unet_cfg, "time_cond_proj_dim", None) is None
            prompt_key = (
                p.prompt,
                p.negative_prompt if do_cfg else None,
                do_cfg,
                p.clip_skip,
                bool(p.a1111_prompt),
                lora.weights_key(
                    getattr(self.pipe, "text_encoder", None),
                    getattr(self.pipe, "text_encoder_2", None),
                ),
            )
            with self._prompt_cache.status(on_status):
                prompt_kwargs = self._prompt_cache.get(
                    prompt_key,
                    lambda: _encode_chunked_prompts(
                        self.pipe,
                        p.prompt,
                        p.negative_prompt,
                        do_cfg=do_cfg,
                        clip_skip=p.clip_skip,
                        a1111_prompt=p.a1111_prompt,
                    ),
                    self.device,
                )
            kv_cache = None
            if self._cross_attns:
                kv_input = (
                    torch.cat([prompt_kwargs["negative_prompt_embeds"], prompt_kwargs["prompt_embeds"]], dim=0)
                    if do_cfg
                    else prompt_kwargs["prompt_embeds"]
                )
                kv_input = kv_input.to(device=self.device, dtype=self.pipe.unet.dtype)
                kv_cache = _precompute_cross_attn_kv(self._cross_attns, kv_input)
            if on_status is not None:
                on_status("preparing")
            with cache.attach(self.denoiser_cache, p.cache, scheduler, space=_latent_space(scheduler)):
                images = self.pipe(
                    width=p.width,
                    height=p.height,
                    num_inference_steps=p.steps,
                    guidance_scale=p.cfg,
                    guidance_rescale=p.cfg_rescale,
                    num_images_per_prompt=len(batch_seeds),
                    generator=runtime.make_generators(batch_seeds, rng_device or self.device),
                    callback_on_step_end=callback,
                    cross_attention_kwargs={"kv_cache": kv_cache} if kv_cache is not None else None,
                    **prompt_kwargs,
                ).images
            pacer.flush()
        except BaseException:
            pacer.close()
            self.pipe.maybe_free_model_hooks()
            raise
        return list(images), {"prediction": actual_prediction}


def _build_pipeline(
    unet: UNet2DConditionModel,
    text_encoder: CLIPTextModel,
    text_encoder_2: CLIPTextModelWithProjection,
    vae: AutoencoderKL,
    spec: loading.LoadSpec,
    v_pred: bool,
) -> SDXLRunner:
    device, offload = spec.device, spec.offload
    te_tokenizer_dir = str(spec.tokenizer_dir / "text_encoder")
    _wrap_vae_decode_cast(vae)
    denoiser_cache = cache.DenoiserCache(unet, _SEAM, "sdxl")
    pipe = StableDiffusionXLPipeline(
        vae=vae,
        text_encoder=text_encoder,
        text_encoder_2=text_encoder_2,
        tokenizer=CLIPTokenizer.from_pretrained(te_tokenizer_dir, local_files_only=True, model_max_length=77),
        # CLIP-G shares CLIP-L's vocab and merges and only pads with "!"
        tokenizer_2=CLIPTokenizer.from_pretrained(
            te_tokenizer_dir, local_files_only=True, model_max_length=77, pad_token="!"
        ),
        unet=unet,
        scheduler=_make_scheduler(architectures.DEFAULT_SDXL_SAMPLER),
    )
    offload_mod.move_and_load_loras(pipe, device, offload, spec.loras)
    cross_attns = _optimize_unet(unet)
    # Top-level blocks are too uneven to stream whole (up_blocks.0 is 2.3 GB), so each resnet and transformer block
    # (at most ~100 MB) is streamed and the rest is left to per-layer offload
    streamed: list[torch.nn.Module] = []
    blocks = [*unet.down_blocks, unet.mid_block, *unet.up_blocks] if offload in ("streaming", "sequential") else []
    for block in blocks:
        attentions = getattr(block, "attentions", None) or ()
        for i, resnet in enumerate(block.resnets):
            streamed.append(resnet)
            if i < len(attentions):
                streamed.extend(attentions[i].transformer_blocks)
    offload_mod.apply_diffusion_pipeline_offload(pipe, device, offload, streamed)
    return SDXLRunner(
        pipe, device, v_pred, cross_attns=cross_attns if offload == "off" else (), denoiser_cache=denoiser_cache
    )


def load(spec: loading.LoadSpec) -> SDXLRunner:
    """Load an SDXL single-file checkpoint (with optional separate VAE) into an SDXLRunner."""
    paths = spec.paths
    ckpt = loading.load_weights(paths["checkpoint"])
    model_dtype = _denoiser_dtype(ckpt, spec.dtype)
    v_pred = "v_pred" in ckpt  # marker key in v-prediction checkpoints such as NoobAI-XL V-Pred
    unet = _load_unet(ckpt, model_dtype)
    clip_l = _load_clip_l(ckpt, CLIPTextConfig(**_CLIP_L_CONFIG), model_dtype)
    clip_g = _load_clip_g(ckpt, CLIPTextConfig(**_CLIP_G_CONFIG), model_dtype)
    vae = _load_vae(loading.load_weights(paths["vae"]) if "vae" in paths else ckpt, spec.vae_dtype)
    del ckpt  # its unused and dtype-cast weights would otherwise stay in RAM through offload
    return _build_pipeline(unet, clip_l, clip_g, vae, spec, v_pred)


def load_split(spec: loading.LoadSpec) -> SDXLRunner:
    """Load split SDXL component safetensors (UNet, CLIP-L, CLIP-G, VAE) into an SDXLRunner."""
    paths = spec.paths
    unet_sd = loading.load_weights(paths["diffusion_model"])
    model_dtype = _denoiser_dtype(unet_sd, spec.dtype)
    v_pred = "v_pred" in unet_sd
    unet = _load_unet(unet_sd, model_dtype)
    del unet_sd
    return _build_pipeline(
        unet,
        _load_clip_l(loading.load_weights(paths["text_encoder"]), CLIPTextConfig(**_CLIP_L_CONFIG), model_dtype),
        _load_clip_g(loading.load_weights(paths["text_encoder_2"]), CLIPTextConfig(**_CLIP_G_CONFIG), model_dtype),
        _load_vae(loading.load_weights(paths["vae"]), spec.vae_dtype),
        spec,
        v_pred,
    )
