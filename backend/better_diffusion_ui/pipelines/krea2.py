"""Krea 2 state-dict adapters, component loader, and runner around diffusers' Krea2Pipeline."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import torch
from diffusers import FlowMatchEulerDiscreteScheduler, Krea2Pipeline, Krea2Transformer2DModel
from diffusers.loaders.single_file_utils import convert_krea2_transformer_checkpoint_to_diffusers
from diffusers.models.embeddings import apply_rotary_emb
from diffusers.models.transformers.transformer_krea2 import (
    Krea2AttnProcessor,
    Krea2RotaryPosEmbed,
    Krea2TransformerBlock,
)
from diffusers.pipelines.krea2.pipeline_krea2 import calculate_shift
from PIL import Image
from transformers import Qwen3VLTextConfig, Qwen3VLTextModel

from .. import kitchen, schemas
from ..models import GenerateParams
from . import cache, loading, lora, quant, runtime
from . import offload as offload_mod
from .schedulers import make_shifted_flow_scheduler

_CHECKPOINT_PREFIXES = ("model.diffusion_model.", "diffusion_model.")
_LORA_PREFIXES = (*_CHECKPOINT_PREFIXES, "base_model.model.")
# Non-default text_config values of Qwen/Qwen3-VL-4B-Instruct; text-only prompts give M-RoPE identical t/h/w
# positions, so mrope_section does not change the output
_TEXT_ENCODER_CONFIG = {
    "hidden_size": 2560,
    "intermediate_size": 9728,
    "num_hidden_layers": 36,
    "num_key_value_heads": 8,
    "rope_parameters": {"rope_theta": 5000000, "rope_type": "default", "mrope_section": [24, 20, 20]},
}
# Krea2Pipeline's resolution-aware shift for the undistilled checkpoint, and the fixed one for Turbo
_BASE_SEQ_LEN, _MAX_SEQ_LEN, _BASE_SHIFT, _MAX_SHIFT = 256, 6400, 0.5, 1.15
_TURBO_MU = 1.15

_orig_rope_forward = Krea2RotaryPosEmbed.forward


@torch.compiler.disable
def _rope_forward(self: Krea2RotaryPosEmbed, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """diffusers' rotary table, computed on the CPU on XPU: Arc A-Series GPUs have no float64.

    Cached because ids.cpu() waits for the GPU and Krea2Pipeline passes the same tensor on every step.
    """
    if ids.device.type != "xpu":
        return _orig_rope_forward(self, ids)
    if getattr(self, "_table_ids", None) is not ids:
        self._table = tuple(freqs.to(ids.device) for freqs in _orig_rope_forward(self, ids.cpu()))
        self._table_ids = ids
    return self._table


Krea2RotaryPosEmbed.forward = _rope_forward

_orig_attention = Krea2AttnProcessor.__call__


def _attention(
    self: Krea2AttnProcessor,
    attn: Any,
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    image_rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """diffusers' attention, with the QK norm and rotary embedding in one kernel where it exists."""
    if image_rotary_emb is None:
        return _orig_attention(self, attn, hidden_states, attention_mask, image_rotary_emb)
    q, k, v = (
        proj(hidden_states).unflatten(-1, (-1, attn.head_dim)).transpose(1, 2)
        for proj in (attn.to_q, attn.to_k, attn.to_v)
    )
    if kitchen.accelerates("rms_rope", q.device):
        cos, sin = (freqs[:, ::2] for freqs in image_rotary_emb)
        q, k = kitchen.rms_rope(
            q, k, cos, sin, attn.norm_q.weight + 1, attn.norm_k.weight + 1, attn.norm_q.eps, "rms_rope"
        )
    else:
        # separate steps, so each frees its input before the next runs
        q = attn.norm_q(q)
        k = attn.norm_k(k)
        q = apply_rotary_emb(q, image_rotary_emb)
        k = apply_rotary_emb(k, image_rotary_emb)
    groups = attn.num_heads // attn.num_kv_heads
    k, v = k.repeat_interleave(groups, dim=1), v.repeat_interleave(groups, dim=1)
    out = kitchen.attention(q, k, v, attention_mask).transpose(1, 2).flatten(2)
    return attn.to_out[0](out * torch.sigmoid(attn.to_gate(hidden_states)))


Krea2AttnProcessor.__call__ = _attention

_orig_block_forward = Krea2TransformerBlock.forward


def _block_forward(
    self: Krea2TransformerBlock,
    hidden_states: torch.Tensor,
    temb: torch.Tensor,
    image_rotary_emb: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """diffusers' block, with each norm and its modulation in one kernel where it exists."""
    if not kitchen.accelerates("rms_adaln", hidden_states.device):
        return _orig_block_forward(self, hidden_states, temb, image_rotary_emb, attention_mask)
    modulation = temb.unflatten(-1, (6, -1)) + self.scale_shift_table
    scale_a, shift_a, gate_a, scale_f, shift_f, gate_f = modulation.unbind(-2)
    x = kitchen.rms_adaln(hidden_states, self.norm1.weight + 1, scale_a, shift_a, self.norm1.eps)
    x = self.attn(x, attention_mask=attention_mask, image_rotary_emb=image_rotary_emb)
    hidden_states = hidden_states + gate_a * x
    x = kitchen.rms_adaln(hidden_states, self.norm2.weight + 1, scale_f, shift_f, self.norm2.eps)
    return hidden_states + gate_f * self.ff(x)


Krea2TransformerBlock.forward = _block_forward


def shift_for(variant: str | None, width: int, height: int) -> float:
    """Krea2Pipeline's exponential time shift exp(mu) as the equivalent flow shift: e^mu / (e^mu + 1/t - 1)."""
    if variant == "turbo":
        return math.exp(_TURBO_MU)
    seq_len = (height // 16) * (width // 16)
    return math.exp(calculate_shift(seq_len, _BASE_SEQ_LEN, _MAX_SEQ_LEN, _BASE_SHIFT, _MAX_SHIFT))


def adapt_transformer_state_dict(raw_sd: dict[str, Any]) -> dict[str, Any]:
    """Original Krea 2 checkpoint keys to Krea2Transformer2DModel; diffusers-format dicts pass through.

    Unscaled fp8 linears stay fp8 and dequantize per forward instead of doubling in size as bf16.
    """
    sd = {
        loading.strip_any_prefix(k, _CHECKPOINT_PREFIXES): quant.wrap_unscaled_fp8(k, v) if k.endswith(".weight") else v
        for k, v in raw_sd.items()
    }
    if "img_in.weight" in sd:
        return sd
    return convert_krea2_transformer_checkpoint_to_diffusers(sd)


def _diffusers_module(path: str) -> str:
    (key,) = convert_krea2_transformer_checkpoint_to_diffusers({f"{path}.weight": None})
    return key.removesuffix(".weight")


def adapt_lora_state_dict(sd: dict[str, torch.Tensor], module_paths: list[str]) -> dict[str, torch.Tensor]:
    """Kohya, AI-Toolkit, and dotted-key LoRAs (with diff_b bias deltas) to peft keys for Krea2Transformer2DModel."""
    if any(k.startswith("transformer.") for k in sd):
        return sd
    resolve = lora.kohya_resolver(module_paths)
    name = lambda base: "transformer." + _diffusers_module(resolve(base))
    out: dict[str, torch.Tensor] = {}
    for key, tensor in sd.items():
        if key.endswith(".diff_b"):
            out[name(loading.strip_any_prefix(key, _LORA_PREFIXES).removesuffix(".diff_b")) + ".diff_b"] = tensor
    pairs = {k: v for k, v in sd.items() if not k.endswith(".diff_b")}
    for base, (down, up) in lora.fold_alpha(pairs, _LORA_PREFIXES).items():
        out[f"{name(base)}.lora_A.weight"] = down
        out[f"{name(base)}.lora_B.weight"] = up
    return out


def _shallow(
    dit: Krea2Transformer2DModel, _tap: cache.Tap, hidden_states: torch.Tensor, timestep: torch.Tensor, **_: Any
) -> torch.Tensor:
    return dit.final_layer(dit.img_in(hidden_states), dit.time_embed(timestep, dtype=hidden_states.dtype))


_SEAM = cache.Seam(
    tap=cache.tap_between("img_in", "final_layer"),
    shallow=_shallow,
    time_module=lambda dit: dit.time_embed,
    time_embedding=lambda embed, t: embed(t / 1000, dtype=torch.float32),
)


class Krea2Runner:
    """Adapter around Krea2Pipeline adding step progress/cancel via scheduler.step."""

    def __init__(self, pipe: Any, device: str, denoiser_cache: cache.DenoiserCache | None = None) -> None:
        self.pipe = pipe
        self.device = device
        self.denoiser_cache = denoiser_cache
        self._prompt_cache = runtime.PromptCache()
        pipe.get_text_hidden_states = self._prompt_cache.wrap(
            pipe.get_text_hidden_states,
            lambda: pipe.text_encoder,
            lambda: pipe._execution_device,
        )

    def _text_length(self, prompts: list[str]) -> int:
        """Tokens the longest prompt takes in Krea2Pipeline's template, up to its default max_sequence_length of 512.

        Both guidance branches share one length because the pipeline passes them the same position_ids.
        """
        pipe = self.pipe
        ids = pipe.tokenizer([pipe.prompt_template_encode_prefix + prompt for prompt in prompts]).input_ids
        template = pipe.prompt_template_encode_num_suffix_tokens - pipe.prompt_template_encode_start_idx
        return min(max(map(len, ids)) + template, 512)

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
        generator = runtime.make_generators(batch_seeds, rng_device or self.device)
        shift = shift_for(p.variant, p.width, p.height)
        # Krea2Pipeline's mu reaches set_timesteps, which the grid schedulers ignore, so the shift is set here
        self.pipe.scheduler = make_shifted_flow_scheduler(p.sampler, p.scheduler, shift, generator)
        unpacked = None
        if on_latents is not None:
            unpacked = lambda x: on_latents(self.pipe._unpack_latents(x, p.height, p.width))
        try:
            with (
                self._prompt_cache.status(on_status),
                runtime.track_scheduler_steps(
                    self.pipe.scheduler,
                    on_step,
                    cancelled,
                    device=self.device,
                    expected_steps=p.steps,
                    on_status=on_status,
                    on_total_steps=on_total_steps,
                    on_latents=unpacked,
                ),
                cache.attach(
                    self.denoiser_cache,
                    p.cache,
                    self.pipe.scheduler,
                    grid=cache.Grid(p.height // 16, p.width // 16),
                ),
            ):
                images = self.pipe(
                    prompt=p.prompt,
                    negative_prompt=p.negative_prompt,
                    width=p.width,
                    height=p.height,
                    num_inference_steps=p.steps,
                    # Krea 2 guides with cond + g * (cond - uncond), the usual CFG scale minus one; 0 disables it
                    guidance_scale=max(p.cfg - 1.0, 0.0),
                    num_images_per_prompt=len(batch_seeds),
                    generator=generator,
                    max_sequence_length=self._text_length([p.prompt, p.negative_prompt] if p.cfg > 1 else [p.prompt]),
                ).images
        except BaseException:
            self.pipe.maybe_free_model_hooks()
            raise
        return list(images), {}


def load(spec: loading.LoadSpec) -> Krea2Runner:
    """Load Krea 2 (Raw or Turbo, same architecture) component safetensors into a Krea2Runner."""
    sds = [loading.load_weights(spec.paths["diffusion_model"])]  # popped, so instantiate_and_load can free the tensors
    module_paths = [loading.strip_any_prefix(k, _CHECKPOINT_PREFIXES).removesuffix(".weight") for k in sds[0]]
    transformer = loading.instantiate_and_load(
        Krea2Transformer2DModel,
        lambda _: adapt_transformer_state_dict(sds.pop()),
        spec.dtype,
        "Krea 2 Transformer",
        component="dit",
    )
    denoiser_cache = cache.DenoiserCache(transformer, _SEAM, "krea2")

    # Prompts are text-only, so the vision tower in the checkpoint is never built
    text_encoder = loading.instantiate_and_load(
        lambda: Qwen3VLTextModel(Qwen3VLTextConfig(**_TEXT_ENCODER_CONFIG)),
        lambda m: loading.adapt_llm_text_encoder_state_dict(
            loading.load_weights(spec.paths["text_encoder"]), set(m.state_dict())
        ),
        spec.dtype,
        "Krea 2 Qwen3-VL Text Encoder",
        component="te",
    )

    vae = loading.load_qwen_image_vae(spec.paths["vae"], spec.vae_dtype, "Krea 2 VAE")

    pipe = Krea2Pipeline(
        scheduler=FlowMatchEulerDiscreteScheduler(),
        vae=vae,
        text_encoder=text_encoder,
        tokenizer=loading.load_qwen_tokenizer(spec.tokenizer_dir / "text_encoder"),
        transformer=transformer,
    )
    offload_mod.move_and_load_loras(
        pipe, spec.device, spec.offload, spec.loras, lambda sd: adapt_lora_state_dict(sd, module_paths)
    )
    streamed = transformer.transformer_blocks if spec.offload in ("streaming", "sequential") else ()
    offload_mod.apply_diffusion_pipeline_offload(pipe, spec.device, spec.offload, streamed)
    return Krea2Runner(pipe, spec.device, denoiser_cache)
