"""Z-Image state-dict adapters, component loader, and runner around diffusers' ZImagePipeline."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from diffusers import FlowMatchEulerDiscreteScheduler, ZImagePipeline, ZImageTransformer2DModel
from diffusers.loaders.single_file_utils import convert_z_image_transformer_checkpoint_to_diffusers
from diffusers.models.transformers.transformer_z_image import RopeEmbedder, ZSingleStreamAttnProcessor
from PIL import Image
from transformers import Qwen3Config, Qwen3Model

from .. import kitchen, schemas
from ..models import GenerateParams
from . import cache, loading, lora, quant, runtime
from . import offload as offload_mod
from .schedulers import make_shifted_flow_scheduler

_CHECKPOINT_PREFIXES = ("model.diffusion_model.", "diffusion_model.", "unsloth_root::")
_LORA_PREFIXES = (*_CHECKPOINT_PREFIXES, "base_model.model.", "transformer.")
# Non-default values from Tongyi-MAI/Z-Image-Turbo config.json files
_TRANSFORMER_CONFIG = {"axes_lens": [1536, 512, 512]}
_TEXT_ENCODER_CONFIG = {
    "hidden_size": 2560,
    "intermediate_size": 9728,
    "num_hidden_layers": 36,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "rope_parameters": {"rope_theta": 1000000, "rope_type": "default"},
}
_VAE_CONFIG = {
    "latent_channels": 16,
    "scaling_factor": 0.3611,
    "shift_factor": 0.1159,
    "use_quant_conv": False,
    "use_post_quant_conv": False,
    "force_upcast": False,  # upstream sets it, but ZImagePipeline decodes in the VAE's own dtype
}


def _rope_table(self: RopeEmbedder, ids: torch.Tensor) -> torch.Tensor:
    """diffusers' rotary table as [L, D/2, 2] cos and sin, since torch.compile generates no code for complex numbers."""
    if self.freqs_cis is None or self.freqs_cis[0].device != ids.device:
        tables = self.precompute_freqs_cis(self.axes_dims, self.axes_lens, self.theta)
        self.freqs_cis = [torch.view_as_real(table).to(ids.device) for table in tables]
    return torch.cat([table[index] for table, index in zip(self.freqs_cis, ids.unbind(-1))], dim=-2)


RopeEmbedder.__call__ = _rope_table


def _rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    real, imag = x.float().unflatten(-1, (-1, 2)).unbind(-1)
    return torch.stack((real * cos - imag * sin, real * sin + imag * cos), dim=-1).flatten(-2).to(x.dtype)


def _attention(
    self: ZSingleStreamAttnProcessor,
    attn: Any,
    hidden_states: torch.Tensor,
    encoder_hidden_states: torch.Tensor | None = None,
    attention_mask: torch.Tensor | None = None,
    freqs_cis: torch.Tensor | None = None,
) -> torch.Tensor:
    """diffusers' attention, with the QK norm and rotary embedding in one kernel where it exists."""
    q, k, v = (
        proj(hidden_states).unflatten(-1, (attn.heads, -1)).transpose(1, 2)
        for proj in (attn.to_q, attn.to_k, attn.to_v)
    )
    cos, sin = freqs_cis.unbind(-1)
    if kitchen.accelerates("rms_rope", q.device):
        q, k = kitchen.rms_rope(q, k, cos, sin, attn.norm_q.weight, attn.norm_k.weight, attn.norm_q.eps, "rms_rope")
    else:
        cos, sin = cos[:, None], sin[:, None]
        q = _rotate(attn.norm_q(q), cos, sin)
        k = _rotate(attn.norm_k(k), cos, sin)
    if attention_mask is not None:
        attention_mask = attention_mask[:, None, None]
    return attn.to_out[0](kitchen.attention(q, k, v, attention_mask).transpose(1, 2).flatten(2))


ZSingleStreamAttnProcessor.__call__ = _attention


def _diffusers_keys(sd: dict[str, Any]) -> dict[str, Any]:
    """Original Z-Image keys to ZImageTransformer2DModel's, splitting fused qkv; diffusers' own keys pass through."""
    if any(k.startswith("all_") for k in sd):  # the converter would rename these again
        return sd
    return convert_z_image_transformer_checkpoint_to_diffusers(sd)


def adapt_transformer_state_dict(raw_sd: dict[str, Any]) -> dict[str, Any]:
    """Original or diffusers-format Z-Image checkpoints to ZImageTransformer2DModel; unscaled fp8 linears stay fp8."""

    def adapt(key: str, v: Any) -> Any:
        if key.endswith(".weight"):
            return quant.wrap_unscaled_fp8(key, v)
        return v.reshape(1, -1) if key.endswith("_pad_token") else v  # 1D in some GGUF files

    return _diffusers_keys({loading.strip_any_prefix(k, _CHECKPOINT_PREFIXES): adapt(k, v) for k, v in raw_sd.items()})


def _original_module(path: str) -> str:
    for ours, original in (
        ("all_x_embedder.2-1", "x_embedder"),
        ("all_final_layer.2-1", "final_layer"),
        (".attention.to_out.0", ".attention.out"),
        (".attention.to_q", ".attention.qkv"),
    ):
        path = path.replace(ours, original)
    return path


def adapt_lora_state_dict(sd: dict[str, torch.Tensor], module_paths: list[str]) -> dict[str, torch.Tensor]:
    """Kohya, dotted-key, and diffusers LoRAs, with original or diffusers names, to ZImagePipeline's keys."""
    resolve = lora.kohya_resolver([*module_paths, *map(_original_module, module_paths)])
    sd = {k.replace(".default.", "."): v for k, v in sd.items()}
    out: dict[str, torch.Tensor] = {}
    for base, (down, up) in lora.fold_alpha(sd, _LORA_PREFIXES).items():
        for key, part in _diffusers_keys({f"{resolve(base)}.weight": up}).items():
            module = f"transformer.{key.removesuffix('.weight')}"
            out[f"{module}.lora_A.weight"] = down
            out[f"{module}.lora_B.weight"] = part
    return out


def _shallow(
    dit: ZImageTransformer2DModel, _tap: cache.Tap, x: list[torch.Tensor], t: torch.Tensor, *_: Any, **__: Any
) -> torch.Tensor:
    patches, sizes, _tokens = zip(*(dit._patchify_image(image, 2, 1) for image in x))
    hidden = dit.all_x_embedder["2-1"](torch.stack(patches))
    out = dit.all_final_layer["2-1"](hidden, c=dit.t_embedder(t * dit.t_scale).to(hidden.dtype))
    return torch.stack(dit.unpatchify(list(out), sizes, 2, 1))


_SEAM = cache.Seam(
    tap=cache.tap_between("all_x_embedder.2-1", "all_final_layer.2-1"),
    shallow=_shallow,
    time_module=lambda dit: dit.t_embedder,
    time_embedding=lambda embed, t: embed(1000 - t),
)


class ZImageRunner:
    """Adapter around ZImagePipeline adding step progress/cancel via scheduler.step."""

    def __init__(self, pipe: Any, device: str, denoiser_cache: cache.DenoiserCache | None = None) -> None:
        self.pipe = pipe
        self.device = device
        self.denoiser_cache = denoiser_cache
        self._prompt_cache = runtime.PromptCache()
        pipe._encode_prompt = self._prompt_cache.wrap(
            pipe._encode_prompt, lambda: pipe.text_encoder, lambda: pipe._execution_device
        )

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
        self.pipe.scheduler = make_shifted_flow_scheduler(p.sampler, p.scheduler, p.shift, generator)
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
                    on_latents=on_latents,
                ),
                cache.attach(self.denoiser_cache, p.cache, self.pipe.scheduler),
            ):
                images = self.pipe(
                    prompt=p.prompt,
                    negative_prompt=p.negative_prompt,
                    width=p.width,
                    height=p.height,
                    num_inference_steps=p.steps,
                    # ZImagePipeline guides with cond + g * (cond - uncond), the usual CFG scale minus one; 0 disables it
                    guidance_scale=max(p.cfg - 1.0, 0.0),
                    num_images_per_prompt=len(batch_seeds),
                    generator=generator,
                ).images
        except BaseException:
            self.pipe.maybe_free_model_hooks()
            raise
        return list(images), {}


def load(spec: loading.LoadSpec) -> ZImageRunner:
    """Load Z-Image (base or Turbo, same architecture) component weights into a ZImageRunner."""
    transformer = loading.instantiate_and_load(
        lambda: ZImageTransformer2DModel(**_TRANSFORMER_CONFIG),
        lambda _: adapt_transformer_state_dict(loading.load_weights(spec.paths["diffusion_model"])),
        spec.dtype,
        "Z-Image Transformer",
        component="dit",
    )
    denoiser_cache = cache.DenoiserCache(transformer, _SEAM, "z_image")

    text_encoder = loading.instantiate_and_load(
        lambda: Qwen3Model(Qwen3Config(**_TEXT_ENCODER_CONFIG)),
        lambda m: loading.adapt_llm_text_encoder_state_dict(
            loading.load_weights(spec.paths["text_encoder"]), set(m.state_dict())
        ),
        spec.dtype,
        "Z-Image Qwen3 Text Encoder",
        component="te",
    )

    pipe = ZImagePipeline(
        scheduler=FlowMatchEulerDiscreteScheduler(),
        vae=loading.load_autoencoder_kl(
            loading.load_weights(spec.paths["vae"]), spec.vae_dtype, "Z-Image VAE", **_VAE_CONFIG
        ),
        text_encoder=text_encoder,
        tokenizer=loading.load_qwen_tokenizer(spec.tokenizer_dir / "text_encoder"),
        transformer=transformer,
    )
    module_paths = [name for name, _ in transformer.named_modules()]
    offload_mod.move_and_load_loras(
        pipe, spec.device, spec.offload, spec.loras, lambda sd: adapt_lora_state_dict(sd, module_paths)
    )
    streamed = (
        [*transformer.noise_refiner, *transformer.context_refiner, *transformer.layers]
        if spec.offload in ("streaming", "sequential")
        else ()
    )
    offload_mod.apply_diffusion_pipeline_offload(pipe, spec.device, spec.offload, streamed)
    return ZImageRunner(pipe, spec.device, denoiser_cache)
