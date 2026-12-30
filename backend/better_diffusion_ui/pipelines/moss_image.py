"""MOSS-Image state-dict adapters, component loader, and runner."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from diffusers import AutoencoderKLFlux2
from diffusers.loaders.single_file_utils import convert_ldm_vae_checkpoint
from PIL import Image
from transformers import Qwen3_5TextConfig, Qwen3_5TextModel

from .. import schemas
from ..models import GenerateParams
from ..vendor.pipeline_moss_image import (
    MOSSImagePipeline,
    MOSSImageScheduler,
    MOSSImageTransformer,
    timestep_sinusoid,
)
from . import cache, loading, lora, runtime
from . import offload as offload_mod
from .schedulers import LinspaceFlowGrid, make_flow_scheduler, make_shifted_flow_scheduler

# Non-default values from OpenMOSS-Team/MOSS-Image-SFT config.json files that affect the loaded modules; its transformer uses all defaults.
# Text-only prompts give M-RoPE identical t/h/w positions, so mrope_section and max_position_embeddings do not change the output.
_TEXT_ENCODER_CONFIG = {
    "rope_parameters": {"rope_theta": 10000000, "partial_rotary_factor": 0.25, "rope_type": "default"}
}
_VAE_DECODER_BLOCK_OUT_CHANNELS = (96, 192, 384, 384)


def adapt_lora_state_dict(sd: dict[str, torch.Tensor], module_paths: list[str]) -> dict[str, torch.Tensor]:
    """Kohya / dotted-key LoRAs to peft keys for MOSSImageTransformer, splitting fused qkv like its loader."""
    resolve = lora.kohya_resolver(
        module_paths + [p.removesuffix(".q") + ".qkv" for p in module_paths if p.endswith(".proj.q")]
    )
    out: dict[str, torch.Tensor] = {}
    for base, (down, up) in lora.fold_alpha(sd, ("model.diffusion_model.", "diffusion_model.", "transformer.")).items():
        base = resolve(base)
        if base.endswith(".proj.qkv"):
            prefix = base.removesuffix(".qkv")
            for name, chunk in zip("qkv", up.chunk(3, dim=0)):
                out[f"{prefix}.{name}.lora_A.weight"] = down
                out[f"{prefix}.{name}.lora_B.weight"] = chunk
        else:
            out[f"{base}.lora_A.weight"] = down
            out[f"{base}.lora_B.weight"] = up
    return out


def adapt_flux2_vae_state_dict(raw_sd: dict[str, torch.Tensor], config: Any) -> dict[str, torch.Tensor]:
    """Normalize a FLUX.2 VAE safetensors dict for AutoencoderKLFlux2, preserving bn stats."""
    stripped = {loading.strip_any_prefix(k, ("vae.", "first_stage_model.")): v for k, v in raw_sd.items()}
    if "encoder.down_blocks.0.resnets.0.conv1.weight" in stripped:
        return stripped

    converted = convert_ldm_vae_checkpoint(stripped, config)
    for key, tensor in stripped.items():
        if key.startswith("bn."):
            converted[key] = tensor
    return converted


def adapt_transformer_state_dict(raw_sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Adapt MOSS-Image DiT weights from fused qkv to split q/k/v attention projections."""
    adapted: dict[str, torch.Tensor] = {}
    for raw_key, tensor in raw_sd.items():
        key = loading.strip_any_prefix(raw_key, ("model.diffusion_model.", "diffusion_model."))
        if ".proj.qkv." in key:
            prefix, suffix = key.split(".proj.qkv.", 1)
            q, k_t, v = tensor.chunk(3, dim=0)
            adapted[f"{prefix}.proj.q.{suffix}"] = q
            adapted[f"{prefix}.proj.k.{suffix}"] = k_t
            adapted[f"{prefix}.proj.v.{suffix}"] = v
        else:
            adapted[key] = tensor
    return adapted


def _make_scheduler(sampler: str, schedule: str, shift: float, generator: runtime.GeneratorArg | None = None) -> Any:
    if schedule == "Automatic":
        return make_flow_scheduler(sampler, MOSSImageScheduler(shift=shift), generator)
    if schedule == "Simple":
        return make_flow_scheduler(sampler, LinspaceFlowGrid(shift=shift), generator)
    return make_shifted_flow_scheduler(sampler, schedule, shift, generator)


def _shallow(dit: MOSSImageTransformer, _tap: cache.Tap, *args: Any, **kwargs: Any) -> torch.Tensor:
    return MOSSImageTransformer.forward(dit, *args, **kwargs, run_blocks=False).sample


_SEAM = cache.Seam(
    tap=cache.tap_between("video_embedder", "final_norm_video"),
    shallow=_shallow,
    time_module=lambda dit: dit.time_embedding,
    time_embedding=lambda embed, t: embed(timestep_sinusoid(t, embed[0].in_features)),
)


class MOSSImageRunner:
    """Adapter around MOSSImagePipeline adding step progress/cancel via scheduler.step."""

    def __init__(self, pipe: Any, device: str, denoiser_cache: cache.DenoiserCache | None = None) -> None:
        self.pipe = pipe
        self.device = device
        self.denoiser_cache = denoiser_cache
        self._prompt_cache = runtime.PromptCache()
        pipe.encode_prompt = self._prompt_cache.wrap(
            pipe.encode_prompt, lambda: pipe.text_encoder, lambda: pipe._execution_device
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
        self.pipe.scheduler = _make_scheduler(p.sampler, p.scheduler, p.shift, generator)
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
                cache.attach(self.denoiser_cache, p.cache, self.pipe.scheduler, grid=cache.Grid()),
            ):
                images = self.pipe(
                    prompt=p.prompt,
                    negative_prompt=p.negative_prompt,
                    width=p.width,
                    height=p.height,
                    num_inference_steps=p.steps,
                    guidance_scale=p.cfg,
                    num_images_per_prompt=len(batch_seeds),
                    generator=generator,
                    uncond_skip_layers=p.skip_layers,
                    slg_layers=p.slg_layers,
                    slg_scale=p.slg_scale,
                    slg_start=p.skip_layer_start,
                    slg_stop=p.skip_layer_stop,
                ).images
        except BaseException:
            self.pipe.maybe_free_model_hooks()
            raise
        return list(images), {}


def _load_vae(path: Path, vae_dtype: torch.dtype) -> AutoencoderKLFlux2:
    """Load the FLUX.2 VAE; its state dict is freed on return instead of staying in RAM through the rest of load."""
    sd = loading.load_weights(path)
    return loading.instantiate_and_load(
        lambda: AutoencoderKLFlux2(
            decoder_block_out_channels=_VAE_DECODER_BLOCK_OUT_CHANNELS, **loading.vae_image_channels(sd)
        ),
        lambda m: adapt_flux2_vae_state_dict(sd, m.config),
        vae_dtype,  # upstream uses fp32, doubling decode VRAM; bf16 decodes fine
        "MOSS-Image FLUX.2 VAE",
        component="vae",
    )


def load(spec: loading.LoadSpec) -> MOSSImageRunner:
    """Load MOSS-Image component safetensors into a MOSSImageRunner."""
    transformer = loading.instantiate_and_load(
        MOSSImageTransformer,
        adapt_transformer_state_dict(loading.load_weights(spec.paths["diffusion_model"])),
        spec.dtype,
        "MOSS-Image Transformer",
        component="dit",
    )
    denoiser_cache = cache.DenoiserCache(transformer, _SEAM, "moss_image")

    # Prompts are text-only, so the vision tower in the checkpoint is never built
    text_encoder = loading.instantiate_and_load(
        lambda: Qwen3_5TextModel(Qwen3_5TextConfig(**_TEXT_ENCODER_CONFIG)),
        lambda m: loading.adapt_llm_text_encoder_state_dict(
            loading.load_weights(spec.paths["text_encoder"]), set(m.state_dict())
        ),
        spec.dtype,
        "MOSS-Image Text Encoder",
        component="te",
    )

    vae = _load_vae(spec.paths["vae"], spec.vae_dtype)

    pipe = MOSSImagePipeline(
        transformer=transformer,
        scheduler=MOSSImageScheduler(),
        text_encoder=text_encoder,
        tokenizer=loading.load_qwen_tokenizer(spec.tokenizer_dir / "text_encoder"),
        vae=vae,
    )
    module_paths = [n for n, _ in transformer.named_modules()]
    offload_mod.move_and_load_loras(
        pipe, spec.device, spec.offload, spec.loras, lambda sd: adapt_lora_state_dict(sd, module_paths)
    )
    # streamed, since per-layer offload would reload them for every guidance branch
    streamed = (
        [*transformer.text_embedder.blocks, *transformer.layers] if spec.offload in ("streaming", "sequential") else ()
    )
    offload_mod.apply_diffusion_pipeline_offload(pipe, spec.device, spec.offload, streamed)

    return MOSSImageRunner(pipe, spec.device, denoiser_cache)
