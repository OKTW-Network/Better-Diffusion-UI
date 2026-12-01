"""MOSS-Image state-dict adapters, component loader, and runner."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from diffusers import AutoencoderKLFlux2, LTXEulerAncestralRFScheduler, UniPCMultistepScheduler
from diffusers.loaders.single_file_utils import convert_ldm_vae_checkpoint
from PIL import Image
from transformers import Qwen2Tokenizer, Qwen3_5TextConfig, Qwen3_5TextModel

from .. import models
from ..vendor.pipeline_moss_image import (
    MOSSImagePipeline,
    MOSSImageScheduler,
    MOSSImageTransformer,
)
from . import common
from .schedulers import FlowMatchERSDEScheduler

# Non-default values from OpenMOSS-Team/MOSS-Image-SFT config.json files that affect the loaded modules; its transformer uses all defaults.
# Text-only prompts give M-RoPE identical t/h/w positions, so mrope_section and max_position_embeddings do not change the output.
_TEXT_ENCODER_CONFIG = {"rope_parameters": {"rope_theta": 10000000, "partial_rotary_factor": 0.25, "rope_type": "default"}}
_VAE_DECODER_BLOCK_OUT_CHANNELS = (96, 192, 384, 384)


def adapt_flux2_vae_state_dict(raw_sd: dict[str, torch.Tensor], config: Any) -> dict[str, torch.Tensor]:
    """Normalize a FLUX.2 VAE safetensors dict for AutoencoderKLFlux2, preserving bn stats."""
    stripped = {
        common.strip_any_prefix(k, ("vae.", "first_stage_model.")): v for k, v in raw_sd.items()
    }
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
        key = common.strip_any_prefix(raw_key, ("model.diffusion_model.", "diffusion_model."))
        if ".proj.qkv." in key:
            prefix, suffix = key.split(".proj.qkv.", 1)
            q, k_t, v = tensor.chunk(3, dim=0)
            adapted[f"{prefix}.proj.q.{suffix}"] = q
            adapted[f"{prefix}.proj.k.{suffix}"] = k_t
            adapted[f"{prefix}.proj.v.{suffix}"] = v
        else:
            adapted[key] = tensor
    return adapted


def adapt_llm_text_encoder_state_dict(
    raw_sd: dict[str, torch.Tensor], expected_keys: set[str]
) -> dict[str, torch.Tensor]:
    """Align text encoder key prefixes against expected_keys and drop unrelated visual/head weights."""
    strip_prefixes = ("model.language_model.", "language_model.model.", "language_model.", "model.")
    candidate_prefixes = ("", "model.", "language_model.", "model.language_model.")
    adapted: dict[str, torch.Tensor] = {}

    for key, tensor in raw_sd.items():
        if key in expected_keys:
            adapted[key] = tensor
            continue
        bare = common.strip_any_prefix(key, strip_prefixes)
        for prefix in candidate_prefixes:
            cand = prefix + bare
            if cand in expected_keys:
                adapted[cand] = tensor
                break
    return adapted


class MOSSImageERSDEScheduler(FlowMatchERSDEScheduler, MOSSImageScheduler):
    """ER-SDE on MOSS-Image's snapped sigma grid."""


def _moss_sigmas(steps: int, shift: float) -> torch.Tensor:
    grid = MOSSImageScheduler(shift=shift)
    grid.set_timesteps(steps)
    return grid.sigmas


class MOSSImageUniPCScheduler(UniPCMultistepScheduler):
    """UniPC on MOSS-Image's snapped sigma grid."""

    def set_timesteps(self, num_inference_steps: int | None = None, device: Any = None, **_: Any) -> None:
        super().set_timesteps(device=device, sigmas=_moss_sigmas(num_inference_steps, self.config.shift)[:-1].numpy())
        # UniPC truncates timesteps to int; the transformer is conditioned on the float value
        self.timesteps = (self.sigmas[:-1] * self.config.num_train_timesteps).to(device)


class MOSSImageEulerAncestralScheduler(LTXEulerAncestralRFScheduler):
    """Euler ancestral (ComfyUI RF variant) on MOSS-Image's snapped sigma grid."""

    generator: torch.Generator | None = None

    def set_timesteps(self, num_inference_steps: int | None = None, device: Any = None, **_: Any) -> None:
        super().set_timesteps(device=device, sigmas=_moss_sigmas(num_inference_steps, self.config.shift))
        # the terminal sigma 0 is not a model step
        self.timesteps = self.timesteps[:-1]

    def step(self, model_output: Any, timestep: Any, sample: Any, generator: Any = None, return_dict: bool = True) -> Any:
        return super().step(model_output, timestep, sample, generator or self.generator, return_dict)


def _make_scheduler(sampler: str, shift: float, seed: int) -> Any:
    if sampler == "UniPC":
        scheduler = MOSSImageUniPCScheduler(prediction_type="flow_prediction", use_flow_sigmas=True)
        scheduler.register_to_config(shift=shift)
        return scheduler
    if sampler == "Euler a":
        scheduler = MOSSImageEulerAncestralScheduler()
        scheduler.register_to_config(shift=shift)
    elif sampler == "ER SDE":
        scheduler = MOSSImageERSDEScheduler(shift=shift)
    else:
        return MOSSImageScheduler(shift=shift)
    # MOSSImagePipeline never passes its generator to step()
    scheduler.generator = torch.Generator().manual_seed(seed)
    return scheduler


class MossImageRunner:
    """Adapter around MOSSImagePipeline adding step progress/cancel via scheduler.step."""

    def __init__(self, pipe: Any, device: str) -> None:
        self.pipe = pipe
        self.device = device

    def generate(
        self,
        p: Any,
        on_step: Callable[[int], None],
        cancelled: Callable[[], bool],
        on_status: Callable[[str], None] | None = None,
        on_total_steps: Callable[[int], None] | None = None,
        on_latents: Callable[[torch.Tensor], None] | None = None,
        rng_device: str | None = None,
    ) -> tuple[Image.Image, str]:
        self.pipe.scheduler = _make_scheduler(p.sampler, p.shift, p.seed)
        try:
            with common.track_scheduler_steps(
                self.pipe.scheduler,
                on_step,
                cancelled,
                device=self.device,
                expected_steps=p.steps,
                on_status=on_status,
                on_total_steps=on_total_steps,
                on_latents=on_latents,
            ):
                image = self.pipe(
                    prompt=p.prompt,
                    negative_prompt=p.negative_prompt,
                    width=p.width,
                    height=p.height,
                    num_inference_steps=p.steps,
                    guidance_scale=p.cfg,
                    generator=torch.Generator(rng_device or self.device).manual_seed(p.seed),
                    uncond_skip_layers=p.skip_layers,
                    slg_layers=p.slg_layers,
                    slg_scale=p.slg_scale,
                    slg_start=p.skip_layer_start,
                    slg_stop=p.skip_layer_stop,
                ).images[0]
        except BaseException:
            if hasattr(self.pipe, "maybe_free_model_hooks"):
                self.pipe.maybe_free_model_hooks()
            raise
        return image, p.sampler


def load(
    paths: dict[str, Path],
    config_dir: Path,
    dtype: torch.dtype,
    device: str,
    offload: models.CpuOffloadMode = "off",
) -> MossImageRunner:
    """Load MOSS-Image component safetensors into a MossImageRunner."""
    transformer = common.instantiate_and_load(
        MOSSImageTransformer,
        adapt_transformer_state_dict(common.load_safetensors(paths["diffusion_model"])),
        dtype,
        "MOSS-Image Transformer",
    )

    # Prompts are text-only, so the vision tower in the checkpoint is never built
    text_encoder = common.instantiate_and_load(
        lambda: Qwen3_5TextModel(Qwen3_5TextConfig(**_TEXT_ENCODER_CONFIG)),
        lambda m: adapt_llm_text_encoder_state_dict(
            common.load_safetensors(paths["text_encoder"]), set(m.state_dict())
        ),
        dtype,
        "MOSS-Image Text Encoder",
    )

    vae = common.instantiate_and_load(
        lambda: AutoencoderKLFlux2(decoder_block_out_channels=_VAE_DECODER_BLOCK_OUT_CHANNELS),
        lambda m: adapt_flux2_vae_state_dict(common.load_safetensors(paths["vae"]), m.config),
        # upstream uses fp32, doubling decode VRAM; bf16 decodes fine, fp16 may overflow so keep fp32 there
        dtype if dtype == torch.bfloat16 else torch.float32,
        "MOSS-Image FLUX.2 VAE",
    )

    tokenizer = Qwen2Tokenizer.from_pretrained(
        str(config_dir / "text_encoder"), local_files_only=True, eos_token="<|im_end|>", unk_token=None
    )
    scheduler = MOSSImageScheduler()

    pipe = MOSSImagePipeline(
        transformer=transformer,
        scheduler=scheduler,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        vae=vae,
    )

    common.apply_diffusion_pipeline_offload(pipe, device, offload)

    return MossImageRunner(pipe, device)
