"""SDXL and SDXL (Split) state-dict adapters, component loaders, and runner."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from diffusers import (
    AutoencoderKL,
    EulerDiscreteScheduler,
    StableDiffusionXLPipeline,
    UNet2DConditionModel,
)
from diffusers.loaders.single_file_utils import convert_open_clip_checkpoint
from PIL import Image
from transformers import (
    CLIPTextConfig,
    CLIPTextModel,
    CLIPTextModelWithProjection,
    CLIPTokenizer,
)

from .. import models
from . import common


def _load_vae(raw_sd: dict[str, torch.Tensor], vae_config_dir: Path, dtype: torch.dtype) -> AutoencoderKL:
    if "encoder.down_blocks.0.resnets.0.conv1.weight" in raw_sd:
        return common.instantiate_and_load(
            lambda: AutoencoderKL.from_config(str(vae_config_dir)),
            raw_sd,
            dtype,
            "SDXL VAE",
        )
    return AutoencoderKL.from_single_file(raw_sd, config=str(vae_config_dir), local_files_only=True, dtype=dtype)


def _adapt_clip_l_state_dict(
    raw_sd: dict[str, torch.Tensor], expected_keys: set[str] | None = None
) -> dict[str, torch.Tensor]:
    prefixes = (
        "cond_stage_model.transformer.",
        "conditioner.embedders.0.transformer.",
        "text_encoder.",
        "clip_l.",
    )
    needs_prefix = expected_keys is not None and any(k.startswith("text_model.") for k in expected_keys)
    adapted: dict[str, torch.Tensor] = {}
    for raw_key, tensor in raw_sd.items():
        key = common.strip_any_prefix(raw_key, prefixes)
        if needs_prefix:
            if not key.startswith("text_model."):
                key = f"text_model.{key}"
        elif key.startswith("text_model."):
            key = key.removeprefix("text_model.")
        adapted[key] = tensor
    return adapted


def _load_clip_l(raw_sd: dict[str, torch.Tensor], config_dir: Path, dtype: torch.dtype) -> CLIPTextModel:
    cfg = CLIPTextConfig.from_pretrained(str(config_dir), local_files_only=True)
    return common.instantiate_and_load(
        lambda: CLIPTextModel(cfg),
        lambda model: _adapt_clip_l_state_dict(raw_sd, set(model.state_dict().keys())),
        dtype,
        "SDXL CLIP-L",
    )


def _adapt_clip_g_state_dict(
    raw_sd: dict[str, torch.Tensor], model: CLIPTextModelWithProjection
) -> dict[str, torch.Tensor]:
    hf_prefixes = ("conditioner.embedders.1.transformer.", "text_encoder_2.", "clip_g.")
    stripped_hf = {common.strip_any_prefix(k, hf_prefixes): v for k, v in raw_sd.items()}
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
    raw_sd: dict[str, torch.Tensor], config_dir: Path, dtype: torch.dtype
) -> CLIPTextModelWithProjection:
    cfg = CLIPTextConfig.from_pretrained(str(config_dir), local_files_only=True)
    return common.instantiate_and_load(
        lambda: CLIPTextModelWithProjection(cfg),
        lambda model: _adapt_clip_g_state_dict(raw_sd, model),
        dtype,
        "SDXL CLIP-G",
    )


def _load_unet(
    raw_sd: dict[str, torch.Tensor], unet_config_dir: Path, dtype: torch.dtype
) -> UNet2DConditionModel:
    if "down_blocks.0.resnets.0.conv1.weight" in raw_sd:
        return common.instantiate_and_load(
            lambda: UNet2DConditionModel.from_config(str(unet_config_dir)),
            raw_sd,
            dtype,
            "SDXL UNet",
        )

    if not any(k.startswith("model.diffusion_model.") for k in raw_sd):
        raw_sd = {
            f"model.diffusion_model.{common.strip_any_prefix(k, ('diffusion_model.',))}": v
            for k, v in raw_sd.items()
        }
    return UNet2DConditionModel.from_single_file(
        raw_sd, config=str(unet_config_dir), local_files_only=True, dtype=dtype
    )


class SDXLRunner:
    """Adapter around StableDiffusionXLPipeline adding step tracking, cancellation, and cleanup."""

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
    ) -> tuple[Image.Image, str]:
        tracker = common.StepTracker(
            p.steps, on_step, on_status=on_status, on_total_steps=on_total_steps
        )

        def callback(pipe, i, t, kwargs):
            common.sync_device(self.device)
            if cancelled():
                pipe._interrupt = True  # diffusers' built-in interrupt flag
                return kwargs
            tracker.step_end(pipe.scheduler)
            if on_latents is not None and (latents := kwargs.get("latents")) is not None:
                on_latents(latents)
            return kwargs

        extra = {"negative_prompt": p.negative_prompt} if p.negative_prompt else {}
        try:
            image = self.pipe(
                prompt=p.prompt,
                width=p.width,
                height=p.height,
                num_inference_steps=p.steps,
                guidance_scale=p.cfg,
                generator=torch.Generator(self.device).manual_seed(p.seed),
                callback_on_step_end=callback,
                **extra,
            ).images[0]
        except BaseException:
            if hasattr(self.pipe, "maybe_free_model_hooks"):
                self.pipe.maybe_free_model_hooks()
            raise
        return image, type(self.pipe.scheduler).__name__


def _build_pipeline(
    unet: UNet2DConditionModel,
    text_encoder: CLIPTextModel,
    text_encoder_2: CLIPTextModelWithProjection,
    vae: AutoencoderKL,
    config_dir: Path,
    device: str,
    offload: models.CpuOffloadMode,
) -> SDXLRunner:
    pipe = StableDiffusionXLPipeline(
        vae=vae,
        text_encoder=text_encoder,
        text_encoder_2=text_encoder_2,
        tokenizer=CLIPTokenizer.from_pretrained(str(config_dir / "text_encoder"), local_files_only=True),
        tokenizer_2=CLIPTokenizer.from_pretrained(str(config_dir / "text_encoder_2"), local_files_only=True),
        unet=unet,
        scheduler=EulerDiscreteScheduler(
            beta_start=0.00085,
            beta_end=0.012,
            beta_schedule="scaled_linear",
            timestep_spacing="leading",
            steps_offset=1,
        ),
    )
    common.apply_diffusion_pipeline_offload(pipe, device, offload)
    return SDXLRunner(pipe, device)


def load(
    paths: dict[str, Path],
    config_dir: Path,
    dtype: torch.dtype,
    device: str,
    offload: models.CpuOffloadMode = "off",
) -> SDXLRunner:
    """Load an SDXL single-file checkpoint (with optional separate VAE) into an SDXLRunner."""
    ckpt = common.load_safetensors(paths["checkpoint"])
    return _build_pipeline(
        _load_unet(ckpt, config_dir / "unet", dtype),
        _load_clip_l(ckpt, config_dir / "text_encoder", dtype),
        _load_clip_g(ckpt, config_dir / "text_encoder_2", dtype),
        _load_vae(common.load_safetensors(paths["vae"]) if "vae" in paths else ckpt, config_dir / "vae", dtype),
        config_dir,
        device,
        offload,
    )


def load_split(
    paths: dict[str, Path],
    config_dir: Path,
    dtype: torch.dtype,
    device: str,
    offload: models.CpuOffloadMode = "off",
) -> SDXLRunner:
    """Load split SDXL component safetensors (UNet, CLIP-L, CLIP-G, VAE) into an SDXLRunner."""
    return _build_pipeline(
        _load_unet(common.load_safetensors(paths["diffusion_model"]), config_dir / "unet", dtype),
        _load_clip_l(common.load_safetensors(paths["text_encoder"]), config_dir / "text_encoder", dtype),
        _load_clip_g(common.load_safetensors(paths["text_encoder_2"]), config_dir / "text_encoder_2", dtype),
        _load_vae(common.load_safetensors(paths["vae"]), config_dir / "vae", dtype),
        config_dir,
        device,
        offload,
    )
