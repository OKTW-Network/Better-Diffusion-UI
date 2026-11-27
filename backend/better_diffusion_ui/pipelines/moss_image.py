"""MOSS-Image state-dict adapters, VLM cleanup, component loader, and runner."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
import transformers
from diffusers import AutoencoderKLFlux2
from diffusers.loaders.single_file_utils import convert_ldm_vae_checkpoint
from PIL import Image
from transformers import AutoConfig, AutoModel, Qwen2Tokenizer

from .. import models
from ..vendor.pipeline_moss_image import (
    MOSSImagePipeline,
    MOSSImageScheduler,
    MOSSImageTransformer,
)
from . import common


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


def _clear_unused_vlm_heads(model: Any) -> None:
    """Drop the vision tower (prompts are text-only) and any lm_head left on meta."""
    if hasattr(model, "model") and hasattr(model.model, "visual"):
        model.model.visual = torch.nn.Module()
    elif hasattr(model, "visual"):
        model.visual = torch.nn.Module()
    if hasattr(model, "lm_head"):
        lm_head = getattr(model, "lm_head")
        if hasattr(lm_head, "weight") and lm_head.weight.device.type == "meta":
            model.lm_head = torch.nn.Identity()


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
    ) -> tuple[Image.Image, str]:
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
                    generator=torch.Generator(self.device).manual_seed(p.seed),
                ).images[0]
        except BaseException:
            if hasattr(self.pipe, "maybe_free_model_hooks"):
                self.pipe.maybe_free_model_hooks()
            raise
        return image, type(self.pipe.scheduler).__name__


def load(
    paths: dict[str, Path],
    config_dir: Path,
    dtype: torch.dtype,
    device: str,
    offload: models.CpuOffloadMode = "off",
) -> MossImageRunner:
    """Load MOSS-Image component safetensors into a MossImageRunner."""
    transformer = common.instantiate_and_load(
        lambda: MOSSImageTransformer.from_config(str(config_dir / "transformer")),
        adapt_transformer_state_dict(common.load_safetensors(paths["diffusion_model"])),
        dtype,
        "MOSS-Image Transformer",
    )

    te_cfg = AutoConfig.from_pretrained(str(config_dir / "text_encoder"), local_files_only=True)
    arch_names = getattr(te_cfg, "architectures", None) or []
    te_cls = next(
        (cls for name in arch_names if (cls := getattr(transformers, name, None)) is not None),
        None,
    )
    visual_prefixes = ("visual.", "model.visual.")
    text_encoder = common.instantiate_and_load(
        lambda: te_cls(te_cfg) if te_cls is not None else AutoModel.from_config(te_cfg),
        lambda m: adapt_llm_text_encoder_state_dict(
            common.load_safetensors(paths["text_encoder"]),
            {k for k in m.state_dict() if not k.startswith(visual_prefixes)},
        ),
        dtype,
        "MOSS-Image Text Encoder",
        ignore_meta_prefixes=(*visual_prefixes, "lm_head."),
    )
    _clear_unused_vlm_heads(text_encoder)

    vae = common.instantiate_and_load(
        lambda: AutoencoderKLFlux2.from_config(str(config_dir / "vae")),
        lambda m: adapt_flux2_vae_state_dict(common.load_safetensors(paths["vae"]), m.config),
        # upstream uses fp32, doubling decode VRAM; bf16 decodes fine, fp16 may overflow so keep fp32 there
        dtype if dtype == torch.bfloat16 else torch.float32,
        "MOSS-Image FLUX.2 VAE",
    )

    tokenizer = Qwen2Tokenizer.from_pretrained(str(config_dir / "text_encoder"), local_files_only=True)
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
