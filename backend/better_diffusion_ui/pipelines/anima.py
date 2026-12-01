"""Anima state-dict adapters, component loader, offload handling, and runner."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from accelerate import cpu_offload, cpu_offload_with_hook
from diffusers import (
    AutoencoderKLQwenImage,
    CosmosTransformer3DModel,
    FlowMatchEulerDiscreteScheduler,
    UniPCMultistepScheduler,
)
from diffusers.guiders import ClassifierFreeGuidance
from diffusers.loaders.single_file_utils import (
    convert_cosmos_transformer_checkpoint_to_diffusers,
    convert_wan_vae_to_diffusers,
)
from diffusers.models import AnimaTextConditioner
from diffusers.modular_pipelines.anima import AnimaAutoBlocks
from PIL import Image
from transformers import (
    Qwen2Tokenizer,
    Qwen3Config,
    Qwen3Model,
    T5TokenizerFast,
)

from .. import models
from . import common
from .schedulers import FlowMatchERSDEScheduler

_OFFLOAD_ORDER = ("text_encoder", "text_conditioner", "transformer", "vae")

# Non-default values from circlestone-labs/Anima-Base-v1.0-Diffusers config.json files; its VAE uses all defaults
_TRANSFORMER_CONFIG = {"num_attention_heads": 16, "rope_scale": (1.0, 4.0, 4.0), "extra_pos_embed_type": None}
_TEXT_ENCODER_CONFIG = {
    "hidden_size": 1024,
    "intermediate_size": 3072,
    "num_hidden_layers": 28,
    "num_attention_heads": 16,
    "num_key_value_heads": 8,
    "rope_parameters": {"rope_theta": 1000000.0, "rope_type": "default"},
}


def split_diffusion_state_dict(
    raw_sd: dict[str, torch.Tensor],
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Split an Anima diffusion checkpoint into (CosmosTransformer3DModel, AnimaTextConditioner) state dicts."""
    transformer_sd: dict[str, torch.Tensor] = {}
    conditioner_sd: dict[str, torch.Tensor] = {}

    for raw_key, tensor in raw_sd.items():
        key = common.strip_any_prefix(raw_key, ("model.diffusion_model.", "diffusion_model.", "net."))
        if key.startswith("llm_adapter."):
            conditioner_sd[key.removeprefix("llm_adapter.")] = tensor
        elif key.startswith("text_conditioner."):
            conditioner_sd[key.removeprefix("text_conditioner.")] = tensor
        else:
            transformer_sd[key] = tensor

    if not conditioner_sd:
        raise ValueError("Anima diffusion safetensors is missing llm_adapter / text_conditioner weights")

    if "transformer_blocks.0.attn1.to_q.weight" not in transformer_sd:
        transformer_sd = convert_cosmos_transformer_checkpoint_to_diffusers(transformer_sd)

    return transformer_sd, conditioner_sd


def adapt_qwen3_state_dict(raw_sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Normalize a Qwen3 text encoder safetensors dict for transformers.Qwen3Model."""
    adapted: dict[str, torch.Tensor] = {}
    for raw_key, tensor in raw_sd.items():
        key = common.strip_any_prefix(raw_key, ("model.",))
        if key.startswith("lm_head."):
            continue
        adapted[key] = tensor
    return adapted


def adapt_qwen_image_vae_state_dict(raw_sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Normalize a Qwen-Image VAE safetensors dict for AutoencoderKLQwenImage."""
    stripped = {
        common.strip_any_prefix(k, ("vae.", "first_stage_model.")): v for k, v in raw_sd.items()
    }
    if "encoder.down_blocks.0.conv1.weight" in stripped:
        return stripped
    return convert_wan_vae_to_diffusers(stripped)


def _apply_offload(
    pipe: Any, device: str, offload: models.CpuOffloadMode
) -> list[Any]:
    if offload == "off":
        pipe.to(device)
        return []

    dev = torch.device(device)
    exec_device = torch.device(f"{dev.type}:0") if dev.type != "cpu" and dev.index is None else dev
    if offload == "model":
        hooks: list[Any] = []
        prev_hook = None
        for name in _OFFLOAD_ORDER:
            mod = getattr(pipe, name, None)
            if not isinstance(mod, torch.nn.Module):
                continue
            _, prev_hook = cpu_offload_with_hook(mod, exec_device, prev_module_hook=prev_hook)
            hooks.append(prev_hook)
        return hooks
    if offload == "group":
        common.apply_group_offload(pipe, exec_device)
        return []

    for name in _OFFLOAD_ORDER:
        mod = getattr(pipe, name, None)
        if isinstance(mod, torch.nn.Module):
            cpu_offload(mod, exec_device, offload_buffers=len(mod._parameters) > 0)
    return []


def _make_scheduler(sampler: str, schedule: str, shift: float, seed: int = 0):
    # Anima's set-timesteps block always passes custom sigmas, so only schedulers accepting them work
    if sampler == "UniPC":
        return UniPCMultistepScheduler(prediction_type="flow_prediction", use_flow_sigmas=True, flow_shift=shift)
    scheduler = (FlowMatchERSDEScheduler if sampler == "ER SDE" else FlowMatchEulerDiscreteScheduler)(
        shift=shift,
        use_karras_sigmas=schedule == "Karras",
        use_exponential_sigmas=schedule == "Exponential",
    )
    if isinstance(scheduler, FlowMatchERSDEScheduler):
        # the modular pipeline never passes its generator to step()
        scheduler.generator = torch.Generator().manual_seed(seed)
    return scheduler


class AnimaRunner:
    """Adapter around diffusers' AnimaModularPipeline adding step progress and cancellation."""

    def __init__(self, pipe: Any, device: str, offload_hooks: list[Any] | None = None) -> None:
        self.pipe = pipe
        self.device = device
        self._offload_hooks = offload_hooks or []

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
        self.pipe.update_components(
            guider=ClassifierFreeGuidance(guidance_scale=p.cfg),
            scheduler=_make_scheduler(p.sampler, p.scheduler, p.shift, p.seed),
        )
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
                images = self.pipe(
                    prompt=p.prompt,
                    negative_prompt=p.negative_prompt or "",
                    width=p.width,
                    height=p.height,
                    num_inference_steps=p.steps,
                    generator=torch.Generator(rng_device or self.device).manual_seed(p.seed),
                    output="images",
                )
        finally:
            for hook in self._offload_hooks:
                hook.offload()
        return images[0], p.sampler


def load(
    paths: dict[str, Path],
    config_dir: Path,
    dtype: torch.dtype,
    device: str,
    offload: models.CpuOffloadMode = "off",
) -> AnimaRunner:
    """Load Anima component safetensors into an AnimaRunner."""
    transformer_sd, conditioner_sd = split_diffusion_state_dict(
        common.load_safetensors(paths["diffusion_model"])
    )
    transformer = common.instantiate_and_load(
        lambda: CosmosTransformer3DModel(**_TRANSFORMER_CONFIG),
        transformer_sd,
        dtype,
        "Anima Transformer",
    )
    text_conditioner = common.instantiate_and_load(
        AnimaTextConditioner,
        conditioner_sd,
        dtype,
        "Anima Text Conditioner",
    )

    text_encoder = common.instantiate_and_load(
        lambda: Qwen3Model(Qwen3Config(**_TEXT_ENCODER_CONFIG)),
        adapt_qwen3_state_dict(common.load_safetensors(paths["text_encoder"])),
        dtype,
        "Anima Qwen3 Text Encoder",
    )

    vae = common.instantiate_and_load(
        AutoencoderKLQwenImage,
        adapt_qwen_image_vae_state_dict(common.load_safetensors(paths["vae"])),
        dtype,
        "Anima VAE",
    )

    tokenizer = Qwen2Tokenizer.from_pretrained(
        str(config_dir / "text_encoder"), local_files_only=True, eos_token="<|im_end|>", unk_token=None
    )
    t5_tokenizer = T5TokenizerFast.from_pretrained(
        str(config_dir / "text_encoder" / "t5_tokenizer"), local_files_only=True
    )
    scheduler = _make_scheduler("Euler", "Simple", models.ARCHITECTURES["anima"].defaults.shift)

    pipe = AnimaAutoBlocks().init_pipeline()
    pipe.update_components(
        transformer=transformer,
        text_conditioner=text_conditioner,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        t5_tokenizer=t5_tokenizer,
        vae=vae,
        scheduler=scheduler,
    )
    hooks = _apply_offload(pipe, device, offload)
    return AnimaRunner(pipe, device, offload_hooks=hooks)
