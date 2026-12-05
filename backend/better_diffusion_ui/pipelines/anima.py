"""Anima state-dict adapters, component loader, offload handling, and runner."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from accelerate import cpu_offload, cpu_offload_with_hook
from diffusers import (
    AutoencoderKLQwenImage,
    CosmosTransformer3DModel,
    FlowMatchEulerDiscreteScheduler,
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
from . import common, lora
from .schedulers import make_flow_scheduler

_OFFLOAD_ORDER = ("text_encoder", "text_conditioner", "transformer", "vae")
_CHECKPOINT_PREFIXES = ("model.diffusion_model.", "diffusion_model.", "net.")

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
        key = common.strip_any_prefix(raw_key, _CHECKPOINT_PREFIXES)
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


def num_transformer_blocks(transformer_sd: dict[str, torch.Tensor]) -> int:
    """Block count of a converted transformer state dict (2B checkpoints have 28, 2.9B have 40)."""
    return 1 + max(int(k.split(".")[1]) for k in transformer_sd if k.startswith("transformer_blocks."))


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


def adapt_lora_state_dict(sd: dict[str, torch.Tensor], module_paths: list[str]) -> dict[str, torch.Tensor]:
    """Kohya / ComfyUI LoRAs to the `diffusion_model.*.lora_A/B` keys diffusers' Anima loader converts."""
    if any(k.startswith(("transformer.", "text_conditioner.")) for k in sd):
        return sd
    resolve = lora.kohya_resolver(module_paths)
    out: dict[str, torch.Tensor] = {}
    for base, (down, up) in lora.fold_alpha(sd, _CHECKPOINT_PREFIXES).items():
        name = "diffusion_model." + resolve(base)
        out[f"{name}.lora_A.weight"] = down
        out[f"{name}.lora_B.weight"] = up
    return out


def _apply_offload(
    pipe: Any, device: str, offload: models.CpuOffloadMode, extra: dict[str, torch.nn.Module] | None = None
) -> list[Any]:
    """`extra` holds components kept outside the pipeline; they run first, before the pipeline's text encoder."""
    extra = extra or {}
    if offload == "off":
        pipe.to(device)
        for mod in extra.values():
            mod.to(device)
        return []

    dev = torch.device(device)
    exec_device = torch.device(f"{dev.type}:0") if dev.type != "cpu" and dev.index is None else dev
    modules = [*extra.values(), *(getattr(pipe, name, None) for name in _OFFLOAD_ORDER)]
    # accelerate's hooks fail on a module without parameters, which has nothing to offload anyway
    modules = [mod for mod in modules if isinstance(mod, torch.nn.Module) and next(mod.parameters(), None) is not None]
    if offload == "model":
        hooks: list[Any] = []
        prev_hook = None
        for mod in modules:
            _, prev_hook = cpu_offload_with_hook(mod, exec_device, prev_module_hook=prev_hook)
            hooks.append(prev_hook)
        return hooks
    if offload == "group":
        common.apply_group_offload(pipe, exec_device)
        common.apply_group_offload(SimpleNamespace(components=extra), exec_device)
        return []

    for mod in modules:
        cpu_offload(mod, exec_device, offload_buffers=len(mod._parameters) > 0)
    return []


class _ShiftedBetaGrid(FlowMatchEulerDiscreteScheduler):
    """Beta spacing (arXiv 2407.12173) over the full unshifted training range [1/T, 1], then shifted.

    diffusers' `use_beta_sigmas` re-spaces the already shifted sigmas between their endpoints, discarding the shift.
    Only the step count of passed sigmas is used: the paper rescales the steps to span the whole diffusion process.
    """

    def set_timesteps(self, num_inference_steps: int | None = None, device: Any = None, sigmas: Any = None, **kwargs):
        n = num_inference_steps if sigmas is None else len(sigmas)
        # drop the 1/T end, the sampler steps to 0 instead: the step into 1/T is ~2.5x as long in log sigma as the one
        # before it, which multistep solvers overshoot extrapolating across
        sigmas = self._convert_to_beta(np.array([1.0, 1 / self.config.num_train_timesteps]), n + 1)[:-1]
        super().set_timesteps(device=device, sigmas=sigmas, **kwargs)


def _make_scheduler(sampler: str, schedule: str, shift: float, generator: torch.Generator | None = None):
    grid = (_ShiftedBetaGrid if schedule == "Beta" else FlowMatchEulerDiscreteScheduler)(
        shift=shift,
        use_karras_sigmas=schedule == "Karras",
        use_exponential_sigmas=schedule == "Exponential",
    )
    return make_flow_scheduler(sampler, grid, generator)


def disable_progress_bars(pipe: Any) -> None:
    # ModularPipeline.set_progress_bar_config only reaches top-level blocks; the denoise loop is nested
    blocks = [pipe._blocks]  # pipe.blocks returns a copy
    while blocks:
        block = blocks.pop()
        if hasattr(block, "set_progress_bar_config"):
            block.set_progress_bar_config(disable=True)
        blocks.extend(block.sub_blocks.values())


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
        on_status: models.OnStatus | None = None,
        on_total_steps: Callable[[int], None] | None = None,
        on_latents: Callable[[torch.Tensor], None] | None = None,
        rng_device: str | None = None,
    ) -> tuple[Image.Image, str]:
        generator = torch.Generator(rng_device or self.device).manual_seed(p.seed)
        self.pipe.update_components(
            guider=ClassifierFreeGuidance(guidance_scale=p.cfg),
            scheduler=_make_scheduler(p.sampler, p.scheduler, p.shift, generator),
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
                    generator=generator,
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
    offload: models.CpuOffloadMode,
    loras: list[tuple[Path, float | None]],
) -> AnimaRunner:
    """Load Anima component safetensors into an AnimaRunner."""
    raw_sd = common.load_safetensors(paths["diffusion_model"])
    module_paths = [common.strip_any_prefix(k, _CHECKPOINT_PREFIXES).removesuffix(".weight") for k in raw_sd]
    transformer_sd, conditioner_sd = split_diffusion_state_dict(raw_sd)
    del raw_sd
    num_layers = num_transformer_blocks(transformer_sd)
    transformer = common.instantiate_and_load(
        lambda: CosmosTransformer3DModel(**_TRANSFORMER_CONFIG, num_layers=num_layers),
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
    pipe, hooks = build_pipe(paths, config_dir, dtype, device, offload, loras, module_paths, transformer, text_conditioner)
    return AnimaRunner(pipe, device, offload_hooks=hooks)


def build_pipe(
    paths: dict[str, Path],
    config_dir: Path,
    dtype: torch.dtype,
    device: str,
    offload: models.CpuOffloadMode,
    loras: list[tuple[Path, float | None]],
    module_paths: list[str],
    transformer: torch.nn.Module,
    text_conditioner: torch.nn.Module,
    extra: dict[str, torch.nn.Module] | None = None,
) -> tuple[Any, list[Any]]:
    """Load the shared Anima components around a transformer and text conditioner, then apply LoRAs and offload."""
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
    disable_progress_bars(pipe)
    if offload == "off":  # LoRAs then fuse in place on the GPU instead of a round trip per layer
        pipe.to(device)
    lora.load(pipe, loras, device, lambda sd: adapt_lora_state_dict(sd, module_paths))
    return pipe, _apply_offload(pipe, device, offload, extra)
