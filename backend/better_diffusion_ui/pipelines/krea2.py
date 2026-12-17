"""Krea 2 state-dict adapters, component loader, and runner around diffusers' Krea2Pipeline."""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from diffusers import FlowMatchEulerDiscreteScheduler, Krea2Pipeline, Krea2Transformer2DModel
from diffusers.loaders.single_file_utils import convert_krea2_transformer_checkpoint_to_diffusers
from diffusers.models.transformers.transformer_krea2 import Krea2RotaryPosEmbed
from diffusers.pipelines.krea2.pipeline_krea2 import calculate_shift
from PIL import Image
from transformers import Qwen3VLTextConfig, Qwen3VLTextModel

from .. import models
from . import common, lora, quant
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


def shift_for(arch: str, width: int, height: int) -> float:
    """Krea2Pipeline's exponential time shift exp(mu) as the equivalent flow shift: e^mu / (e^mu + 1/t - 1)."""
    if arch == "krea2_turbo":
        return math.exp(_TURBO_MU)
    seq_len = (height // 16) * (width // 16)
    return math.exp(calculate_shift(seq_len, _BASE_SEQ_LEN, _MAX_SEQ_LEN, _BASE_SHIFT, _MAX_SHIFT))


def adapt_transformer_state_dict(raw_sd: dict[str, Any]) -> dict[str, Any]:
    """Original / ComfyUI Krea 2 checkpoint keys to Krea2Transformer2DModel; diffusers-format dicts pass through.

    Unscaled fp8 linears stay fp8 and dequantize per forward instead of doubling in size as bf16.
    """
    sd = {
        common.strip_any_prefix(k, _CHECKPOINT_PREFIXES): quant.wrap_unscaled_fp8(k, v) if k.endswith(".weight") else v
        for k, v in raw_sd.items()
    }
    if "img_in.weight" in sd:
        return sd
    return convert_krea2_transformer_checkpoint_to_diffusers(sd)


def _diffusers_module(path: str) -> str:
    (key,) = convert_krea2_transformer_checkpoint_to_diffusers({f"{path}.weight": None})
    return key.removesuffix(".weight")


def adapt_lora_state_dict(sd: dict[str, torch.Tensor], module_paths: list[str]) -> dict[str, torch.Tensor]:
    """Kohya / ComfyUI / AI-Toolkit LoRAs, with diff_b bias deltas, to peft keys for Krea2Transformer2DModel."""
    if any(k.startswith("transformer.") for k in sd):
        return sd
    resolve = lora.kohya_resolver(module_paths)
    name = lambda base: "transformer." + _diffusers_module(resolve(base))
    out: dict[str, torch.Tensor] = {}
    for key, tensor in sd.items():
        if key.endswith(".diff_b"):
            out[name(common.strip_any_prefix(key, _LORA_PREFIXES).removesuffix(".diff_b")) + ".diff_b"] = tensor
    pairs = {k: v for k, v in sd.items() if not k.endswith(".diff_b")}
    for base, (down, up) in lora.fold_alpha(pairs, _LORA_PREFIXES).items():
        out[f"{name(base)}.lora_A.weight"] = down
        out[f"{name(base)}.lora_B.weight"] = up
    return out


class Krea2Runner:
    """Adapter around Krea2Pipeline adding step progress/cancel via scheduler.step."""

    def __init__(self, pipe: Any, device: str) -> None:
        self.pipe = pipe
        self.device = device
        self._prompt_cache = common.PromptCache()
        pipe.get_text_hidden_states = self._prompt_cache.wrap(
            pipe.get_text_hidden_states,
            lambda: pipe.text_encoder,
            lambda: pipe._execution_device,
        )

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
        shift = shift_for(p.architecture, p.width, p.height)
        # Krea2Pipeline's mu reaches set_timesteps, which the grid schedulers ignore, so the shift is set here
        self.pipe.scheduler = make_shifted_flow_scheduler(p.sampler, p.scheduler, shift, generator)
        unpacked = None
        if on_latents is not None:
            unpacked = lambda x: on_latents(self.pipe._unpack_latents(x, p.height, p.width))
        try:
            with (
                self._prompt_cache.status(on_status),
                common.track_scheduler_steps(
                    self.pipe.scheduler,
                    on_step,
                    cancelled,
                    device=self.device,
                    expected_steps=p.steps,
                    on_status=on_status,
                    on_total_steps=on_total_steps,
                    on_latents=unpacked,
                ),
            ):
                image = self.pipe(
                    prompt=p.prompt,
                    negative_prompt=p.negative_prompt,
                    width=p.width,
                    height=p.height,
                    num_inference_steps=p.steps,
                    # Krea 2 guides with cond + g * (cond - uncond), the usual CFG scale minus one; 0 disables it
                    guidance_scale=max(p.cfg - 1.0, 0.0),
                    generator=generator,
                ).images[0]
        except BaseException:
            self.pipe.maybe_free_model_hooks()
            raise
        return image, p.sampler


def load(
    paths: dict[str, Path],
    config_dir: Path,
    dtype: torch.dtype,
    vae_dtype: torch.dtype,
    device: str,
    offload: models.CpuOffloadMode,
    loras: list[tuple[Path, float | None]],
) -> Krea2Runner:
    """Load Krea 2 (Raw or Turbo, same architecture) component safetensors into a Krea2Runner."""
    raw_sd = common.load_safetensors(paths["diffusion_model"])
    module_paths = [common.strip_any_prefix(k, _CHECKPOINT_PREFIXES).removesuffix(".weight") for k in raw_sd]
    transformer = common.instantiate_and_load(
        Krea2Transformer2DModel, adapt_transformer_state_dict(raw_sd), dtype, "Krea 2 Transformer"
    )
    del raw_sd

    # Prompts are text-only, so the vision tower in the checkpoint is never built
    text_encoder = common.instantiate_and_load(
        lambda: Qwen3VLTextModel(Qwen3VLTextConfig(**_TEXT_ENCODER_CONFIG)),
        lambda m: common.adapt_llm_text_encoder_state_dict(
            common.load_safetensors(paths["text_encoder"]), set(m.state_dict())
        ),
        dtype,
        "Krea 2 Qwen3-VL Text Encoder",
    )

    vae = common.load_qwen_image_vae(paths["vae"], vae_dtype, "Krea 2 VAE")

    pipe = Krea2Pipeline(
        scheduler=FlowMatchEulerDiscreteScheduler(),
        vae=vae,
        text_encoder=text_encoder,
        tokenizer=common.load_qwen_tokenizer(config_dir / "text_encoder"),
        transformer=transformer,
    )
    if offload == "off":  # LoRAs then fuse in place on the GPU instead of a round trip per layer
        common.report_phase("moving_to_gpu")
        pipe.to(device)
    lora.load(pipe, loras, device, lambda sd: adapt_lora_state_dict(sd, module_paths))
    streamed = transformer.transformer_blocks if offload in ("group", "sequential") else ()
    common.apply_diffusion_pipeline_offload(pipe, device, offload, streamed)
    return Krea2Runner(pipe, device)
