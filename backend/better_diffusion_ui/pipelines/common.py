"""Shared state-dict loading, offload, tiling, compile, and step-tracking utilities."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Protocol

import torch
from accelerate import init_empty_weights
from PIL import Image
from safetensors.torch import load_file

from .. import models


class PipelineRunner(Protocol):
    """Common interface implemented by all architecture pipeline runners."""

    pipe: Any

    def generate(
        self,
        p: Any,
        on_step: Callable[[int], None],
        cancelled: Callable[[], bool],
        on_status: Callable[[str], None] | None = None,
        on_total_steps: Callable[[int], None] | None = None,
        on_latents: Callable[[torch.Tensor], None] | None = None,
    ) -> tuple[Image.Image, str]: ...


def load_safetensors(path: Path) -> dict[str, torch.Tensor]:
    """Load one .safetensors file or all shards of a sharded checkpoint onto CPU."""
    state_dict: dict[str, torch.Tensor] = {}
    for shard in models.shard_paths(path):
        state_dict.update(load_file(str(shard), device="cpu"))
    return state_dict


def strip_any_prefix(key: str, prefixes: tuple[str, ...]) -> str:
    """Strip the first matching prefix from a state-dict key, if any."""
    for prefix in prefixes:
        if key.startswith(prefix):
            return key.removeprefix(prefix)
    return key


def load_into_empty_model(
    model: Any,
    state_dict: dict[str, torch.Tensor],
    dtype: torch.dtype,
    label: str,
    ignore_meta_prefixes: tuple[str, ...] = (),
) -> Any:
    """Assign weights into an empty/meta model, verify no unexpected meta params remain, and cast."""
    model.load_state_dict(state_dict, strict=False, assign=True)
    if hasattr(model, "tie_weights"):
        model.tie_weights()

    missing_meta = [
        name
        for name, param in model.named_parameters()
        if param.device.type == "meta" and not name.startswith(ignore_meta_prefixes)
    ]
    if missing_meta:
        sample = ", ".join(missing_meta[:5])
        raise ValueError(f"{label} weights missing {len(missing_meta)} parameter(s), e.g.: {sample}")

    return model.to(dtype=dtype)


def instantiate_and_load(
    model_factory: Callable[[], Any],
    state_dict: dict[str, torch.Tensor],
    dtype: torch.dtype,
    label: str,
    ignore_meta_prefixes: tuple[str, ...] = (),
) -> Any:
    """Instantiate a model on the meta device and load its weights directly into memory."""
    with init_empty_weights():
        model = model_factory()
    return load_into_empty_model(
        model, state_dict, dtype, label, ignore_meta_prefixes=ignore_meta_prefixes
    )


def normalize_offload_device(device: str) -> torch.device:
    """Normalize device strings like 'cuda' to an indexed torch.device (e.g. 'cuda:0') for accelerate."""
    dev = torch.device(device)
    if dev.type != "cpu" and dev.index is None:
        return torch.device(f"{dev.type}:0")
    return dev


def apply_diffusion_pipeline_offload(
    pipe: Any, device: str, offload: models.CpuOffloadMode
) -> None:
    """Configure CPU offload or move a standard DiffusionPipeline onto the execution device."""
    if offload == "model" and hasattr(pipe, "enable_model_cpu_offload"):
        pipe.enable_model_cpu_offload(device=device)
    elif offload == "sequential" and hasattr(pipe, "enable_sequential_cpu_offload"):
        pipe.enable_sequential_cpu_offload(device=device)
    else:
        pipe.to(device)


def set_vae_tiling(vae: Any, tile: int | None) -> None:
    """Tile decoding at `tile` pixels; None disables. Overrides diffusers' default (1024 for SDXL/FLUX.2)."""
    if not tile:
        vae.disable_tiling()
        return
    if hasattr(vae, "tile_latent_min_size"):  # AutoencoderKL / Flux2, fixed 25% overlap
        vae.enable_tiling()
        vae.tile_sample_min_size = tile
        vae.tile_latent_min_size = tile // 2 ** (len(vae.config.block_out_channels) - 1)
    else:  # Qwen-Image; same 25% overlap as its 256/192 default
        vae.enable_tiling(tile, tile, tile * 3 // 4, tile * 3 // 4)


def compile_denoiser(pipe: Any) -> None:
    """torch.compile the UNet/transformer in place, so offload hooks and runner references stay valid.

    Compilation is lazy: the first generation (and each new resolution) pays the compile time.
    """
    inner = getattr(pipe, "pipe", pipe)  # runners wrap .pipe
    for name in ("unet", "transformer"):
        if isinstance(mod := getattr(inner, name, None), torch.nn.Module):
            mod.compile()


def sync_device(device: str | torch.device | None) -> None:
    """Block until queued GPU kernels on the target device have completed."""
    if not device:
        return
    dev_type = torch.device(device).type
    if dev_type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
    elif dev_type == "xpu" and hasattr(torch, "xpu") and torch.xpu.is_available():
        torch.xpu.synchronize()


class StepTracker:
    """Map scheduler step callbacks to normalized denoising steps and post-denoise status."""

    def __init__(
        self,
        expected_steps: int,
        on_step: Callable[[int], None],
        on_status: Callable[[str], None] | None = None,
        on_total_steps: Callable[[int], None] | None = None,
    ) -> None:
        self.expected_steps = expected_steps
        self.on_step = on_step
        self.on_status = on_status
        self.on_total_steps = on_total_steps
        self._calls = 0
        self._completed = 0
        self._reported_total: int | None = None

    def step_end(self, scheduler: Any) -> None:
        self._calls += 1
        timesteps = getattr(scheduler, "timesteps", None)
        order = max(1, int(getattr(scheduler, "order", 1) or 1))
        num_timesteps = (
            len(timesteps) if timesteps is not None and len(timesteps) > 0 else self.expected_steps * order
        )
        is_last = self._calls >= num_timesteps
        if order == 1:
            total = num_timesteps
            step_done: int | None = min(self._calls, total)
        else:
            num_warmup = max(num_timesteps - self.expected_steps * order, 0)
            total = self.expected_steps
            if is_last or (self._calls > num_warmup and self._calls % order == 0):
                self._completed = min(self._completed + 1, total)
                step_done = self._completed
            else:
                step_done = None
        if step_done is not None:
            if self.on_total_steps is not None and total != self._reported_total:
                self.on_total_steps(total)
                self._reported_total = total
            self.on_step(step_done)
            if is_last and self.on_status is not None:
                self.on_status("Decoding image…")


@contextmanager
def track_scheduler_steps(
    scheduler: Any,
    on_step: Callable[[int], None],
    cancelled: Callable[[], bool],
    *,
    device: str | torch.device | None = None,
    expected_steps: int = 1,
    on_status: Callable[[str], None] | None = None,
    on_total_steps: Callable[[int], None] | None = None,
    on_latents: Callable[[torch.Tensor], None] | None = None,
):
    """Wrap scheduler.step to report normalized step progress, previews, and cancellation."""
    orig_step = scheduler.step
    tracker = StepTracker(
        expected_steps, on_step, on_status=on_status, on_total_steps=on_total_steps
    )

    def step_wrapper(*args, **kwargs):
        if cancelled():
            raise InterruptedError("cancelled")
        result = orig_step(*args, **kwargs)
        sync_device(device)
        if cancelled():
            raise InterruptedError("cancelled")
        tracker.step_end(scheduler)
        if on_latents is not None:
            on_latents(result[0])  # tuple or SchedulerOutput; both index to prev_sample
        if cancelled():
            raise InterruptedError("cancelled")
        return result

    scheduler.step = step_wrapper
    try:
        yield
    finally:
        scheduler.step = orig_step
