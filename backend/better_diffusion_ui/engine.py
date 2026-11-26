"""diffusers inference: one model loaded at a time (single GPU)."""

import contextlib
import gc
from collections.abc import Callable

import torch
from PIL import Image
from pydantic import BaseModel, Field, model_validator

from . import DATA, model_downloads, model_loaders, models, preview, settings

def _xpu_available() -> bool:
    return hasattr(torch, "xpu") and torch.xpu.is_available()


def _device() -> str:
    # NVIDIA CUDA and AMD ROCm builds share "cuda"; Intel builds use "xpu"
    if torch.cuda.is_available():
        return "cuda"
    if _xpu_available() or getattr(torch.version, "xpu", None):
        return "xpu"
    return "cuda"


def _dtype() -> torch.dtype:
    # bf16 avoids SDXL VAE fp16 overflow and matches Flux; fall back to fp16 on GPUs without native bf16
    # (e.g. NVIDIA Turing / RTX 20 / GTX 16, where diffusers auto-upcasts SDXL's VAE via force_upcast)
    if torch.cuda.is_available():
        return (
            torch.bfloat16
            if torch.cuda.is_bf16_supported(including_emulation=False)
            else torch.float16
        )
    if _xpu_available() and not torch.xpu.is_bf16_supported(including_emulation=False):
        return torch.float16
    return torch.bfloat16


class GenerateParams(BaseModel):
    architecture: models.ArchitectureId = "sdxl"
    components: dict[str, str] = Field(default_factory=dict)
    config: str | None = None
    prompt: str = Field(min_length=1)
    negative_prompt: str = ""
    width: int = Field(1024, ge=256, le=2048, multiple_of=8)
    height: int = Field(1024, ge=256, le=2048, multiple_of=8)
    steps: int = Field(25, ge=1, le=150)
    cfg: float = Field(7.0, ge=0, le=30)
    seed: int | None = Field(None, ge=0, lt=2**32, description="random if omitted")

    @model_validator(mode="after")
    def _validate_model_selection(self):
        self.components = {
            k: models.validate_safetensors_relpath(v)
            for k, v in self.components.items()
            if v.strip()
        }

        if self.config is not None:
            stripped = self.config.strip()
            self.config = models.validate_config_name(stripped) if stripped else None

        arch = models.ARCHITECTURES[self.architecture]
        mult = arch.dimension_multiple
        if self.width % mult != 0 or self.height % mult != 0:
            raise ValueError(
                f"{arch.label} requires width and height divisible by {mult}, got {self.width}x{self.height}"
            )
        return self

    def model_summary(self) -> str:
        primary = (
            self.components.get("checkpoint")
            or self.components.get("diffusion_model")
            or next(iter(self.components.values()), "")
        )
        return f"{self.architecture}: {primary}" if primary else self.architecture


class DeviceInfo(BaseModel):
    torch: str
    cuda: str | None
    hip: str | None
    xpu: str | None
    gpu: str | None


_pipe = None
_loaded_key: tuple[str, tuple[tuple[str, str], ...], str, str] | None = None


def device_info() -> DeviceInfo:
    if torch.cuda.is_available():
        gpu = torch.cuda.get_device_name(0)
    elif _xpu_available():
        gpu = torch.xpu.get_device_name(0)
    else:
        gpu = None
    return DeviceInfo(
        torch=torch.__version__,
        cuda=torch.version.cuda,
        hip=torch.version.hip,
        xpu=getattr(torch.version, "xpu", None),
        gpu=gpu,
    )


def _load(
    p: GenerateParams,
    on_status: Callable[[str], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
):
    global _pipe, _loaded_key
    arch = models.ARCHITECTURES[p.architecture]
    paths = model_downloads.ensure_components(
        p.architecture, p.components, on_status=on_status, cancelled=cancelled
    )
    if cancelled and cancelled():
        raise InterruptedError("cancelled")
    config_dir = model_downloads.ensure_config(
        arch, p.config, on_status=on_status, cancelled=cancelled
    )
    device = _device()
    s = settings.load()
    offload = s.cpu_offload
    cache_key = (
        p.architecture,
        tuple(sorted((k, str(v)) for k, v in paths.items())),
        str(config_dir),
        offload,
        s.torch_compile,
    )
    if _loaded_key == cache_key and _pipe is not None:
        return _pipe

    if cancelled and cancelled():
        raise InterruptedError("cancelled")

    _pipe = _loaded_key = None
    gc.collect()
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif device == "xpu" and _xpu_available():
        torch.xpu.empty_cache()

    if on_status:
        suffix = f" (CPU offload: {offload})" if offload != "off" else ""
        suffix += " (torch.compile)" if s.torch_compile else ""
        on_status(f"Loading {arch.label}{suffix}…")
    pipe = model_loaders.load_pipeline(
        p.architecture, paths, config_dir, _dtype(), device, cpu_offload=offload
    )
    if s.torch_compile:
        model_loaders.compile_denoiser(pipe)
    _pipe, _loaded_key = pipe, cache_key
    return _pipe


def generate(
    p: GenerateParams,
    on_step: Callable[[int], None],
    cancelled: Callable[[], bool],
    on_status: Callable[[str], None] | None = None,
    on_total_steps: Callable[[int], None] | None = None,
    on_preview: Callable[[str], None] | None = None,
) -> tuple[Image.Image, str]:
    """Return (image, sampler name). Blocking; call it from a thread."""
    pipe = _load(p, on_status=on_status, cancelled=cancelled)
    if cancelled():
        raise InterruptedError("cancelled")
    device = _device()
    s = settings.load()
    if (vae := getattr(getattr(pipe, "pipe", pipe), "vae", None)) is not None:  # runners wrap .pipe
        model_loaders.set_vae_tiling(vae, s.vae_tile_size if s.vae_tiling else None)
    decode = preview.decoder(p.architecture, device, _dtype(), on_status) if on_preview else None
    if on_status:
        on_status("Preparing…")

    def on_latents(latents: torch.Tensor | None) -> None:
        if decode is not None and on_preview is not None and latents is not None:
            on_preview(preview.to_data_url(decode(latents)))

    with _tunable_op(s.tunable_op and device == "cuda" and torch.cuda.is_available(), p):
        if hasattr(pipe, "generate"):
            return pipe.generate(
                p,
                on_step,
                cancelled,
                on_status=on_status,
                on_total_steps=on_total_steps,
                on_latents=on_latents,
            )

        tracker = model_loaders.StepTracker(
            p.steps, on_step, on_status=on_status, on_total_steps=on_total_steps
        )

        def callback(pipe, i, t, kwargs):
            model_loaders.sync_device(device)
            if cancelled():
                pipe._interrupt = True  # diffusers' built-in interrupt flag
                return kwargs
            tracker.step_end(pipe.scheduler)
            on_latents(kwargs.get("latents"))
            return kwargs

        extra = {"negative_prompt": p.negative_prompt} if p.negative_prompt else {}
        try:
            image = pipe(
                prompt=p.prompt,
                width=p.width,
                height=p.height,
                num_inference_steps=p.steps,
                guidance_scale=p.cfg,
                generator=torch.Generator(device).manual_seed(p.seed),
                callback_on_step_end=callback,
                **extra,
            ).images[0]
        except BaseException:
            if hasattr(pipe, "maybe_free_model_hooks"):
                pipe.maybe_free_model_hooks()
            raise
        return image, type(pipe.scheduler).__name__


_tuned: set[tuple] = set()


def _tunable_op(enabled: bool, p: GenerateParams) -> contextlib.AbstractContextManager:
    """Configure TunableOp (CUDA/ROCm only) and return the context to run the generation in.

    Prompt length changes the token dim (M) of text GEMMs, and with joint attention of the whole
    transformer, so exact-shape tuning would re-benchmark on every new prompt. Tune only on the first
    run per model + size; under the M wildcard mask later prompts reuse those kernels via wildcard
    fallback, and unseen shapes use the default kernel without benchmarking.
    """
    if torch.cuda.is_available():
        torch.cuda.tunable.enable(enabled)
    if not enabled:
        return contextlib.nullcontext()
    tunable = torch.cuda.tunable
    # results are read on first use and written at process exit; keep them in data/ instead of the cwd
    tunable.set_filename(str(DATA / "tunableop_results.csv"), insert_device_ordinal=True)
    key = (_loaded_key, p.width, p.height)
    tunable.tuning_enable(key not in _tuned)
    _tuned.add(key)
    tunable.wildcard_fallback_enable(True)
    return tunable.dynamic_dims_mask(M=True)
