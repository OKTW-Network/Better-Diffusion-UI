"""diffusers inference: one model loaded at a time (single GPU)."""

from collections.abc import Callable

import torch
from diffusers import AutoPipelineForText2Image
from huggingface_hub import scan_cache_dir
from huggingface_hub.errors import CacheNotFound
from PIL import Image
from pydantic import BaseModel, Field

# Both NVIDIA CUDA and AMD ROCm builds of PyTorch use the "cuda" device
DEVICE = "cuda"


def _dtype() -> torch.dtype:
    # bf16 avoids SDXL VAE fp16 overflow and matches Flux; fall back to fp16 on GPUs without native bf16
    # (e.g. NVIDIA Turing / RTX 20 / GTX 16, where diffusers auto-upcasts SDXL's VAE via force_upcast)
    if torch.cuda.is_available() and not torch.cuda.is_bf16_supported(including_emulation=False):
        return torch.float16
    return torch.bfloat16


class GenerateParams(BaseModel):
    model: str = Field(pattern=r"^[\w.-]+/[\w.-]+$", description="Hugging Face repo id")
    prompt: str = Field(min_length=1)
    negative_prompt: str = ""
    width: int = Field(1024, ge=256, le=2048, multiple_of=8)
    height: int = Field(1024, ge=256, le=2048, multiple_of=8)
    steps: int = Field(30, ge=1, le=150)
    cfg: float = Field(7.0, ge=0, le=30)
    seed: int | None = Field(None, ge=0, lt=2**32, description="random if omitted")


class DeviceInfo(BaseModel):
    torch: str
    cuda: str | None
    hip: str | None
    gpu: str | None


_pipe = None
_model: str | None = None


def device_info() -> DeviceInfo:
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    return DeviceInfo(
        torch=torch.__version__,
        cuda=torch.version.cuda,
        hip=torch.version.hip,
        gpu=gpu,
    )


def local_models() -> list[str]:
    """diffusers-format models already downloaded to data/models."""
    try:
        cache = scan_cache_dir()
    except CacheNotFound:
        return []
    return sorted(
        r.repo_id
        for r in cache.repos
        if r.repo_type == "model"
        and any(f.file_name == "model_index.json" for rev in r.revisions for f in rev.files)
    )


def _load(model: str):
    global _pipe, _model
    if _model == model:
        return _pipe
    _pipe = _model = None
    torch.cuda.empty_cache()
    # safetensors only: pickle (.bin) weights can run arbitrary code on load, and any repo id is accepted
    kw = {"dtype": _dtype(), "use_safetensors": True}
    try:  # prefer fp16 weights: half the download size
        pipe = AutoPipelineForText2Image.from_pretrained(model, variant="fp16", **kw)
    except (ValueError, OSError):  # repo has no fp16 variant
        pipe = AutoPipelineForText2Image.from_pretrained(model, **kw)
    _pipe, _model = pipe.to(DEVICE), model
    return _pipe


def generate(
    p: GenerateParams, on_step: Callable[[int], None], cancelled: Callable[[], bool]
) -> tuple[Image.Image, str]:
    """Return (image, sampler name). Blocking; call it from a thread."""
    pipe = _load(p.model)

    def callback(pipe, i, t, kwargs):
        on_step(i + 1)
        if cancelled():
            pipe._interrupt = True  # diffusers' built-in interrupt flag
        return kwargs

    extra = {"negative_prompt": p.negative_prompt} if p.negative_prompt else {}
    image = pipe(
        prompt=p.prompt,
        width=p.width,
        height=p.height,
        num_inference_steps=p.steps,
        guidance_scale=p.cfg,
        generator=torch.Generator(DEVICE).manual_seed(p.seed),
        callback_on_step_end=callback,
        **extra,
    ).images[0]
    return image, type(pipe.scheduler).__name__
