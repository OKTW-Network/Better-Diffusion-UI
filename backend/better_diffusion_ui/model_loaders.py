"""State-dict adapters and pipeline loaders for local .safetensors components."""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch
import transformers
from accelerate import cpu_offload, cpu_offload_with_hook, init_empty_weights
from diffusers import (
    AutoencoderKL,
    AutoencoderKLFlux2,
    AutoencoderKLQwenImage,
    CosmosTransformer3DModel,
    EulerDiscreteScheduler,
    FlowMatchEulerDiscreteScheduler,
    StableDiffusionXLPipeline,
    UNet2DConditionModel,
)
from diffusers.guiders import ClassifierFreeGuidance
from diffusers.loaders.single_file_utils import (
    convert_cosmos_transformer_checkpoint_to_diffusers,
    convert_ldm_vae_checkpoint,
    convert_open_clip_checkpoint,
    convert_wan_vae_to_diffusers,
)
from diffusers.models import AnimaTextConditioner
from diffusers.modular_pipelines.anima import AnimaAutoBlocks
from PIL import Image
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import (
    AutoConfig,
    AutoModel,
    AutoTokenizer,
    CLIPTextConfig,
    CLIPTextModel,
    CLIPTextModelWithProjection,
    CLIPTokenizer,
    Qwen2Tokenizer,
    Qwen3Config,
    Qwen3Model,
    T5TokenizerFast,
)

from . import models


def load_safetensors(path: Path) -> dict[str, torch.Tensor]:
    return load_file(str(path), device="cpu")


def _safetensors_keys(path: Path) -> set[str]:
    with safe_open(str(path), framework="pt", device="cpu") as f:
        return set(f.keys())


def _strip_any_prefix(key: str, prefixes: tuple[str, ...]) -> str:
    for prefix in prefixes:
        if key.startswith(prefix):
            return key.removeprefix(prefix)
    return key


def split_anima_diffusion_state_dict(
    raw_sd: dict[str, torch.Tensor],
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Split an Anima diffusion checkpoint into (CosmosTransformer3DModel, AnimaTextConditioner) state dicts."""
    transformer_sd: dict[str, torch.Tensor] = {}
    conditioner_sd: dict[str, torch.Tensor] = {}

    for raw_key, tensor in raw_sd.items():
        key = _strip_any_prefix(raw_key, ("model.diffusion_model.", "diffusion_model.", "net."))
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
        key = _strip_any_prefix(raw_key, ("model.",))
        if key.startswith("lm_head."):
            continue
        adapted[key] = tensor
    return adapted


def adapt_qwen_image_vae_state_dict(raw_sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Normalize a Qwen-Image VAE safetensors dict for AutoencoderKLQwenImage."""
    stripped = {
        _strip_any_prefix(k, ("vae.", "first_stage_model.")): v for k, v in raw_sd.items()
    }
    if "encoder.down_blocks.0.conv1.weight" in stripped:
        return stripped
    return convert_wan_vae_to_diffusers(stripped)


def adapt_flux2_vae_state_dict(raw_sd: dict[str, torch.Tensor], config: Any) -> dict[str, torch.Tensor]:
    """Normalize a FLUX.2 VAE safetensors dict for AutoencoderKLFlux2, preserving bn stats."""
    stripped = {
        _strip_any_prefix(k, ("vae.", "first_stage_model.")): v for k, v in raw_sd.items()
    }
    if "encoder.down_blocks.0.resnets.0.conv1.weight" in stripped:
        return stripped

    converted = convert_ldm_vae_checkpoint(stripped, config)
    for key, tensor in stripped.items():
        if key.startswith("bn."):
            converted[key] = tensor
    return converted


def adapt_moss_transformer_state_dict(
    raw_sd: dict[str, torch.Tensor], expected_keys: set[str]
) -> dict[str, torch.Tensor]:
    """Adapt MOSS-Image DiT weights between fused qkv and split q/k/v attention projections."""
    stripped = {
        _strip_any_prefix(k, ("model.diffusion_model.", "diffusion_model.")): v
        for k, v in raw_sd.items()
    }
    expects_split = any(".proj.q." in k for k in expected_keys)
    expects_fused = any(".proj.qkv." in k for k in expected_keys)

    if expects_split and any(".proj.qkv." in k for k in stripped):
        adapted: dict[str, torch.Tensor] = {}
        for key, tensor in stripped.items():
            if ".proj.qkv." in key:
                prefix, suffix = key.split(".proj.qkv.", 1)
                q, k_t, v = tensor.chunk(3, dim=0)
                adapted[f"{prefix}.proj.q.{suffix}"] = q
                adapted[f"{prefix}.proj.k.{suffix}"] = k_t
                adapted[f"{prefix}.proj.v.{suffix}"] = v
            else:
                adapted[key] = tensor
        return adapted

    if expects_fused and any(".proj.q." in k for k in stripped):
        adapted = {}
        qkv_groups: dict[tuple[str, str], dict[str, torch.Tensor]] = {}
        for key, tensor in stripped.items():
            matched = False
            for part in ("q", "k", "v"):
                marker = f".proj.{part}."
                if marker in key:
                    prefix, suffix = key.split(marker, 1)
                    qkv_groups.setdefault((prefix, suffix), {})[part] = tensor
                    matched = True
                    break
            if not matched:
                adapted[key] = tensor
        for (prefix, suffix), parts in qkv_groups.items():
            if {"q", "k", "v"} <= set(parts):
                adapted[f"{prefix}.proj.qkv.{suffix}"] = torch.cat(
                    [parts["q"], parts["k"], parts["v"]], dim=0
                )
        return adapted

    return stripped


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
        bare = _strip_any_prefix(key, strip_prefixes)
        for prefix in candidate_prefixes:
            cand = prefix + bare
            if cand in expected_keys:
                adapted[cand] = tensor
                break
    return adapted


def _load_into_empty_model(
    model: Any,
    state_dict: dict[str, torch.Tensor],
    dtype: torch.dtype,
    label: str,
    ignore_meta_prefixes: tuple[str, ...] = (),
) -> Any:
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


def _instantiate_and_load(
    model_factory: Callable[[], Any],
    state_dict: dict[str, torch.Tensor],
    dtype: torch.dtype,
    label: str,
    ignore_meta_prefixes: tuple[str, ...] = (),
) -> Any:
    with init_empty_weights():
        model = model_factory()
    return _load_into_empty_model(
        model, state_dict, dtype, label, ignore_meta_prefixes=ignore_meta_prefixes
    )


def _load_sdxl_vae(vae_path: Path, vae_config_dir: Path, dtype: torch.dtype) -> AutoencoderKL:
    keys = _safetensors_keys(vae_path)
    if "encoder.down_blocks.0.resnets.0.conv1.weight" in keys:
        return _instantiate_and_load(
            lambda: AutoencoderKL.from_config(str(vae_config_dir)),
            load_safetensors(vae_path),
            dtype,
            "SDXL VAE",
        )
    return AutoencoderKL.from_single_file(
        str(vae_path), config=str(vae_config_dir), local_files_only=True, dtype=dtype
    )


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
        key = _strip_any_prefix(raw_key, prefixes)
        if needs_prefix:
            if not key.startswith("text_model."):
                key = f"text_model.{key}"
        elif key.startswith("text_model."):
            key = key.removeprefix("text_model.")
        adapted[key] = tensor
    return adapted


def _load_sdxl_clip_l(path: Path, config_dir: Path, dtype: torch.dtype) -> CLIPTextModel:
    cfg = CLIPTextConfig.from_pretrained(str(config_dir), local_files_only=True)
    with init_empty_weights():
        model = CLIPTextModel(cfg)
    sd = _adapt_clip_l_state_dict(load_safetensors(path), set(model.state_dict().keys()))
    return _load_into_empty_model(model, sd, dtype, "SDXL CLIP-L")


def _load_sdxl_clip_g(path: Path, config_dir: Path, dtype: torch.dtype) -> CLIPTextModelWithProjection:
    cfg = CLIPTextConfig.from_pretrained(str(config_dir), local_files_only=True)
    raw_sd = load_safetensors(path)

    with init_empty_weights():
        model = CLIPTextModelWithProjection(cfg)

    hf_prefixes = ("conditioner.embedders.1.transformer.", "text_encoder_2.", "clip_g.")
    stripped_hf = {_strip_any_prefix(k, hf_prefixes): v for k, v in raw_sd.items()}
    if any(k.startswith("text_model.encoder.layers.") for k in stripped_hf):
        sd = stripped_hf
    elif any(k.startswith("encoder.layers.") for k in stripped_hf):
        sd = {
            k if k.startswith(("text_model.", "text_projection.")) else f"text_model.{k}": v
            for k, v in stripped_hf.items()
        }
    else:
        normalized = {}
        for k, v in raw_sd.items():
            nk = k
            for pfx in ("", "conditioner.embedders.1.model.", "cond_stage_model.model.", "clip_g."):
                if nk.startswith(f"{pfx}resblocks."):
                    nk = f"{pfx}transformer.{nk.removeprefix(pfx)}"
                    break
            normalized[nk] = v
        prefix = next(
            (
                pfx
                for pfx in ("", "conditioner.embedders.1.model.", "cond_stage_model.model.", "clip_g.")
                if f"{pfx}transformer.resblocks.0.attn.in_proj_weight" in normalized
                or f"{pfx}token_embedding.weight" in normalized
            ),
            "",
        )
        sd = convert_open_clip_checkpoint(model, normalized, prefix=prefix)

    return _load_into_empty_model(model, sd, dtype, "SDXL CLIP-G")


def _load_sdxl_unet(path: Path, unet_config_dir: Path, dtype: torch.dtype) -> UNet2DConditionModel:
    keys = _safetensors_keys(path)
    if "down_blocks.0.resnets.0.conv1.weight" in keys:
        return _instantiate_and_load(
            lambda: UNet2DConditionModel.from_config(str(unet_config_dir)),
            load_safetensors(path),
            dtype,
            "SDXL UNet",
        )

    raw_sd = load_safetensors(path)
    if not any(k.startswith("model.diffusion_model.") for k in raw_sd):
        raw_sd = {
            f"model.diffusion_model.{_strip_any_prefix(k, ('diffusion_model.',))}": v
            for k, v in raw_sd.items()
        }
    return UNet2DConditionModel.from_single_file(
        raw_sd, config=str(unet_config_dir), local_files_only=True, dtype=dtype
    )


def load_sdxl(
    paths: dict[str, Path],
    config_dir: Path,
    dtype: torch.dtype,
    device: str,
    offload: models.CpuOffloadMode = "off",
) -> StableDiffusionXLPipeline:
    vae = _load_sdxl_vae(paths["vae"], config_dir / "vae", dtype) if "vae" in paths else None
    extra = {"vae": vae} if vae is not None else {}
    pipe = StableDiffusionXLPipeline.from_single_file(
        str(paths["checkpoint"]),
        config=str(config_dir),
        local_files_only=True,
        dtype=dtype,
        **extra,
    )
    _apply_diffusion_pipeline_offload(pipe, device, offload)
    return pipe


def load_sdxl_split(
    paths: dict[str, Path],
    config_dir: Path,
    dtype: torch.dtype,
    device: str,
    offload: models.CpuOffloadMode = "off",
) -> StableDiffusionXLPipeline:
    unet = _load_sdxl_unet(paths["diffusion_model"], config_dir / "unet", dtype)
    text_encoder = _load_sdxl_clip_l(paths["text_encoder"], config_dir / "text_encoder", dtype)
    text_encoder_2 = _load_sdxl_clip_g(paths["text_encoder_2"], config_dir / "text_encoder_2", dtype)
    vae = _load_sdxl_vae(paths["vae"], config_dir / "vae", dtype)
    tokenizer = CLIPTokenizer.from_pretrained(str(config_dir / "tokenizer"), local_files_only=True)
    tokenizer_2 = CLIPTokenizer.from_pretrained(str(config_dir / "tokenizer_2"), local_files_only=True)
    scheduler = EulerDiscreteScheduler.from_pretrained(str(config_dir / "scheduler"), local_files_only=True)

    pipe = StableDiffusionXLPipeline(
        vae=vae,
        text_encoder=text_encoder,
        text_encoder_2=text_encoder_2,
        tokenizer=tokenizer,
        tokenizer_2=tokenizer_2,
        unet=unet,
        scheduler=scheduler,
    )
    _apply_diffusion_pipeline_offload(pipe, device, offload)
    return pipe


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
def _track_scheduler_steps(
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


class _AnimaRunner:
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
    ) -> tuple[Image.Image, str]:
        self.pipe.update_components(guider=ClassifierFreeGuidance(guidance_scale=p.cfg))
        try:
            with _track_scheduler_steps(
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
                    generator=torch.Generator(self.device).manual_seed(p.seed),
                    output="images",
                )
        finally:
            for hook in self._offload_hooks:
                hook.offload()
        return images[0], type(self.pipe.scheduler).__name__


def load_anima(
    paths: dict[str, Path],
    config_dir: Path,
    dtype: torch.dtype,
    device: str,
    offload: models.CpuOffloadMode = "off",
) -> _AnimaRunner:
    transformer_sd, conditioner_sd = split_anima_diffusion_state_dict(
        load_safetensors(paths["diffusion_model"])
    )
    transformer = _instantiate_and_load(
        lambda: CosmosTransformer3DModel.from_config(str(config_dir / "transformer")),
        transformer_sd,
        dtype,
        "Anima Transformer",
    )
    text_conditioner = _instantiate_and_load(
        lambda: AnimaTextConditioner.from_config(str(config_dir / "text_conditioner")),
        conditioner_sd,
        dtype,
        "Anima Text Conditioner",
    )

    te_cfg = Qwen3Config.from_pretrained(str(config_dir / "text_encoder"), local_files_only=True)
    text_encoder = _instantiate_and_load(
        lambda: Qwen3Model(te_cfg),
        adapt_qwen3_state_dict(load_safetensors(paths["text_encoder"])),
        dtype,
        "Anima Qwen3 Text Encoder",
    )

    vae = _instantiate_and_load(
        lambda: AutoencoderKLQwenImage.from_config(str(config_dir / "vae")),
        adapt_qwen_image_vae_state_dict(load_safetensors(paths["vae"])),
        dtype,
        "Anima VAE",
    )

    tokenizer = Qwen2Tokenizer.from_pretrained(str(config_dir / "tokenizer"), local_files_only=True)
    t5_tokenizer = T5TokenizerFast.from_pretrained(str(config_dir / "t5_tokenizer"), local_files_only=True)
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
        str(config_dir / "scheduler"), local_files_only=True
    )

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
    hooks = _apply_anima_offload(pipe, device, offload)
    return _AnimaRunner(pipe, device, offload_hooks=hooks)


def _import_moss_module(config_dir: Path):
    pipeline_file = config_dir / "pipeline_moss_image.py"
    if not pipeline_file.is_file():
        raise FileNotFoundError(f"missing pipeline_moss_image.py in config folder: {config_dir}")

    digest = hashlib.sha256(pipeline_file.read_bytes()).hexdigest()
    if digest != models.MOSS_PIPELINE_SHA256:
        raise ValueError(
            f"pipeline_moss_image.py checksum mismatch ({digest}); refusing to execute unverified code"
        )

    mod_name = f"better_diffusion_ui._dynamic_moss_{digest[:16]}"
    if mod_name in sys.modules:
        return sys.modules[mod_name]

    spec = importlib.util.spec_from_file_location(mod_name, str(pipeline_file))
    if spec is None or spec.loader is None:
        raise ImportError(f"could not load module spec from {pipeline_file}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(mod_name, None)
        raise
    return module


def _clear_unused_vlm_heads(model: Any, raw_sd: dict[str, torch.Tensor]) -> None:
    """Clear unused visual/lm_head submodules left on meta when loading text-only encoder weights."""
    if not any("visual." in k for k in raw_sd):
        if hasattr(model, "model") and hasattr(model.model, "visual"):
            model.model.visual = torch.nn.Module()
        elif hasattr(model, "visual"):
            model.visual = torch.nn.Module()
    if "lm_head.weight" not in raw_sd and hasattr(model, "lm_head"):
        lm_head = getattr(model, "lm_head")
        if hasattr(lm_head, "weight") and lm_head.weight.device.type == "meta":
            model.lm_head = torch.nn.Identity()


class _MossImageRunner:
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
            with _track_scheduler_steps(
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
        finally:
            if hasattr(self.pipe, "maybe_free_model_hooks"):
                self.pipe.maybe_free_model_hooks()
        return image, type(self.pipe.scheduler).__name__


_ANIMA_OFFLOAD_ORDER = ("text_encoder", "text_conditioner", "transformer", "vae")


def _normalize_offload_device(device: str) -> torch.device:
    dev = torch.device(device)
    if dev.type != "cpu" and dev.index is None:
        return torch.device(f"{dev.type}:0")
    return dev


def _apply_diffusion_pipeline_offload(
    pipe: Any, device: str, offload: models.CpuOffloadMode
) -> None:
    if offload == "model" and hasattr(pipe, "enable_model_cpu_offload"):
        pipe.enable_model_cpu_offload(device=device)
    elif offload == "sequential" and hasattr(pipe, "enable_sequential_cpu_offload"):
        pipe.enable_sequential_cpu_offload(device=device)
    else:
        pipe.to(device)


def _apply_anima_offload(
    pipe: Any, device: str, offload: models.CpuOffloadMode
) -> list[Any]:
    if offload == "off":
        pipe.to(device)
        return []

    exec_device = _normalize_offload_device(device)
    if offload == "model":
        hooks: list[Any] = []
        prev_hook = None
        for name in _ANIMA_OFFLOAD_ORDER:
            mod = getattr(pipe, name, None)
            if not isinstance(mod, torch.nn.Module):
                continue
            _, prev_hook = cpu_offload_with_hook(mod, exec_device, prev_module_hook=prev_hook)
            hooks.append(prev_hook)
        return hooks

    for name in _ANIMA_OFFLOAD_ORDER:
        mod = getattr(pipe, name, None)
        if isinstance(mod, torch.nn.Module):
            cpu_offload(mod, exec_device, offload_buffers=len(mod._parameters) > 0)
    return []


def load_moss_image(
    paths: dict[str, Path],
    config_dir: Path,
    dtype: torch.dtype,
    device: str,
    offload: models.CpuOffloadMode = "off",
) -> _MossImageRunner:
    moss_mod = _import_moss_module(config_dir)

    with init_empty_weights():
        transformer = moss_mod.MOSSImageTransformer.from_config(str(config_dir / "transformer"))
    transformer = _load_into_empty_model(
        transformer,
        adapt_moss_transformer_state_dict(
            load_safetensors(paths["diffusion_model"]), set(transformer.state_dict().keys())
        ),
        dtype,
        "MOSS-Image Transformer",
    )

    te_cfg = AutoConfig.from_pretrained(str(config_dir / "text_encoder"), local_files_only=True)
    arch_names = getattr(te_cfg, "architectures", None) or []
    te_cls = next((getattr(transformers, name, None) for name in arch_names), None)
    raw_te_sd = load_safetensors(paths["text_encoder"])
    with init_empty_weights():
        text_encoder = te_cls(te_cfg) if te_cls is not None else AutoModel.from_config(te_cfg)

    ignore_prefixes = (
        ("visual.", "model.visual.", "lm_head.")
        if not any("visual." in k for k in raw_te_sd)
        else ()
    )
    text_encoder = _load_into_empty_model(
        text_encoder,
        adapt_llm_text_encoder_state_dict(raw_te_sd, set(text_encoder.state_dict().keys())),
        dtype,
        "MOSS-Image Text Encoder",
        ignore_meta_prefixes=ignore_prefixes,
    )
    _clear_unused_vlm_heads(text_encoder, raw_te_sd)

    with init_empty_weights():
        vae = AutoencoderKLFlux2.from_config(str(config_dir / "vae"))
    vae = _load_into_empty_model(
        vae,
        adapt_flux2_vae_state_dict(load_safetensors(paths["vae"]), vae.config),
        # upstream uses fp32, doubling decode VRAM; bf16 decodes fine, fp16 may overflow so keep fp32 there
        dtype if dtype == torch.bfloat16 else torch.float32,
        "MOSS-Image FLUX.2 VAE",
    )

    tokenizer = AutoTokenizer.from_pretrained(str(config_dir / "tokenizer"), local_files_only=True)
    scheduler = moss_mod.MOSSImageScheduler.from_pretrained(
        str(config_dir / "scheduler"), local_files_only=True
    )

    pipe = moss_mod.MOSSImagePipeline(
        transformer=transformer,
        scheduler=scheduler,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        vae=vae,
    )

    _apply_diffusion_pipeline_offload(pipe, device, offload)

    return _MossImageRunner(pipe, device)


def load_pipeline(
    architecture: models.ArchitectureId,
    paths: dict[str, Path],
    config_dir: Path,
    dtype: torch.dtype,
    device: str,
    cpu_offload: models.CpuOffloadMode = "off",
) -> Any:
    loaders: dict[
        models.ArchitectureId,
        Callable[[dict[str, Path], Path, torch.dtype, str, models.CpuOffloadMode], Any],
    ] = {
        "sdxl": load_sdxl,
        "sdxl_split": load_sdxl_split,
        "anima": load_anima,
        "moss_image": load_moss_image,
    }
    return loaders[architecture](paths, config_dir, dtype, device, cpu_offload)
