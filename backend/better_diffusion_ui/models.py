"""Local model catalog, per-architecture directory layout, and path validation."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal, Protocol

from pydantic import BaseModel, Field, NonNegativeInt, PlainSerializer, WithJsonSchema, model_validator

from . import MODELS

# a decimal string in JSON: 64-bit values exceed JavaScript's 2**53 safe integers
Seed = Annotated[
    int,
    Field(ge=0, lt=2**64),
    PlainSerializer(str, return_type=str, when_used="json"),
    WithJsonSchema({"type": "string", "pattern": r"^\d+$"}),
]


Phase = Literal[
    "downloading",
    "downloading_tokenizer",
    "loading_model",
    "converting_weights",
    "moving_to_gpu",
    "applying_loras",
    "setting_up_offload",
    "loading_preview_decoder",
    "encoding_prompt",
    "preparing",
    "compiling",
    "tuning",
    "decoding",
    "saving",
]


class OnStatus(Protocol):
    """Report a job phase as a code the UI localizes; `args` are its values, e.g. a model name or bytes done."""

    def __call__(self, phase: Phase, /, **args: str | int) -> None: ...


ArchitectureId = Literal[
    "sdxl", "sdxl_split", "anima", "anima_3_8b", "moss_image", "krea2", "krea2_turbo", "minimax_h3_image"
]
CpuOffloadMode = Literal["off", "model", "group", "sequential"]
MAX_DIMENSION = 8192  # the largest side any architecture allows; each sets its own ArchitectureInfo.max_dimension
Precision = Literal["auto", "bf16", "fp16", "fp32"]

_SIGMA_SCHEDULES = ["Automatic", "Karras", "Exponential", "Beta", "SGM Uniform"]
_SPACING_SCHEDULES = ["Automatic", "SGM Uniform"]
# sampler -> supported schedule types (first is the default)
SDXL_SAMPLERS: dict[str, list[str]] = {
    "Euler a": _SPACING_SCHEDULES,
    "Euler": _SIGMA_SCHEDULES,
    "LMS": _SIGMA_SCHEDULES,
    "Heun": _SIGMA_SCHEDULES,
    "DPM2": _SIGMA_SCHEDULES,
    "DPM2 a": _SIGMA_SCHEDULES,
    "DPM++ 2S": ["Automatic", "Karras", "Exponential", "Beta"],
    "DPM++ SDE": _SIGMA_SCHEDULES,
    "DPM++ 2M": _SIGMA_SCHEDULES,
    "DPM++ 2M SDE": _SIGMA_SCHEDULES,
    "DPM++ 2M SDE Heun": _SIGMA_SCHEDULES,
    "DPM++ 3M SDE": _SIGMA_SCHEDULES,
    "DEIS": _SIGMA_SCHEDULES,
    # Beta overshoots it far more than Karras at few steps (4 steps: ~14x the target std vs ~3.7x)
    "SA-Solver": ["Automatic", "Karras", "Exponential", "SGM Uniform"],
    "ER SDE": _SIGMA_SCHEDULES,
    "RES Multistep": _SIGMA_SCHEDULES,
    "RES Multistep SDE": _SIGMA_SCHEDULES,
    "RES 3M": _SIGMA_SCHEDULES,
    "RES 2S": _SIGMA_SCHEDULES,
    "RES 3S": _SIGMA_SCHEDULES,
    "UniPC": _SIGMA_SCHEDULES,
    "DDIM": _SPACING_SCHEDULES,
    "DDPM": _SPACING_SCHEDULES,
    "PLMS": _SPACING_SCHEDULES,
    "LCM": _SPACING_SCHEDULES,
    "TCD": _SPACING_SCHEDULES,
}
DEFAULT_SDXL_SAMPLER = "Euler a"
# these diffusers schedulers lack rescale_betas_zero_snr, which v-prediction SDXL needs
SDXL_NO_V_PRED_SAMPLERS = ["LMS", "Heun", "DPM2", "DPM2 a", "DPM++ 2S", "DPM++ SDE", "DEIS", "SA-Solver", "PLMS"]
# zero terminal SNR puts sigma_max at ~4096, so these spend most steps where the image has no signal
SDXL_NO_V_PRED_SCHEDULES = ["Karras", "Exponential"]
FLOW_SAMPLERS = [
    "Euler",
    "Euler a",
    "Heun",
    "DPM++ 2S",
    "DPM++ 2M",
    "DPM++ 2M SDE",
    "DPM++ 2M SDE Heun",
    "DPM++ 3M SDE",
    "DEIS",
    "SA-Solver",
    "ER SDE",
    "RES Multistep",
    "RES Multistep SDE",
    "RES 3M",
    "RES 2S",
    "RES 3S",
    "UniPC",
    "LCM",
]
# schedules of pipelines.schedulers.make_shifted_flow_scheduler
SHIFTED_FLOW_SAMPLERS: dict[str, list[str]] = {s: ["Simple", "Karras", "Exponential", "Beta"] for s in FLOW_SAMPLERS}
# the Anima 3.8B model card recommends RES Multistep with Beta
ANIMA_3_8B_SAMPLERS: dict[str, list[str]] = {s: ["Beta", "Simple", "Karras", "Exponential"] for s in FLOW_SAMPLERS}
# MOSS-Image snaps its sigmas to the training grid, so it has no schedule choice. The grid's last step before 0 is
# ~5x longer in log sigma than the one before it, which the multistep solvers overshoot extrapolating across
MOSS_IMAGE_SAMPLERS: dict[str, list[str]] = {
    s: ["Simple"] for s in ["Euler", "Euler a", "Heun", "DPM++ 2S", "DEIS", "ER SDE", "RES 2S", "RES 3S", "LCM"]
}

MOSS_CONFIG_REVISION = "f972bd4b4b9e3852133cc5da954d87bc32cd8fb9"
# Pinned: the loader understands this snapshot's unsloth_prequant formats
UNSLOTH_MOSS_REVISIONS = {
    "SFT": "8fb0d8c3a126cfd1406acaf96698dbfe9d99b680",
    "Base": "599ababd2e98f69839d83bbeb1dc81bb2cc63996",
}
QWEN35_4B_REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
QWEN3_VL_4B_REVISION = "ebb281ec70b05090aa6165b016eac8ec08e71b17"
# Pinned: the loader understands this snapshot's Semantic Connector v2 bundle
ANIMA_3_8B_REVISION = "3ef641256377dc4e7efbf35d426ca31c1fe5180b"
# Pinned: the loader understands these snapshots' key layouts and quant formats
MINIMAX_H3_REVISION = "8ced60068623def5b74b4d10558117cb61d6482d"
UNSLOTH_MINIMAX_H3_REVISION = "cae8483940f3ab5aafb242d0c6d2abccbcc6d6a2"
UNSLOTH_MINIMAX_H3_VIDEO_REVISION = "ef59bb509ed406bb9fec489f184a1bc91381044d"
_SHARD_RE = re.compile(r"^(.+)-(\d{5})-of-(\d{5})\.safetensors$", re.IGNORECASE)


@dataclass(frozen=True)
class DefaultWeightSource:
    filename: str
    repo_id: str
    repo_file: str
    revision: str | None = None


@dataclass(frozen=True)
class ConfigSource:
    repo_id: str
    files: dict[str, str]
    revision: str | None = None


class ComponentSlot(BaseModel):
    key: str
    label: str
    folder: str
    required: bool = True
    default_files: list[str] = Field(default_factory=list)


class SamplingOptions(BaseModel):
    """Architecture-specific options; None means the architecture does not use it."""

    shift: float | None = Field(None, gt=0, le=20, description="Flow-matching timestep shift")
    clip_skip: int | None = Field(None, ge=1, le=12, description="1 = last CLIP layer, 2 = penultimate")
    prediction: Literal["auto", "epsilon", "v_prediction"] | None = Field(
        None, description="auto detects v-prediction from the checkpoint"
    )
    cfg_rescale: float | None = Field(None, ge=0, le=1)
    a1111_prompt: bool | None = Field(None, description="Parse A1111 prompt weights (text:1.2), (), [] and BREAK")
    skip_layers: list[NonNegativeInt] | None = Field(None, description="DiT blocks skipped in the negative CFG branch")
    slg_layers: list[NonNegativeInt] | None = Field(None, description="Skip Layer Guidance blocks")
    slg_scale: float | None = Field(None, ge=0, le=10)
    skip_layer_start: float | None = Field(None, ge=0, le=1, description="Fraction of steps where skipping starts")
    skip_layer_stop: float | None = Field(None, ge=0, le=1, description="Fraction of steps where skipping stops")


class LoraRef(BaseModel):
    file: str = Field(description="Path relative to the architecture's lora_folder")
    weight: float = Field(1.0, ge=-4, le=4)


class GenerateParams(SamplingOptions):
    """Omitted sampler, schedule type and sampling options are filled with the architecture defaults."""

    architecture: ArchitectureId = "sdxl"
    components: dict[str, str] = Field(default_factory=dict)
    loras: list[LoraRef] = Field(default_factory=list)
    prompt: str = Field(min_length=1)
    negative_prompt: str = ""
    width: int = Field(1024, ge=256, le=MAX_DIMENSION, multiple_of=8, description="The architecture may allow less")
    height: int = Field(1024, ge=256, le=MAX_DIMENSION, multiple_of=8, description="The architecture may allow less")
    steps: int = Field(25, ge=1, le=150)
    cfg: float = Field(7.0, ge=0, le=30)
    sampler: str | None = None
    scheduler: str | None = Field(None, description="Schedule type, e.g. Karras")
    seed: Seed | None = Field(None, description="random if omitted")

    @model_validator(mode="after")
    def _validate_model_selection(self):
        self.components = {k: validate_component_relpath(v) for k, v in self.components.items() if v.strip()}
        for lora in self.loras:
            lora.file = validate_safetensors_relpath(lora.file)
        if len({lora.file for lora in self.loras}) != len(self.loras):
            raise ValueError("each LoRA can only be added once")

        self.sampler = (self.sampler or "").strip() or None
        self.scheduler = (self.scheduler or "").strip() or None

        arch = ARCHITECTURES[self.architecture]
        if arch.samplers:
            self.sampler = self.sampler or arch.default_sampler
            if self.sampler not in arch.samplers:
                raise ValueError(
                    f"{arch.label} does not support sampler '{self.sampler}'; choose one of: {', '.join(arch.samplers)}"
                )
            schedules = arch.schedulers[self.sampler]
            self.scheduler = self.scheduler or schedules[0]
            if self.scheduler not in schedules:
                raise ValueError(
                    f"{self.sampler} does not support schedule type '{self.scheduler}'; choose one of: {', '.join(schedules)}"
                )
        elif self.sampler is not None:
            raise ValueError(f"{arch.label} does not support custom samplers")
        else:
            self.scheduler = None

        for name, default in arch.defaults.model_dump().items():
            if default is None:
                setattr(self, name, None)
            elif getattr(self, name) is None:
                setattr(self, name, default)
        if self.skip_layer_start is not None and self.skip_layer_start > self.skip_layer_stop:
            raise ValueError("skip_layer_start must not exceed skip_layer_stop")
        if self.prediction == "v_prediction" and self.sampler in arch.v_pred_unsupported_samplers:
            raise ValueError(f"{self.sampler} does not support v-prediction models")
        if self.prediction == "v_prediction" and self.scheduler in arch.v_pred_unsupported_schedules:
            raise ValueError(f"The {self.scheduler} schedule does not support v-prediction models")
        if arch.dit_layers is not None:
            for layer in (*(self.skip_layers or ()), *(self.slg_layers or ())):
                if layer >= arch.dit_layers:
                    raise ValueError(f"{arch.label} skip layers must be 0-{arch.dit_layers - 1}, got {layer}")

        if arch.fixed_sampling:
            self.steps, self.cfg = arch.default_steps, arch.default_cfg

        mult = arch.dimension_multiple
        if self.width % mult != 0 or self.height % mult != 0:
            raise ValueError(
                f"{arch.label} requires width and height divisible by {mult}, got {self.width}x{self.height}"
            )
        if max(self.width, self.height) > arch.max_dimension:
            raise ValueError(f"{arch.label} allows at most {arch.max_dimension} pixels per side")
        if arch.max_area is not None and self.width * self.height > arch.max_area:
            raise ValueError(f"{arch.label} allows at most {arch.max_area} pixels per image")
        return self

    def model_summary(self) -> str:
        primary = (
            self.components.get("checkpoint")
            or self.components.get("diffusion_model")
            or next(iter(self.components.values()), "")
        )
        return f"{self.architecture}: {primary}" if primary else self.architecture


class GpuInfo(BaseModel):
    index: int
    name: str
    memory: int = Field(description="bytes")
    integrated: bool


def pick_gpu(wanted: int | None, found: list[GpuInfo]) -> int | None:
    """The configured GPU, or the discrete GPU with the most memory (APU / iGPU may enumerate first)."""
    if not found:
        return None
    if wanted is not None and wanted < len(found):
        return wanted
    return max(found, key=lambda g: (not g.integrated, g.memory)).index


class DeviceInfo(BaseModel):
    torch: str
    cuda: str | None
    hip: str | None
    xpu: str | None
    gpu: str | None
    device_index: int | None = Field(description="GPU in use, after resolving the automatic choice")
    gpus: list[GpuInfo]
    triton: bool = Field(description="Triton usable on this GPU; torch.compile and INT8/FP8 matmul need it")


class SizePreset(BaseModel):
    label: str = Field(description="Aspect ratio, e.g. 16:9")
    width: int
    height: int


class ArchitectureInfo(BaseModel):
    id: ArchitectureId
    label: str
    folder: str
    lora_folder: str
    default_steps: int
    default_cfg: float
    dimension_multiple: int
    slots: list[ComponentSlot]
    samplers: list[str] = Field(default_factory=list)
    default_sampler: str | None = None
    schedulers: dict[str, list[str]] = Field(
        default_factory=dict, description="Schedule types per sampler; the first is the default"
    )
    defaults: SamplingOptions = Field(
        default_factory=SamplingOptions, description="Default sampling options; unset ones are unsupported"
    )
    v_pred_unsupported_samplers: list[str] = Field(default_factory=list)
    v_pred_unsupported_schedules: list[str] = Field(default_factory=list)
    dit_layers: int | None = Field(None, description="DiT block count; skip layer indices must be below it")
    max_dimension: int = Field(2048, description="Largest width or height")
    max_area: int | None = Field(None, description="Largest width * height, if below max_dimension squared")
    fixed_sampling: bool = Field(False, description="Steps and CFG are fixed to the defaults (distilled checkpoints)")
    default_size: tuple[int, int] | None = Field(None, description="(width, height) to switch to, if not 1024x1024")
    size_presets: list[SizePreset] | None = Field(None, description="Replaces the UI's 1024-pixel size presets")


class ModelsCatalog(BaseModel):
    models_dir: str
    architectures: list[ArchitectureInfo]
    files: dict[str, list[str]]


_ANIMA_CONFIG = ConfigSource(
    "circlestone-labs/Anima-Base-v1.0-Diffusers",
    {
        "text_encoder/tokenizer.json": "tokenizer/tokenizer.json",
        "text_encoder/t5_tokenizer/tokenizer.json": "t5_tokenizer/tokenizer.json",
    },
)
CONFIG_SOURCES: dict[str, tuple[ConfigSource, ...]] = {
    "sdxl": (
        ConfigSource(
            "stabilityai/stable-diffusion-xl-base-1.0",
            {
                "text_encoder/vocab.json": "tokenizer/vocab.json",
                "text_encoder/merges.txt": "tokenizer/merges.txt",
            },
        ),
    ),
    "anima": (_ANIMA_CONFIG,),
    "anima_3_8b": (
        _ANIMA_CONFIG,
        ConfigSource(
            "Qwen/Qwen3.5-4B",
            {"text_encoder_2/tokenizer.json": "tokenizer.json"},
            revision=QWEN35_4B_REVISION,
        ),
    ),
    "moss_image": (
        ConfigSource(
            "OpenMOSS-Team/MOSS-Image-SFT",
            {
                "text_encoder/tokenizer.json": "tokenizer/tokenizer.json",
                "text_encoder/chat_template.jinja": "tokenizer/chat_template.jinja",
            },
            revision=MOSS_CONFIG_REVISION,
        ),
    ),
    # Krea's repos are gated; Krea 2 uses the unmodified Qwen3-VL-4B tokenizer
    "krea2": (
        ConfigSource(
            "Qwen/Qwen3-VL-4B-Instruct",
            {"text_encoder/tokenizer.json": "tokenizer.json"},
            revision=QWEN3_VL_4B_REVISION,
        ),
    ),
    # MiniMax H3 Image's tokenizer.json is byte-identical to Qwen3-VL's; no file comes from MiniMax's repo
    "minimax_h3_image": (
        ConfigSource(
            "Qwen/Qwen3-VL-4B-Instruct",
            {"text_encoder/tokenizer.json": "tokenizer.json"},
            revision=QWEN3_VL_4B_REVISION,
        ),
    ),
}

_ANIMA_TEXT_ENCODER = DefaultWeightSource(
    filename="qwen_3_06b_base.safetensors",
    repo_id="circlestone-labs/Anima",
    repo_file="split_files/text_encoders/qwen_3_06b_base.safetensors",
)
# same weights as the ComfyUI-format qwen_image_vae.safetensors in Anima / Krea 2 repos, which the loader also reads
_QWEN_IMAGE_VAE = DefaultWeightSource(
    filename="qwen_image_vae.safetensors",
    repo_id="Qwen/Qwen-Image",
    repo_file="vae/diffusion_pytorch_model.safetensors",
    revision="75e0b4be04f60ec59a75f475837eced720f823b6",
)
# Krea 2's text encoder is the unmodified Qwen3-VL-4B-Instruct
_QWEN3_VL_4B = DefaultWeightSource(
    filename="qwen3_vl_4b_instruct_bf16",
    repo_id="Qwen/Qwen3-VL-4B-Instruct",
    repo_file="model.safetensors.index.json",
    revision=QWEN3_VL_4B_REVISION,
)
DEFAULT_WEIGHT_SOURCES: dict[tuple[ArchitectureId, str], tuple[DefaultWeightSource, ...]] = {
    ("sdxl", "checkpoint"): (
        DefaultWeightSource(
            filename="sd_xl_base_1.0.safetensors",
            repo_id="stabilityai/stable-diffusion-xl-base-1.0",
            repo_file="sd_xl_base_1.0.safetensors",
        ),
    ),
    ("sdxl", "vae"): (
        DefaultWeightSource(
            filename="sdxl_vae.safetensors",
            repo_id="madebyollin/sdxl-vae-fp16-fix",
            repo_file="sdxl_vae.safetensors",
        ),
    ),
    ("sdxl_split", "diffusion_model"): (
        DefaultWeightSource(
            filename="sdxl_base_1.0_unet_fp16.safetensors",
            repo_id="stabilityai/stable-diffusion-xl-base-1.0",
            repo_file="unet/diffusion_pytorch_model.fp16.safetensors",
        ),
    ),
    ("sdxl_split", "text_encoder"): (
        DefaultWeightSource(
            filename="sdxl_clip_l_fp16.safetensors",
            repo_id="stabilityai/stable-diffusion-xl-base-1.0",
            repo_file="text_encoder/model.fp16.safetensors",
        ),
    ),
    ("sdxl_split", "text_encoder_2"): (
        DefaultWeightSource(
            filename="sdxl_clip_g_fp16.safetensors",
            repo_id="stabilityai/stable-diffusion-xl-base-1.0",
            repo_file="text_encoder_2/model.fp16.safetensors",
        ),
    ),
    ("sdxl_split", "vae"): (
        DefaultWeightSource(
            filename="sdxl_vae.safetensors",
            repo_id="madebyollin/sdxl-vae-fp16-fix",
            repo_file="sdxl_vae.safetensors",
        ),
    ),
    ("anima", "diffusion_model"): (
        DefaultWeightSource(
            filename="anima-aesthetic-v1.1.safetensors",
            repo_id="circlestone-labs/Anima",
            repo_file="split_files/diffusion_models/anima-aesthetic-v1.1.safetensors",
        ),
        DefaultWeightSource(
            filename="anima-turbo-v1.2.safetensors",
            repo_id="circlestone-labs/Anima",
            repo_file="split_files/diffusion_models/anima-turbo-v1.2.safetensors",
        ),
        DefaultWeightSource(
            filename="anima-turbo-v1.2b.safetensors",
            repo_id="circlestone-labs/Anima",
            repo_file="split_files/diffusion_models/anima-turbo-v1.2b.safetensors",
        ),
        DefaultWeightSource(
            filename="anima-base-v1.0.safetensors",
            repo_id="circlestone-labs/Anima",
            repo_file="split_files/diffusion_models/anima-base-v1.0.safetensors",
        ),
    ),
    ("anima", "text_encoder"): (_ANIMA_TEXT_ENCODER,),
    ("anima", "vae"): (_QWEN_IMAGE_VAE,),
    ("anima_3_8b", "diffusion_model"): (
        DefaultWeightSource(
            filename="Anima-3.8B-v1.1.safetensors",
            repo_id="lylogummy/Anima-3.8B",
            repo_file="difussion_models/Anima-3.8B-v1.1.safetensors",
            revision=ANIMA_3_8B_REVISION,
        ),
    ),
    ("anima_3_8b", "text_encoder"): (_ANIMA_TEXT_ENCODER,),
    ("anima_3_8b", "text_encoder_2"): (
        DefaultWeightSource(
            filename="qwen35_4b.safetensors",
            repo_id="lylogummy/Anima-3.8B",
            repo_file="text_encoders/qwen35_4b.safetensors",
            revision=ANIMA_3_8B_REVISION,
        ),
    ),
    ("anima_3_8b", "vae"): (_QWEN_IMAGE_VAE,),
    ("moss_image", "diffusion_model"): (
        DefaultWeightSource(
            filename="moss_image_sft_bf16",
            repo_id="OpenMOSS-Team/MOSS-Image-SFT",
            repo_file="transformer/diffusion_pytorch_model.safetensors.index.json",
        ),
        DefaultWeightSource(
            filename="moss_image_base_bf16",
            repo_id="OpenMOSS-Team/MOSS-Image-Base",
            repo_file="transformer/diffusion_pytorch_model.safetensors.index.json",
        ),
        *(
            DefaultWeightSource(
                filename=f"MOSS-Image-{variant}-{scheme}.safetensors",
                repo_id=f"unsloth/MOSS-Image-{variant}-FP8",
                repo_file=f"MOSS-Image-{variant}-{scheme}.safetensors",
                revision=UNSLOTH_MOSS_REVISIONS[variant],
            )
            for variant in ("SFT", "Base")
            for scheme in ("INT8-ConvRot", "INT8", "FP8")
        ),
    ),
    ("moss_image", "text_encoder"): (
        DefaultWeightSource(
            filename="qwen3.5_9b_bf16",
            repo_id="OpenMOSS-Team/MOSS-Image-SFT",
            repo_file="text_encoder/model.safetensors.index.json",
        ),
        # Base and SFT share a byte-identical text encoder, so Unsloth publishes it once
        DefaultWeightSource(
            filename="MOSS-Image-SFT-text_encoder-INT8-ConvRot.safetensors",
            repo_id="unsloth/MOSS-Image-SFT-FP8",
            repo_file="MOSS-Image-SFT-text_encoder-INT8-ConvRot.safetensors",
            revision=UNSLOTH_MOSS_REVISIONS["SFT"],
        ),
    ),
    ("moss_image", "vae"): (
        DefaultWeightSource(
            filename="flux2-vae_small.safetensors",
            repo_id="OpenMOSS-Team/MOSS-Image-SFT",
            repo_file="vae/diffusion_pytorch_model.safetensors",
        ),
    ),
    ("krea2", "text_encoder"): (_QWEN3_VL_4B,),
    ("krea2", "vae"): (_QWEN_IMAGE_VAE,),
    ("krea2_turbo", "text_encoder"): (_QWEN3_VL_4B,),
    ("krea2_turbo", "vae"): (_QWEN_IMAGE_VAE,),
    # Unsloth first, then MiniMax's own. MiniMax's original transformer/ shards are left out: they also need the
    # repo-root PDD_HEADS_FILE
    ("minimax_h3_image", "diffusion_model"): (
        *(
            DefaultWeightSource(
                filename=f"MiniMax-H3-Image-{scheme}.safetensors",
                repo_id="unsloth/MiniMax-H3-Image-FP8",
                repo_file=f"MiniMax-H3-Image-{scheme}.safetensors",
                revision=UNSLOTH_MINIMAX_H3_REVISION,
            )
            for scheme in ("INT8-ConvRot", "FP8")
        ),
        DefaultWeightSource(
            filename="minimax_h3_image_diffusers_bf16",
            repo_id="MiniMaxAI/MiniMax-H3-Image",
            repo_file="transformer_diffusers/diffusion_pytorch_model.safetensors.index.json",
            revision=MINIMAX_H3_REVISION,
        ),
    ),
    # Unsloth's INT8 copy lives in its MiniMax-H3 video repo
    ("minimax_h3_image", "text_encoder"): (
        DefaultWeightSource(
            filename="qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
            repo_id="unsloth/MiniMax-H3-FP8",
            repo_file="text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
            revision=UNSLOTH_MINIMAX_H3_VIDEO_REVISION,
        ),
        DefaultWeightSource(
            filename="minimax_h3_te_official_bf16",
            repo_id="MiniMaxAI/MiniMax-H3-Image",
            repo_file="text_encoder/model.safetensors.index.json",
            revision=MINIMAX_H3_REVISION,
        ),
    ),
    # Unsloth publishes no VAE
    ("minimax_h3_image", "vae"): (
        DefaultWeightSource(
            filename="minimax_h3_image_vae_diffusers.safetensors",
            repo_id="MiniMaxAI/MiniMax-H3-Image",
            repo_file="vae_diffusers/diffusion_pytorch_model.safetensors",
            revision=MINIMAX_H3_REVISION,
        ),
    ),
}


def _slot(
    arch_id: ArchitectureId,
    key: str,
    label: str,
    folder: str,
    *,
    required: bool = True,
) -> ComponentSlot:
    sources = DEFAULT_WEIGHT_SOURCES.get((arch_id, key), ())
    return ComponentSlot(
        key=key,
        label=label,
        folder=folder,
        required=required,
        default_files=[s.filename for s in sources],
    )


_SDXL_DEFAULTS = SamplingOptions(clip_skip=2, prediction="auto", cfg_rescale=0.0, a1111_prompt=False)

ARCHITECTURES: dict[ArchitectureId, ArchitectureInfo] = {
    "sdxl": ArchitectureInfo(
        id="sdxl",
        label="SDXL",
        folder="sdxl",
        lora_folder="sdxl/lora",
        default_steps=25,
        default_cfg=7.0,
        dimension_multiple=8,
        slots=[
            _slot("sdxl", "checkpoint", "Checkpoint", "sdxl/checkpoint"),
            _slot("sdxl", "vae", "VAE", "sdxl/vae", required=False),
        ],
        samplers=list(SDXL_SAMPLERS),
        default_sampler=DEFAULT_SDXL_SAMPLER,
        schedulers=SDXL_SAMPLERS,
        defaults=_SDXL_DEFAULTS,
        v_pred_unsupported_samplers=SDXL_NO_V_PRED_SAMPLERS,
        v_pred_unsupported_schedules=SDXL_NO_V_PRED_SCHEDULES,
    ),
    "sdxl_split": ArchitectureInfo(
        id="sdxl_split",
        label="SDXL (Split)",
        folder="sdxl",
        lora_folder="sdxl/lora",
        default_steps=25,
        default_cfg=7.0,
        dimension_multiple=8,
        slots=[
            _slot("sdxl_split", "diffusion_model", "Diffusion Model (UNet)", "sdxl/unet"),
            _slot("sdxl_split", "text_encoder", "Text Encoder 1 (CLIP-L)", "sdxl/text_encoder"),
            _slot("sdxl_split", "text_encoder_2", "Text Encoder 2 (CLIP-G)", "sdxl/text_encoder_2"),
            _slot("sdxl_split", "vae", "VAE", "sdxl/vae"),
        ],
        samplers=list(SDXL_SAMPLERS),
        default_sampler=DEFAULT_SDXL_SAMPLER,
        schedulers=SDXL_SAMPLERS,
        defaults=_SDXL_DEFAULTS,
        v_pred_unsupported_samplers=SDXL_NO_V_PRED_SAMPLERS,
        v_pred_unsupported_schedules=SDXL_NO_V_PRED_SCHEDULES,
    ),
    "anima": ArchitectureInfo(
        id="anima",
        label="Anima",
        folder="anima",
        lora_folder="anima/lora",
        default_steps=30,
        default_cfg=4.0,
        dimension_multiple=16,
        slots=[
            _slot("anima", "diffusion_model", "Diffusion Model", "anima/transformer"),
            _slot("anima", "text_encoder", "Text Encoder (Qwen3-0.6B)", "anima/text_encoder"),
            _slot("anima", "vae", "VAE (Qwen-Image)", "anima/vae"),
        ],
        samplers=list(SHIFTED_FLOW_SAMPLERS),
        default_sampler="ER SDE",
        schedulers=SHIFTED_FLOW_SAMPLERS,
        defaults=SamplingOptions(shift=3.0, a1111_prompt=False),
    ),
    "anima_3_8b": ArchitectureInfo(
        id="anima_3_8b",
        label="Anima 3.8B",
        folder="anima_3_8b",
        lora_folder="anima_3_8b/lora",
        default_steps=30,
        default_cfg=5.0,
        dimension_multiple=16,
        slots=[
            _slot("anima_3_8b", "diffusion_model", "Diffusion Model", "anima_3_8b/transformer"),
            _slot("anima_3_8b", "text_encoder", "Text Encoder (Qwen3-0.6B)", "anima/text_encoder"),
            _slot("anima_3_8b", "text_encoder_2", "Text Encoder 2 (Qwen3.5-4B)", "anima_3_8b/text_encoder_2"),
            _slot("anima_3_8b", "vae", "VAE (Qwen-Image)", "anima/vae"),
        ],
        samplers=list(ANIMA_3_8B_SAMPLERS),
        default_sampler="RES Multistep",
        schedulers=ANIMA_3_8B_SAMPLERS,
        defaults=SamplingOptions(shift=3.0, a1111_prompt=False),
    ),
    "moss_image": ArchitectureInfo(
        id="moss_image",
        label="MOSS-Image",
        folder="moss_image",
        lora_folder="moss_image/lora",
        default_steps=50,
        default_cfg=3.0,
        dimension_multiple=16,
        slots=[
            _slot("moss_image", "diffusion_model", "Diffusion Model", "moss_image/transformer"),
            _slot("moss_image", "text_encoder", "Text Encoder (Qwen3.5-9B)", "moss_image/text_encoder"),
            _slot("moss_image", "vae", "VAE (FLUX.2)", "moss_image/vae"),
        ],
        samplers=list(MOSS_IMAGE_SAMPLERS),
        default_sampler="Euler",
        schedulers=MOSS_IMAGE_SAMPLERS,
        defaults=SamplingOptions(
            shift=5.0,
            skip_layers=[22],
            slg_layers=[],
            slg_scale=0.0,
            skip_layer_start=0.0,
            skip_layer_stop=1.0,
        ),
        dit_layers=42,
    ),
    **{
        arch_id: ArchitectureInfo(
            id=arch_id,
            label=label,
            folder="krea2",
            lora_folder="krea2/lora",
            default_steps=steps,
            default_cfg=cfg,
            dimension_multiple=16,
            slots=[
                _slot(arch_id, "diffusion_model", "Diffusion Model", "krea2/transformer"),
                _slot(arch_id, "text_encoder", "Text Encoder (Qwen3-VL-4B)", "krea2/text_encoder"),
                _slot(arch_id, "vae", "VAE (Qwen-Image)", "krea2/vae"),
            ],
            samplers=list(SHIFTED_FLOW_SAMPLERS),
            default_sampler="Euler",
            schedulers=SHIFTED_FLOW_SAMPLERS,
        )
        # no shift option: the runner sets the shift each checkpoint was distilled / trained with
        for arch_id, label, steps, cfg in (
            ("krea2", "Krea 2 Raw", 28, 5.5),
            ("krea2_turbo", "Krea 2 Turbo", 8, 1.0),
        )
    },
    "minimax_h3_image": ArchitectureInfo(
        id="minimax_h3_image",
        label="MiniMax H3 Image",
        folder="minimax_h3_image",
        lora_folder="minimax_h3_image/lora",
        default_steps=6,
        default_cfg=1.0,
        dimension_multiple=32,
        slots=[
            _slot("minimax_h3_image", "diffusion_model", "Diffusion Model", "minimax_h3_image/transformer"),
            _slot("minimax_h3_image", "text_encoder", "Text Encoder (Qwen3-VL-32B)", "minimax_h3_image/text_encoder"),
            _slot("minimax_h3_image", "vae", "VAE", "minimax_h3_image/vae"),
        ],
        # guidance- and step-distilled: six steps on a fixed grid, one output head each, no CFG
        fixed_sampling=True,
        # generated at 4 MP or more (smaller sizes upscale the canvas), best near 16 MP
        max_dimension=6272,
        max_area=20 * 1024 * 1024,
        default_size=(2048, 2048),
        size_presets=[
            SizePreset(label=label, width=w, height=h)
            for label, w, h in (
                ("1:1", 4096, 4096),
                ("2:3", 3360, 5024),
                ("3:2", 5024, 3360),
                ("3:4", 3552, 4736),
                ("4:3", 4736, 3552),
                ("9:16", 3072, 5472),
                ("16:9", 5472, 3072),
                ("21:9", 6272, 2688),
            )
        ],
    ),
}

SLOT_FOLDERS = sorted(
    {slot.folder for arch in ARCHITECTURES.values() for slot in arch.slots}
    | {arch.lora_folder for arch in ARCHITECTURES.values()}
)


def ensure_model_dirs() -> None:
    """Create every architecture's component folders inside data/models."""
    for folder in SLOT_FOLDERS:
        (MODELS / folder).mkdir(parents=True, exist_ok=True)


def shard_paths(path: Path) -> list[Path]:
    """Return every file of a shard folder or of a set named like model-00001-of-00004.safetensors, or just path."""
    if path.is_dir():
        path = next((p for p in sorted(path.iterdir()) if _SHARD_RE.match(p.name)), path)
    m = _SHARD_RE.match(path.name)
    if not m:
        return [path]
    prefix, count = m.group(1), int(m.group(3))
    if count < 1:
        return [path]
    return [path.with_name(f"{prefix}-{k:05d}-of-{count:05d}{path.suffix}") for k in range(1, count + 1)]


def component_ready(path: Path) -> bool:
    """Return whether path is a .safetensors file or a shard set with every shard in place."""
    return all(p.is_file() for p in shard_paths(path))


def _scan_safetensors(folder: Path) -> list[str]:
    if not folder.is_dir():
        return []
    found: list[str] = []
    for p in folder.iterdir():
        if p.name.startswith("."):
            continue
        shard = _SHARD_RE.match(p.name)
        if p.is_file() and (p.suffix.lower() != ".safetensors" or (shard and int(shard.group(2)) != 1)):
            continue
        if component_ready(p):
            found.append(p.name)
    return sorted(found)


def catalog() -> ModelsCatalog:
    """Ensure model folders exist and return architectures and discovered .safetensors files."""
    ensure_model_dirs()
    return ModelsCatalog(
        models_dir=str(MODELS),
        architectures=list(ARCHITECTURES.values()),
        files={folder: _scan_safetensors(MODELS / folder) for folder in SLOT_FOLDERS},
    )


def validate_component_relpath(relpath: str) -> str:
    """Validate a .safetensors file or shard folder name directly inside a component folder."""
    name = relpath.strip()
    if not name:
        raise ValueError("component filename cannot be empty")
    if name in (".", "..") or any(c in name for c in "/\\:"):
        raise ValueError(f"invalid component path: {relpath}")
    return name


def validate_safetensors_relpath(relpath: str) -> str:
    """Validate a .safetensors file name directly inside a component folder."""
    clean = validate_component_relpath(relpath)
    if not clean.lower().endswith(".safetensors"):
        raise ValueError(f"only .safetensors files are supported: {relpath}")
    return clean


def model_path(folder: str, name: str) -> Path:
    """Join a validated name onto a model folder, rejecting anything that would land outside it."""
    base = os.path.normpath(MODELS / folder)
    target = os.path.normpath(os.path.join(base, name))
    if not target.startswith(base + os.sep):
        raise ValueError(f"invalid component path: {name}")
    return Path(target)


def resolve_lora(architecture: ArchitectureId, relpath: str) -> Path:
    folder = ARCHITECTURES[architecture].lora_folder
    clean = validate_safetensors_relpath(relpath)
    target = model_path(folder, clean)
    if not target.is_file():
        raise FileNotFoundError(f"LoRA not found in {folder}: {clean}")
    return target


def find_default_source(
    architecture: ArchitectureId, slot_key: str, filename: str | None = None
) -> DefaultWeightSource | None:
    """Look up a registered default Hugging Face weight source for an architecture slot."""
    sources = DEFAULT_WEIGHT_SOURCES.get((architecture, slot_key), ())
    if not sources:
        return None
    if filename is None:
        return sources[0]
    return next((src for src in sources if src.filename == filename), None)


def resolve_components(
    architecture: ArchitectureId,
    components: dict[str, str],
    *,
    allow_missing_defaults: bool = False,
) -> dict[str, Path]:
    """Validate and resolve all component files for an architecture."""
    arch = ARCHITECTURES[architecture]
    slots_by_key = {slot.key: slot for slot in arch.slots}
    unknown = set(components) - set(slots_by_key)
    if unknown:
        raise ValueError(f"unknown component(s) for {architecture}: {', '.join(sorted(unknown))}")

    resolved: dict[str, Path] = {}
    for slot in arch.slots:
        raw = (components.get(slot.key) or "").strip()
        if not raw:
            if slot.required:
                raise ValueError(f"missing required component '{slot.key}' ({slot.label}) for {architecture}")
            continue
        clean = validate_component_relpath(raw)
        target = model_path(slot.folder, clean)
        if target.is_file() and not clean.lower().endswith(".safetensors"):
            raise ValueError(f"only .safetensors files are supported: {clean}")
        if component_ready(target) or (
            allow_missing_defaults and find_default_source(architecture, slot.key, clean) is not None
        ):
            resolved[slot.key] = target
        else:
            raise FileNotFoundError(f"safetensors file not found in {slot.folder}: {clean}")
    return resolved
