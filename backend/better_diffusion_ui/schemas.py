"""Shared Pydantic schemas, protocols, and hardware selection types."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated, Literal, NamedTuple, Protocol

from pydantic import BaseModel, Field, NonNegativeInt, PlainSerializer, WithJsonSchema

# a decimal string in JSON: 64-bit values exceed JavaScript's 2**53 safe integers
Seed = Annotated[
    int,
    Field(ge=0, lt=2**64),
    PlainSerializer(str, return_type=str, when_used="json"),
    WithJsonSchema({"type": "string", "pattern": r"^\d+$"}),
]


Stage = Literal["queued", "downloading", "loading", "encoding", "generating", "finishing"]
STAGE_ORDER: tuple[Stage, ...] = ("queued", "downloading", "loading", "encoding", "generating", "finishing")
Activity = Literal["compiling", "tuning"]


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


class JobReporter(Protocol):
    """Where a running generation reports: the Job on the server, or the pipe to it in the generation process."""

    def step(self, step: int, /) -> None: ...
    def total_steps(self, total: int, /) -> None: ...
    def status(self, phase: Phase, /, **args: str | int) -> None: ...
    def progress(self, fraction: float | None, /) -> None: ...
    def previews(self, data_urls: list[str], /) -> None: ...
    def cancelled(self) -> bool: ...


BatchSeedMode = Literal["increment", "random"]
ArchitectureId = Literal["sdxl", "sdxl_split", "anima", "anima_3_8b", "moss_image", "krea2", "krea2_turbo"]
CpuOffloadMode = Literal["off", "model", "streaming", "sequential"]
Precision = Literal["auto", "bf16", "fp16", "fp32"]


class Size(NamedTuple):
    dense: int  # values stored in whatever dtype the model runs in
    stored: int = 0  # bytes of quantized tensors, kept as they are

    def bytes(self, width: int) -> int:
        return self.dense * width + self.stored


class ModuleWeights(NamedTuple):
    """What the VRAM estimate needs to know about one module (denoiser, text encoder, VAE...)."""

    total: Size
    rest: Size  # outside the repeated blocks
    block: Size  # the largest block
    leaf: Size  # the largest layer
    quant_layer: int = 0  # values in the largest INT8 / FP8 layer
    gguf_layer: int = 0  # values in the largest GGUF layer


@dataclass(frozen=True)
class DefaultWeightSource:
    filename: str
    repo_id: str
    repo_file: str
    weights: dict[str, ModuleWeights]  # vram.summarize() of the file, for estimates before it is downloaded
    revision: str | None = None


@dataclass(frozen=True)
class TokenizerSource:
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
    triton: bool = Field(description="Triton usable on this GPU; torch.compile needs it")
    fused_matmul: bool = Field(description="INT8 matmul works on this GPU without torch.compile")
    int8_attention: bool = Field(description="this GPU can run the int8_attention setting")


class HealthInfo(DeviceInfo):
    version: str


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
    negative_guides_below_one: bool = Field(
        False, description="CFG below 1 steers toward the negative prompt instead of ignoring it"
    )


class ModelsCatalog(BaseModel):
    models_dir: str
    architectures: list[ArchitectureInfo]
    files: dict[str, list[str]]
