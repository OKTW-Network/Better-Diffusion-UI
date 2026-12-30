"""Shared Pydantic schemas, protocols, and hardware selection types."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal, NamedTuple, Protocol

from pydantic import BaseModel, Field, FiniteFloat, NonNegativeInt, PlainSerializer, WithJsonSchema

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
ComponentCode = Literal["checkpoint", "unet", "dit", "te", "te1", "te2", "vae"]
TimingKey = Literal["compile", "tunable_op", "offload"]


class Timings(BaseModel):
    """Per-stage elapsed seconds for a generation round; compile, tunable_op, and offload are included in the stages above."""

    downloading: float | None = None
    loading: float | None = None
    encoding: float | None = None
    generating: float | None = None
    decoding: float | None = None
    compile: float | None = Field(None, description="Included in stages above: torch.compile time")
    tunable_op: float | None = Field(None, description="Included in stages above: TunableOp GEMM tuning time")
    offload: float | None = Field(
        None, description="Included in stages above: CPU offload setup and weight transfer time"
    )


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
    def timing(self, key: TimingKey, seconds: float, /) -> None: ...
    def start_batch(self, batch_index: int, /) -> None: ...
    def model_hash(self, model: Path, sha256: str, size: int, mtime_ns: int, /) -> None: ...
    def cancelled(self) -> bool: ...


BatchSeedMode = Literal["increment", "random"]
ArchitectureId = Literal["sdxl", "sdxl_split", "anima", "anima_3_8b", "moss_image", "krea2", "z_image"]
LEGACY_ARCHITECTURES: dict[str, tuple[ArchitectureId, str]] = {
    "krea2_turbo": ("krea2", "turbo"),
}


def migrate_legacy_architecture(data: Any) -> Any:
    """Map legacy split Turbo architecture IDs to (architecture, variant)."""
    if (
        isinstance(data, dict)
        and isinstance(arch := data.get("architecture"), str)
        and (mapped := LEGACY_ARCHITECTURES.get(arch))
    ):
        arch_id, variant_id = mapped
        return {**data, "architecture": arch_id, "variant": data.get("variant") or variant_id}
    return data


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


class _Cache(BaseModel):
    warmup: int = Field(6, ge=1, le=50, description="Steps at the start that always run the whole denoiser")
    tail: int = Field(1, ge=0, le=50, description="Steps at the end that always run the whole denoiser")


class TaylorSeerCache(_Cache):
    method: Literal["taylorseer"]
    interval: int = Field(3, ge=2, le=10, description="Run the whole denoiser once every this many steps")
    order: int = Field(1, ge=1, le=3, description="Order of the Taylor expansion")


class HiCacheCache(_Cache):
    method: Literal["hicache"]
    interval: int = Field(3, ge=2, le=10, description="Run the whole denoiser once every this many steps")
    order: int = Field(2, ge=1, le=3, description="Order of the Hermite expansion")
    sigma: float = Field(0.5, ge=0.1, le=1, description="Contraction factor of the Hermite polynomials")


class SpectrumCache(_Cache):
    method: Literal["spectrum"]
    window: int = Field(2, ge=2, le=10, description="First interval between whole denoiser runs")
    flex: float = Field(0.75, ge=0, le=5, description="How much the interval grows after each whole run")
    degree: int = Field(4, ge=1, le=6, description="Highest Chebyshev polynomial degree")
    ridge: float = Field(0.1, ge=0.001, le=10, description="Ridge regularization of the fit")
    blend: float = Field(0.5, ge=0, le=1, description="Weight of the spectral forecast; the rest is linear")


class TeaCache(_Cache):
    method: Literal["teacache"]
    threshold: float = Field(0.2, ge=0, le=2, description="Accumulated predicted change that triggers a whole run")


class SeaCache(_Cache):
    method: Literal["seacache"]
    threshold: float = Field(0.2, ge=0, le=2, description="Accumulated filtered change that triggers a whole run")
    beta: float = Field(2, ge=0, le=4, description="Power-law exponent of the image spectrum")
    order: int = Field(0, ge=0, le=1, description="0 reuses the cached features, 1 extrapolates them linearly")


class EasyCache(_Cache):
    method: Literal["easycache"]
    threshold: float = Field(0.1, ge=0, le=1, description="Accumulated predicted change that triggers a whole run")


class SpecKCastCache(_Cache):
    method: Literal["speckcast"]
    threshold: float = Field(0.1, ge=0, le=2, description="Forecast risk that triggers a whole run")
    max_skip: int = Field(10, ge=1, le=20, description="Most steps skipped in a row")
    tau: float = Field(0.1, ge=0.01, le=1, description="Correlation length of the forecast's velocity")
    temperature: float = Field(2, ge=0.5, le=5, description="Width of each frequency band's transition")
    risk_decay: float = Field(0.6, ge=0, le=2, description="How much more risk later steps accept")


class DeepCacheCache(_Cache):
    method: Literal["deepcache"]
    interval: int = Field(3, ge=2, le=10, description="Run the whole denoiser once every this many steps")
    branch: int = Field(0, ge=0, le=2, description="Extra shallow layers recomputed on skipped steps")


CacheOptions = Annotated[
    TaylorSeerCache | HiCacheCache | SpectrumCache | TeaCache | SeaCache | EasyCache | SpecKCastCache | DeepCacheCache,
    Field(discriminator="method"),
]


CALIBRATION_PROMPTS = (
    "a red fox standing in fresh snow at sunrise, photograph",
    "anime girl with long silver hair reading a book in a library, detailed background",
    "wide view of a crowded night market with neon signs and rain reflections",
    "still life oil painting of fruit and a glass vase on a wooden table",
    "minimalist poster of a sailboat on a flat blue sea",
    "close-up portrait of an old fisherman with a grey beard, dramatic light",
)
MIN_CALIBRATION_STEPS = 8  # fewer leave too little after the warm-up to fit


class CacheCalibration(BaseModel):
    """One model's own constants for TeaCache and SpecKCast; pipelines.cache.Calibration explains them."""

    steps: int = Field(description="Steps of the generations it was fitted to")
    # finite: JSON turns NaN into null, which would make the model's whole sidecar unreadable
    poly: list[FiniteFloat]
    reach: list[FiniteFloat]
    power: list[FiniteFloat]
    drift: list[list[FiniteFloat]]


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


class ArchitectureVariant(BaseModel):
    id: str
    label: str
    default_steps: int
    default_cfg: float
    default_sampler: str | None = None
    defaults: SamplingOptions = Field(default_factory=SamplingOptions)
    caches: list[CacheOptions] = Field(default_factory=list)
    default_files: dict[str, list[str]] = Field(
        default_factory=dict,
        description="Preferred default weight filenames per slot key for this variant",
    )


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
    caches: list[CacheOptions] = Field(
        default_factory=list, description="Supported denoiser cache methods, each with this architecture's defaults"
    )
    variants: list[ArchitectureVariant] = Field(
        default_factory=list, description="Optional model variants (e.g. Base vs Turbo); the first is the default"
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
