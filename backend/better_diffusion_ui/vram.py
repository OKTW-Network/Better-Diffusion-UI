"""Peak VRAM and offloaded RAM a generation needs, from the weight files' headers and the architecture, before anything is loaded.

Counts the tensors alive at once, so it is the same for every GPU vendor; driver, allocator and kernel workspace
overhead come on top. Pure Python: the server process must not import torch.
"""

from __future__ import annotations

import functools
import json
import re
from collections import defaultdict
from collections.abc import Iterable
from math import prod
from pathlib import Path
from typing import Any

import psutil
from pydantic import BaseModel, Field, model_validator

from . import gguf_header, models, schemas
from .architectures import ARCHITECTURES, find_default_source
from .schemas import ModuleWeights, Size
from .settings import SystemSettings

_FLOAT = ("F64", "F32", "F16", "BF16")
_FP8 = ("F8_E4M3", "F8_E5M2")
_PACKED_INT4 = ("nvfp4", "awq_w4a16", "svdquant_w4a4", "convrot_w4a4", "asym_w4a8_int8")
_INT4_SIDES = ("weight_scale_2", "weight_zero", "weight_zeros", "proj_down", "weight_proj_down")
_GGUF = "GGUF"  # stands in for every quantized GGUF type
_MAX_HEADER = 100_000_000  # the format's own limit
# The innermost repeated block of a tensor name: what streaming and sequential offload move at once
_BLOCK_RE = re.compile(
    r"^(?:.*\.)?(?:(?:transformer_blocks|blocks|layers|noise_refiner|context_refiner|resblocks|resnets)\.\d+"
    r"|(?:input_blocks|output_blocks)\.\d+\.0|middle_block\.\d+)(?=\.)"
)
_CHECKPOINT_MODULES = {
    "denoiser": ("model.diffusion_model.", "diffusion_model."),
    "text_encoder": ("conditioner.embedders.0.", "cond_stage_model.transformer.", "text_encoder.", "clip_l."),
    "text_encoder_2": ("conditioner.embedders.1.", "cond_stage_model.model.", "text_encoder_2.", "clip_g."),
    "vae": ("first_stage_model.", "vae."),
}
_STAGES = {
    "encoding": ("text_encoder", "text_encoder_2", "conditioner"),
    "generating": ("denoiser",),
    "finishing": ("vae",),
}
_STREAMING_BLOCKS = 3  # stream_blocks holds at most three

# Activation bytes at 2 bytes per value, counted by running each architecture's modules on the meta device and tracking
# the live tensors. The denoiser's do not depend on its depth, only on pixels: (per pixel, per pixel and extra guidance
# branch, fixed). Anima and Krea 2 run their guidance branches one after another.
_SDXL = (157.5, 157.5, 0)
_ANIMA = (196, 0, 1 << 20)
_KREA2 = (580, 0, 110 << 20)
_Z_IMAGE = (474.5, 474.5, 60 << 20)
_DENOISE: dict[schemas.ArchitectureId, tuple[float, float, int]] = {
    "sdxl": _SDXL,
    "sdxl_split": _SDXL,
    "anima": _ANIMA,
    "anima_3_8b": _ANIMA,
    "moss_image": (467, 51, 16 << 20),
    "krea2": _KREA2,
    "z_image": _Z_IMAGE,
}
# Bytes per pixel, at 2 bytes per value, of the features a denoiser cache keeps for one image and guidance branch: a DiT
# holds its hidden size per 16x16 px token, SDXL 320 channels per 8x8 px latent
_CACHED_FEATURES: dict[schemas.ArchitectureId, float] = {
    "sdxl": 10,
    "sdxl_split": 10,
    "anima": 16,
    "anima_3_8b": 16,
    "moss_image": 24,
    "krea2": 48,
    "z_image": 30,
}
_DECODE_PER_PIXEL: dict[schemas.ArchitectureId, int] = {
    "sdxl": 1536,
    "sdxl_split": 1536,
    "anima": 3269,
    "anima_3_8b": 3269,
    "moss_image": 1153,
    "krea2": 3269,
    "z_image": 1536,
}
_ENCODE: dict[schemas.ArchitectureId, int] = {  # at 512 tokens; CLIP at 77
    "sdxl": 16 << 20,
    "sdxl_split": 16 << 20,
    "anima": 95 << 20,
    "anima_3_8b": 250 << 20,
    "moss_image": 298 << 20,
    "krea2": 196 << 20,
    "z_image": 196 << 20,
}


class VramRequest(BaseModel):
    """The parts of GenerateParams that change memory use; no prompt, which may still be empty."""

    architecture: schemas.ArchitectureId
    components: dict[str, str] = Field(default_factory=dict)
    loras: list[str] = Field(default_factory=list, description="file names")
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    cfg: float
    slg_layers: list[int] | None = None
    slg_scale: float | None = None
    batch_size: int = Field(1, ge=1)
    cache: schemas.CacheOptions | None = None
    settings: SystemSettings | None = Field(
        None, description="system settings to estimate with; null uses the saved settings"
    )

    @model_validator(mode="before")
    @classmethod
    def _migrate_legacy(cls, data: Any) -> Any:
        return schemas.migrate_legacy_architecture(data)


class VramEstimate(BaseModel):
    """Peak VRAM bytes of each job stage; the generation needs the largest."""

    encoding: int
    generating: int
    finishing: int
    ram: int = Field(description="bytes of weights CPU offload keeps in system RAM; 0 when it is off")
    ram_total: int = Field(description="bytes of system RAM installed")


def _module(arch: str, slot: str, key: str) -> str | None:
    """The module a tensor is loaded into; None if the loader drops it."""
    if slot == "checkpoint":
        return next((name for name, prefixes in _CHECKPOINT_MODULES.items() if key.startswith(prefixes)), None)
    if slot == "diffusion_model":
        if key.startswith(("text_encoders.", "vae.")):  # all-in-one checkpoints
            return None
        # Anima 3.8B runs its adapter inside the transformer
        adapter = arch == "anima" and {"llm_adapter", "text_conditioner"} & set(key.split(".")[:3])
        return "conditioner" if adapter else "denoiser"
    if slot.startswith("text_encoder") and {"visual", "lm_head"} & set(key.split(".")[:3]):
        return None
    return slot


def _keeps_fp8(arch: str, module: str, key: str, header: dict[str, Any], quantized: dict[str, str]) -> bool:
    """Whether an FP8 tensor stays FP8 in memory; the loaders cast most unscaled ones to the compute dtype."""
    layer = key.removesuffix(".weight")
    return (
        key.endswith("._weight_qdata")
        or layer in quantized
        or any(f"{layer}.{side}" in header for side in ("weight_scale", "scale_weight", "comfy_quant"))
        or (arch.startswith(("krea2", "z_image")) and module == "denoiser")
        or (arch == "anima_3_8b" and module == "text_encoder_2")
    )


def summarize(arch: str, slot: str, headers: Iterable[dict[str, Any]]) -> dict[str, ModuleWeights]:
    """Sizes of each module in a component, from the header of every shard."""
    tensors: dict[str, Any] = {}
    quantized: dict[str, str] = {}
    for header in headers:
        tensors.update(header)
        if raw := (tensors.pop("__metadata__", None) or {}).get("_quantization_metadata"):
            quantized.update({k: v.get("format", "") for k, v in json.loads(raw)["layers"].items()})
    layers: dict[str, dict[str | None, dict[str, list[int]]]] = defaultdict(lambda: defaultdict(dict))
    quant_layer: dict[str, int] = defaultdict(int)
    gguf_layer: dict[str, int] = defaultdict(int)
    for key, info in tensors.items():
        if (module := _module(arch, slot, key)) is None:
            continue
        dtype, numel = info["dtype"], prod(info["shape"])
        start, end = info["data_offsets"]
        dense = dtype in _FLOAT or (dtype in _FP8 and not _keeps_fp8(arch, module, key, tensors, quantized))
        ndim = len(info["shape"])
        if not dense and ndim in (2, 4) and (dtype in ("I8", *_FP8) or (dtype == "U8" and key.endswith(".weight"))):
            layer = key.removesuffix(".weight")
            int4 = (
                ndim == 4 or quantized.get(layer) in _PACKED_INT4 or any(f"{layer}.{s}" in tensors for s in _INT4_SIDES)
            )
            quant_layer[module] = max(quant_layer[module], 2 * numel if int4 else numel)
        if dtype == _GGUF:
            gguf_layer[module] = max(gguf_layer[module], numel)
        block = m.group() if (m := _BLOCK_RE.match(key)) else None
        size = layers[module][block].setdefault(key.rpartition(".")[0], [0, 0])
        size[0 if dense else 1] += numel if dense else end - start

    def add(sizes: Iterable[Iterable[int]]) -> Size:
        return Size(*(sum(part) for part in zip((0, 0), *sizes)))

    def largest(sizes: Iterable[Size]) -> Size:
        return max(sizes, key=lambda s: s.bytes(2), default=Size(0))

    out = {}
    for module, blocks in layers.items():
        totals = {block: add(sizes.values()) for block, sizes in blocks.items()}
        out[module] = ModuleWeights(
            total=add(totals.values()),
            rest=totals.pop(None, Size(0)),
            block=largest(totals.values()),
            leaf=largest(Size(*size) for sizes in blocks.values() for size in sizes.values()),
            quant_layer=quant_layer[module],
            gguf_layer=gguf_layer[module],
        )
    return out


def _read_gguf_header(path: Path) -> dict[str, Any]:
    """The tensors of a .gguf file in the layout of a safetensors header."""
    header = {}
    for t in gguf_header.read(path)[1]:
        # only linear layers stay quantized; embeddings and convolutions load as dense weights
        dense = t.kind.name in _FLOAT or len(t.shape) != 2 or t.name.endswith(("embed_tokens.weight", ".embed.weight"))
        dtype = "BF16" if dense else _GGUF
        header[t.name] = {"dtype": dtype, "shape": t.shape, "data_offsets": (t.offset, t.offset + t.size)}
    return header


def _read_header(path: Path) -> dict[str, Any]:
    if path.suffix.lower() == ".gguf":
        return _read_gguf_header(path)
    with open(path, "rb") as f:
        size = int.from_bytes(f.read(8), "little")
        if size > _MAX_HEADER:
            raise ValueError(f"{path} is not a safetensors file")
        return json.loads(f.read(size))


@functools.lru_cache(maxsize=64)
def _summarize_files(arch: str, slot: str, files: tuple[tuple[Path, int, int], ...]) -> dict[str, ModuleWeights]:
    return summarize(arch, slot, [_read_header(path) for path, _, _ in files])


def _weights(arch: schemas.ArchitectureId, slot: str, path: Path) -> dict[str, ModuleWeights]:
    if not models.component_ready(path):  # resolve_components only lets a default through that is not downloaded yet
        return find_default_source(arch, slot, path.name).weights
    stats = [(shard, shard.stat()) for shard in models.shard_paths(path)]
    return _summarize_files(arch, slot, tuple((shard, st.st_size, st.st_mtime_ns) for shard, st in stats))


def _branches(p: VramRequest) -> int:
    """Guidance branches the denoiser evaluates per step, at once or one after another."""
    guided = p.cfg != 1 if ARCHITECTURES[p.architecture].negative_guides_below_one else p.cfg > 1
    return 1 + guided + bool(p.architecture == "moss_image" and p.slg_layers and p.slg_scale)


def _cached_copies(cache: schemas.CacheOptions | None) -> int:
    """Past steps whose features the denoiser cache keeps on the GPU."""
    match cache:
        case None | schemas.SpecKCastCache():  # SpecKCast forecasts the latents, which are tiny
            return 0
        case schemas.TaylorSeerCache() | schemas.HiCacheCache() | schemas.SeaCache():
            return cache.order + 1
        case schemas.SpectrumCache():
            return cache.degree + 4
        case schemas.DeepCacheCache(branch=2):  # its features have twice the channels
            return 2
        case _:
            return 1


def _resident(m: ModuleWeights, offload: schemas.CpuOffloadMode, width: int) -> int:
    """Weight bytes a running module holds on the GPU."""
    if offload == "streaming":  # what is outside the blocks stays for the whole call, e.g. an LLM's token embedding
        return min(m.total.bytes(width), m.rest.bytes(width) + _STREAMING_BLOCKS * m.block.bytes(width))
    if offload == "sequential":
        return max(m.block.bytes(width), m.leaf.bytes(width))
    return m.total.bytes(width)


def estimate(p: VramRequest, s: SystemSettings) -> VramEstimate:
    """Raises ValueError or OSError when a component is missing or unreadable."""
    arch = p.architecture
    paths = models.resolve_components(arch, p.components, allow_missing_defaults=True)
    weights: dict[str, ModuleWeights] = {}
    for slot, path in paths.items():
        weights |= _weights(arch, slot, path)  # a separate VAE comes after the checkpoint and replaces its own
    if "denoiser" not in weights:
        raise ValueError("no diffusion model weights found")

    compute = 4 if s.compute_dtype == "fp32" else 2
    # diffusers decodes an fp16 SDXL VAE in fp32
    vae = 4 if s.vae_dtype == "fp32" or (s.vae_dtype == "fp16" and arch.startswith("sdxl")) else 2
    width = lambda module: vae if module == "vae" else compute

    denoiser = weights["denoiser"]
    if not s.lora_fuse or denoiser.total.stored:  # fused deltas disappear into dense weights only
        # shortcut: counts a LoRA's text encoder part as the denoiser's too; split it if such LoRAs get large
        lora = sum(
            m.total.dense for file in p.loras for m in _weights(arch, "lora", models.resolve_lora(arch, file)).values()
        )
        weights["denoiser"] = denoiser._replace(total=Size(denoiser.total.dense + lora, denoiser.total.stored))

    pixels = p.width * p.height
    per_pixel, per_branch, fixed = _DENOISE[arch]
    tile = s.vae_tile_size if s.vae_tiling else max(p.width, p.height)
    generating_px = (
        (per_pixel + per_branch * (_branches(p) * p.batch_size - 1)) * pixels + fixed
        if arch == "moss_image"
        else ((per_pixel + per_branch * (_branches(p) - 1)) * pixels + fixed) * p.batch_size
    )
    generating_px += _cached_copies(p.cache) * _CACHED_FEATURES[arch] * pixels * _branches(p) * p.batch_size
    rgb = 3 * pixels * vae
    tile_decode = _DECODE_PER_PIXEL[arch] * min(tile, p.width) * min(tile, p.height) * vae // 2
    activations = {
        "encoding": _ENCODE[arch] * compute // 2,
        "generating": int(generating_px) * compute // 2,
        "finishing": max(tile_decode + (p.batch_size - 1) * rgb, 2 * p.batch_size * rgb)
        if p.batch_size > 1
        else tile_decode,
    }
    everything = sum(m.total.bytes(width(name)) for name, m in weights.items())
    # shortcut: with fast_safetensors off, model and sequential offload leave unconverted weights in the file cache, which
    # the OS can reclaim; subtract those if users pick that setting to save RAM
    ram = 0 if s.cpu_offload == "off" else everything
    peaks = {}
    for stage, names in _STAGES.items():
        active = [name for name in names if name in weights]
        resident = [_resident(weights[name], s.cpu_offload, width(name)) for name in active]
        held = everything if s.cpu_offload == "off" else max(resident, default=0)
        # A quantized layer is rebuilt in fp32 and scaled, two dense copies, unless it multiplies as INT8 / FP8; GGUF
        # layers never do
        rebuilt = [weights[n].quant_layer for n in active if not (n == "denoiser" and s.quant_matmul)]
        rebuilt += [weights[n].gguf_layer for n in active]
        peaks[stage] = held + activations[stage] + 8 * max(rebuilt, default=0)
    return VramEstimate(**peaks, ram=ram, ram_total=psutil.virtual_memory().total)
