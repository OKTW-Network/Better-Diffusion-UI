"""Shared safetensors loading, progress reporting, model instantiation, and state-dict adapters."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Generator, Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from accelerate import init_empty_weights
from diffusers import AutoencoderKLQwenImage
from diffusers.loaders.single_file_utils import convert_wan_vae_to_diffusers
from safetensors import safe_open
from safetensors.torch import _getdtype
from transformers import Qwen2Tokenizer

from .. import models, schemas, settings
from . import quant

log = logging.getLogger(__name__)


@dataclass
class LoadSpec:
    """What every architecture loader gets: resolved files, precision, device and offload, and LoRAs."""

    paths: dict[str, Path]
    tokenizer_dir: Path
    dtype: torch.dtype
    vae_dtype: torch.dtype
    device: str
    offload: schemas.CpuOffloadMode = "off"
    loras: list[tuple[Path, float | None]] = field(default_factory=list)  # (file, fused strength or None)


def _merge_metadata(dst: dict[str, str], src: dict[str, str] | None) -> None:
    if not src:
        return
    for key, val in src.items():
        if key == "_quantization_metadata" and key in dst:
            a, b = json.loads(dst[key]), json.loads(val)
            dst[key] = json.dumps({**a, **b, "layers": {**a.get("layers", {}), **b.get("layers", {})}})
        elif key == "unsloth_metadata" and key in dst:
            a, b = json.loads(dst[key]), json.loads(val)
            fqns = list(dict.fromkeys([*a.get("activation_rotation_fqns", ()), *b.get("activation_rotation_fqns", ())]))
            dst[key] = json.dumps({**a, **b, "activation_rotation_fqns": fqns})
        else:
            dst[key] = val


class _LoadReport:
    """Progress of load_safetensors over every weight file of a model, with the work around the reads as phases."""

    def __init__(
        self,
        paths: Iterable[Path],
        on_status: schemas.OnStatus,
        on_progress: Callable[[float | None], None] | None,
        args: dict[str, str | int],
        cancelled: Callable[[], bool],
        labels: dict[Path, str] | None = None,
    ) -> None:
        self.on_status = on_status
        self.on_progress = on_progress or (lambda _: None)
        self.args = args
        self.cancelled = cancelled
        self.labels = dict(labels) if labels else {}
        self.total = sum(shard.stat().st_size for path in paths for shard in models.shard_paths(path))
        self.done = self.percent = 0

    def check_cancelled(self) -> None:
        if self.cancelled():
            raise InterruptedError("cancelled")

    def read(self, size: int) -> None:
        self.done += size
        if (percent := self.done * 100 // self.total) != self.percent:
            self.percent = percent
            self.on_progress(percent / 100)


_load_report: ContextVar[_LoadReport | None] = ContextVar("load_report", default=None)


@contextmanager
def report_load(
    paths: Iterable[Path],
    on_status: schemas.OnStatus,
    on_progress: Callable[[float | None], None] | None,
    cancelled: Callable[[], bool],
    labels: dict[Path, str] | None = None,
    **args: str | int,
) -> Generator[None]:
    """Report the loaders run in this block; `args` go with the "loading_model" phase."""
    report = _LoadReport(paths, on_status, on_progress, args, cancelled, labels=labels)
    token = _load_report.set(report)
    try:
        yield
    finally:
        _load_report.reset(token)
        if on_progress:
            on_progress(None)


def check_cancelled() -> None:
    """Raise InterruptedError if the surrounding report_load was cancelled."""
    if (report := _load_report.get()) is not None:
        report.check_cancelled()


def report_phase(phase: schemas.Phase, **args: str | int) -> None:
    """Report a loading phase to the surrounding report_load, if any."""
    if (report := _load_report.get()) is None:
        return
    report.check_cancelled()
    if phase != "converting_weights":  # happens between reads; the others start once every file is read
        report.on_progress(None)
    report.on_status(phase, **args)


_READ_THREADS = 16
_READ_PIECE = 32 << 20
# dtypes safe_open reads that safetensors' Python table lacks
_EXTRA_DTYPES = {"F8_E8M0": torch.float8_e8m0fnu, "F4": torch.float4_e2m1fn_x2}


def _read_pieces(path: str, pieces: list[tuple[int, memoryview]], cancelled: Callable[[], bool] | None = None) -> int:
    """Read each (file offset, buffer) piece of `path`; the number of bytes read."""
    with open(path, "rb", buffering=0) as f:
        for offset, view in pieces:
            if cancelled is not None and cancelled():
                raise InterruptedError("cancelled")
            f.seek(offset)
            while view.nbytes:
                if not (got := f.readinto(view)):
                    raise EOFError(f"{path} ends inside its tensor data")
                view = view[got:]
    return sum(view.nbytes for _, view in pieces)


def load_safetensors(path: Path) -> dict[str, Any]:
    """Load one .safetensors file or all shards onto CPU; quantized layers become QuantWeight values."""
    state_dict: dict[str, Any] = {}
    metadata: dict[str, str] = {}
    if not models.component_ready(path):
        raise FileNotFoundError(f"missing .safetensors file or shard in {path}")
    shards = [str(shard) for shard in models.shard_paths(path)]
    report = _load_report.get()
    check_cancelled()
    if report:
        args = report.args
        if (label := report.labels.get(path)) is not None:
            args = {**args, "name": label}
        report.on_status("loading_model", **args)
    if settings.load().fast_safetensors:  # mmap page faults read at queue depth 1
        batches = []
        for shard in shards:
            check_cancelled()
            # rejects bad headers: sizes past the file or the format's limit, offsets out of bounds or off their shape
            with safe_open(shard, "pt", device="cpu") as f:
                _merge_metadata(metadata, f.metadata())
            with open(shard, "rb") as f:
                base = 8 + int.from_bytes(f.read(8), "little")
                header = json.loads(f.read(base - 8))
            header.pop("__metadata__", None)
            pieces = []
            for k, v in header.items():
                start, end = v["data_offsets"]
                data = torch.empty(end - start, dtype=torch.uint8)
                shape = v["shape"]
                if v["dtype"] == "F4":  # the header counts FP4 values; safe_open packs two per byte, as here
                    shape = [*shape[:-1], shape[-1] // 2]
                dtype = _EXTRA_DTYPES.get(v["dtype"]) or _getdtype(v["dtype"])
                state_dict[k] = torch.empty(0, dtype=dtype).set_(data.untyped_storage(), 0, shape)
                view = memoryview(data.numpy())
                pieces += [(base + start + i, view[i : i + _READ_PIECE]) for i in range(0, end - start, _READ_PIECE)]
            pieces.sort(key=lambda piece: piece[0])
            batch: list[tuple[int, memoryview]] = []
            size = 0
            for piece in pieces:
                batch.append(piece)
                size += piece[1].nbytes
                if size >= _READ_PIECE:
                    batches.append((shard, batch))
                    batch, size = [], 0
            if batch:
                batches.append((shard, batch))
        cancelled = report.cancelled if report else None
        pool = ThreadPoolExecutor(_READ_THREADS)
        try:
            futures = [pool.submit(_read_pieces, shard, batch, cancelled) for shard, batch in batches]
            for read in as_completed(futures):
                check_cancelled()
                size = read.result()
                if report:
                    report.read(size)
        finally:
            pool.shutdown(cancel_futures=True)  # a failed read skips the queued rest of the model
    else:
        for shard in shards:  # no progress: mmap reads the data only when a later step touches it
            check_cancelled()
            with safe_open(shard, "pt", device="cpu") as f:
                _merge_metadata(metadata, f.metadata())
                for k in list(f.keys()):
                    check_cancelled()
                    state_dict[k] = f.get_tensor(k)
    check_cancelled()
    return quant.group_quantized_layers(state_dict, metadata)


def strip_any_prefix(key: str, prefixes: tuple[str, ...]) -> str:
    """Strip the first matching prefix from a state-dict key, if any."""
    for prefix in prefixes:
        if key.startswith(prefix):
            return key.removeprefix(prefix)
    return key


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
        bare = strip_any_prefix(key, strip_prefixes)
        for prefix in candidate_prefixes:
            cand = prefix + bare
            if cand in expected_keys:
                adapted[cand] = tensor
                break
    return adapted


def vae_image_channels(sd: dict[str, torch.Tensor]) -> dict[str, int]:
    """Image channels of an AutoencoderKL-style VAE (LDM or diffusers keys, any prefix): 3 for RGB, 4 for RGBA."""

    def dim(suffix: str, axis: int) -> int:
        return next((v.shape[axis] for k, v in sd.items() if k.endswith(suffix)), 3)

    return {"in_channels": dim("encoder.conv_in.weight", 1), "out_channels": dim("decoder.conv_out.weight", 0)}


def adapt_qwen_image_vae_state_dict(raw_sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Normalize a Qwen-Image VAE safetensors dict for AutoencoderKLQwenImage."""
    stripped = {strip_any_prefix(k, ("vae.", "first_stage_model.")): v for k, v in raw_sd.items()}
    if "encoder.down_blocks.0.conv1.weight" in stripped:
        return stripped
    return convert_wan_vae_to_diffusers(stripped)


def load_qwen_image_vae(path: Path, dtype: torch.dtype, label: str) -> AutoencoderKLQwenImage:
    """Load a Qwen-Image VAE; RGBA variants (4 image channels) decode into RGBA images."""
    sd = adapt_qwen_image_vae_state_dict(load_safetensors(path))
    channels = vae_image_channels(sd)["out_channels"]
    return instantiate_and_load(lambda: AutoencoderKLQwenImage(input_channels=channels), sd, dtype, label)


def load_qwen_tokenizer(path: Path) -> Qwen2Tokenizer:
    """A Qwen tokenizer saved as a bare tokenizer.json, which alone does not set the chat EOS."""
    return Qwen2Tokenizer.from_pretrained(str(path), local_files_only=True, eos_token="<|im_end|>", unk_token=None)


def instantiate_and_load(
    model_factory: Callable[[], Any],
    state_dict: dict[str, torch.Tensor] | Callable[[Any], dict[str, torch.Tensor]],
    dtype: torch.dtype,
    label: str,
) -> Any:
    """Instantiate a model on the meta device, load/verify its weights, and cast to dtype."""
    check_cancelled()
    with init_empty_weights():
        model = model_factory()
    sd = state_dict(model) if callable(state_dict) else state_dict
    check_cancelled()
    keep_fp32 = getattr(model, "_keep_in_fp32_modules", None) or ()
    keep = lambda name: any(k in name.split(".") for k in keep_fp32)
    swapped = quant.install_quantized_layers(
        model, sd, lambda name: torch.float32 if keep(name) else dtype, check_cancelled
    )
    check_cancelled()
    unexpected = model.load_state_dict(sd, strict=False, assign=True).unexpected_keys
    check_cancelled()
    # older checkpoints store position_ids, now a non-persistent buffer in transformers
    unexpected = [k for k in unexpected if not k.endswith("position_ids")]
    if unexpected:
        sample = ", ".join(unexpected[:5])
        log.warning("%s weights have %d unused tensor(s), e.g.: %s", label, len(unexpected), sample)
    if hasattr(model, "tie_weights"):
        model.tie_weights()

    missing_meta = [name for name, param in model.named_parameters() if param.device.type == "meta"]
    if missing_meta:
        sample = ", ".join(missing_meta[:5])
        raise ValueError(f"{label} weights missing {len(missing_meta)} parameter(s), e.g.: {sample}")

    # diffusers' ModelMixin.to() warns on every dtype cast, so honor _keep_in_fp32_modules here instead
    converting = False
    for name, tensor in [*model.named_parameters(), *model.named_buffers()]:
        check_cancelled()
        module, _, attr = name.rpartition(".")
        if module in swapped and attr != "bias":
            continue  # quantized storage and its scales stay as loaded
        target = torch.float32 if keep(name) else dtype
        if tensor.is_floating_point() and tensor.dtype != target:
            if not converting:
                converting = True
                report_phase("converting_weights", name=label)
            tensor.data = tensor.data.to(target)
    return model
