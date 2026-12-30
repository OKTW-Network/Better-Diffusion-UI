"""Shared safetensors and GGUF loading, progress reporting, model instantiation, and state-dict adapters."""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable, Generator, Iterable
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO

import torch
import torch.nn.functional as F
from accelerate import init_empty_weights
from diffusers import AutoencoderKL, AutoencoderKLQwenImage
from diffusers.loaders.single_file_utils import convert_ldm_vae_checkpoint, convert_wan_vae_to_diffusers
from diffusers.models.autoencoders.autoencoder_kl_qwenimage import QwenImageCausalConv3d
from gguf import GGMLQuantizationType
from safetensors import safe_open
from safetensors.torch import _getdtype
from transformers import Qwen2Tokenizer

from .. import gguf_header, models, schemas, settings
from . import gguf_blocks, quant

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


OnHash = Callable[[Path, str, int, int], None]  # (model, SHA-256, file size, file mtime in ns)


class _LoadReport:
    """Progress of load_weights over every weight file of a model, with the work around the reads as phases."""

    def __init__(
        self,
        paths: Iterable[Path],
        on_status: schemas.OnStatus,
        on_progress: Callable[[float | None], None] | None,
        args: dict[str, str | int],
        cancelled: Callable[[], bool],
        components: dict[Path, str] | None = None,
        unhashed: dict[Path, Path] | None = None,
        on_hash: OnHash | None = None,
    ) -> None:
        self.on_status = on_status
        self.on_progress = on_progress or (lambda _: None)
        self.args = args
        self.cancelled = cancelled
        self.components = dict(components) if components else {}
        self.unhashed = unhashed or {}
        self.on_hash = on_hash or (lambda *_: None)
        self.hasher: _FileHash | None = None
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
    components: dict[Path, str] | None = None,
    unhashed: dict[Path, Path] | None = None,
    on_hash: OnHash | None = None,
    **args: str | int,
) -> Generator[None]:
    """Report the loaders run in this block; `args` go with the "loading_model" phase.

    `unhashed` maps each weight file to hash while it loads to the model `on_hash` gets with the result.
    """
    report = _LoadReport(paths, on_status, on_progress, args, cancelled, components, unhashed, on_hash)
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
_GGUF_DTYPES = {
    GGMLQuantizationType.F32: torch.float32,
    GGMLQuantizationType.F16: torch.float16,
    GGMLQuantizationType.BF16: torch.bfloat16,
}


class _FileHash:
    """SHA-256 of a file, from the buffers its loader filled in file order; bytes in no buffer are read here."""

    def __init__(self, file: BinaryIO, on_read: Callable[[int], None] | None) -> None:
        self.file = file
        self.on_read = on_read
        self.digest = hashlib.sha256()
        self.at = 0

    def add(self, offset: int, view: memoryview) -> None:
        self.read_to(offset)
        rest = view[self.at - offset :]  # tensors in a GGUF file may overlap
        self.digest.update(rest)
        self.at += rest.nbytes

    def read_to(self, end: int) -> None:
        self.file.seek(self.at)
        while self.at < end:
            check_cancelled()
            if not (data := self.file.read(min(_READ_PIECE, end - self.at))):
                raise EOFError(f"{self.file.name} got shorter while it was read")
            self.digest.update(data)
            self.at += len(data)
            if self.on_read:
                self.on_read(len(data))


@contextmanager
def hashing(path: Path, *, progress: bool = False) -> Generator[None]:
    """Hash the file loaded in this block, if the surrounding report_load asks for it."""
    report = _load_report.get()
    if report is None or (model := report.unhashed.get(path)) is None:
        yield
        return
    st = path.stat()
    with open(path, "rb") as f:
        report.hasher = hasher = _FileHash(f, report.read if progress else None)
        try:
            yield
        finally:
            report.hasher = None
        hasher.read_to(st.st_size)
    report.on_hash(model, hasher.digest.hexdigest().upper(), st.st_size, st.st_mtime_ns)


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


def _read_all(files: Iterable[tuple[str, list[tuple[int, memoryview]]]]) -> None:
    """Fill the (file offset, buffer) pairs of each file with parallel reads."""
    batches = []
    for path, buffers in files:
        pieces = [(at + i, view[i : i + _READ_PIECE]) for at, view in buffers for i in range(0, len(view), _READ_PIECE)]
        pieces.sort(key=lambda piece: piece[0])
        batch: list[tuple[int, memoryview]] = []
        size = 0
        for piece in pieces:
            batch.append(piece)
            size += piece[1].nbytes
            if size >= _READ_PIECE:
                batches.append((path, batch))
                batch, size = [], 0
        if batch:
            batches.append((path, batch))
    report = _load_report.get()
    cancelled = report.cancelled if report else None
    pool = ThreadPoolExecutor(_READ_THREADS)
    try:
        futures = [pool.submit(_read_pieces, path, batch, cancelled) for path, batch in batches]
        for (_, batch), read in zip(batches, futures):  # in file order, which the hash needs
            check_cancelled()
            size = read.result()
            if report:
                if report.hasher:
                    for offset, view in batch:
                        report.hasher.add(offset, view)
                report.read(size)
    finally:
        pool.shutdown(cancel_futures=True)  # a failed read skips the queued rest of the model


def _undo_qwen35_conversion(sd: dict[str, torch.Tensor], fields: dict[str, Any]) -> torch.Tensor:
    """Undo llama.cpp's changes to Qwen3.5's values and row order; returns the column order out_proj still needs.

    Its conversion/qwen.py interleaves the V heads of the K heads, adds 1 to the norms, and stores A_log as -exp(A_log).
    """
    k_heads, head_dim = fields["qwen35.ssm.group_count"], fields["qwen35.ssm.state_size"]
    v_heads = fields["qwen35.ssm.inner_size"] // head_dim
    heads = torch.arange(v_heads).view(-1, k_heads).T.flatten()
    rows = (heads[:, None] * head_dim + torch.arange(head_dim)).flatten()
    for key, tensor in sd.items():
        module, _, name = key.rpartition("linear_attn.")
        if not module:
            if key.endswith("norm.weight"):
                sd[key] = tensor - 1
        elif name in ("in_proj_qkv.weight", "conv1d.weight"):
            qk = len(tensor) - len(rows)
            tensor = torch.cat((tensor[:qk], tensor[qk:][rows]))
            sd[key] = tensor.unsqueeze(1) if name == "conv1d.weight" else tensor
        elif name == "in_proj_z.weight":
            sd[key] = tensor[rows]
        elif name in ("in_proj_a.weight", "in_proj_b.weight", "dt_bias"):
            sd[key] = tensor[heads]
        elif name == "A_log":
            sd[key] = (-tensor[heads]).log()
    return rows


def _load_gguf(path: Path) -> dict[str, Any]:
    """Load a .gguf file onto CPU; quantized weights become QuantWeight values."""
    fields, tensors = gguf_header.read(path)
    for t in tensors:
        if t.kind not in _GGUF_DTYPES and t.kind not in gguf_blocks.DECODERS:
            raise ValueError(f"{path.name}: unsupported GGUF quantization {t.kind.name} in {t.name}")
    if settings.load().fast_safetensors:
        raw = [torch.empty(t.size, dtype=torch.uint8) for t in tensors]
        _read_all([(str(path), [(t.offset, memoryview(data.numpy())) for t, data in zip(tensors, raw)])])
    else:
        mapped = torch.from_file(str(path), size=path.stat().st_size, dtype=torch.uint8)
        raw = [mapped[t.offset : t.offset + t.size] for t in tensors]
    sd: dict[str, Any] = {}
    for t, data in zip(tensors, raw):
        dtype = _GGUF_DTYPES.get(t.kind)
        sd[t.name] = data.view(dtype).view(t.shape) if dtype else data.view(*t.stored[:-1], -1)
    columns = _undo_qwen35_conversion(sd, fields) if fields.get("general.architecture") == "qwen35" else None
    for t in tensors:
        reorder = columns is not None and t.name.endswith("linear_attn.out_proj.weight")
        if t.kind in _GGUF_DTYPES:
            if reorder:
                sd[t.name] = sd[t.name][:, columns]
            continue
        # int: torch.compile ignores a changed enum, and would run another type's decoder on blocks of the same size
        conf = {"format": "gguf", "kind": int(t.kind), "reshaped": t.shape if t.shape != t.stored else None}
        # clone: streaming repoints a buffer's .data at the next layer's unfinished copy, so layers must not share one
        parts = {"weight": sd[t.name]} | ({"weight_columns": columns.clone()} if reorder else {})
        if t.kind in gguf_blocks.CODEBOOK_KINDS:
            parts["weight_codebook"] = torch.tensor(gguf_blocks.IQ4_CODEBOOK, dtype=torch.float32)
        weight = quant.QuantWeight(t.name.removesuffix(".weight"), conf, parts)
        sd[t.name] = weight if t.name.endswith(".weight") else weight.dequantize()
    check_cancelled()
    return sd


def load_weights(path: Path) -> dict[str, Any]:
    """Load one .safetensors or .gguf file or all shards onto CPU; quantized layers become QuantWeight values."""
    if not models.component_ready(path):
        raise FileNotFoundError(f"missing model file or shard in {path}")
    report = _load_report.get()
    check_cancelled()
    if report:
        args = report.args
        if (component := report.components.get(path)) is not None:
            args = {**args, "component": component}
        report.on_status("loading_model", **args)
    with hashing(path, progress=True):
        return _load_gguf(path) if path.suffix.lower() == ".gguf" else _load_safetensors(path)


def _load_safetensors(path: Path) -> dict[str, Any]:
    state_dict: dict[str, Any] = {}
    metadata: dict[str, str] = {}
    shards = [str(shard) for shard in models.shard_paths(path)]
    if settings.load().fast_safetensors:  # mmap page faults read at queue depth 1
        files = []
        for shard in shards:
            check_cancelled()
            # rejects bad headers: sizes past the file or the format's limit, offsets out of bounds or off their shape
            with safe_open(shard, "pt", device="cpu") as f:
                _merge_metadata(metadata, f.metadata())
            with open(shard, "rb") as f:
                base = 8 + int.from_bytes(f.read(8), "little")
                header = json.loads(f.read(base - 8))
            header.pop("__metadata__", None)
            buffers = []
            for k, v in header.items():
                start, end = v["data_offsets"]
                data = torch.empty(end - start, dtype=torch.uint8)
                shape = v["shape"]
                if v["dtype"] == "F4":  # the header counts FP4 values; safe_open packs two per byte, as here
                    shape = [*shape[:-1], shape[-1] // 2]
                dtype = _EXTRA_DTYPES.get(v["dtype"]) or _getdtype(v["dtype"])
                state_dict[k] = torch.empty(0, dtype=dtype).set_(data.untyped_storage(), 0, shape)
                buffers.append((base + start, memoryview(data.numpy())))
            files.append((shard, buffers))
        _read_all(files)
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


def load_autoencoder_kl(
    raw_sd: dict[str, torch.Tensor], dtype: torch.dtype, label: str, **config: Any
) -> AutoencoderKL:
    """Load an SDXL or FLUX.1 VAE from LDM or diffusers keys; `config` holds the values the two differ in."""
    is_diffusers = "encoder.down_blocks.0.resnets.0.conv1.weight" in raw_sd
    return instantiate_and_load(
        lambda: AutoencoderKL(
            down_block_types=("DownEncoderBlock2D",) * 4,
            up_block_types=("UpDecoderBlock2D",) * 4,
            block_out_channels=(128, 256, 512, 512),
            layers_per_block=2,
            sample_size=1024,
            **vae_image_channels(raw_sd),
            **config,
        ),
        lambda m: raw_sd if is_diffusers else convert_ldm_vae_checkpoint(raw_sd, m.config),
        dtype,
        label,
        component="vae",
    )


def adapt_qwen_image_vae_state_dict(raw_sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Normalize a Qwen-Image VAE safetensors dict for AutoencoderKLQwenImage."""
    stripped = {strip_any_prefix(k, ("vae.", "first_stage_model.")): v for k, v in raw_sd.items()}
    if "encoder.down_blocks.0.conv1.weight" in stripped:
        return stripped
    return convert_wan_vae_to_diffusers(stripped)


_orig_causal_conv3d = QwenImageCausalConv3d.forward


def _causal_conv3d(self: QwenImageCausalConv3d, x: torch.Tensor, cache_x: torch.Tensor | None = None) -> torch.Tensor:
    """diffusers' causal convolution, in 2D for images: before a lone frame there is only zero padding."""
    if x.shape[2] != 1 or cache_x is not None:
        return _orig_causal_conv3d(self, x, cache_x)
    padding = (self._padding[2], self._padding[0])
    return F.conv2d(x.squeeze(2), self.weight[:, :, -1], self.bias, self.stride[1:], padding).unsqueeze(2)


QwenImageCausalConv3d.forward = _causal_conv3d


def load_qwen_image_vae(path: Path, dtype: torch.dtype, label: str) -> AutoencoderKLQwenImage:
    """Load a Qwen-Image VAE; RGBA variants (4 image channels) decode into RGBA images."""
    sd = adapt_qwen_image_vae_state_dict(load_weights(path))
    channels = vae_image_channels(sd)["out_channels"]
    return instantiate_and_load(
        lambda: AutoencoderKLQwenImage(input_channels=channels), sd, dtype, label, component="vae"
    )


def load_qwen_tokenizer(path: Path) -> Qwen2Tokenizer:
    """A Qwen tokenizer saved as a bare tokenizer.json, which alone does not set the chat EOS."""
    return Qwen2Tokenizer.from_pretrained(str(path), local_files_only=True, eos_token="<|im_end|>", unk_token=None)


def instantiate_and_load(
    model_factory: Callable[[], Any],
    state_dict: dict[str, torch.Tensor] | Callable[[Any], dict[str, torch.Tensor]],
    dtype: torch.dtype,
    label: str,
    *,
    component: schemas.ComponentCode | None = None,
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
    del sd, state_dict  # so that the cast below frees each source tensor instead of keeping both copies in RAM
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
                report_phase("converting_weights", **({"component": component} if component else {}))
            tensor.data = tensor.data.to(target)
    return model
