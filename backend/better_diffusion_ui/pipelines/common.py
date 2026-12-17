"""Shared state-dict loading, offload, tiling, compile, and step-tracking utilities."""

from __future__ import annotations

import json
import logging
import sys
import time
import weakref
from collections.abc import Callable, Generator, Iterable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, as_completed, wait
from contextlib import contextmanager
from contextvars import ContextVar
from functools import partial, wraps
from pathlib import Path
from typing import Any, Protocol

import accelerate
import torch
from accelerate import init_empty_weights
from accelerate.hooks import CpuOffload
from diffusers import AutoencoderKLQwenImage
from diffusers.hooks import apply_group_offloading
from diffusers.loaders.single_file_utils import convert_wan_vae_to_diffusers
from diffusers.utils.torch_utils import randn_tensor as _orig_randn_tensor
from PIL import Image
from safetensors import safe_open
from safetensors.torch import _getdtype
from transformers import Qwen2Tokenizer

from .. import models, settings
from . import quant

log = logging.getLogger(__name__)
_STREAMED: weakref.WeakSet[torch.nn.Module] = weakref.WeakSet()  # blocks offloaded by stream_blocks
_STREAM_RESETTERS: weakref.WeakKeyDictionary[torch.nn.Module, Callable[[], None]] = weakref.WeakKeyDictionary()


class PipelineRunner(Protocol):
    """Common interface implemented by all architecture pipeline runners."""

    pipe: Any
    device: str

    def generate(
        self,
        p: Any,
        on_step: Callable[[int], None],
        cancelled: Callable[[], bool],
        on_status: models.OnStatus | None = None,
        on_total_steps: Callable[[int], None] | None = None,
        on_latents: Callable[[torch.Tensor], None] | None = None,
        rng_device: str | None = None,
    ) -> tuple[Image.Image, str]: ...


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
        on_status: models.OnStatus,
        on_progress: Callable[[float | None], None] | None,
        args: dict[str, str | int],
    ) -> None:
        self.on_status = on_status
        self.on_progress = on_progress or (lambda _: None)
        self.args = args
        self.total = sum(shard.stat().st_size for path in paths for shard in models.shard_paths(path))
        self.done = self.percent = 0

    def read(self, size: int) -> None:
        self.done += size
        if (percent := self.done * 100 // self.total) != self.percent:
            self.percent = percent
            self.on_progress(percent / 100)


_load_report: ContextVar[_LoadReport | None] = ContextVar("load_report", default=None)


@contextmanager
def report_load(
    paths: Iterable[Path],
    on_status: models.OnStatus | None,
    on_progress: Callable[[float | None], None] | None,
    **args: str | int,
) -> Generator[None]:
    """Report the loaders run in this block; `args` go with the "loading_model" phase."""
    token = _load_report.set(_LoadReport(paths, on_status, on_progress, args) if on_status else None)
    try:
        yield
    finally:
        _load_report.reset(token)
        if on_progress:
            on_progress(None)


def report_phase(phase: models.Phase) -> None:
    """Report a loading phase to the surrounding report_load, if any."""
    if (report := _load_report.get()) is None:
        return
    if phase != "converting_weights":  # happens between reads; the others start once every file is read
        report.on_progress(None)
    report.on_status(phase)


_READ_THREADS = 16
_READ_PIECE = 32 << 20
# dtypes safe_open reads that safetensors' Python table lacks
_EXTRA_DTYPES = {"F8_E8M0": torch.float8_e8m0fnu, "F4": torch.float4_e2m1fn_x2}


def _read_pieces(path: str, pieces: list[tuple[int, memoryview]]) -> int:
    """Read each (file offset, buffer) piece of `path`; the number of bytes read."""
    with open(path, "rb", buffering=0) as f:
        for offset, view in pieces:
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
    if report := _load_report.get():
        report.on_status("loading_model", **report.args)
    if settings.load().fast_safetensors:  # mmap page faults read at queue depth 1
        batches = []
        for shard in shards:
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
        pool = ThreadPoolExecutor(_READ_THREADS)
        try:
            for read in as_completed([pool.submit(_read_pieces, *batch) for batch in batches]):
                size = read.result()
                if report:
                    report.read(size)
        finally:
            pool.shutdown(cancel_futures=True)  # a failed read skips the queued rest of the model
    else:
        for shard in shards:  # no progress: mmap reads the data only when a later step touches it
            with safe_open(shard, "pt", device="cpu") as f:
                _merge_metadata(metadata, f.metadata())
                state_dict.update({k: f.get_tensor(k) for k in f.keys()})  # noqa: SIM118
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
    with init_empty_weights():
        model = model_factory()
    sd = state_dict(model) if callable(state_dict) else state_dict
    keep_fp32 = getattr(model, "_keep_in_fp32_modules", None) or ()
    keep = lambda name: any(k in name.split(".") for k in keep_fp32)
    swapped = quant.install_quantized_layers(model, sd, lambda name: torch.float32 if keep(name) else dtype)
    unexpected = model.load_state_dict(sd, strict=False, assign=True).unexpected_keys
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
        module, _, attr = name.rpartition(".")
        if module in swapped and attr != "bias":
            continue  # quantized storage and its scales stay as loaded
        target = torch.float32 if keep(name) else dtype
        if tensor.is_floating_point() and tensor.dtype != target:
            if not converting:
                converting = True
                report_phase("converting_weights")
            tensor.data = tensor.data.to(target)
    return model


class _MmapOffload(CpuOffload):
    """Model offload that puts mmap-loaded weights back instead of copying them from the GPU into private RAM."""

    cpu_weights: dict[torch.nn.Parameter, torch.Tensor] | None = None

    @torch.compiler.disable
    def pre_forward(self, module: torch.nn.Module, *args: Any, **kwargs: Any) -> Any:
        if self.cpu_weights is None and not settings.load().fast_safetensors:
            self.cpu_weights = {p: p.data for p in module.parameters() if p.device.type == "cpu"}
        return super().pre_forward(module, *args, **kwargs)

    def init_hook(self, module: torch.nn.Module) -> torch.nn.Module:
        for p, cpu in (self.cpu_weights or {}).items():
            if p.dtype == cpu.dtype:  # diffusers casts an fp16 SDXL VAE while it is on the GPU
                p.data = cpu
        self.cpu_weights = None
        return super().init_hook(module)

    def detach_hook(self, module: torch.nn.Module) -> torch.nn.Module:
        return self.init_hook(module)  # diffusers removes the hooks before it moves the pipeline to the CPU


accelerate.big_modeling.CpuOffload = _MmapOffload  # what cpu_offload_with_hook creates, for diffusers too


def apply_diffusion_pipeline_offload(
    pipe: Any, device: str, offload: models.CpuOffloadMode, streamed: Sequence[torch.nn.Module] = ()
) -> None:
    """Configure CPU offload or move a standard DiffusionPipeline onto the execution device.

    Under sequential or group offload, `streamed` (in execution order) goes through stream_blocks instead.
    """
    if offload != "off":
        report_phase("setting_up_offload")
    if offload == "model" and hasattr(pipe, "enable_model_cpu_offload"):
        pipe.enable_model_cpu_offload(device=device)
    elif offload == "sequential" and hasattr(pipe, "enable_sequential_cpu_offload"):
        with _detached(pipe.components.values(), streamed):
            pipe.enable_sequential_cpu_offload(device=device)
        stream_blocks(streamed, torch.device(device), prefetch=False)
    elif offload == "group":
        apply_group_offload(pipe, torch.device(device), streamed)
    else:
        pipe.to(device)


@contextmanager
def _detached(roots: Iterable[Any], modules: Sequence[torch.nn.Module]) -> Generator[None]:
    """Detach `modules` from their parents under `roots` for the block, so offload hooks skip them."""
    ids = {id(m) for m in modules}
    saved = [
        (parent, parent._modules)
        for root in roots
        if isinstance(root, torch.nn.Module)
        for parent in root.modules()
        if any(id(child) in ids for child in parent._modules.values())
    ]
    for parent, children in saved:
        parent._modules = {name: child for name, child in children.items() if id(child) not in ids}
    try:
        yield
    finally:
        for parent, children in saved:
            parent._modules = children  # the original dict, so a ModuleList keeps its order


def pin_packed(tensors: Iterable[torch.Tensor], chunk: int = 1 << 28) -> None:
    """Move tensors in place into shared pinned buffers, each into the first buffer with room left.

    torch's pinned allocator rounds every allocation up to a power of two (SDXL's 6.5 GB of weights pinned one by one
    take 8.6 GB), so the buffers are power-of-two sized themselves and later tensors fill their tails. Input order is
    kept, so the loaded storage each tensor came from is freed as soon as its last tensor moves.
    """
    tensors = [t for t in tensors if t.nbytes]
    remaining = sum(t.nbytes + 511 for t in tensors)
    buffers: list[list] = []  # [buffer, used bytes]
    for t in tensors:
        n = t.nbytes
        slot = next((b for b in buffers if b[1] + n <= b[0].numel()), None)
        if slot is None:
            size = max(1 << (n - 1).bit_length(), min(chunk, 1 << (remaining - 1).bit_length()))
            slot = [torch.empty(size, dtype=torch.uint8, pin_memory=True), 0]
            buffers.append(slot)
        buf, off = slot
        view = buf[off : off + n].view(t.dtype).view(t.shape)
        view.copy_(t.data)
        if t._base is None:
            t.data = view
        else:  # .data = keeps a view's _base alive
            torch.utils.swap_tensors(t, view)
        slot[1] = (off + n + 511) & ~511
        remaining -= n + 511


def apply_group_offload(pipe: Any, device: torch.device, streamed: Sequence[torch.nn.Module] = ()) -> None:
    """Per-layer offload from pinned RAM, prefetching the next layer on a side stream while this one runs.

    `streamed` (in execution order) goes through stream_blocks instead: leaf_level lets the CPU queue copies of
    most of a model ahead, filling VRAM.
    """
    with _detached(pipe.components.values(), streamed):
        for name, mod in pipe.components.items():
            if not isinstance(mod, torch.nn.Module):
                continue
            if name == "vae" and mod.dtype == torch.float16 and getattr(mod.config, "force_upcast", False):
                mod.to(device)  # SDXL upcasts it via .to(dtype), but group offload would onload its stale fp16 copy
                continue
            pin_packed([*mod.parameters(), *mod.buffers()])  # diffusers' pin_memory() then keeps these as they are
            if name.startswith("text_encoder") and isinstance(getattr(mod, "layers", None), torch.nn.ModuleList):
                # per decoder layer, since Qwen3.5's linear attention reads conv1d.weight without calling conv1d
                apply_group_offloading(
                    mod,
                    device,
                    offload_type="block_level",
                    num_blocks_per_group=1,
                    use_stream=True,
                    record_stream=True,
                )
            else:
                # leaf_level, since block_level only splits top-level ModuleLists and keeps CLIP / VAE whole
                apply_group_offloading(mod, device, offload_type="leaf_level", use_stream=True, record_stream=True)
    stream_blocks(streamed, device)


def stream_blocks(blocks: Sequence[torch.nn.Module], device: torch.device, prefetch: bool = True) -> None:
    """Offload each block whole to RAM, copying block i + 1 in on a side stream while block i runs.

    `blocks` is in execution order. Weights stay on the GPU for the block's whole call, so a model that runs
    every guidance branch through a block in one call loads them once per step instead of once per branch
    (leaf_level reloads per call). Block i + 1 is queued once block i is copied and the GPU has finished block
    i - 2, bounding VRAM to three blocks (two when the copies are slower than compute) where leaf_level lets the
    CPU queue copies of most of the model ahead. The CPU waits for each copy; having the compute stream wait on the
    copy stream instead measured no faster. One copy stream, since the caching
    allocator reuses memory only per stream. Without prefetch, each block is copied in on the compute stream right
    before it runs, holding one block, from unpinned RAM: pinning would lock the whole model in RAM. The same wait
    still applies, since XPU holds a pinned copy of every queued block until the GPU has run it.
    """
    if not blocks:
        return
    _STREAMED.update(blocks)
    backend = torch.get_device_module(device)
    copy_stream = backend.Stream(device) if prefetch else None
    if prefetch:
        pin_packed(t for block in blocks for t in (*block.parameters(), *block.buffers()))
    offloaded = [{t: t.data for t in (*block.parameters(), *block.buffers())} for block in blocks]
    loaded: set[int] = set()
    finished: list[torch.Event] = []

    def onload(index: int) -> None:
        compute = backend.current_stream()
        with backend.stream(copy_stream if prefetch else compute):
            for tensor, cpu in offloaded[index].items():
                tensor.data = cpu.to(device, non_blocking=True)
                tensor.data.record_stream(compute)
        if prefetch:
            copy_stream.query()  # Windows drivers batch submissions: without a flush the copy waits for the next sync
        loaded.add(index)

    @torch.compiler.disable
    def before(index: int, _module: torch.nn.Module, _args: Any) -> None:
        if index not in loaded:
            onload(index)
        if prefetch:
            copy_stream.synchronize()  # usually done already; polling's 0.5 ms Windows sleep slowed SDXL steps 3%
            if index + 1 < len(blocks):
                onload(index + 1)

    @torch.compiler.disable
    def after(index: int, _module: torch.nn.Module, _args: Any, _output: Any) -> None:
        for tensor, cpu in offloaded[index].items():
            tensor.data = cpu  # record_stream frees the GPU copy once the GPU is done with this block
        loaded.discard(index)
        if finished:  # synchronize() spins a CPU core (even blocking events on HIP Windows)
            wait_event(finished.pop(), poll=1e-4)
        event = torch.Event(device)
        event.record()
        finished.append(event)

    for index, block in enumerate(blocks):
        block.register_forward_pre_hook(partial(before, index))
        block.register_forward_hook(partial(after, index))

    def reset() -> None:
        for index in list(loaded):
            for tensor, cpu in offloaded[index].items():
                tensor.data = cpu
        loaded.clear()
        finished.clear()

    _STREAM_RESETTERS[blocks[0]] = reset


def reset_streamed_blocks() -> None:
    """Restore any streamed blocks left on GPU after an interrupted or failed forward back to CPU."""
    for reset in list(_STREAM_RESETTERS.values()):
        reset()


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


def compile_denoiser(pipe: PipelineRunner, device: str, quant_matmul: bool) -> None:
    """torch.compile the UNet/transformer in place, so offload hooks and runner references stay valid.

    Under offload, only the forward of each stream_blocks block is compiled: the offload hooks then run outside
    the graphs instead of breaking the whole-model graph at every block and leaf layer. The rest of the model,
    leaf-offloaded, runs eager.
    Compilation is lazy: the first generation (and each new resolution) pays the compile time.
    quant_matmul runs quantized layers as INT8 / FP8 matmuls on `device`.
    """
    for name in ("unet", "transformer"):
        if isinstance(mod := getattr(pipe.pipe, name, None), torch.nn.Module):
            blocks = [block for block in mod.modules() if block in _STREAMED]
            if quant_matmul:  # compiled layers only: eager, quantizing activations costs more than the matmul saves
                for region in blocks or [mod]:
                    quant.enable_quant_matmul(region, device)
            if blocks:  # static parameter shapes: one graph per block width, SDXL's resnets alone need 14
                torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 64)
            for block in blocks:
                block.forward = torch.compile(block.forward)
            if not blocks:
                mod.compile()


_SIDE_STREAMS: dict[torch.device, torch.Stream] = {}


def side_stream(device: torch.device) -> torch.Stream:
    """One stream per device for small blocking copies that must not wait behind the compute stream.

    High priority: streams come round-robin from a 32-stream pool per priority, and offload creates default-priority
    copy streams on every model load, so a default-priority stream would sooner or later share their queue and wait
    behind whole weight transfers.
    """
    if (stream := _SIDE_STREAMS.get(device)) is None:
        stream = _SIDE_STREAMS[device] = torch.Stream(device, priority=-1)
    return stream


def to_device_unqueued(cpu: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Copy a CPU tensor to `device` on an idle side stream: returns once copied, not after the queued compute.

    Not a non_blocking copy from pinned memory: on Windows ROCm, events recorded while such a copy is in flight
    occasionally lose the copy, and every step records one (StepPacer, previews, the pinned allocator's frees).
    """
    compute = torch.accelerator.current_stream(device)
    with side_stream(device):
        out = torch.empty_like(cpu, device=device)
        out.copy_(cpu)
    out.record_stream(compute)
    return out


def async_randn_tensor(
    shape: tuple[int, ...] | list[int],
    generator: list[torch.Generator] | torch.Generator | None = None,
    device: str | torch.device | None = None,
    dtype: torch.dtype | None = None,
    layout: torch.layout | None = None,
) -> torch.Tensor:
    """Create random tensors asynchronously on device when using a CPU generator."""
    dev = torch.device(device) if device is not None else torch.device("cpu")
    if (
        isinstance(generator, torch.Generator)
        and generator.device.type == "cpu"
        and dev.type in ("cuda", "xpu")
        and torch.accelerator.is_available()
        and layout in (None, torch.strided)
    ):
        cpu = torch.randn(shape, generator=generator, device="cpu", dtype=dtype, layout=layout)
        return to_device_unqueued(cpu, dev)
    return _orig_randn_tensor(shape, generator=generator, device=device, dtype=dtype, layout=layout)


def enable_async_randn(scheduler: Any) -> None:
    """Patch diffusers scheduler modules so CPU-generator noise transfers non-blocking."""
    for cls in type(scheduler).__mro__:
        mod = sys.modules.get(cls.__module__)
        if getattr(mod, "randn_tensor", None) is _orig_randn_tensor:
            mod.randn_tensor = async_randn_tensor


def prepare_async_scheduler(scheduler: Any, device: str | torch.device | None) -> None:
    """Keep `scheduler.step()` free of per-step GPU->CPU syncs while keeping `timesteps` on GPU for the denoiser."""
    enable_async_randn(scheduler)
    dev = torch.device(device) if device is not None else None
    if dev is None or dev.type not in ("cuda", "xpu") or getattr(scheduler, "_async_prepared", False):
        return
    scheduler._async_prepared = True

    cpu_ts: torch.Tensor | None = None
    call_idx = 0

    def snapshot() -> None:
        nonlocal cpu_ts, call_idx
        ts = getattr(scheduler, "timesteps", None)
        cpu_ts = ts.cpu() if isinstance(ts, torch.Tensor) and ts.device.type != "cpu" else None
        call_idx = 0

    snapshot()

    orig_set = scheduler.set_timesteps

    @wraps(orig_set)
    def set_timesteps_wrap(*args: Any, **kwargs: Any) -> Any:
        res = orig_set(*args, **kwargs)
        snapshot()
        return res

    scheduler.set_timesteps = set_timesteps_wrap

    orig_step = scheduler.step

    @wraps(orig_step)
    def async_step(*args: Any, **kwargs: Any) -> Any:
        nonlocal call_idx
        idx = call_idx
        call_idx = idx + 1
        if cpu_ts is None or idx >= len(cpu_ts):
            return orig_step(*args, **kwargs)
        cpu_t = cpu_ts[idx]
        if len(args) >= 2 and isinstance(args[1], torch.Tensor) and args[1].device.type != "cpu":
            args = (args[0], cpu_t, *args[2:])
        elif isinstance(kwargs.get("timestep"), torch.Tensor) and kwargs["timestep"].device.type != "cpu":
            kwargs = {**kwargs, "timestep": cpu_t}
        gpu_ts = scheduler.timesteps
        scheduler.timesteps = cpu_ts
        try:
            return orig_step(*args, **kwargs)
        finally:
            scheduler.timesteps = gpu_ts

    scheduler.step = async_step


def wait_event(event: torch.Event, cancelled: Callable[[], bool] | None = None, poll: float = 0.001) -> bool:
    """Sleep until `event` completes without spinning a CPU core; False if cancelled early."""
    while not event.query():
        if cancelled is not None and cancelled():
            return False
        time.sleep(poll)
    return True


class StepTracker:
    """Map scheduler step callbacks to normalized denoising steps and post-denoise status."""

    def __init__(
        self,
        expected_steps: int,
        on_step: Callable[[int], None],
        on_status: models.OnStatus | None = None,
        on_total_steps: Callable[[int], None] | None = None,
    ) -> None:
        self.expected_steps = expected_steps
        self.on_step = on_step
        self.on_status = on_status
        self.on_total_steps = on_total_steps
        self._calls = 0
        self._completed = 0
        self._reported_total: int | None = None

    def total_calls(self, scheduler: Any) -> int:
        timesteps = getattr(scheduler, "timesteps", None)
        if timesteps is not None and len(timesteps) > 0:
            return len(timesteps)
        order = max(1, int(getattr(scheduler, "order", 1) or 1))
        return self.expected_steps * order

    def step_end(self, scheduler: Any) -> None:
        self._calls += 1
        order = max(1, int(getattr(scheduler, "order", 1) or 1))
        num_timesteps = self.total_calls(scheduler)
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
                self.on_status("decoding")


_step_watcher = ThreadPoolExecutor(1, thread_name_prefix="step-watcher")


class StepPacer:
    """Keep the CPU at most one denoising step ahead of the GPU so the GPU stays fed.

    A watcher thread reports each step once the GPU finishes it: offload hooks block the CPU through the whole next
    step, so reporting from the CPU side would lag a step behind.
    """

    def __init__(
        self,
        expected_steps: int,
        on_step: Callable[[int], None],
        cancelled: Callable[[], bool],
        *,
        device: str | torch.device | None = None,
        on_status: models.OnStatus | None = None,
        on_total_steps: Callable[[int], None] | None = None,
    ) -> None:
        self.tracker = StepTracker(expected_steps, on_step, on_status=on_status, on_total_steps=on_total_steps)
        self.cancelled = cancelled
        dev = torch.device(device) if device is not None else None
        self._device = dev if dev is not None and dev.type in ("cuda", "xpu") else None
        self._queued = 0
        self._pending: Future[bool] | None = None
        self._closed = False

    def _stopped(self) -> bool:
        return self._closed or self.cancelled()

    def _report(self, event: torch.Event, scheduler: Any) -> bool:
        if not wait_event(event, self._stopped) or self._stopped():
            return False
        self.tracker.step_end(scheduler)
        return True

    def _finish_pending(self) -> bool:
        if self._pending is None:
            return True
        pending, self._pending = self._pending, None
        return pending.result()

    def step_end(self, scheduler: Any) -> bool:
        if self.cancelled():
            return False
        self._queued += 1
        if self._device is None:
            self.tracker.step_end(scheduler)
            return True
        done = torch.Event(self._device)
        done.record()
        if not self._finish_pending():
            return False
        self._pending = _step_watcher.submit(self._report, done, scheduler)
        if self._queued >= self.tracker.total_calls(scheduler):
            return self._finish_pending()
        return True

    def flush(self) -> bool:
        return self._finish_pending()

    def close(self) -> None:
        """Drop an unreported step so no progress lands after the denoising loop has failed."""
        self._closed = True
        if self._pending is not None:
            wait([self._pending])


def _move_tensors(value: Any, device: torch.device | str) -> Any:
    """Recursively move tensors in nested tuples, lists, and dicts to `device`."""
    if isinstance(value, torch.Tensor):
        return value.detach().to(device)
    if isinstance(value, tuple):
        return tuple(_move_tensors(v, device) for v in value)
    if isinstance(value, list):
        return [_move_tensors(v, device) for v in value]
    if isinstance(value, dict):
        return {k: _move_tensors(v, device) for k, v in value.items()}
    return value


class PromptCache:
    """CPU-backed LRU cache for encoded prompt embeddings."""

    # shortcut: 3-entry per-runner CPU cache clears on model unload; increase max_entries if multi-prompt queues need more history
    def __init__(self, max_entries: int = 3) -> None:
        self._max_entries = max_entries
        self._entries: dict[Any, Any] = {}
        self.on_status: models.OnStatus | None = None

    @contextmanager
    def status(self, on_status: models.OnStatus | None) -> Generator[None]:
        self.on_status = on_status
        try:
            yield
        finally:
            self.on_status = None

    def get(
        self,
        key: Any,
        encode: Callable[[], Any],
        device: torch.device | str,
    ) -> Any:
        if key in self._entries:
            value = self._entries.pop(key)
            self._entries[key] = value
            return _move_tensors(value, device)
        if self.on_status is not None:
            self.on_status("encoding_prompt")
        result = encode()
        if len(self._entries) >= self._max_entries:
            self._entries.pop(next(iter(self._entries)))
        self._entries[key] = _move_tensors(result, "cpu")
        return result

    def wrap(
        self,
        encode: Callable[..., Any],
        text_encoder: Callable[[], Any],
        device: Callable[[], torch.device | str],
    ) -> Callable[..., Any]:
        """Wrap `encode(prompt, *args, **kwargs)` to cache by normalized prompt, extra args, and TE LoRA scales."""
        from . import lora

        def wrapped(prompt: Any, *args: Any, **kwargs: Any) -> Any:
            prompts = (prompt,) if isinstance(prompt, str) else tuple(prompt)
            key = (prompts, args, tuple(sorted(kwargs.items())), lora.weights_key(text_encoder()))
            return self.get(key, lambda: encode(prompt, *args, **kwargs), device())

        return wrapped


@contextmanager
def track_scheduler_steps(
    scheduler: Any,
    on_step: Callable[[int], None],
    cancelled: Callable[[], bool],
    *,
    device: str | torch.device | None = None,
    expected_steps: int = 1,
    on_status: models.OnStatus | None = None,
    on_total_steps: Callable[[int], None] | None = None,
    on_latents: Callable[[torch.Tensor], None] | None = None,
):
    """Wrap scheduler.step to report normalized step progress, previews, and cancellation."""
    prepare_async_scheduler(scheduler, device)
    orig_step = scheduler.step
    orig_set_timesteps = scheduler.set_timesteps
    pacer = StepPacer(
        expected_steps,
        on_step,
        cancelled,
        device=device,
        on_status=on_status,
        on_total_steps=on_total_steps,
    )

    def step_wrapper(*args, **kwargs):
        if cancelled():
            raise InterruptedError("cancelled")
        result = orig_step(*args, **kwargs)
        if on_latents is not None and not cancelled():
            # the clean image predicted at this step: prev_sample still holds most of its noise until the last steps.
            # Every tracked scheduler is flow matching on timesteps = sigma * 1000
            velocity, t, sample = args[:3]
            on_latents(sample - t / 1000 * velocity)
        if not pacer.step_end(scheduler) or cancelled():
            raise InterruptedError("cancelled")
        return result

    @wraps(orig_set_timesteps)
    def set_timesteps_wrapper(*args, **kwargs):
        if on_status is not None:
            on_status("preparing")  # every pipeline calls this once its prompts are encoded
        return orig_set_timesteps(*args, **kwargs)

    scheduler.step = step_wrapper
    scheduler.set_timesteps = set_timesteps_wrapper
    try:
        yield
        if not pacer.flush():
            raise InterruptedError("cancelled")
    finally:
        pacer.close()
        scheduler.step = orig_step
        scheduler.set_timesteps = orig_set_timesteps
