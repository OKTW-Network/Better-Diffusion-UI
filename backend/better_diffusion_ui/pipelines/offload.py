"""CPU offload, pinned block streaming, VAE tiling, and torch.compile helpers."""

from __future__ import annotations

import time
import weakref
from collections.abc import Callable, Generator, Iterable, Sequence
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from typing import Any

import accelerate
import torch
from accelerate.hooks import AlignDevicesHook, CpuOffload
from diffusers.hooks import apply_group_offloading
from diffusers.hooks.group_offloading import GroupOffloadingHook
from diffusers.models.transformers.transformer_z_image import ZImageTransformerBlock

from .. import schemas
from . import loading, lora, quant
from .runtime import PipelineRunner, wait_event

_STREAMED: weakref.WeakSet[torch.nn.Module] = weakref.WeakSet()  # blocks offloaded by stream_blocks
_STREAM_RESETTERS: weakref.WeakKeyDictionary[torch.nn.Module, Callable[[], None]] = weakref.WeakKeyDictionary()

_offload_sec: float | None = None
_offload_depth = 0
_offload_t0 = 0.0


class _OffloadTimer:
    __slots__ = ()

    def __enter__(self) -> None:
        global _offload_depth, _offload_t0
        if _offload_sec is not None:
            if _offload_depth == 0:
                _offload_t0 = time.perf_counter()
            _offload_depth += 1

    def __exit__(self, *_exc: object) -> None:
        global _offload_depth, _offload_sec
        if _offload_sec is not None and _offload_depth > 0:
            _offload_depth -= 1
            if _offload_depth == 0:
                _offload_sec += time.perf_counter() - _offload_t0


time_offload = _OffloadTimer()


@contextmanager
def track_offload() -> Generator[Callable[[], float]]:
    """Accumulate wall-clock seconds spent in offload setup and weight transfers inside this block."""
    global _offload_sec, _offload_depth
    prev_sec, prev_depth = _offload_sec, _offload_depth
    _offload_sec, _offload_depth = 0.0, 0
    try:
        yield lambda: _offload_sec or 0.0
    finally:
        _offload_sec, _offload_depth = prev_sec, prev_depth


class _KeepWeightsOffload(CpuOffload):
    """Model offload that puts the original CPU weights back instead of copying them from the GPU into new RAM."""

    cpu_weights: dict[torch.nn.Parameter, torch.Tensor] | None = None

    @torch.compiler.disable
    def pre_forward(self, module: torch.nn.Module, *args: Any, **kwargs: Any) -> Any:
        with time_offload:
            if self.cpu_weights is None:
                self.cpu_weights = {p: p.data for p in module.parameters() if p.device.type == "cpu"}
            return super().pre_forward(module, *args, **kwargs)

    def init_hook(self, module: torch.nn.Module) -> torch.nn.Module:
        with time_offload:
            for p, cpu in (self.cpu_weights or {}).items():
                if p.dtype == cpu.dtype:  # diffusers casts an fp16 SDXL VAE while it is on the GPU
                    p.data = cpu
            self.cpu_weights = None
            return super().init_hook(module)

    def detach_hook(self, module: torch.nn.Module) -> torch.nn.Module:
        return self.init_hook(module)  # diffusers removes the hooks before it moves the pipeline to the CPU


accelerate.big_modeling.CpuOffload = _KeepWeightsOffload  # what cpu_offload_with_hook creates, for diffusers too

_orig_group_pre_forward = GroupOffloadingHook.pre_forward
_orig_group_post_forward = GroupOffloadingHook.post_forward


def _timed_group_pre_forward(self: GroupOffloadingHook, module: torch.nn.Module, *args: Any, **kwargs: Any) -> Any:
    with time_offload:
        return _orig_group_pre_forward(self, module, *args, **kwargs)


def _timed_group_post_forward(self: GroupOffloadingHook, module: torch.nn.Module, output: Any) -> Any:
    with time_offload:
        return _orig_group_post_forward(self, module, output)


GroupOffloadingHook.pre_forward = _timed_group_pre_forward
GroupOffloadingHook.post_forward = _timed_group_post_forward

_orig_align_onload = AlignDevicesHook._onload_weights
_orig_align_offload = AlignDevicesHook._offload_weights


@torch.compiler.disable
def _timed_align_onload(self: AlignDevicesHook, module: torch.nn.Module) -> None:
    with time_offload:
        _orig_align_onload(self, module)


@torch.compiler.disable
def _timed_align_offload(self: AlignDevicesHook, module: torch.nn.Module) -> None:
    with time_offload:
        _orig_align_offload(self, module)


AlignDevicesHook._onload_weights = _timed_align_onload
AlignDevicesHook._offload_weights = _timed_align_offload


@contextmanager
def detached_modules(roots: Iterable[Any], modules: Sequence[torch.nn.Module]) -> Generator[None]:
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
        loading.check_cancelled()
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


def apply_streaming_offload(pipe: Any, device: torch.device, streamed: Sequence[torch.nn.Module] = ()) -> None:
    """Per-layer offload from pinned RAM, prefetching the next layer on a side stream while this one runs.

    `streamed` (in execution order) goes through stream_blocks instead: leaf_level lets the CPU queue copies of
    most of a model ahead, filling VRAM.
    """
    with detached_modules(pipe.components.values(), streamed):
        for name, mod in pipe.components.items():
            loading.check_cancelled()
            if not isinstance(mod, torch.nn.Module):
                continue
            if name == "vae" and mod.dtype == torch.float16 and getattr(mod.config, "force_upcast", False):
                mod.to(device)  # SDXL upcasts it via .to(dtype), but the hooks would onload its stale fp16 copy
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
    allocator reuses memory only per stream. Without prefetch, each block is copied in on the compute stream once the
    GPU has finished the one before, holding one block, from unpinned RAM: pinning would lock the whole model in RAM.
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
        with time_offload:
            if index not in loaded:
                onload(index)
            if prefetch:
                copy_stream.synchronize()  # usually done already; polling's 0.5 ms Windows sleep slowed SDXL steps 3%
                if index + 1 < len(blocks):
                    onload(index + 1)

    @torch.compiler.disable
    def after(index: int, _module: torch.nn.Module, _args: Any, _output: Any) -> None:
        with time_offload:
            for tensor, cpu in offloaded[index].items():
                tensor.data = cpu  # record_stream frees the GPU copy once the GPU is done with this block
            loaded.discard(index)
        if not prefetch:
            # The next block is copied into the memory this one just freed. An event is not enough here: on ROCm, a copy
            # queued right after one can run before earlier kernels
            backend.synchronize(device)
            return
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


def apply_diffusion_pipeline_offload(
    pipe: Any, device: str, offload: schemas.CpuOffloadMode, streamed: Sequence[torch.nn.Module] = ()
) -> None:
    """Configure CPU offload or move a standard DiffusionPipeline onto the execution device.

    Under sequential or streaming offload, `streamed` (in execution order) goes through stream_blocks instead.
    """
    if offload != "off":
        loading.report_phase("setting_up_offload")
    if offload == "model" and hasattr(pipe, "enable_model_cpu_offload"):
        with time_offload:
            pipe.enable_model_cpu_offload(device=device)
    elif offload == "sequential" and hasattr(pipe, "enable_sequential_cpu_offload"):
        with time_offload:
            with detached_modules(pipe.components.values(), streamed):
                pipe.enable_sequential_cpu_offload(device=device)
            stream_blocks(streamed, torch.device(device), prefetch=False)
    elif offload == "streaming":
        with time_offload:
            apply_streaming_offload(pipe, torch.device(device), streamed)
    else:
        pipe.to(device)
    loading.check_cancelled()


def move_and_load_loras(
    pipe: Any,
    device: str,
    offload: schemas.CpuOffloadMode,
    loras: list[tuple[Path, float | None]],
    adapt_lora: Callable[[dict[str, torch.Tensor]], dict[str, torch.Tensor]] | None = None,
) -> None:
    """Move an un-offloaded pipeline to GPU first so LoRAs fuse in place instead of round-tripping per layer."""
    if offload == "off":
        loading.report_phase("moving_to_gpu")
        pipe.to(device)
        loading.check_cancelled()
    lora.load(pipe, loras, device, adapt_lora)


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


def enable_fused_matmul(pipe: PipelineRunner, device: str) -> None:
    """Run the UNet/transformer's quantized layers as INT8 matmuls wherever that is faster without torch.compile."""
    for name in ("unet", "transformer"):
        if isinstance(mod := getattr(pipe.pipe, name, None), torch.nn.Module):
            quant.enable_quant_matmul(mod, device, compiled=False)


def compile_denoiser(pipe: PipelineRunner, device: str, quant_matmul: bool) -> None:
    """torch.compile the UNet/transformer in place, so offload hooks and runner references stay valid.

    Under offload, only the forward of each stream_blocks block is compiled: the offload hooks then run outside
    the graphs instead of breaking the whole-model graph at every block and leaf layer. The rest of the model,
    leaf-offloaded, runs eager. Z-Image is compiled per block without offload too: the rest of its forward branches on
    each prompt's length, so whole-model graphs would never stop recompiling.
    Compilation is lazy: the first generation (and each new resolution) pays the compile time.
    quant_matmul runs quantized layers as INT8 / FP8 matmuls on `device`.
    """
    for name in ("unet", "transformer"):
        loading.check_cancelled()
        if isinstance(mod := getattr(pipe.pipe, name, None), torch.nn.Module):
            blocks = [m for m in mod.modules() if m in _STREAMED or isinstance(m, ZImageTransformerBlock)]
            if quant_matmul:
                for region in blocks or [mod]:
                    loading.check_cancelled()
                    quant.enable_quant_matmul(region, device, compiled=True)
            if blocks:  # static parameter shapes: one graph per block width, SDXL's resnets alone need 14
                torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 64)
            for block in blocks:
                loading.check_cancelled()
                block.forward = torch.compile(block.forward)
            if not blocks:
                mod.compile()
