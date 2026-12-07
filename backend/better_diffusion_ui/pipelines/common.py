"""Shared state-dict loading, offload, tiling, compile, and step-tracking utilities."""

from __future__ import annotations

import json
import logging
import time
import weakref
from collections.abc import Callable, Generator, Iterable, Sequence
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from typing import Any, Protocol

import torch
from accelerate import init_empty_weights
from diffusers import AutoencoderKLQwenImage
from diffusers.hooks import apply_group_offloading
from diffusers.loaders.single_file_utils import convert_wan_vae_to_diffusers
from fastsafetensors import SafeTensorsFileLoader
from PIL import Image
from safetensors import safe_open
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


def load_safetensors(path: Path) -> dict[str, Any]:
    """Load one .safetensors file or all shards onto CPU; quantized layers become QuantWeight values."""
    state_dict: dict[str, Any] = {}
    metadata: dict[str, str] = {}
    if not models.component_ready(path):
        raise FileNotFoundError(f"missing .safetensors file or shard in {path}")
    shards = [str(shard) for shard in models.shard_paths(path)]
    if settings.load().fast_safetensors:
        # mmap page faults read at queue depth 1; fastsafetensors reads in parallel and bypasses the page cache
        loader = SafeTensorsFileLoader(None, "cpu", nogds=True)
        try:
            loader.add_filenames({0: shards})
            buffer = loader.copy_files_to_device()
            try:
                state_dict = {k: buffer.get_tensor(k) for k in buffer.key_to_rank_lidx}
            finally:
                buffer.close()
            for meta, _ in loader.meta.values():
                _merge_metadata(metadata, meta.metadata)
        finally:
            loader.close()
    else:
        for shard in shards:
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
    for name, tensor in [*model.named_parameters(), *model.named_buffers()]:
        module, _, attr = name.rpartition(".")
        if module in swapped and attr != "bias":
            continue  # quantized storage and its scales stay as loaded
        if tensor.is_floating_point():
            tensor.data = tensor.data.to(torch.float32 if keep(name) else dtype)
    return model


def apply_diffusion_pipeline_offload(
    pipe: Any, device: str, offload: models.CpuOffloadMode, streamed: Sequence[torch.nn.Module] = ()
) -> None:
    """Configure CPU offload or move a standard DiffusionPipeline onto the execution device.

    Under sequential or group offload, `streamed` (in execution order) goes through stream_blocks instead.
    """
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
        else:  # .data = keeps a view's _base, e.g. a QuantLinear scale's whole loaded file, alive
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
    CPU queue copies of most of the model ahead. The CPU waits for each copy instead of the compute stream waiting
    on the copy stream, which on ROCm ran the copies serially with compute. One copy stream, since the caching
    allocator reuses memory only per stream. Without prefetch, each block is copied in on the compute stream right
    before it runs, holding one block, from unpinned RAM: pinning would lock the whole model in RAM.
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
        loaded.add(index)

    @torch.compiler.disable
    def before(index: int, _module: torch.nn.Module, _args: Any) -> None:
        if index not in loaded:
            onload(index)
        if prefetch:
            copy_stream.synchronize()
            if index + 1 < len(blocks):
                onload(index + 1)

    @torch.compiler.disable
    def after(index: int, _module: torch.nn.Module, _args: Any, _output: Any) -> None:
        for tensor, cpu in offloaded[index].items():
            tensor.data = cpu  # record_stream frees the GPU copy once the GPU is done with this block
        loaded.discard(index)
        if not prefetch:
            return
        if finished:
            finished.pop().synchronize()
        event = torch.Event(device, blocking=True)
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


def sync_device(device: str | torch.device | None) -> None:
    """Block until queued GPU kernels on the target device have completed."""
    if not device:
        return
    dev_type = torch.device(device).type
    if dev_type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
    elif dev_type == "xpu" and hasattr(torch, "xpu") and torch.xpu.is_available():
        torch.xpu.synchronize()


def wait_device(device: str | torch.device | None) -> None:
    """Sleep until queued GPU kernels have completed; synchronize() would spin a CPU core meanwhile."""
    if not device or torch.device(device).type not in ("cuda", "xpu"):
        return
    done = torch.Event(torch.device(device))
    done.record()
    while not done.query():
        time.sleep(0.001)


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

    def step_end(self, scheduler: Any) -> None:
        self._calls += 1
        timesteps = getattr(scheduler, "timesteps", None)
        order = max(1, int(getattr(scheduler, "order", 1) or 1))
        num_timesteps = len(timesteps) if timesteps is not None and len(timesteps) > 0 else self.expected_steps * order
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
                self.on_status("Decoding image")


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
    orig_step = scheduler.step
    tracker = StepTracker(expected_steps, on_step, on_status=on_status, on_total_steps=on_total_steps)

    def step_wrapper(*args, **kwargs):
        if cancelled():
            raise InterruptedError("cancelled")
        wait_device(device)  # else the step's first GPU->CPU or pageable copy spin-waits for the whole model call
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
