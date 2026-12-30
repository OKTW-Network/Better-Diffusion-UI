"""diffusers inference: one model loaded at a time (single GPU)."""

import contextlib
import functools
import gc
import hashlib
import importlib.util
import logging
import os
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import comfy_kitchen as ck
import torch
from PIL import Image
from torch._dynamo.callback import callback_handler

from . import (
    DATA,
    architectures,
    hf_downloads,
    kitchen,
    library,
    models,
    pipelines,
    preview,
    schemas,
    settings,
    tunable_log,
)
from .models import GenerateParams
from .schemas import DeviceInfo, GpuInfo

log = logging.getLogger(__name__)


def _pin_triton_backend() -> None:
    # Triton refuses to pick when several backends report a GPU (e.g. Intel + NVIDIA under WSL2: "2 active drivers")
    if getattr(torch.version, "xpu", None):
        name = "intel"
    elif torch.version.hip:
        name = "amd"
    elif torch.version.cuda:
        name = "nvidia"
    else:
        return
    try:
        from triton.backends import backends
    except ImportError:
        return
    if name in backends:
        os.environ.setdefault("TRITON_DEFAULT_BACKEND", name)


_pin_triton_backend()


def _xpu_available() -> bool:
    return hasattr(torch, "xpu") and torch.xpu.is_available()


@functools.cache
def _gpus() -> tuple[GpuInfo, ...]:
    accel = torch.cuda if torch.cuda.is_available() else torch.xpu if _xpu_available() else None
    if accel is None:
        return ()
    out = []
    for i in range(accel.device_count()):
        p = accel.get_device_properties(i)
        with torch.accelerator.device_index(i):  # is_bf16_supported only checks the current device
            # not asked on XPU, which answers False whenever ocloc is not installed
            if accel is torch.cuda and not accel.is_bf16_supported():
                log.warning("GPU %d (%s) cannot run bf16; auto precision uses fp16 instead.", i, p.name)
            elif accel is torch.cuda and not accel.is_bf16_supported(including_emulation=False):
                log.warning(
                    "GPU %d (%s) has no hardware bf16 and emulates it, which may be slow. If so, change the compute or "
                    "VAE precision in the System tab.",
                    i,
                    p.name,
                )
        integrated = bool(getattr(p, "is_integrated_gpu" if accel is torch.xpu else "is_integrated", False))
        out.append(GpuInfo(index=i, name=p.name, memory=p.total_memory, integrated=integrated))
    return tuple(out)


def gpus() -> list[GpuInfo]:
    return list(_gpus())


def _device_index(s: settings.SystemSettings) -> int | None:
    return schemas.pick_gpu(s.device_index, gpus())


def _device(s: settings.SystemSettings) -> str:
    # NVIDIA CUDA and AMD ROCm builds share "cuda"; Intel builds use "xpu"
    if torch.cuda.is_available():
        kind = "cuda"
    elif _xpu_available() or getattr(torch.version, "xpu", None):
        kind = "xpu"
    else:
        kind = "cuda"
    idx = _device_index(s)
    return kind if idx is None else f"{kind}:{idx}"


_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


def _dtype(precision: schemas.Precision) -> torch.dtype:
    """auto is bf16 even when emulated, since newer models and SDXL's VAE overflow in fp16; fp16 if bf16 cannot run."""
    if precision != "auto":
        return _DTYPES[precision]
    # checks the current device, which generate() sets; XPU always runs bf16
    return torch.float16 if torch.cuda.is_available() and not torch.cuda.is_bf16_supported() else torch.bfloat16


@dataclass(frozen=True)
class LoadKey:
    """Everything that makes a loaded model reusable; any change reloads it."""

    architecture: str
    paths: tuple[tuple[str, str], ...]
    loras: tuple[tuple[str, float | None], ...]  # unfused strengths are None: they change in place
    device: str
    compute_dtype: schemas.Precision
    vae_dtype: schemas.Precision
    offload: schemas.CpuOffloadMode
    compile: bool
    quant_matmul: bool
    fast_safetensors: bool


_pipe = None
_loaded_key: LoadKey | None = None


def device_info(s: settings.SystemSettings) -> DeviceInfo:
    found = gpus()
    index = _device_index(s)
    return DeviceInfo(
        torch=torch.__version__,
        cuda=torch.version.cuda,
        hip=torch.version.hip,
        xpu=getattr(torch.version, "xpu", None),
        gpu=found[index].name if index is not None else None,
        device_index=index,
        gpus=found,
        triton=_triton_available(s),
        fused_matmul=_fused_matmul(_device(s)),
        int8_attention=ck.int8_attention_is_available(torch.device(_device(s))),
    )


def _fused_matmul(device: str) -> bool:
    return torch.accelerator.is_available() and kitchen.accelerates("int8_linear", torch.device(device))


def _triton_available(s: settings.SystemSettings) -> bool:
    # not installed (--no-triton) stays silent; every other failure is logged by the test kernel
    if importlib.util.find_spec("triton") is None or not torch.accelerator.is_available():
        return False
    return _triton_works(_device(s))


@functools.cache
def _triton_works(device: str) -> bool:
    # torch's has_triton() swallows Triton's real error
    try:
        import triton
        import triton.language as tl

        @triton.jit
        def add_one(x):
            tl.store(x, tl.load(x) + 1)

        with torch.accelerator.device_index(torch.device(device).index):
            x = torch.zeros(1, device=device)
            add_one[(1,)](x)
            if x.item() == 1:
                return True
        log.warning("Triton test kernel returned a wrong result on %s", device)
    except Exception:
        log.warning("Triton test failed on %s; torch.compile is disabled", device, exc_info=True)
    return False


def free_memory() -> None:
    gc.collect()
    if torch.accelerator.is_available():
        torch.accelerator.empty_cache()
        torch.accelerator.empty_host_cache()  # streaming offload's pinned RAM, shown as shared GPU memory


def _load(p: GenerateParams, r: schemas.JobReporter, s: settings.SystemSettings):
    global _pipe, _loaded_key
    arch = architectures.ARCHITECTURES[p.architecture]
    paths = models.resolve_components(p.architecture, p.components, allow_missing_defaults=True)
    device = _device(s)
    dtype = _dtype(s.compute_dtype)
    vae_dtype = _dtype(s.vae_dtype)
    loras = [(models.resolve_lora(p.architecture, lora.file), lora.weight if s.lora_fuse else None) for lora in p.loras]
    offload = s.cpu_offload
    compile_ = s.torch_compile and _triton_available(s)
    quant_matmul = s.quant_matmul and (compile_ or _fused_matmul(device))
    cache_key = LoadKey(
        architecture=p.architecture,
        paths=tuple(sorted((k, str(v)) for k, v in paths.items())),
        loras=tuple((str(path), strength) for path, strength in loras),
        device=device,
        compute_dtype=s.compute_dtype,
        vae_dtype=s.vae_dtype,
        offload=offload,
        compile=compile_,
        quant_matmul=quant_matmul,
        fast_safetensors=s.fast_safetensors,
    )
    if _loaded_key == cache_key and _pipe is not None:
        log.info("Reusing loaded %s pipeline on %s", p.architecture, device)
        return _pipe

    if r.cancelled():
        raise InterruptedError("cancelled")

    if _loaded_key is not None:
        log.info("Unloading previous %s pipeline", _loaded_key.architecture)
    # Free the previous model before auto-downloading so it does not hold VRAM/RAM during a long fetch.
    _pipe = _loaded_key = None
    # Graphs hang off the shared forward code objects, so a discarded model's entries would count toward the new
    # model's recompile_limit until a frame falls back to eager (INT8/FP8 matmul is then slower than dense)
    torch.compiler.reset()
    free_memory()

    t0 = time.perf_counter()
    log.info(
        "Loading %s pipeline on %s (compute=%s, vae=%s, offload=%s, compile=%s, quant_matmul=%s, fast_safetensors=%s, loras=%d)",
        p.architecture,
        device,
        str(dtype).removeprefix("torch."),
        str(vae_dtype).removeprefix("torch."),
        offload,
        compile_,
        quant_matmul,
        s.fast_safetensors,
        len(loras),
    )

    paths = hf_downloads.ensure_components(
        p.architecture, p.components, on_status=r.status, cancelled=r.cancelled, on_progress=r.progress
    )
    if r.cancelled():
        raise InterruptedError("cancelled")
    tokenizer_dir = hf_downloads.ensure_tokenizers(
        arch, on_status=r.status, cancelled=r.cancelled, on_progress=r.progress
    )
    if r.cancelled():
        raise InterruptedError("cancelled")

    compile_mode = "quant_matmul" if quant_matmul else "compile" if compile_ else "off"
    slot_components = {
        paths[slot.key]: architectures.slot_component(p.architecture, slot.key)
        for slot in arch.slots
        if slot.key in paths
    }
    with pipelines.loading.report_load(
        paths.values(),
        r.status,
        r.progress,
        cancelled=r.cancelled,
        components=slot_components,
        unhashed=library.unhashed(p),
        on_hash=r.model_hash,
        name=arch.label,
        offload=offload,
        compile=compile_mode,
    ):
        pipe = pipelines.load_pipeline(
            p.architecture, pipelines.LoadSpec(paths, tokenizer_dir, dtype, vae_dtype, device, offload, loras)
        )
        pipelines.loading.check_cancelled()
        if quant_matmul:
            pipelines.enable_fused_matmul(pipe, device)
        if compile_:
            pipelines.compile_denoiser(pipe, device, quant_matmul)
        pipelines.loading.check_cancelled()
    _pipe, _loaded_key = pipe, cache_key
    log.info("Loaded %s pipeline in %.1fs", p.architecture, time.perf_counter() - t0)
    return _pipe


def generate(
    p: GenerateParams,
    r: schemas.JobReporter,
    s: settings.SystemSettings,
    seeds: list[int] | None = None,
) -> tuple[list[Image.Image], dict[str, Any]]:
    """Return (images, resolved_meta). Blocking; call it from a thread."""
    # indexless "cuda" (torch.cuda.synchronize, is_bf16_supported, streams) follows the thread's current device.
    # Load in inference mode too: matmul folds strided inputs differently for weights that require grad, so weights
    # made outside it (offload off) gave other images than offload's onloaded copies
    with torch.accelerator.device_index(_device_index(s)), torch.inference_mode():
        return _generate(p, r, s, seeds=seeds)


def calibrate(p: GenerateParams, r: schemas.JobReporter, s: settings.SystemSettings) -> schemas.CacheCalibration:
    """Fit the calibrated caches to the model and settings of `p`. Blocking; call it from a thread."""
    recorder = pipelines.calibration.Recorder()
    with torch.accelerator.device_index(_device_index(s)), torch.inference_mode():
        denoiser_cache = _load(p, r, s).denoiser_cache
        denoiser_cache.recorder = recorder
        try:
            for i, prompt in enumerate(schemas.CALIBRATION_PROMPTS):
                r.start_batch(i)
                _generate(p.model_copy(update={"prompt": prompt}), r, s, seeds=[i])
                if r.cancelled():  # diffusers still returns after an interrupt
                    raise InterruptedError("cancelled")
        finally:
            denoiser_cache.recorder = None
        return recorder.fit()


def _generate(
    p: GenerateParams,
    r: schemas.JobReporter,
    s: settings.SystemSettings,
    seeds: list[int] | None = None,
) -> tuple[list[Image.Image], dict[str, Any]]:
    with pipelines.offload.track_offload() as offload_elapsed:
        pipe = _load(p, r, s)
        if (sec := offload_elapsed()) > 0:
            r.timing("offload", sec)
        cancelled = r.cancelled
        if cancelled():
            raise InterruptedError("cancelled")
        device = pipe.device  # not _device(): the GPU setting may have changed while the model loaded
        int8_attention = s.int8_attention and ck.int8_attention_is_available(torch.device(device))
        if kitchen.int8_attention != int8_attention:
            kitchen.int8_attention = int8_attention
            torch.compiler.reset()  # each toggle would otherwise add graphs until the model hits its recompile_limit
        if (denoiser_cache := getattr(pipe, "denoiser_cache", None)) is not None:
            denoiser_cache.prepare(p.cache)  # may reset torch.compile, which drops the callbacks registered below
            denoiser_cache.calibration = library.read_meta(library.denoiser(p)).calibration if p.cache else None
        if p.loras:
            pipelines.lora.set_weights(pipe.pipe, [lora.weight for lora in p.loras])
        if (vae := getattr(pipe.pipe, "vae", None)) is not None:
            pipelines.set_vae_tiling(vae, s.vae_tile_size if s.vae_tiling else None)
        decode = preview.decoder(p.architecture, device, _dtype(s.vae_dtype), r.status)

        previews = ThreadPoolExecutor(1, "preview") if decode is not None else None
        pending: list[Future] = []

        def publish(image: torch.Tensor, decoded: torch.Event) -> None:
            try:
                if not pipelines.runtime.wait_event(decoded, cancelled, poll=0.005) or cancelled():
                    return
                if image.device.type != "cpu":
                    # A non_blocking D2H copy is only safe to read after a sync, and on Windows ROCm an event recorded
                    # after it is not enough. A blocking copy on an idle stream syncs without waiting for the denoiser.
                    with pipelines.runtime.side_stream(image.device):
                        image = image.cpu()
                r.previews(preview.to_data_urls(image))
            except Exception:  # a broken preview must never fail the generation itself
                log.exception("preview failed")

        def on_latents(latents: torch.Tensor | None) -> None:
            pending[:] = [f for f in pending if not f.done()]
            # The CPU runs a step ahead, so the last step's preview is usually still waiting for its decode on the GPU;
            # skip only when two are in flight instead of queueing decodes faster than they publish
            if previews is None or latents is None or len(pending) > 1:
                return
            try:
                image = decode(latents)  # type: ignore[misc]
                decoded = torch.Event(latents.device)
                decoded.record()
                pending.append(previews.submit(publish, image, decoded))
            except Exception:  # a broken preview must never fail the generation itself
                log.exception("preview failed")

        try:
            with (
                _tunable_op(s.tunable_op and torch.cuda.is_available(), p, cancelled),
                _compile_and_tuning_status(
                    r.status,
                    cancelled,
                    on_compile_end=getattr(r, "compile_end", None),
                    on_compile_time=lambda sec: r.timing("compile", sec),
                ),
            ):
                images, meta = pipe.generate(
                    p,
                    r.step,
                    cancelled,
                    on_status=r.status,
                    on_total_steps=r.total_steps,
                    on_latents=on_latents,
                    rng_device="cpu" if s.cpu_rng else device,
                    seeds=seeds,
                )
                return images, meta | {"cpu_offload": s.cpu_offload}
        finally:
            if previews is not None:
                previews.shutdown()  # jobs clears job.previews after we return; don't let a late preview land after that
            pipelines.offload.reset_streamed_blocks()
            if (sec := offload_elapsed()) > 0:
                r.timing("offload", sec)


_TUNABLE_POLL_INTERVAL = 0.2
_TUNABLE_COMPILE_IDLE = 1.0


@contextlib.contextmanager
def _compile_and_tuning_status(
    on_status: schemas.OnStatus,
    cancelled: Callable[[], bool],
    *,
    on_compile_end: Callable[[], None] | None = None,
    on_compile_time: Callable[[float], None] | None = None,
):
    """Report torch.compile graphs and TunableOp GEMMs as they happen; neither exposes a total, so show counts.

    Both run inside the first denoiser forward, before any scheduler.step checks for cancellation: abort at the next
    graph compile, and stop tuning so the remaining GEMMs run untuned until that check.
    """
    compiles = 0
    compiling = False
    compile_start_results: int | None = None
    compile_t0: float | None = None
    compile_sec = 0.0

    tunable = torch.cuda.tunable
    tuning = torch.cuda.is_available() and tunable.is_enabled() and tunable.tuning_is_enabled()
    stop = threading.Event()
    log_path = tunable_log.tunable_log_path() if tuning else None
    has_log = log_path is not None and log_path.is_file()

    def concrete_results() -> int:
        return sum("*" not in row[1] for row in tunable.get_results())

    def handle_compile_start(_args) -> None:
        nonlocal compiles, compiling, compile_start_results, compile_t0
        if cancelled():
            raise InterruptedError("cancelled")
        if compile_t0 is None:
            compile_t0 = time.perf_counter()
        if tuning and not has_log:
            compile_start_results = concrete_results()
        compiles += 1
        compiling = True
        on_status("compiling", graphs=compiles)

    def handle_compile_end(_args) -> None:
        nonlocal compiling, compile_t0, compile_sec
        compiling = False
        if on_compile_end is not None:
            on_compile_end()
        if compile_t0 is not None:
            compile_sec += time.perf_counter() - compile_t0
            compile_t0 = None
            if on_compile_time is not None:
                on_compile_time(compile_sec)

    def poll(baseline: int | None) -> None:
        last = baseline
        tuning_graph: int | None = None
        last_change = 0.0
        while not stop.wait(_TUNABLE_POLL_INTERVAL):
            if cancelled():
                tunable.tuning_enable(False)
                return
            if baseline is None:
                continue
            n = concrete_results()
            in_compile = compiling
            graph = compiles
            if n != last:
                if in_compile and (compile_start_results is None or n <= compile_start_results):
                    continue
                last = n
                if in_compile:
                    tuning_graph = graph
                    last_change = time.monotonic()
                else:
                    tuning_graph = None
                on_status("tuning", tuned=n - baseline)
            elif in_compile and tuning_graph == graph and time.monotonic() - last_change >= _TUNABLE_COMPILE_IDLE:
                tuning_graph = None
                on_status("compiling", graphs=graph)
            elif not in_compile:
                tuning_graph = None

    # When tunableop.log exists, the server process tails it (Inductor's pad_mm can hold this process's GIL during
    # FindFastest); this thread then only checks cancellation. Otherwise fall back to get_results().
    poller = (
        threading.Thread(target=poll, args=(None if has_log else concrete_results(),), daemon=True) if tuning else None
    )
    callback_handler.register_start_callback(handle_compile_start)
    callback_handler.register_end_callback(handle_compile_end)
    if poller:
        poller.start()
    try:
        yield
    finally:
        if compile_t0 is not None:
            compile_sec += time.perf_counter() - compile_t0
            if on_compile_time is not None:
                on_compile_time(compile_sec)
        callback_handler.remove_start_callback(handle_compile_start)
        callback_handler.remove_end_callback(handle_compile_end)
        stop.set()
        if poller:
            poller.join()


_tuned: set[tuple] = set()


@contextlib.contextmanager
def _tunable_op(enabled: bool, p: GenerateParams, cancelled: Callable[[], bool]):
    """Configure TunableOp (CUDA/ROCm only) and run the generation in its context.

    Prompt length changes the token dim (M) of text GEMMs, and with joint attention of the whole
    transformer, so exact-shape tuning would re-benchmark on every new prompt. Tune only on the first
    run per model + size; under the M wildcard mask later prompts reuse those kernels via wildcard
    fallback, and unseen shapes use the default kernel without benchmarking.
    """
    if torch.cuda.is_available():
        if (log_path := tunable_log.tunable_log_path(min_level=1)) is not None:
            log_path.parent.mkdir(parents=True, exist_ok=True)
        torch.cuda.tunable.enable(enabled)
    if not enabled:
        yield
        return
    tunable = torch.cuda.tunable
    # results are read on first use and appended as each GEMM is tuned. One file per validator set (torch, BLAS,
    # GPU arch): on a mismatch TunableOp skips loading the file yet still appends under the old header, so a torch
    # upgrade or a Windows and a WSL2 backend sharing data/ would mix kernels from different BLAS builds
    folder = DATA / "tunableop"
    folder.mkdir(parents=True, exist_ok=True)
    tag = hashlib.sha1(repr(sorted(tunable.get_validators())).encode()).hexdigest()[:8]
    tunable.set_filename(str(folder / f"results_{tag}.csv"), insert_device_ordinal=True)
    key = (_loaded_key, p.width, p.height, p.batch_size)
    fresh = key not in _tuned
    log.info(
        "TunableOp %s for %s %dx%d batch=%d (results_%s.csv)",
        "tuning" if fresh else "using cached results",
        p.architecture,
        p.width,
        p.height,
        p.batch_size,
        tag,
    )
    tunable.tuning_enable(fresh)
    _tuned.add(key)
    tunable.wildcard_fallback_enable(True)
    try:
        with tunable.dynamic_dims_mask(M=True):
            yield
    finally:
        if fresh and cancelled():  # tuning was cut short; tune this size again next run
            _tuned.discard(key)
