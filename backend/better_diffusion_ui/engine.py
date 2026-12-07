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

import torch
from PIL import Image
from pydantic import BaseModel, Field, model_validator
from torch._dynamo.callback import callback_handler

from . import DATA, model_downloads, models, pipelines, preview, settings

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


class GpuInfo(BaseModel):
    index: int
    name: str
    memory: int = Field(description="bytes")
    integrated: bool
    bf16: bool = Field(description="native bf16; without it models run in fp16")


@functools.cache
def _gpus() -> tuple[GpuInfo, ...]:
    accel = torch.cuda if torch.cuda.is_available() else torch.xpu if _xpu_available() else None
    if accel is None:
        return ()
    out = []
    for i in range(accel.device_count()):
        p = accel.get_device_properties(i)
        with torch.accelerator.device_index(i):  # is_bf16_supported only checks the current device
            bf16 = accel.is_bf16_supported(including_emulation=False)
        integrated = bool(getattr(p, "is_integrated", False))
        out.append(GpuInfo(index=i, name=p.name, memory=p.total_memory, integrated=integrated, bf16=bf16))
    return tuple(out)


def gpus() -> list[GpuInfo]:
    return list(_gpus())


def _device_index(s: settings.SystemSettings | None = None) -> int | None:
    """The configured GPU, or the discrete GPU with the most memory (APU / iGPU may enumerate first)."""
    found = gpus()
    if not found:
        return None
    wanted = (settings.load() if s is None else s).device_index
    if wanted is not None and wanted < len(found):
        return wanted
    return max(found, key=lambda g: (not g.integrated, g.memory)).index


def _device(s: settings.SystemSettings | None = None) -> str:
    # NVIDIA CUDA and AMD ROCm builds share "cuda"; Intel builds use "xpu"
    if torch.cuda.is_available():
        kind = "cuda"
    elif _xpu_available() or getattr(torch.version, "xpu", None):
        kind = "xpu"
    else:
        kind = "cuda"
    idx = _device_index(s)
    return kind if idx is None else f"{kind}:{idx}"


def _dtype(s: settings.SystemSettings | None = None) -> torch.dtype:
    # bf16 avoids SDXL VAE fp16 overflow and matches Flux; fall back to fp16 on GPUs without native bf16
    # (e.g. NVIDIA Turing / RTX 20 / GTX 16, where diffusers auto-upcasts SDXL's VAE via force_upcast)
    idx = _device_index(s)
    return torch.float16 if idx is not None and not gpus()[idx].bf16 else torch.bfloat16


class GenerateParams(models.SamplingOptions):
    """Omitted sampler, schedule type and sampling options are filled with the architecture defaults."""

    architecture: models.ArchitectureId = "sdxl"
    components: dict[str, str] = Field(default_factory=dict)
    loras: list[models.LoraRef] = Field(default_factory=list)
    prompt: str = Field(min_length=1)
    negative_prompt: str = ""
    width: int = Field(1024, ge=256, le=2048, multiple_of=8)
    height: int = Field(1024, ge=256, le=2048, multiple_of=8)
    steps: int = Field(25, ge=1, le=150)
    cfg: float = Field(7.0, ge=0, le=30)
    sampler: str | None = None
    scheduler: str | None = Field(None, description="Schedule type, e.g. Karras")
    seed: models.Seed | None = Field(None, description="random if omitted")

    @model_validator(mode="after")
    def _validate_model_selection(self):
        self.components = {k: models.validate_component_relpath(v) for k, v in self.components.items() if v.strip()}
        for lora in self.loras:
            lora.file = models.validate_safetensors_relpath(lora.file)
        if len({lora.file for lora in self.loras}) != len(self.loras):
            raise ValueError("each LoRA can only be added once")

        self.sampler = (self.sampler or "").strip() or None
        self.scheduler = (self.scheduler or "").strip() or None

        arch = models.ARCHITECTURES[self.architecture]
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

        mult = arch.dimension_multiple
        if self.width % mult != 0 or self.height % mult != 0:
            raise ValueError(
                f"{arch.label} requires width and height divisible by {mult}, got {self.width}x{self.height}"
            )
        return self

    def model_summary(self) -> str:
        primary = (
            self.components.get("checkpoint")
            or self.components.get("diffusion_model")
            or next(iter(self.components.values()), "")
        )
        return f"{self.architecture}: {primary}" if primary else self.architecture


class DeviceInfo(BaseModel):
    torch: str
    cuda: str | None
    hip: str | None
    xpu: str | None
    gpu: str | None
    device_index: int | None = Field(description="GPU in use, after resolving the automatic choice")
    gpus: list[GpuInfo]
    triton: bool = Field(description="Triton usable on this GPU; torch.compile and INT8/FP8 matmul need it")


_pipe = None
_loaded_key: tuple[str, tuple[tuple[str, str], ...], tuple[str, ...], str, str, bool, bool] | None = None


def device_info() -> DeviceInfo:
    s = settings.load()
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
    )


def _triton_available(s: settings.SystemSettings | None = None) -> bool:
    # not installed (--no-triton) stays silent; every other failure is logged by the test kernel
    if importlib.util.find_spec("triton") is None or not torch.accelerator.is_available():
        return False
    return _triton_works(_device(s))


@functools.cache
def _triton_works(device: str) -> bool:
    # torch's has_triton() and flash-linear-attention swallow Triton's real error and silently fall back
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
        log.warning("Triton test failed on %s; torch.compile and INT8/FP8 matmul are disabled", device, exc_info=True)
    return False


def free_memory() -> None:
    gc.collect()
    if torch.accelerator.is_available():
        torch.accelerator.empty_cache()
        torch.accelerator.empty_host_cache()  # group offload's pinned RAM, shown as shared GPU memory


def _load(
    p: GenerateParams,
    on_status: models.OnStatus | None = None,
    cancelled: Callable[[], bool] | None = None,
    on_progress: Callable[[float | None], None] | None = None,
    *,
    s: settings.SystemSettings | None = None,
):
    global _pipe, _loaded_key
    arch = models.ARCHITECTURES[p.architecture]
    paths = models.resolve_components(p.architecture, p.components, allow_missing_defaults=True)
    s = settings.load() if s is None else s
    device = _device(s)
    dtype = _dtype(s)
    loras = [(models.resolve_lora(p.architecture, lora.file), lora.weight if s.lora_fuse else None) for lora in p.loras]
    offload = s.cpu_offload
    compile_ = s.torch_compile and _triton_available(s)
    quant_matmul = compile_ and s.quant_matmul
    cache_key = (
        p.architecture,
        tuple(sorted((k, str(v)) for k, v in paths.items())),
        tuple((str(path), strength) for path, strength in loras),  # unfused strengths change in place
        device,
        offload,
        compile_,
        quant_matmul,
    )
    if _loaded_key == cache_key and _pipe is not None:
        return _pipe

    if cancelled and cancelled():
        raise InterruptedError("cancelled")

    # Free the previous model before auto-downloading so it does not hold VRAM/RAM during a long fetch.
    _pipe = _loaded_key = None
    # Graphs hang off the shared forward code objects, so a discarded model's entries would count toward the new
    # model's recompile_limit until a frame falls back to eager (INT8/FP8 matmul is then slower than dense)
    torch.compiler.reset()
    free_memory()

    paths = model_downloads.ensure_components(
        p.architecture, p.components, on_status=on_status, cancelled=cancelled, on_progress=on_progress
    )
    if cancelled and cancelled():
        raise InterruptedError("cancelled")
    config_dir = model_downloads.ensure_config(arch, on_status=on_status, cancelled=cancelled, on_progress=on_progress)
    if cancelled and cancelled():
        raise InterruptedError("cancelled")

    if on_status:
        suffix = f" (CPU offload: {offload})" if offload != "off" else ""
        suffix += " (torch.compile, INT8/FP8 matmul)" if quant_matmul else " (torch.compile)" if compile_ else ""
        on_status(f"Loading {arch.label}{suffix}")
    pipe = pipelines.load_pipeline(p.architecture, paths, config_dir, dtype, device, cpu_offload=offload, loras=loras)
    if compile_:
        pipelines.compile_denoiser(pipe, device, quant_matmul)
    _pipe, _loaded_key = pipe, cache_key
    return _pipe


def generate(
    p: GenerateParams,
    on_step: Callable[[int], None],
    cancelled: Callable[[], bool],
    on_status: models.OnStatus | None = None,
    on_total_steps: Callable[[int], None] | None = None,
    on_preview: Callable[[str], None] | None = None,
    on_progress: Callable[[float | None], None] | None = None,
) -> tuple[Image.Image, str]:
    """Return (image, sampler name). Blocking; call it from a thread."""
    s = settings.load()
    # indexless "cuda" (torch.cuda.synchronize, is_bf16_supported, streams) follows the thread's current device.
    # Load in inference mode too: matmul folds strided inputs differently for weights that require grad, so weights
    # made outside it (offload off) gave other images than offload's onloaded copies
    with torch.accelerator.device_index(_device_index(s)), torch.inference_mode():
        return _generate(p, on_step, cancelled, on_status, on_total_steps, on_preview, on_progress, s=s)


def _generate(
    p: GenerateParams,
    on_step: Callable[[int], None],
    cancelled: Callable[[], bool],
    on_status: models.OnStatus | None,
    on_total_steps: Callable[[int], None] | None,
    on_preview: Callable[[str], None] | None,
    on_progress: Callable[[float | None], None] | None,
    *,
    s: settings.SystemSettings | None = None,
) -> tuple[Image.Image, str]:
    s = settings.load() if s is None else s
    pipe = _load(p, on_status=on_status, cancelled=cancelled, on_progress=on_progress, s=s)
    if cancelled():
        raise InterruptedError("cancelled")
    device = pipe.device  # not _device(): the GPU setting may have changed while the model loaded
    if p.loras:
        pipelines.lora.set_weights(pipe.pipe, [lora.weight for lora in p.loras])
    if (vae := getattr(pipe.pipe, "vae", None)) is not None:
        pipelines.set_vae_tiling(vae, s.vae_tile_size if s.vae_tiling else None)
    decode = preview.decoder(p.architecture, device, _dtype(s), on_status) if on_preview else None
    if on_status:
        on_status("Preparing")

    previews = ThreadPoolExecutor(1, "preview") if decode is not None and on_preview is not None else None
    pending: list[Future] = []

    def publish(image: torch.Tensor, decoded: torch.Event) -> None:
        try:
            while not decoded.query():  # synchronize() spin-waits a whole CPU core (torch.Event ignores blocking=True)
                time.sleep(0.005)
            if image.device.type != "cpu":
                # A non_blocking D2H copy is only safe to read after a sync, and on Windows ROCm an event recorded
                # after it is not enough. A blocking copy on an idle stream syncs without waiting for the denoiser.
                stream = torch.Stream(image.device)
                stream.wait_event(decoded)
                with stream:
                    image = image.cpu()
            on_preview(preview.to_data_url(image))  # type: ignore[misc]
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
            _compile_and_tuning_status(on_status, cancelled) if on_status else contextlib.nullcontext(),
        ):
            return pipe.generate(
                p,
                on_step,
                cancelled,
                on_status=on_status,
                on_total_steps=on_total_steps,
                on_latents=on_latents,
                rng_device="cpu" if s.cpu_rng else device,
            )
    finally:
        if previews is not None:
            previews.shutdown()  # jobs clears job.preview after we return; don't let a late preview land after that
        pipelines.common.reset_streamed_blocks()


@contextlib.contextmanager
def _compile_and_tuning_status(on_status: models.OnStatus, cancelled: Callable[[], bool]):
    """Report torch.compile graphs and TunableOp GEMMs as they happen; neither exposes a total, so show counts.

    Both run inside the first denoiser forward, before any scheduler.step checks for cancellation: abort at the next
    graph compile, and stop tuning so the remaining GEMMs run untuned until that check.
    """
    compiles = 0

    def on_compile(_args) -> None:
        nonlocal compiles
        if cancelled():
            raise InterruptedError("cancelled")
        compiles += 1
        on_status("Compiling with torch.compile", f"{compiles} graphs")

    tunable = torch.cuda.tunable
    tuning = torch.cuda.is_available() and tunable.is_enabled() and tunable.tuning_is_enabled()
    stop = threading.Event()

    def poll(baseline: int) -> None:
        last = baseline
        while not stop.wait(1):
            if cancelled():
                tunable.tuning_enable(False)
                return
            if (n := len(tunable.get_results())) != last:
                last = n
                on_status("Tuning GEMMs with TunableOp", f"{n - baseline} tuned")

    # TunableOp has no callback, but each tuned GEMM lands in get_results() right away
    poller = threading.Thread(target=poll, args=(len(tunable.get_results()),), daemon=True) if tuning else None
    callback_handler.register_start_callback(on_compile)
    if poller:
        poller.start()
    try:
        yield
    finally:
        callback_handler.remove_start_callback(on_compile)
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
    key = (_loaded_key, p.width, p.height)
    fresh = key not in _tuned
    tunable.tuning_enable(fresh)
    _tuned.add(key)
    tunable.wildcard_fallback_enable(True)
    try:
        with tunable.dynamic_dims_mask(M=True):
            yield
    finally:
        if fresh and cancelled():  # tuning was cut short; tune this size again next run
            _tuned.discard(key)
