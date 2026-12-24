"""Pipeline runner protocol, async stream/scheduler helpers, step tracking, and prompt caching."""

from __future__ import annotations

import sys
import time
from collections.abc import Callable, Generator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import contextmanager
from functools import wraps
from typing import Any, Protocol

import torch
from diffusers.utils.torch_utils import randn_tensor as _orig_randn_tensor
from PIL import Image

from .. import schemas
from ..models import GenerateParams
from . import lora


class PipelineRunner(Protocol):
    """Common interface implemented by all architecture pipeline runners."""

    pipe: Any
    device: str

    def generate(
        self,
        p: GenerateParams,
        on_step: Callable[[int], None],
        cancelled: Callable[[], bool],
        on_status: schemas.OnStatus | None = None,
        on_total_steps: Callable[[int], None] | None = None,
        on_latents: Callable[[torch.Tensor], None] | None = None,
        rng_device: str | None = None,
        seeds: list[int] | None = None,
    ) -> tuple[list[Image.Image], dict[str, Any]]: ...


GeneratorArg = torch.Generator | list[torch.Generator]


def make_generators(seeds: Sequence[int], device: str) -> GeneratorArg:
    """One Generator for a single image, or one per image in a parallel batch for individual reproducibility."""
    if len(seeds) == 1:
        return torch.Generator(device).manual_seed(seeds[0])
    return [torch.Generator(device).manual_seed(s) for s in seeds]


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
    gens = generator if isinstance(generator, list) else [generator]
    if (
        dev.type in ("cuda", "xpu")
        and torch.accelerator.is_available()
        and layout in (None, torch.strided)
        and gens
        and all(isinstance(g, torch.Generator) and g.device.type == "cpu" for g in gens)
    ):
        cpu = _orig_randn_tensor(tuple(shape), generator=generator, device="cpu", dtype=dtype, layout=layout)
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
        on_status: schemas.OnStatus | None = None,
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
        on_status: schemas.OnStatus | None = None,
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
        self.on_status: schemas.OnStatus | None = None

    @contextmanager
    def status(self, on_status: schemas.OnStatus | None) -> Generator[None]:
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
    on_status: schemas.OnStatus | None = None,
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
