"""Single-GPU job queue: runs one generation job at a time."""

import asyncio
import logging
import secrets
import time
from typing import Literal

from pydantic import BaseModel, Field

from . import models, schemas, store, worker_process

log = logging.getLogger(__name__)

Status = Literal["queued", "running", "done", "error", "cancelled"]
FINAL = ("done", "error", "cancelled")


class Job(BaseModel):
    id: str
    params: models.GenerateParams
    status: Status = "queued"
    step: int = 0
    total_steps: int | None = None
    step_rate: float | None = Field(None, description="Denoising speed in steps per second")
    phase: schemas.Phase | None = Field(None, description="Current non-step phase; the UI turns it into localized text")
    phase_args: dict[str, str | int] = Field(
        default_factory=dict, description="Values for `phase`, e.g. model name or bytes downloaded"
    )
    progress: float | None = Field(
        None, ge=0, le=1, description="Progress (0-1) of the current non-step phase, e.g. model download"
    )
    preview: str | None = Field(None, description="JPEG data URL of the latest denoising step")
    image: store.ImageMeta | None = None
    error: str | None = None
    cancel: bool = Field(False, exclude=True)
    owner: str | None = Field(None, exclude=True, description="Tab that submitted it; it gets the previews")


# shortcut: jobs live in memory, are never evicted and vanish on restart; each is tiny,
# add cleanup only if the server runs for very long periods
jobs: dict[str, Job] = {}
_queue: asyncio.Queue[Job] = asyncio.Queue()


def submit(params: models.GenerateParams, owner: str | None = None) -> Job:
    if params.seed is None:
        params = params.model_copy(update={"seed": secrets.randbelow(2**32)})
    job = Job(id=secrets.token_hex(8), params=params, total_steps=params.steps, owner=owner)
    jobs[job.id] = job
    _queue.put_nowait(job)
    return job


def cancel(job: Job) -> None:
    job.cancel = True
    if job.status == "queued":
        job.status = "cancelled"


STATUS_LOG_INTERVAL = 10.0


def _progress_logger(job_id: str):
    """Log a line when the phase changes, and at most every STATUS_LOG_INTERVAL seconds within one phase."""
    last_key: str | None = None
    last_at = 0.0

    def log_progress(key: str, msg: str) -> None:
        nonlocal last_key, last_at
        now = time.monotonic()
        if key != last_key or now - last_at >= STATUS_LOG_INTERVAL:
            last_key, last_at = key, now
            log.info("Job %s: %s", job_id, msg)

    return log_progress


class _JobReporter:
    """JobReporter that updates a Job from the worker thread and logs its progress."""

    def __init__(self, job: Job) -> None:
        self._job = job
        self._log = _progress_logger(job.id)
        self._step_t0 = 0.0
        self._step_s0: int | None = None

    def cancelled(self) -> bool:
        return self._job.cancel

    def step(self, s: int, /) -> None:
        job = self._job
        job.step = s
        job.phase, job.phase_args = None, {}
        job.progress = None
        now = time.perf_counter()
        # measured from the first reported step: earlier work (encoding, warm-up) would skew the rate
        if self._step_s0 is None or s <= self._step_s0:
            self._step_t0, self._step_s0 = now, s
            job.step_rate = None
        msg = f"Step {s} / {job.total_steps}"
        if s > self._step_s0:
            elapsed = now - self._step_t0
            rate = job.step_rate = (s - self._step_s0) / elapsed
            speed = f"{rate:.2f} it/s" if rate >= 1 else f"{1 / rate:.2f} s/it"
            msg += f" ({speed}, {elapsed:.1f}s elapsed"
            if left := (job.total_steps or s) - s:
                msg += f", ~{left / rate:.1f}s left"
            msg += ")"
        if s == job.total_steps:  # bypass throttling so the total denoising time is always logged
            log.info("Job %s: %s", job.id, msg)
        else:
            self._log("step", msg)

    def total_steps(self, total: int, /) -> None:
        self._job.total_steps = total

    def status(self, phase: schemas.Phase, /, **args: str | int) -> None:
        self._job.phase, self._job.phase_args = phase, args
        self._log(phase, " ".join([phase, *(f"{k}={v}" for k, v in args.items())]))

    def progress(self, fraction: float | None, /) -> None:
        self._job.progress = None if fraction is None else min(1.0, max(0.0, fraction))

    def preview(self, data_url: str, /) -> None:
        self._job.preview = data_url


async def worker() -> None:
    while True:
        await _run_job(await _queue.get())


async def _run_job(job: Job) -> None:
    if job.cancel:
        job.status = "cancelled"
        return
    job.status = "running"
    job.phase, job.phase_args = None, {}
    job.progress = None
    p = job.params
    log.info(
        "Job %s started: %s, %dx%d, %d steps, seed %d",
        job.id,
        p.model_summary(),
        p.width,
        p.height,
        p.steps,
        p.seed,
    )
    start = time.perf_counter()
    reporter = _JobReporter(job)
    try:
        image, meta = await asyncio.to_thread(worker_process.generate, job.params, reporter)
        if job.cancel:  # diffusers still returns a half-denoised image after an interrupt; drop it
            job.phase, job.phase_args = None, {}
            job.progress = None
            job.status = "cancelled"
            return
        reporter.status("saving")
        fields = (
            job.params.model_dump()
            | meta
            | {
                "model": job.params.model_summary(),
                "duration_sec": round(time.perf_counter() - start, 2),
            }
        )
        job.image = await asyncio.to_thread(store.save, image, fields)
        job.phase, job.phase_args = None, {}
        job.progress = None
        job.status = "done"
    except Exception as e:  # one failed job must not kill the worker
        job.phase, job.phase_args = None, {}
        job.progress = None
        if job.cancel:
            job.status = "cancelled"
        else:
            log.exception("Job %s failed", job.id)
            job.error = f"{type(e).__name__}: {e}"
            job.status = "error"
    finally:
        job.preview = None  # finished jobs stay in memory; don't keep their preview JPEGs
        log.info("Job %s %s after %.1fs", job.id, job.status, time.perf_counter() - start)
