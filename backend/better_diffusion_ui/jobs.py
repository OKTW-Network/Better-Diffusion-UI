"""Single-GPU job queue: runs one generation job at a time."""

import asyncio
import logging
import secrets
import time
from typing import Literal

from pydantic import BaseModel, Field

from . import engine, store

log = logging.getLogger(__name__)

Status = Literal["queued", "running", "done", "error", "cancelled"]
FINAL = ("done", "error", "cancelled")


class Job(BaseModel):
    id: str
    params: engine.GenerateParams
    status: Status = "queued"
    step: int = 0
    total_steps: int | None = None
    message: str | None = None
    detail: str | None = Field(None, description="Fast-changing counter within `message`, e.g. download size")
    progress: float | None = Field(
        None, ge=0, le=1, description="Progress (0-1) of the current non-step phase, e.g. model download"
    )
    preview: str | None = Field(None, description="JPEG data URL of the latest denoising step")
    image: store.ImageMeta | None = None
    error: str | None = None
    cancel: bool = Field(False, exclude=True)


# shortcut: jobs live in memory, are never evicted and vanish on restart; each is tiny,
# add cleanup only if the server runs for very long periods
jobs: dict[str, Job] = {}
_queue: asyncio.Queue[Job] = asyncio.Queue()


def submit(params: engine.GenerateParams) -> Job:
    if params.seed is None:
        params = params.model_copy(update={"seed": secrets.randbelow(2**32)})
    job = Job(id=secrets.token_hex(8), params=params, total_steps=params.steps)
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


async def worker() -> None:
    while True:
        job = await _queue.get()
        if job.cancel:
            job.status = "cancelled"
            continue
        job.status = "running"
        job.message = job.detail = None
        job.progress = None
        p = job.params
        log.info(
            "Job %s started: %s, %dx%d, %d steps, seed %d",
            job.id, p.model_summary(), p.width, p.height, p.steps, p.seed,
        )
        log_progress = _progress_logger(job.id)
        start = time.perf_counter()

        def on_step(s: int) -> None:
            job.step = s
            job.message = job.detail = None
            job.progress = None
            log_progress("step", f"Step {s} / {job.total_steps}")

        def on_total_steps(total: int) -> None:
            job.total_steps = total

        def on_status(message: str, detail: str | None = None, /) -> None:
            job.message, job.detail = message, detail
            log_progress(message, f"{message} ({detail})" if detail else message)

        def on_preview(url: str) -> None:
            job.preview = url

        def on_progress(p: float | None) -> None:
            job.progress = None if p is None else min(1.0, max(0.0, p))

        try:
            image, sampler = await asyncio.to_thread(
                engine.generate,
                job.params,
                on_step,
                lambda: job.cancel,
                on_status,
                on_total_steps,
                on_preview,
                on_progress,
            )
            if job.cancel:  # diffusers still returns a half-denoised image after an interrupt; drop it
                job.message = job.detail = None
                job.progress = None
                job.status = "cancelled"
                continue
            on_status("Saving image")
            fields = job.params.model_dump() | {
                "model": job.params.model_summary(),
                "sampler": sampler,
                "duration_sec": round(time.perf_counter() - start, 2),
            }
            job.image = await asyncio.to_thread(store.save, image, fields)
            job.message = job.detail = None
            job.progress = None
            job.status = "done"
        except Exception as e:  # one failed job must not kill the worker
            job.message = job.detail = None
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
            # every job: offload leaves VRAM cached otherwise; here, not in except, so a failed job's traceback frames are released
            await asyncio.to_thread(engine.free_memory)
