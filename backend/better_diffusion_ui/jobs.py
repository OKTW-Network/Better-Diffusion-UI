"""Single-GPU job queue: runs one generation job at a time."""

import asyncio
import secrets
import time
import traceback
from typing import Literal

from pydantic import BaseModel, Field

from . import engine, store

Status = Literal["queued", "running", "done", "error", "cancelled"]
FINAL = ("done", "error", "cancelled")


class Job(BaseModel):
    id: str
    params: engine.GenerateParams
    status: Status = "queued"
    step: int = 0
    total_steps: int | None = None
    message: str | None = None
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


async def worker() -> None:
    while True:
        job = await _queue.get()
        if job.cancel:
            job.status = "cancelled"
            continue
        job.status = "running"
        job.message = None

        def on_step(s: int) -> None:
            job.step = s
            job.message = None

        def on_total_steps(total: int) -> None:
            job.total_steps = total

        def on_status(msg: str) -> None:
            job.message = msg

        def on_preview(url: str) -> None:
            job.preview = url

        try:
            start = time.perf_counter()
            image, sampler = await asyncio.to_thread(
                engine.generate,
                job.params,
                on_step,
                lambda: job.cancel,
                on_status,
                on_total_steps,
                on_preview,
            )
            if job.cancel:  # diffusers still returns a half-denoised image after an interrupt; drop it
                job.message = None
                job.status = "cancelled"
                continue
            job.message = "Saving image…"
            fields = job.params.model_dump() | {
                "model": job.params.model_summary(),
                "sampler": sampler,
                "duration_sec": round(time.perf_counter() - start, 2),
            }
            job.image = await asyncio.to_thread(store.save, image, fields)
            job.message = None
            job.status = "done"
        except Exception as e:  # one failed job must not kill the worker
            job.message = None
            if job.cancel:
                job.status = "cancelled"
            else:
                traceback.print_exc()
                job.error = f"{type(e).__name__}: {e}"
                job.status = "error"
        finally:
            job.preview = None  # finished jobs stay in memory; don't keep their preview JPEGs
