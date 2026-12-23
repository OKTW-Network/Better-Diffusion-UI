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
    stage: schemas.Stage | None = Field("queued", description="Current macro stage of the job")
    stages: list[schemas.Stage] = Field(
        default_factory=lambda: ["queued"], description="Ordered stages this job runs through"
    )
    stage_durations: dict[schemas.Stage, float] = Field(
        default_factory=dict, description="Elapsed seconds of completed stages"
    )
    stage_started_at: float | None = Field(None, description="Unix timestamp (seconds) when the current stage started")
    phase: schemas.Phase | None = Field(None, description="Current non-step phase; the UI turns it into localized text")
    phase_args: dict[str, str | int] = Field(
        default_factory=dict, description="Values for `phase`, e.g. model name or bytes downloaded"
    )
    activity: schemas.Activity | None = Field(
        None, description="Background optimization activity within the current stage"
    )
    activity_args: dict[str, str | int] = Field(
        default_factory=dict, description="Values for `activity`, e.g. compiled graph count or tuned GEMM count"
    )
    progress: float | None = Field(
        None, ge=0, le=1, description="Progress (0-1) of the current non-step phase, e.g. model download"
    )
    preview: str | None = Field(None, description="JPEG data URL of the latest denoising step")
    image: store.ImageMeta | None = None
    error: str | None = None
    cancel: bool = Field(False, exclude=True)
    owner: str | None = Field(None, exclude=True, description="Tab that submitted it; it gets the previews")
    queued_at: float = Field(default_factory=time.perf_counter, exclude=True)


# shortcut: jobs live in memory, are never evicted and vanish on restart; each is tiny,
# add cleanup only if the server runs for very long periods
jobs: dict[str, Job] = {}
_queue: asyncio.Queue[Job] = asyncio.Queue()


def submit(params: models.GenerateParams, owner: str | None = None) -> Job:
    if params.seed is None:
        params = params.model_copy(update={"seed": secrets.randbelow(2**32)})
    job = Job(
        id=secrets.token_hex(8),
        params=params,
        total_steps=params.steps,
        owner=owner,
        stage_started_at=round(time.time(), 2),
    )
    jobs[job.id] = job
    _queue.put_nowait(job)
    log.info("Job %s queued: %s, seed=%s", job.id, params.model_summary(), params.seed)
    return job


def cancel(job: Job) -> None:
    was_active = job.status not in FINAL and not job.cancel
    job.cancel = True
    if job.status == "queued":
        job.status = "cancelled"
        if was_active:
            log.info("Job %s cancelled (was queued)", job.id)
    elif was_active:
        log.info("Job %s cancellation requested", job.id)


STATUS_LOG_INTERVAL = 10.0
QUEUE_RECORD_THRESHOLD = 0.5

_PHASE_STAGE: dict[schemas.Phase, schemas.Stage] = {
    "downloading": "downloading",
    "downloading_tokenizer": "downloading",
    "loading_model": "loading",
    "converting_weights": "loading",
    "moving_to_gpu": "loading",
    "applying_loras": "loading",
    "setting_up_offload": "loading",
    "loading_preview_decoder": "loading",
    "encoding_prompt": "encoding",
    "preparing": "generating",
    "decoding": "finishing",
    "saving": "finishing",
}
_STAGE_RANK = {stage: idx for idx, stage in enumerate(schemas.STAGE_ORDER)}
_ACTIVITIES: frozenset[str] = frozenset(("compiling", "tuning"))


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
        self._stage_t0: float | None = None

    def cancelled(self) -> bool:
        return self._job.cancel

    def _enter_stage(self, target: schemas.Stage) -> bool:
        job = self._job
        if job.stage is not None and _STAGE_RANK[target] < _STAGE_RANK[job.stage]:
            return False
        if job.stage != target:
            now_mono = time.perf_counter()
            if job.stage is not None and self._stage_t0 is not None:
                job.stage_durations = {
                    **job.stage_durations,
                    job.stage: round(now_mono - self._stage_t0, 2),
                }
            if not job.stages or job.stages == ["queued"]:
                job.stages = [*job.stages, *schemas.STAGE_ORDER[_STAGE_RANK[target] :]]
            elif target not in job.stages:
                job.stages = sorted({*job.stages, target}, key=_STAGE_RANK.__getitem__)
            job.stage = target
            self._stage_t0 = now_mono
            job.stage_started_at = round(time.time(), 2)
            job.activity, job.activity_args = None, {}
            job.progress = None
        return True

    def step(self, s: int, /) -> None:
        job = self._job
        self._enter_stage("generating")
        job.step = s
        job.phase, job.phase_args = None, {}
        job.activity, job.activity_args = None, {}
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
        if phase in _ACTIVITIES:
            self._job.activity, self._job.activity_args = phase, args
            self._log(phase, " ".join([phase, *(f"{k}={v}" for k, v in args.items())]))
            return
        target = _PHASE_STAGE[phase]
        if not self._enter_stage(target):
            return
        self._job.phase, self._job.phase_args = phase, args
        if phase in ("decoding", "saving"):
            self._job.activity, self._job.activity_args = None, {}
            self._job.progress = None
        self._log(phase, " ".join([phase, *(f"{k}={v}" for k, v in args.items())]))

    def progress(self, fraction: float | None, /) -> None:
        self._job.progress = None if fraction is None else min(1.0, max(0.0, fraction))

    def preview(self, data_url: str, /) -> None:
        self._job.preview = data_url


async def worker() -> None:
    while True:
        await _run_job(await _queue.get())


def _log_job_start(job: Job) -> None:
    p = job.params
    parts = [
        f"arch={p.architecture}",
        f"size={p.width}x{p.height}",
        f"steps={p.steps}",
        f"cfg={p.cfg:g}",
    ]
    if p.sampler:
        parts.append(f"sampler={p.sampler}")
    if p.scheduler:
        parts.append(f"scheduler={p.scheduler}")
    parts.append(f"seed={p.seed}")
    for name in schemas.SamplingOptions.model_fields:
        if (val := getattr(p, name)) is not None:
            parts.append(f"{name}={val}")
    log.info("Job %s started: %s", job.id, ", ".join(parts))

    if p.components or p.loras:
        model_parts = []
        if p.components:
            model_parts.append(", ".join(f"{k}={v}" for k, v in p.components.items()))
        if p.loras:
            model_parts.append("loras: " + ", ".join(f"{lora.file} ({lora.weight:g})" for lora in p.loras))
        log.info("Job %s models: %s", job.id, " | ".join(model_parts))

    log.info("Job %s prompt: %r", job.id, p.prompt)
    if p.negative_prompt:
        log.info("Job %s negative_prompt: %r", job.id, p.negative_prompt)


async def _run_job(job: Job) -> None:
    if job.cancel:
        job.status = "cancelled"
        return
    start = time.perf_counter()
    queued_sec = start - job.queued_at
    waited = queued_sec >= QUEUE_RECORD_THRESHOLD
    job.status = "running"
    job.stage = None
    job.stage_started_at = None
    job.stages = ["queued"] if waited else []
    job.stage_durations = {"queued": round(queued_sec, 2)} if waited else {}
    job.phase, job.phase_args = None, {}
    job.activity, job.activity_args = None, {}
    job.progress = None
    p = job.params
    _log_job_start(job)
    reporter = _JobReporter(job)
    meta: dict[str, object] = {}
    try:
        image, meta = await asyncio.to_thread(worker_process.generate, job.params, reporter)
        if job.cancel:  # diffusers still returns a half-denoised image after an interrupt; drop it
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
        job.status = "done"
    except Exception as e:  # one failed job must not kill the worker
        if job.cancel:
            job.status = "cancelled"
        else:
            log.exception("Job %s failed", job.id)
            job.error = f"{type(e).__name__}: {e}"
            job.status = "error"
    finally:
        job.phase, job.phase_args = None, {}
        job.activity, job.activity_args = None, {}
        job.progress = None
        job.stage_started_at = None
        job.preview = None  # finished jobs stay in memory; don't keep their preview JPEGs
        details: list[str] = []
        if job.image is not None:
            details.append(f"image {job.image.id}")
        for k, v in meta.items():
            if getattr(p, k, None) != v:
                details.append(f"{k}={v}")
        suffix = f" ({', '.join(details)})" if details else ""
        log.info("Job %s %s after %.1fs%s", job.id, job.status, time.perf_counter() - start, suffix)
