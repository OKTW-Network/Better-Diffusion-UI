"""Single-GPU job queue: runs one generation job at a time."""

import asyncio
import itertools
import logging
import secrets
import time
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from . import architectures, library, models, schemas, store, worker_process

log = logging.getLogger(__name__)

Status = Literal["queued", "running", "done", "error", "cancelled"]
FINAL = ("done", "error", "cancelled")


class Job(BaseModel):
    id: str
    params: models.GenerateParams
    status: Status = "queued"
    step: int = 0
    total_steps: int | None = None
    batch_index: int = 0
    step_rate: float | None = Field(None, description="Denoising speed in steps per second")
    stage: schemas.Stage | None = Field("queued", description="Current macro stage of the job")
    stages: list[schemas.Stage] = Field(
        default_factory=lambda: ["queued"], description="Ordered stages this job runs through"
    )
    stage_durations: dict[schemas.Stage, float] = Field(
        default_factory=dict, description="Elapsed seconds of completed stages"
    )
    overhead_durations: dict[schemas.TimingKey, float] = Field(
        default_factory=dict, description="Elapsed seconds of compile/offload overhead within this round"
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
    previews: list[str] = Field(default_factory=list, description="JPEG data URLs of the latest denoising step")
    images: list[store.ImageMeta] = Field(default_factory=list)
    error: str | None = None
    calibrate: bool = Field(False, description="Fits the model's cache calibration instead of saving images")
    cancel: bool = Field(False, exclude=True)
    owner: str | None = Field(None, exclude=True, description="Tab that submitted it; it gets the previews")
    queued_at: float = Field(default_factory=time.perf_counter, exclude=True)


# shortcut: jobs live in memory, are never evicted and vanish on restart; each is tiny,
# add cleanup only if the server runs for very long periods
jobs: dict[str, Job] = {}
_queue: asyncio.Queue[Job] = asyncio.Queue()


def resolve_batch_seeds(base_seed: int, total: int, mode: schemas.BatchSeedMode) -> list[int]:
    if mode == "random":
        return [base_seed, *(secrets.randbelow(2**32) for _ in range(max(total - 1, 0)))]
    return [(base_seed + i) % (2**64) for i in range(max(total, 1))]


def _calibration_params(p: models.GenerateParams) -> models.GenerateParams:
    schedules = architectures.ARCHITECTURES[p.architecture].schedulers["Euler"]
    return p.model_copy(
        update={
            "sampler": "Euler",  # adds no noise, so the outputs change only because the timestep does
            "scheduler": p.scheduler if p.scheduler in schedules else schedules[0],
            # the result is the model's, whatever it is later combined with
            "loras": [],
            "negative_prompt": "",
            "cache": None,
            "seed": 0,
            "batch_size": 1,
            "batch_count": len(schemas.CALIBRATION_PROMPTS),
        }
    )


def submit(params: models.GenerateParams, owner: str | None = None, *, calibrate: bool = False) -> Job:
    if calibrate:
        params = _calibration_params(params)
    elif params.seed is None:
        params = params.model_copy(update={"seed": secrets.randbelow(2**32)})
    job = Job(
        id=secrets.token_hex(8),
        params=params,
        total_steps=params.steps,
        owner=owner,
        stage_started_at=round(time.time(), 2),
        calibrate=calibrate,
    )
    jobs[job.id] = job
    _queue.put_nowait(job)
    batch = f", batch={params.batch_count}x{params.batch_size}" if params.batch_count * params.batch_size > 1 else ""
    log.info("Job %s queued: %s, seed=%s%s", job.id, params.model_summary(), params.seed, batch)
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


def _clear_transient(job: Job) -> None:
    job.phase, job.phase_args = None, {}
    job.activity, job.activity_args = None, {}
    job.progress = None
    job.stage_started_at = None
    job.previews = []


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

    def _prefix(self) -> str:
        count = self._job.params.batch_count
        return f"[Batch {self._job.batch_index + 1}/{count}] " if count > 1 else ""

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
        prefixed = f"{self._prefix()}{msg}"
        if s == job.total_steps:  # bypass throttling so the total denoising time is always logged
            log.info("Job %s: %s", job.id, prefixed)
        else:
            self._log("step", prefixed)

    def total_steps(self, total: int, /) -> None:
        self._job.total_steps = total

    def status(self, phase: schemas.Phase, /, **args: str | int) -> None:
        if phase in _ACTIVITIES:
            self._job.activity, self._job.activity_args = phase, args
            self._log(phase, self._prefix() + " ".join([phase, *(f"{k}={v}" for k, v in args.items())]))
            return
        target = _PHASE_STAGE[phase]
        if not self._enter_stage(target):
            return
        self._job.phase, self._job.phase_args = phase, args
        if phase in ("decoding", "saving"):
            self._job.activity, self._job.activity_args = None, {}
            self._job.progress = None
        self._log(phase, self._prefix() + " ".join([phase, *(f"{k}={v}" for k, v in args.items())]))

    def progress(self, fraction: float | None, /) -> None:
        self._job.progress = None if fraction is None else min(1.0, max(0.0, fraction))

    def previews(self, data_urls: list[str], /) -> None:
        self._job.previews = data_urls

    def timing(self, key: schemas.TimingKey, seconds: float, /) -> None:
        rounded = round(seconds, 2)
        if rounded > 0:
            self._job.overhead_durations = {**self._job.overhead_durations, key: rounded}

    def finish_decoding(self) -> float | None:
        if self._job.stage == "finishing" and self._stage_t0 is not None:
            return round(time.perf_counter() - self._stage_t0, 2)
        return None

    def round_timings(self, decoding_sec: float | None) -> schemas.Timings | None:
        sd = self._job.stage_durations
        od = self._job.overhead_durations
        fields = {
            k: v
            for k, v in (
                ("downloading", sd.get("downloading")),
                ("loading", sd.get("loading")),
                ("encoding", sd.get("encoding")),
                ("generating", sd.get("generating")),
                ("decoding", decoding_sec),
                ("compile", od.get("compile")),
                ("tunable_op", od.get("tunable_op")),
                ("offload", od.get("offload")),
            )
            if v is not None
        }
        return schemas.Timings(**fields) if fields else None

    def finish_stage(self) -> None:
        job = self._job
        if job.stage is not None and self._stage_t0 is not None:
            job.stage_durations = {
                **job.stage_durations,
                job.stage: round(time.perf_counter() - self._stage_t0, 2),
            }
            self._stage_t0 = None

    def model_hash(self, model: Path, sha256: str, size: int, mtime_ns: int, /) -> None:
        try:
            library.update_meta(model, sha256=sha256, hashed_size=size, hashed_mtime_ns=mtime_ns)
        except OSError as e:  # raising here would abandon the running generation
            log.warning("Cannot save the hash of %s: %s", model.name, e)

    def start_batch(self, batch_index: int) -> None:
        job = self._job
        job.batch_index = batch_index
        if batch_index == 0:
            return
        # Reset stage monotonicity so subsequent rounds can enter generating/finishing cleanly.
        _clear_transient(job)
        job.step, job.step_rate = 0, None
        job.stage, job.stages, job.stage_durations, job.overhead_durations = None, [], {}, {}
        self._step_s0, self._step_t0, self._stage_t0 = None, 0.0, None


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
    if p.batch_count * p.batch_size > 1:
        parts.append(f"batch={p.batch_count}x{p.batch_size}")
        parts.append(f"seed_mode={p.batch_seed_mode}")
    for name in schemas.SamplingOptions.model_fields:
        if (val := getattr(p, name)) is not None:
            parts.append(f"{name}={val}")
    if p.cache is not None:
        parts.append(f"cache=({p.cache})")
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
    job.stages = ["queued"] if waited else []
    job.stage_durations = {"queued": round(queued_sec, 2)} if waited else {}
    _clear_transient(job)
    p = job.params
    total_images = p.batch_count * p.batch_size
    is_batch = total_images > 1
    base_seed = p.seed if p.seed is not None else secrets.randbelow(2**32)
    all_seeds = resolve_batch_seeds(base_seed, total_images, p.batch_seed_mode)
    base_fields = p.model_dump(exclude=None if is_batch else {"batch_size", "batch_count", "batch_seed_mode"}) | {
        "model": p.model_summary(),
        **({"batch_id": job.id} if is_batch else {}),
    }
    _log_job_start(job)
    reporter = _JobReporter(job)
    meta: dict[str, object] = {}
    try:
        if job.calibrate:
            calibration = await asyncio.to_thread(worker_process.calibrate, p, reporter)
            if job.cancel:
                job.status = "cancelled"
                return
            await asyncio.to_thread(library.update_meta, library.denoiser(p), calibration=calibration)
            job.status = "done"
            return
        for batch_idx, round_seeds in enumerate(itertools.batched(all_seeds, p.batch_size, strict=True)):
            if job.cancel:
                job.status = "cancelled"
                return
            reporter.start_batch(batch_idx)
            if p.batch_count > 1:
                log.info(
                    "Job %s: Batch %d/%d (seeds=%s)",
                    job.id,
                    batch_idx + 1,
                    p.batch_count,
                    ", ".join(map(str, round_seeds)),
                )
            round_start = time.perf_counter()
            images, meta = await asyncio.to_thread(worker_process.generate, p, reporter, list(round_seeds))
            if job.cancel:  # diffusers still returns half-denoised images after an interrupt; drop them
                job.status = "cancelled"
                return
            decoding_sec = reporter.finish_decoding()
            reporter.status("saving")
            timings = reporter.round_timings(decoding_sec)
            round_fields = (
                base_fields
                | meta
                | {
                    "duration_sec": round(time.perf_counter() - round_start, 2),
                    **({"timings": timings} if timings is not None else {}),
                }
            )
            offset = batch_idx * p.batch_size
            hashes = await asyncio.to_thread(library.hashes, p)
            saved = [
                await asyncio.to_thread(
                    store.save,
                    img,
                    round_fields | {"seed": seed, **({"batch_pos": offset + idx} if is_batch else {})},
                    hashes,
                )
                for idx, (img, seed) in enumerate(zip(images, round_seeds, strict=True))
            ]
            job.images = [*job.images, *saved]
            job.previews = []
            reporter.finish_stage()
            stage_parts = [
                f"{k}={v:.2f}s"
                for k in ("downloading", "loading", "encoding", "generating", "decoding")
                if timings is not None and (v := getattr(timings, k)) is not None
            ]
            if (finishing := job.stage_durations.get("finishing")) is not None:
                saving_sec = round(max(0.0, finishing - decoding_sec), 2) if decoding_sec is not None else finishing
                stage_parts.append(f"saving={saving_sec:.2f}s")
            overhead_parts = [
                f"{k}={v:.2f}s"
                for k in ("compile", "tunable_op", "offload")
                if timings is not None and (v := getattr(timings, k)) is not None
            ]
            if stage_parts or overhead_parts:
                overhead = f" ({', '.join(overhead_parts)})" if overhead_parts else ""
                log.info("Job %s: %stimings: %s%s", job.id, reporter._prefix(), ", ".join(stage_parts), overhead)
        job.status = "done"
    except Exception as e:  # one failed job must not kill the worker
        if job.cancel:
            job.status = "cancelled"
        else:
            log.exception("Job %s failed", job.id)
            job.error = f"{type(e).__name__}: {e}"
            job.status = "error"
    finally:
        reporter.finish_stage()
        _clear_transient(job)  # finished jobs stay in memory; don't keep their preview JPEGs
        details: list[str] = []
        if len(job.images) == 1:
            details.append(f"image {job.images[0].id}")
        elif job.images:
            details.append(f"{len(job.images)} images ({job.images[0].id}..{job.images[-1].id})")
        for k, v in meta.items():
            if getattr(p, k, None) != v:
                details.append(f"{k}={v}")
        suffix = f" ({', '.join(details)})" if details else ""
        log.info("Job %s %s after %.1fs%s", job.id, job.status, time.perf_counter() - start, suffix)
