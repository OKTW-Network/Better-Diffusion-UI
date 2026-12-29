"""Runs generation in a child process: GPU calls can hold the GIL for seconds (e.g. TunableOp tuning a GEMM),
which in one process froze every HTTP request. The server process never touches the GPU."""

from __future__ import annotations

import contextlib
import logging
import logging.handlers
import multiprocessing
import pickle
import signal
import threading
import traceback
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from . import models, schemas, settings, tunable_log

if TYPE_CHECKING:
    from PIL import Image

log = logging.getLogger(__name__)
_ctx = multiprocessing.get_context("spawn")  # fork would copy a GPU runtime that is not fork-safe
_lock = threading.Lock()
_proc: multiprocessing.process.BaseProcess | None = None
_conn = None
_cancel = None
_infos: dict[int | None, schemas.DeviceInfo] | None = None  # per GPU index, probed in the child on first use
_starting = False


def _child(conn, cancel, s: settings.SystemSettings) -> None:
    settings.pin(s)
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl-C reaches the whole console; the server ends us on exit
    send_lock = threading.Lock()

    def send(msg: tuple) -> None:  # the preview and TunableOp poller threads report too
        with send_lock:
            conn.send(msg)

    app_log = logging.getLogger("better_diffusion_ui")
    app_log.handlers = [logging.handlers.QueueHandler(SimpleNamespace(put_nowait=lambda r: send(("log", r))))]
    app_log.setLevel(logging.INFO)
    app_log.propagate = False

    if (log_path := tunable_log.tunable_log_path(min_level=1)) is not None:
        with contextlib.suppress(OSError):
            log_path.unlink()

    from . import engine

    info = engine.device_info(s)
    send(("ready", {info.device_index: info}))
    while True:
        try:
            kind, *args = conn.recv()
        except EOFError:
            return
        if kind == "gc":
            engine.free_memory()
            send(("gc",))
        elif kind == "info":
            send(("info", engine.device_info(settings.load().model_copy(update={"device_index": args[0]}))))
        else:
            settings.pin(args[1])  # for the pipeline code that reads settings deep inside loading
            _run(engine, *args, send, cancel, calibrate=kind == "calibrate")


class _PipeReporter:
    """JobReporter that forwards each report to the server, which applies it to the Job."""

    def __init__(self, send: Callable[[tuple], None], cancel) -> None:
        self._send = send
        self.cancelled = cancel.is_set

    def compile_end(self) -> None:
        self._send(("compile_end",))

    def step(self, step: int, /) -> None:
        self._send(("step", step))

    def total_steps(self, total: int, /) -> None:
        self._send(("total_steps", total))

    def status(self, phase: schemas.Phase, /, **args: str | int) -> None:
        self._send(("status", phase, args))

    def progress(self, fraction: float | None, /) -> None:
        self._send(("progress", fraction))

    def previews(self, data_urls: list[str], /) -> None:
        self._send(("previews", data_urls))

    def timing(self, key: schemas.TimingKey, seconds: float, /) -> None:
        self._send(("timing", key, seconds))

    def start_batch(self, batch_index: int, /) -> None:
        self._send(("start_batch", batch_index))

    def model_hash(self, model: Path, sha256: str, size: int, mtime_ns: int, /) -> None:
        self._send(("model_hash", model, sha256, size, mtime_ns))


def _run(
    engine,
    p: models.GenerateParams,
    s: settings.SystemSettings,
    seeds: list[int] | None,
    send: Callable[[tuple], None],
    cancel,
    *,
    calibrate: bool = False,
) -> None:
    from huggingface_hub.utils._xet import abort_xet_session

    done = threading.Event()

    def abort_download() -> None:
        # hf_xet ignores exceptions from its progress callback, so a running model download must be aborted here
        while not done.is_set():
            if cancel.wait(0.2):
                abort_xet_session()
                return

    threading.Thread(target=abort_download, daemon=True).start()
    try:
        reporter = _PipeReporter(send, cancel)
        if calibrate:
            send(("done", engine.calibrate(p, reporter, s)))
        else:
            send(("done", *engine.generate(p, reporter, s, seeds=seeds)))
    except Exception as e:  # noqa: BLE001 - the server re-raises and logs it
        tb = traceback.format_exc()
        try:
            pickle.dumps(e)
        except (pickle.PicklingError, TypeError, AttributeError):
            e = RuntimeError(f"{type(e).__name__}: {e}")
        send(("error", e, tb))
    finally:
        done.set()
        engine.free_memory()  # every job: offload leaves VRAM cached otherwise


def start() -> None:
    """Spawn the generation process; it imports torch and probes the GPUs while the server starts."""
    global _proc, _conn, _cancel, _starting
    _conn, child = _ctx.Pipe()
    _cancel = _ctx.Event()
    _starting = True
    _proc = _ctx.Process(target=_child, args=(child, _cancel, settings.load()), name="generation", daemon=True)
    _proc.start()
    child.close()


def _recv() -> tuple:
    """Next message from the child; its log records are re-emitted here."""
    while True:
        try:
            msg = _conn.recv()
        except (EOFError, OSError) as e:
            _proc.join(5)
            raise RuntimeError(f"generation process exited (code {_proc.exitcode})") from e
        if msg[0] != "log":
            return msg
        logging.getLogger(msg[1].name).handle(msg[1])


def _ready() -> None:
    global _infos, _starting
    if _proc is None or not _proc.is_alive():
        if _proc is not None:
            log.warning("Generation process exited (code %s); restarting it", _proc.exitcode)
        start()
    if _starting:
        _infos = (_infos or {}) | _recv()[1]
        _starting = False


def device_info() -> schemas.DeviceInfo:
    if _infos is None:
        with _lock:
            _ready()
    known = next(iter(_infos.values()))
    index = schemas.pick_gpu(settings.load().device_index, known.gpus)
    if index in _infos:
        return _infos[index]
    if not _lock.acquire(blocking=False):
        # shortcut: a job holds the child, so show the newly picked GPU with the last probed Triton result until it ends
        return known.model_copy(update={"device_index": index, "gpu": known.gpus[index].name})
    try:
        _ready()
        _conn.send(("info", index))
        _infos[index] = _recv()[1]
        log.info(
            "Probed GPU %s: %s (triton=%s, fused_matmul=%s)",
            index,
            _infos[index].gpu,
            _infos[index].triton,
            _infos[index].fused_matmul,
        )
        return _infos[index]
    finally:
        _lock.release()


def free_memory() -> None:
    if not _lock.acquire(blocking=False):
        log.info("Memory cleanup skipped: generation job is running")
        return  # a running job frees memory when it ends
    try:
        _ready()
        _conn.send(("gc",))
        _recv()
        log.info("Freed GPU and host memory")
    finally:
        _lock.release()


def generate(
    p: models.GenerateParams, r: schemas.JobReporter, seeds: list[int] | None = None
) -> tuple[list[Image.Image], dict[str, Any]]:
    """engine.generate with the current settings, run in the child. Blocking; call it from a thread."""
    images, meta = _run_in_child("job", p, r, seeds)
    return images, meta


def calibrate(p: models.GenerateParams, r: schemas.JobReporter) -> schemas.CacheCalibration:
    """engine.calibrate, run like `generate`."""
    (calibration,) = _run_in_child("calibrate", p, r)
    return calibration


def _run_in_child(kind: str, p: models.GenerateParams, r: schemas.JobReporter, seeds: list[int] | None = None) -> list:
    with _lock:
        _ready()
        _cancel.clear()
        s = settings.load()
        log_path = tunable_log.tunable_log_path() if s.tunable_op else None
        tunable = tunable_log.TunableStatusTracker(log_path) if log_path is not None else None
        try:
            _conn.send((kind, p, s, seeds))
            while True:
                if r.cancelled():
                    _cancel.set()
                try:
                    ready = _conn.poll(0.05 if tunable is not None else 0.1)
                except OSError:  # Windows raises here once the child is gone; _recv reports it
                    ready = True
                if tunable is not None:
                    tunable.poll(r.status, r.timing)
                if not ready:
                    continue
                event, *args = _recv()
                if event == "done":
                    return args
                if event == "error":
                    e, tb = args
                    e.add_note(f"In the generation process:\n{tb}")
                    raise e
                if event == "compile_end":
                    if tunable is not None:
                        tunable.compile_end(r.status, r.timing)
                elif event == "timing":
                    if args[0] == "compile" and tunable is not None:
                        r.timing("compile", max(0.0, args[1] - tunable.compile_overlap))
                    else:
                        r.timing(*args)
                elif event == "start_batch":
                    if tunable is not None and args[0] > 0:
                        tunable.reset_timings()
                    r.start_batch(*args)
                elif event == "status":
                    if tunable is not None and args[0] == "compiling":
                        tunable.compile_start(int(args[1].get("graphs", 1)))
                    r.status(args[0], **args[1])
                else:
                    getattr(r, event)(*args)  # step, total_steps, previews, progress or model_hash
        finally:
            if tunable is not None:
                tunable.finish(r.timing)
                tunable.close()
