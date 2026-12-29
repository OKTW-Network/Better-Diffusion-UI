"""Pure-Python reader for PyTorch's TunableOp verbose log (safe to import in the server process without torch)."""

from __future__ import annotations

import ctypes
import hashlib
import os
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from . import schemas


def _mbcs_ok(path: Path) -> bool:
    try:
        str(path).encode("mbcs", errors="strict")
    except UnicodeEncodeError:
        return False
    return True


def _win_mbcs_dir(directory: Path) -> Path | None:
    if _mbcs_ok(directory):
        return directory
    try:
        directory.mkdir(parents=True, exist_ok=True)
    except OSError:
        return None
    buf = ctypes.create_unicode_buffer(32768)
    n = ctypes.windll.kernel32.GetShortPathNameW(str(directory), buf, len(buf))
    if not n or n >= len(buf):
        return None
    short = Path(buf.value)
    return short if _mbcs_ok(short) else None


def default_log_path(data: Path) -> Path:
    """Default TunableOp log path; on Windows, resolve an ANSI-code-page-safe path for C++ std::ofstream."""
    path = data / "logs" / "tunableop.log"
    if sys.platform != "win32" or _mbcs_ok(path):
        return path
    tag = hashlib.sha1(str(data).encode()).hexdigest()[:8]
    for directory, name in (
        (path.parent, path.name),
        (Path(tempfile.gettempdir()), f"better-diffusion-ui-{tag}-tunableop.log"),
    ):
        if (safe_dir := _win_mbcs_dir(directory)) is not None:
            candidate = safe_dir / name
            if _mbcs_ok(candidate):
                return candidate
    return path


def tunable_log_path(*, min_level: int = 2) -> Path | None:
    """Path of PyTorch's TunableOp verbose log file when enabled at >= min_level."""
    raw = os.environ.get("PYTORCH_TUNABLEOP_VERBOSE_FILENAME", "").strip()
    if not raw or raw in ("err", "out"):
        return None
    try:
        level = int(os.environ.get("PYTORCH_TUNABLEOP_VERBOSE", "0"))
    except ValueError:
        return None
    if level < min_level:
        return None
    return Path(raw)


class TunableLogWatcher:
    """Tail PyTorch's TunableOp verbose log in binary mode to count GEMM tuning starts and completions."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._file = None
        self._partial = b""
        self.started = 0
        self.tuned = 0
        self._open(seek_end=True)

    def _open(self, *, seek_end: bool) -> bool:
        f = None
        try:
            f = self._path.open("rb")
            if seek_end:
                f.seek(0, os.SEEK_END)
        except OSError:
            if f is not None:
                f.close()
            return False
        self._file = f
        return True

    def poll(self) -> tuple[int, int]:
        if self._file is None and not self._open(seek_end=False):
            return (self.started, self.tuned)
        assert self._file is not None
        try:
            if self._path.stat().st_size < self._file.tell():
                self._file.seek(0)
                self._partial = b""
            chunk = self._file.read()
        except OSError:
            return (self.started, self.tuned)
        if chunk:
            lines = (self._partial + chunk).splitlines(keepends=True)
            if lines and not lines[-1].endswith((b"\n", b"\r")):
                self._partial = lines.pop()
            else:
                self._partial = b""
            for line in lines:
                if b"finding fastest for " in line:
                    self.started += 1
                elif b"found fastest for " in line:
                    self.tuned += 1
        return (self.started, self.tuned)

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None


class TunableStatusTracker:
    """Turn TunableOp log events and compile callbacks into job status updates."""

    def __init__(self, path: Path) -> None:
        self._watcher = TunableLogWatcher(path)
        self._compiling = False
        self._compiles = 0
        self._shown: Literal["compiling", "tuning"] | None = None
        self._last = (0, 0)
        self._tuning_t0: float | None = None
        self._tuning_sec = 0.0
        self._compile_overlap = 0.0

    def _flush_span(self, now: float, *, keep_active: bool) -> bool:
        if self._tuning_t0 is None:
            return False
        dt = max(0.0, now - self._tuning_t0)
        self._tuning_sec += dt
        if self._compiling:
            self._compile_overlap += dt
        self._tuning_t0 = now if keep_active else None
        return dt > 0

    @property
    def compile_overlap(self) -> float:
        live = (
            max(0.0, time.perf_counter() - self._tuning_t0) if self._compiling and self._tuning_t0 is not None else 0.0
        )
        return self._compile_overlap + live

    def _emit_status(self, state: tuple[int, int], on_status: schemas.OnStatus) -> None:
        started, tuned = state
        active = started > tuned
        if active or (not self._compiling and state != self._last):
            if self._shown != "tuning" or state != self._last:
                self._shown = "tuning"
                self._last = state
                on_status("tuning", tuned=tuned)
        elif self._compiling and self._shown == "tuning":
            self._shown = "compiling"
            self._last = state
            on_status("compiling", graphs=self._compiles)

    def compile_start(self, graphs: int) -> None:
        if self._tuning_t0 is not None and not self._compiling:
            self._flush_span(time.perf_counter(), keep_active=True)
        self._compiling = True
        self._compiles = graphs
        self._shown = "compiling"

    def compile_end(
        self, on_status: schemas.OnStatus, on_timing: Callable[[schemas.TimingKey, float], None] | None = None
    ) -> None:
        now = time.perf_counter()
        state = self._watcher.poll()
        active = state[0] > state[1]
        if self._flush_span(now, keep_active=active) and on_timing is not None and self._tuning_sec > 0:
            on_timing("tunable_op", self._tuning_sec)
        self._compiling = False
        self._emit_status(state, on_status)

    def poll(
        self, on_status: schemas.OnStatus, on_timing: Callable[[schemas.TimingKey, float], None] | None = None
    ) -> None:
        now = time.perf_counter()
        state = self._watcher.poll()
        started, tuned = state
        active = started > tuned
        if active:
            if self._tuning_t0 is None:
                self._tuning_t0 = now
        elif self._flush_span(now, keep_active=False) and on_timing is not None and self._tuning_sec > 0:
            on_timing("tunable_op", self._tuning_sec)
        self._emit_status(state, on_status)

    def reset_timings(self) -> None:
        self._flush_span(time.perf_counter(), keep_active=False)
        self._tuning_sec = 0.0
        self._compile_overlap = 0.0

    def finish(self, on_timing: Callable[[schemas.TimingKey, float], None] | None = None) -> float:
        self._watcher.poll()
        self._flush_span(time.perf_counter(), keep_active=False)
        if on_timing is not None and self._tuning_sec > 0:
            on_timing("tunable_op", self._tuning_sec)
        return self._tuning_sec

    def close(self) -> None:
        self._watcher.close()
