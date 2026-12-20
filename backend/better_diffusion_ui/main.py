"""Lightweight CLI and server entrypoint so startup progress logs before heavy ML imports."""

from __future__ import annotations

import argparse
import contextlib
import copy
import io
import logging
import logging.config
import socket
import sys
import time
from pathlib import Path

from . import DATA

log = logging.getLogger(__name__)
LOG_FILE = DATA / "logs" / "latest.log"


def long_paths_enabled() -> bool:
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\FileSystem") as key:
            return winreg.QueryValueEx(key, "LongPathsEnabled")[0] == 1
    except OSError:
        return False


def use_tinycc_without_msvc() -> str | None:
    """Point Triton at its bundled TinyCC when it would pick ROCm's clang-cl but MSVC / Windows SDK are missing.

    clang-cl has no C headers of its own, so without MSVC every Triton launcher build fails ('stdio.h' not found).
    Returns the TinyCC path if CC was set.
    """
    import os
    import sysconfig
    import warnings

    platlib = Path(sysconfig.get_path("platlib"))
    tcc = platlib / "triton" / "runtime" / "tcc" / "tcc.exe"
    clang_cl = platlib / "_rocm_sdk_core" / "lib" / "llvm" / "bin" / "clang-cl.exe"
    if "CC" in os.environ or not clang_cl.is_file() or not tcc.is_file():
        return None
    try:
        from triton.windows_utils import find_msvc, find_winsdk
    except ImportError:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if find_msvc(False)[0] and find_winsdk(False)[0]:
            return None
    os.environ["CC"] = str(tcc)
    return str(tcc)


def triton_without_c_compiler() -> bool:
    """Triton on Linux builds its launchers with CC, else gcc, else clang; it has no bundled compiler there."""
    import importlib.util
    import os
    import shutil

    if importlib.util.find_spec("triton") is None:
        return False
    return not (os.environ.get("CC") or shutil.which("gcc") or shutil.which("clang"))


def set_linux_malloc_defaults() -> None:
    """Reduce glibc heap retention in the spawned worker for direct `uv run` launches (start.sh covers the server too)."""
    import os
    import sysconfig

    # Setting glibc's trim threshold (128 KiB in bytes) disables dynamic threshold growth
    os.environ.setdefault("MALLOC_TRIM_THRESHOLD_", "131072")
    if sysconfig.get_config_var("WITH_MIMALLOC"):
        os.environ.setdefault("PYTHONMALLOC", "mimalloc")


def rotate_log(path: Path) -> None:
    """Keep only the previous run's log next to the new one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # another running instance still holds the file open on Windows; keep appending instead of failing startup
    with contextlib.suppress(FileNotFoundError, PermissionError):
        path.replace(path.with_name("previous.log"))


QUIET_PATHS = ("/api/health", "/api/events")  # tabs reconnect to /api/events whenever they come back into view


def skip_health_check(record: logging.LogRecord) -> bool:
    """Drop successful health checks and event stream connections from the access log; failures still show."""
    args = record.args
    return not (isinstance(args, tuple) and len(args) == 5 and args[2].split("?")[0] in QUIET_PATHS and args[4] < 400)


def build_log_config() -> dict:
    """Return Uvicorn's logging config extended to cover the app logger and the log file."""
    from uvicorn.config import LOGGING_CONFIG

    config = copy.deepcopy(LOGGING_CONFIG)
    config["formatters"]["file"] = {"format": "%(asctime)s %(levelname)s %(name)s: %(message)s"}
    config["handlers"]["file"] = {
        "class": "logging.FileHandler",
        "formatter": "file",
        "filename": str(LOG_FILE),
        "encoding": "utf-8",
    }
    config["loggers"]["better_diffusion_ui"] = {
        "handlers": ["default"],
        "level": "INFO",
        "propagate": False,
    }
    for logger in ("better_diffusion_ui", "uvicorn", "uvicorn.access"):
        config["loggers"][logger]["handlers"].append("file")
    config["loggers"]["uvicorn.access"]["filters"] = [skip_health_check]
    return config


def serve(host: str = "127.0.0.1", port: int = 8765) -> None:
    """Start the uvicorn server for the FastAPI application."""
    import uvicorn

    from . import server

    srv = uvicorn.Server(uvicorn.Config(server.app, host=host, port=port, log_config=build_log_config()))
    server.app.state.uvicorn_server = srv
    handle_exit = srv.handle_exit

    def on_exit(sig, frame) -> None:
        server.stop_work()
        handle_exit(sig, frame)

    srv.handle_exit = on_exit
    startup = srv.startup

    async def startup_then_show_url(sockets=None) -> None:
        await startup(sockets)
        show_access_url(host, port)

    srv.startup = startup_then_show_url
    # uvicorn re-raises Ctrl-C after its graceful shutdown; it is a normal exit, not a crash
    with contextlib.suppress(KeyboardInterrupt):
        srv.run()


def lan_ip() -> str:
    """Return this machine's LAN IPv4 address (UDP connect sends no packets; it only picks a route)."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("10.254.254.254", 1))
            return s.getsockname()[0]
        except OSError:
            return "127.0.0.1"


def show_access_url(host: str, port: int) -> None:
    """Print (not log, so the token stays out of log files) the sign-in URL, plus a QR code beyond loopback."""
    import segno

    from . import auth

    shown = lan_ip() if host in ("0.0.0.0", "::") else host
    url = f"http://{f'[{shown}]' if ':' in shown else shown}:{port}/#token={auth.token()}"
    print(f"\nOpen this URL in a browser: {url}\n", flush=True)
    if host not in ("127.0.0.1", "localhost", "::1"):
        qr = io.StringIO()
        segno.make(url, error="l").terminal(qr, compact=True)
        # a redirected stdout in a legacy code page (e.g. cp950) cannot encode the block characters
        with contextlib.suppress(UnicodeEncodeError):
            print(qr.getvalue(), end="", flush=True)


def run(argv: list[str] | None = None) -> None:
    """Parse CLI arguments, log import progress, and launch the HTTP server."""
    ap = argparse.ArgumentParser(prog="better-diffusion-ui")
    ap.add_argument(
        "--host",
        default="127.0.0.1",
        help="use 0.0.0.0 to allow LAN (phone) access; the console prints a sign-in URL and QR code with the access token",
    )
    ap.add_argument("--port", type=int, default=8765)
    a, _ = ap.parse_known_args(argv)

    rotate_log(LOG_FILE)
    logging.config.dictConfig(build_log_config())
    sys.excepthook = lambda *exc: log.critical("Uncaught exception", exc_info=exc)
    t0 = time.perf_counter()
    log.info("Starting Better Diffusion UI...")
    if sys.platform == "win32" and not long_paths_enabled():
        log.warning(
            "Windows long path support is disabled; PyTorch may fail to load files with paths longer than "
            "260 characters. To enable it, run this in an administrator Command Prompt: "
            "reg add HKLM\\SYSTEM\\CurrentControlSet\\Control\\FileSystem /v LongPathsEnabled /t REG_DWORD /d 1 /f"
        )
    if sys.platform == "win32" and use_tinycc_without_msvc():
        log.warning(
            "MSVC / Windows SDK not found; Triton will use its bundled TinyCC instead of ROCm's clang-cl. "
            "If torch.compile fails, install Visual Studio Build Tools with 'Desktop development with C++'."
        )
    if sys.platform == "linux":
        set_linux_malloc_defaults()
        if triton_without_c_compiler():
            log.warning(
                "No C compiler (CC, gcc or clang) found; Triton needs one for torch.compile. "
                "Install it (e.g. sudo apt install build-essential) or reinstall with --no-triton."
            )
    from . import worker_process

    worker_process.start()  # after CC/malloc env is set, which the child inherits; it loads the GPU stack while the server loads
    log.info("Loading diffusion libraries and web server...")
    from . import server  # noqa: F401

    info = worker_process.device_info()
    log.info("Loaded in %.1fs (PyTorch %s).", time.perf_counter() - t0, info.torch)
    if not info.gpus:
        log.warning("No GPU detected.")
    for g in info.gpus:
        log.info(
            "%s GPU %d: %s, %.1f GB%s",
            "*" if g.index == info.device_index else " ",
            g.index,
            g.name,
            g.memory / 2**30,
            ", integrated" if g.integrated else "",
        )
    serve(host=a.host, port=a.port)
