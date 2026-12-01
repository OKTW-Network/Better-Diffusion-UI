"""Lightweight CLI and server entrypoint so startup progress logs before heavy ML imports."""

from __future__ import annotations

import argparse
import copy
import logging
import logging.config
import sys
import time

log = logging.getLogger(__name__)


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
    from pathlib import Path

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


def build_log_config() -> dict:
    """Return Uvicorn's logging config extended to cover the app logger."""
    from uvicorn.config import LOGGING_CONFIG

    config = copy.deepcopy(LOGGING_CONFIG)
    config["loggers"]["better_diffusion_ui"] = {
        "handlers": ["default"],
        "level": "INFO",
        "propagate": False,
    }
    return config


def serve(host: str = "127.0.0.1", port: int = 8765) -> None:
    """Start the uvicorn server for the FastAPI application."""
    import uvicorn

    from . import server

    # ProactorEventLoop closes the listening socket when a client resets before accept (WinError 64),
    # leaving the server unreachable. Fixed upstream by gh-93821 (first 3.14 release after 3.14.10); drop this once the runtime has it.
    srv = uvicorn.Server(
        uvicorn.Config(
            server.app,
            host=host,
            port=port,
            loop="asyncio:SelectorEventLoop",
            log_config=build_log_config(),
        )
    )
    server.app.state.uvicorn_server = srv
    srv.run()


def run(argv: list[str] | None = None) -> None:
    """Parse CLI arguments, log import progress, and launch the HTTP server."""
    ap = argparse.ArgumentParser(prog="better-diffusion-ui")
    ap.add_argument(
        "--host",
        default="127.0.0.1",
        help="use 0.0.0.0 to allow LAN (phone) access; there is no authentication, so only do this on trusted networks",
    )
    ap.add_argument("--port", type=int, default=8765)
    a, _ = ap.parse_known_args(argv)

    logging.config.dictConfig(build_log_config())
    t0 = time.perf_counter()
    log.info("Starting Better Diffusion UI...")
    if sys.platform == "win32" and not long_paths_enabled():
        log.warning(
            "Windows long path support is disabled; PyTorch may fail to load files with paths longer than "
            "260 characters. To enable it, run this in an administrator Command Prompt: "
            "reg add HKLM\\SYSTEM\\CurrentControlSet\\Control\\FileSystem /v LongPathsEnabled /t REG_DWORD /d 1 /f"
        )
    log.info("Loading PyTorch...")
    import torch  # noqa: F401

    if sys.platform == "win32" and use_tinycc_without_msvc():
        log.warning(
            "MSVC / Windows SDK not found; Triton will use its bundled TinyCC instead of ROCm's clang-cl. "
            "If torch.compile fails, install Visual Studio Build Tools with 'Desktop development with C++'."
        )
    log.info("Loading diffusion libraries and web server...")
    from . import server

    info = server.engine.device_info()
    gpu_label = info.gpu or "CPU / no GPU detected"
    log.info("Loaded in %.1fs (PyTorch %s, GPU: %s).", time.perf_counter() - t0, info.torch, gpu_label)
    serve(host=a.host, port=a.port)
