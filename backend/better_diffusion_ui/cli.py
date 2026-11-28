"""Lightweight CLI entrypoint so startup progress prints before heavy ML imports."""

from __future__ import annotations

import argparse
import time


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

    t0 = time.perf_counter()
    print("Starting Better Diffusion UI...", flush=True)
    print("Loading PyTorch...", flush=True)
    import torch  # noqa: F401

    print("Loading diffusion libraries and web server...", flush=True)
    from . import main

    info = main.engine.device_info()
    gpu_label = info.gpu or "CPU / no GPU detected"
    print(
        f"Loaded in {time.perf_counter() - t0:.1f}s (PyTorch {info.torch}, GPU: {gpu_label}).",
        flush=True,
    )
    main.serve(host=a.host, port=a.port)
