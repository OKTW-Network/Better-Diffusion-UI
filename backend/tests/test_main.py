import logging
import os
import signal
import sys
import sysconfig
import threading
import time
from types import SimpleNamespace

from better_diffusion_ui import civitai_downloads, events, jobs, main, models, schemas, server, worker_process
from better_diffusion_ui.main import rotate_log


def test_rotate_log_keeps_only_previous_run(tmp_path):
    log = tmp_path / "logs" / "latest.log"
    rotate_log(log)
    log.write_text("run 1")
    rotate_log(log)
    log.write_text("run 2")
    rotate_log(log)

    assert not log.exists()
    assert sorted(p.name for p in log.parent.iterdir()) == ["previous.log"]
    assert (log.parent / "previous.log").read_text() == "run 2"


def test_access_log_hides_only_successful_health_checks():
    def logged(path: str, status: int) -> bool:
        args = ("1.2.3.4:5", "GET", path, "1.1", status)
        return main.skip_health_check(logging.LogRecord("uvicorn.access", logging.INFO, "", 0, "%s", args, None))

    assert not logged("/api/health", 200)
    assert not logged("/api/health?x=1", 200)
    assert logged("/api/health", 500)
    assert not logged("/api/events", 200)
    assert logged("/api/events", 401)
    assert logged("/api/jobs", 200)


def test_triton_falls_back_to_tinycc_only_without_msvc(monkeypatch, tmp_path):
    tcc = tmp_path / "triton" / "runtime" / "tcc" / "tcc.exe"
    clang_cl = tmp_path / "_rocm_sdk_core" / "lib" / "llvm" / "bin" / "clang-cl.exe"
    for f in (tcc, clang_cl):
        f.parent.mkdir(parents=True)
        f.touch()
    monkeypatch.setattr(sysconfig, "get_path", lambda name: str(tmp_path))
    msvc: list = [None, [], []]
    winsdk: list = [["ucrt"], []]
    utils = SimpleNamespace(find_msvc=lambda env_only: msvc, find_winsdk=lambda env_only: winsdk)
    monkeypatch.setitem(sys.modules, "triton.windows_utils", utils)
    monkeypatch.setenv("CC", "user-cc")

    assert main.use_tinycc_without_msvc() is None

    monkeypatch.delenv("CC")
    msvc[0] = "cl.exe"
    assert main.use_tinycc_without_msvc() is None
    assert "CC" not in os.environ

    msvc[0] = None
    assert main.use_tinycc_without_msvc() == str(tcc)
    assert os.environ["CC"] == str(tcc)


def test_ctrl_c_cancels_jobs_and_exits_cleanly(monkeypatch):
    job = jobs.Job(id="j1", params=models.GenerateParams(architecture="sdxl", prompt="x"), status="running")
    monkeypatch.setattr(jobs, "jobs", {job.id: job})
    monkeypatch.setattr(civitai_downloads, "_shutting_down", False)
    monkeypatch.setattr(civitai_downloads, "downloads", {})
    monkeypatch.setattr(events, "_closed", False)
    monkeypatch.setattr(events, "_loop", None)
    monkeypatch.setattr(models, "ensure_model_dirs", lambda: None)
    monkeypatch.setattr(main, "build_log_config", lambda: None)
    monkeypatch.setattr(main, "show_access_url", lambda host, port: None)
    monkeypatch.setattr(server.app.state, "uvicorn_server", None, raising=False)

    def press_ctrl_c() -> None:
        while not getattr(server.app.state.uvicorn_server, "started", False):
            time.sleep(0.05)
        signal.raise_signal(signal.SIGINT)

    threading.Thread(target=press_ctrl_c, daemon=True).start()
    main.serve(port=0)
    assert job.cancel


def test_cli_ignores_unknown_args(monkeypatch, tmp_path):
    served: list[tuple[str, int]] = []
    monkeypatch.setattr(main, "LOG_FILE", tmp_path / "latest.log")
    monkeypatch.setattr(main.logging.config, "dictConfig", lambda _cfg: None)
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)
    monkeypatch.setattr(main, "use_tinycc_without_msvc", lambda: None)
    monkeypatch.setattr(main, "set_linux_malloc_defaults", lambda: None)
    monkeypatch.setattr(main, "serve", lambda host, port: served.append((host, port)))
    monkeypatch.setattr(worker_process, "start", lambda: None)
    monkeypatch.setattr(
        worker_process,
        "device_info",
        lambda: schemas.DeviceInfo(
            torch="2.15.0",
            cuda=None,
            hip=None,
            xpu=None,
            gpu=None,
            device_index=None,
            gpus=[],
            triton=False,
            fused_matmul=False,
            int8_attention=False,
        ),
    )

    main.run(["--gpu", "amd", "--host", "0.0.0.0", "--port", "9000"])
    assert served == [("0.0.0.0", 9000)]
