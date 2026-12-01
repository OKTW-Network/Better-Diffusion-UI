import signal
import threading
import time

from better_diffusion_ui import engine, jobs, main, models, server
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


def test_ctrl_c_cancels_jobs_and_exits_cleanly(monkeypatch):
    job = jobs.Job(id="j1", params=engine.GenerateParams(architecture="sdxl", prompt="x"), status="running")
    monkeypatch.setattr(jobs, "jobs", {job.id: job})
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
