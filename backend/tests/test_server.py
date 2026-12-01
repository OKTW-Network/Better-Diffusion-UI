from types import SimpleNamespace

from fastapi.testclient import TestClient

from better_diffusion_ui import engine, jobs, server


def test_shutdown_cancels_jobs_and_stops_server(monkeypatch):
    job = jobs.Job(id="j1", params=engine.GenerateParams(architecture="sdxl", prompt="x"), status="running")
    monkeypatch.setattr(jobs, "jobs", {job.id: job})
    client = TestClient(server.app)

    assert client.delete("/api/server").status_code == 503

    srv = SimpleNamespace(should_exit=False)
    monkeypatch.setattr(server.app.state, "uvicorn_server", srv, raising=False)
    assert client.delete("/api/server").status_code == 204
    assert srv.should_exit and job.cancel


def test_cancel_aborts_xet_download_only_for_running_job(monkeypatch):
    params = engine.GenerateParams(architecture="sdxl", prompt="x")
    running = jobs.Job(id="r", params=params, status="running")
    queued = jobs.Job(id="q", params=params)
    monkeypatch.setattr(jobs, "jobs", {"r": running, "q": queued})
    aborts: list[None] = []
    monkeypatch.setattr(server, "abort_xet_session", lambda: aborts.append(None))
    client = TestClient(server.app)

    assert client.delete("/api/jobs/q").json()["status"] == "cancelled"
    assert queued.cancel and aborts == []
    client.delete("/api/jobs/r")
    assert running.cancel and running.status == "running" and len(aborts) == 1
