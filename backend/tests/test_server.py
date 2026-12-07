import os
import stat
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from better_diffusion_ui import auth, engine, jobs, server


@pytest.fixture(autouse=True)
def fixed_token(monkeypatch):
    monkeypatch.setattr(auth, "token", lambda: "secret")


def _client() -> TestClient:
    return TestClient(server.app, cookies={auth.COOKIE: "secret"})


def test_api_requires_cookie_set_by_auth():
    client = TestClient(server.app)
    assert client.get("/api/settings").status_code == 401
    assert client.post("/api/auth", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.post("/api/auth").status_code == 401
    assert client.get("/api/settings").status_code == 401

    assert client.post("/api/auth", headers={"Authorization": "Bearer secret"}).status_code == 204
    assert client.get("/api/settings").status_code == 200


def test_shutdown_cancels_jobs_and_stops_server(monkeypatch):
    job = jobs.Job(id="j1", params=engine.GenerateParams(architecture="sdxl", prompt="x"), status="running")
    monkeypatch.setattr(jobs, "jobs", {job.id: job})
    client = _client()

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
    client = _client()

    assert client.delete("/api/jobs/q").json()["status"] == "cancelled"
    assert queued.cancel and aborts == []
    client.delete("/api/jobs/r")
    assert running.cancel and running.status == "running" and len(aborts) == 1


def test_auth_token_creates_and_reloads_file(tmp_path, monkeypatch):
    monkeypatch.undo()  # undo the autouse fixed_token fixture to test the real auth.token()
    token_path = tmp_path / "token"
    monkeypatch.setattr(auth, "TOKEN_PATH", token_path)
    auth.token.cache_clear()
    try:
        t1 = auth.token()
        assert len(t1) >= 16 and token_path.read_text(encoding="utf-8").strip() == t1
        if os.name != "nt":
            assert stat.S_IMODE(token_path.stat().st_mode) == 0o600
        auth.token.cache_clear()
        assert auth.token() == t1
    finally:
        auth.token.cache_clear()
