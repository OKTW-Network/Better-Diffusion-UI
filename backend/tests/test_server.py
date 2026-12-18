import os
import stat
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from better_diffusion_ui import auth, civitai, engine, events, jobs, server, store
from tests.test_store import FIELDS


@pytest.fixture
def fixed_token(monkeypatch):
    monkeypatch.setattr(auth, "token", lambda: "secret")


def _client() -> TestClient:
    return TestClient(server.app, cookies={auth.COOKIE: "secret"})


def test_api_requires_cookie_set_by_auth(fixed_token):
    client = TestClient(server.app)
    assert client.get("/api/settings").status_code == 401
    assert client.post("/api/auth", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.post("/api/auth").status_code == 401
    assert client.get("/api/settings").status_code == 401

    assert client.post("/api/auth", headers={"Authorization": "Bearer secret"}).status_code == 204
    assert client.get("/api/settings").status_code == 200


def test_truncated_image_thumbnail_is_404_not_crash(tmp_path, monkeypatch, fixed_token):
    monkeypatch.setattr(store, "OUTPUTS", tmp_path)
    meta = store.save(Image.effect_noise((64, 64), 64), FIELDS)
    path = store.path_of(meta.id)
    path.write_bytes(path.read_bytes()[:-200])  # metadata intact, pixel data cut off
    client = _client()

    assert [m["id"] for m in client.get("/api/images").json()] == [meta.id]
    assert client.get(f"/api/images/{meta.id}.thumb.webp").status_code == 404


def test_shutdown_cancels_jobs_and_stops_server(monkeypatch, fixed_token):
    job = jobs.Job(id="j1", params=engine.GenerateParams(architecture="sdxl", prompt="x"), status="running")
    monkeypatch.setattr(jobs, "jobs", {job.id: job})
    monkeypatch.setattr(civitai, "_shutting_down", False)
    monkeypatch.setattr(civitai, "downloads", {})
    monkeypatch.setattr(events, "_closed", False)
    monkeypatch.setattr(events, "_loop", None)
    client = _client()

    assert client.delete("/api/server").status_code == 503

    srv = SimpleNamespace(should_exit=False)
    monkeypatch.setattr(server.app.state, "uvicorn_server", srv, raising=False)
    assert client.delete("/api/server").status_code == 204
    assert srv.should_exit and job.cancel


def test_auth_token_creates_and_reloads_file(tmp_path, monkeypatch):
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
