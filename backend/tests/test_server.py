import asyncio
import os
import stat
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from better_diffusion_ui import auth, civitai_downloads, events, jobs, models, schemas, server, store, worker_process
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


def test_images_stay_cached_while_json_is_never_stored(tmp_path, monkeypatch, fixed_token):
    monkeypatch.setattr(store, "OUTPUTS", tmp_path)
    meta = store.save(Image.new("RGB", (64, 64)), FIELDS)
    client = _client()

    assert client.get("/api/images").headers.get_list("cache-control") == ["no-store"]
    for url in (f"/api/images/{meta.id}.png", f"/api/images/{meta.id}.thumb.webp"):
        (value,) = client.get(url).headers.get_list("cache-control")
        assert "immutable" in value


def test_shutdown_cancels_jobs_and_stops_server(monkeypatch, fixed_token):
    job = jobs.Job(id="j1", params=models.GenerateParams(architecture="sdxl", prompt="x"), status="running")
    monkeypatch.setattr(jobs, "jobs", {job.id: job})
    monkeypatch.setattr(civitai_downloads, "_shutting_down", False)
    monkeypatch.setattr(civitai_downloads, "downloads", {})
    monkeypatch.setattr(events, "_closed", False)
    monkeypatch.setattr(events, "_loop", None)
    client = _client()

    assert client.delete("/api/server").status_code == 503

    orig_cancel = jobs.cancel

    def cancel_with_concurrent_submit(j: jobs.Job) -> None:
        orig_cancel(j)
        if "j2" not in jobs.jobs:
            jobs.jobs["j2"] = jobs.Job(
                id="j2", params=models.GenerateParams(architecture="sdxl", prompt="y"), status="queued"
            )

    monkeypatch.setattr(jobs, "cancel", cancel_with_concurrent_submit)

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


def test_job_endpoints_run_on_event_loop(monkeypatch, fixed_token):
    async def idle():
        await asyncio.Event().wait()

    monkeypatch.setattr(jobs, "jobs", {})
    monkeypatch.setattr(jobs, "_queue", asyncio.Queue())
    monkeypatch.setattr(jobs, "worker", idle)
    monkeypatch.setattr(civitai_downloads, "worker", idle)
    monkeypatch.setattr(events, "broadcaster", idle)
    monkeypatch.setattr(models, "ensure_model_dirs", lambda: None)
    monkeypatch.setattr(models, "resolve_components", lambda *_a, **_k: {})
    loops: list[tuple[str, asyncio.AbstractEventLoop]] = []
    orig_submit, orig_job, orig_cancel = jobs.submit, server._job, jobs.cancel

    def wrap_submit(*args, **kwargs):
        loops.append(("submit", asyncio.get_running_loop()))
        return orig_submit(*args, **kwargs)

    def wrap_job(*args, **kwargs):
        loops.append(("job", asyncio.get_running_loop()))
        return orig_job(*args, **kwargs)

    def wrap_cancel(*args, **kwargs):
        loops.append(("cancel", asyncio.get_running_loop()))
        return orig_cancel(*args, **kwargs)

    monkeypatch.setattr(jobs, "submit", wrap_submit)
    monkeypatch.setattr(server, "_job", wrap_job)
    monkeypatch.setattr(jobs, "cancel", wrap_cancel)

    with _client() as client:
        res = client.post("/api/jobs", json={"architecture": "sdxl", "prompt": "cat", "steps": 2, "seed": 1})
        assert res.status_code == 200
        job_id = res.json()["id"]
        assert client.get(f"/api/jobs/{job_id}").json()["status"] == "queued"
        assert client.delete(f"/api/jobs/{job_id}").json()["status"] == "cancelled"

    assert [name for name, _ in loops] == ["submit", "job", "job", "cancel"]
    assert len({loop for _, loop in loops}) == 1


def test_health_includes_backend_version(monkeypatch, fixed_token):
    info = schemas.DeviceInfo(
        torch="2.15.0",
        cuda=None,
        hip=None,
        xpu=None,
        gpu="Test GPU",
        device_index=0,
        gpus=[],
        triton=False,
        fused_matmul=False,
        int8_attention=False,
    )
    monkeypatch.setattr(worker_process, "device_info", lambda: info)
    res = _client().get("/api/health")
    assert res.status_code == 200
    assert res.json()["version"] == server.VERSION
    assert res.json()["gpu"] == "Test GPU"


def test_auth_and_civitai_key_logs_never_leak_secrets(tmp_path, monkeypatch, caplog, fixed_token):
    from better_diffusion_ui import civitai

    monkeypatch.setattr(civitai, "KEY_PATH", tmp_path / "civitai_token")
    client = TestClient(server.app)
    with caplog.at_level("INFO", logger="better_diffusion_ui"):
        assert client.post("/api/auth", headers={"Authorization": "Bearer wrong-secret"}).status_code == 401
        assert client.post("/api/auth", headers={"Authorization": "Bearer secret"}).status_code == 204
        authed = _client()
        assert authed.put("/api/civitai/key", json={"key": "civ-super-secret"}).status_code == 200
        assert authed.put("/api/civitai/key", json={"key": ""}).status_code == 200

    assert "Rejected invalid auth token" in caplog.text
    assert "Client authenticated" in caplog.text
    assert "Civitai API key updated" in caplog.text
    assert "Civitai API key cleared" in caplog.text
    for secret in ("wrong-secret", "secret", "civ-super-secret"):
        assert secret not in caplog.text
