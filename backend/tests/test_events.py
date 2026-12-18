import asyncio
import json
from pathlib import Path

import pytest

from better_diffusion_ui import civitai_downloads, events, jobs, models


@pytest.fixture(autouse=True)
def fresh_events(monkeypatch):
    monkeypatch.setattr(events, "_posted", events.deque())
    monkeypatch.setattr(events, "_subscribers", set())
    monkeypatch.setattr(events, "_loop", None)
    monkeypatch.setattr(events, "_closed", False)
    monkeypatch.setattr(events, "_job_state", {})
    monkeypatch.setattr(events, "_finished", set())
    monkeypatch.setattr(events, "_downloads", [])
    monkeypatch.setattr(events, "_downloads_at", float("-inf"))
    monkeypatch.setattr(jobs, "jobs", {})
    monkeypatch.setattr(civitai_downloads, "downloads", {})


def _subscriber(size: int = events.QUEUE_SIZE, client: str | None = None, job: str | None = None) -> asyncio.Queue:
    sub = events.Subscriber(client, job, asyncio.Queue(size))
    events._subscribers.add(sub)
    return sub.queue


def _drain(q: asyncio.Queue) -> list[dict]:
    out = []
    while not q.empty():
        data = q.get_nowait()
        out.append(None if data is None else json.loads(data.removeprefix("data: ").strip()))
    return out


def _job(job_id: str, **fields) -> jobs.Job:
    params = models.GenerateParams(
        architecture="sdxl", components={"checkpoint": "sdxl.safetensors"}, prompt="cat", steps=3, seed=1
    )
    job = jobs.Job(id=job_id, params=params, total_steps=3, **fields)
    jobs.jobs[job.id] = job
    return job


def test_job_messages_send_each_preview_once_and_stop_after_the_final_state():
    q = _subscriber(job="a")
    job = _job("a", status="running", step=1, preview="data:a")

    def ticked() -> list[dict]:
        events.tick()
        return [m["job"] for m in _drain(q)]

    [first] = ticked()
    assert (first["status"], first["step"], first["preview"]) == ("running", 1, "data:a")
    assert ticked() == []
    job.step = 2  # a step without a new preview must not resend the old one
    [msg] = ticked()
    assert msg["step"] == 2
    assert "preview" not in msg
    job.preview = "data:b"
    assert ticked()[0]["preview"] == "data:b"
    job.preview, job.step, job.status = None, 3, "done"  # clearing it is a change too
    [final] = ticked()
    assert (final["status"], final["step"], final["preview"]) == ("done", 3, None)
    assert ticked() == []


def test_job_that_finishes_between_ticks_still_sends_its_final_state():
    q = _subscriber()
    job = _job("a")
    job.status = "cancelled"  # cancelled while queued, before any tick saw it
    events.tick()
    assert [m["job"]["status"] for m in _drain(q)] == ["cancelled"]


def test_job_cancelled_while_a_tick_reads_it_leaves_no_ghost_in_snapshots(monkeypatch):
    _job("a")
    dump = jobs.Job.model_dump

    def cancelled_during_dump(self, **kwargs):
        self.status = "cancelled"  # DELETE /api/jobs/{id} runs in another thread
        return dump(self, **kwargs)

    monkeypatch.setattr(jobs.Job, "model_dump", cancelled_during_dump)
    events.tick()
    assert events.snapshot(events.Subscriber())["jobs"] == []


def test_previews_only_go_to_tabs_following_the_job():
    owner, follower, other = _subscriber(client="tab1"), _subscriber(client="tab2", job="a"), _subscriber()
    job = _job("a", status="running", step=1, preview="data:1", owner="tab1")
    events.tick()
    assert [m["job"]["preview"] for m in _drain(owner) + _drain(follower)] == ["data:1", "data:1"]
    [msg] = _drain(other)
    assert (msg["job"]["step"], "preview" in msg["job"]) == (1, False)
    job.preview = "data:2"  # a new preview alone: nothing for the other tab
    events.tick()
    assert (len(_drain(owner)), len(_drain(follower)), _drain(other)) == (1, 1, [])
    snaps = [events.snapshot(events.Subscriber(client=c))["jobs"][0]["preview"] for c in ("tab1", "tab3")]
    assert snaps == ["data:2", None]


def test_snapshot_lists_unfinished_jobs_in_submission_order_with_their_last_preview():
    _job("a", status="running", preview="data:a")
    _job("b")
    events.tick()
    _job("c", status="done")
    events.tick()
    snap = events.snapshot(events.Subscriber(job="a"))
    assert [(j["id"], j["preview"]) for j in snap["jobs"]] == [("a", "data:a"), ("b", None)]


def test_finished_download_refreshes_the_model_lists():
    q = _subscriber()
    dl = civitai_downloads.Download.model_construct(
        id="d", folder="loras", name="x.safetensors", model_name="x", file_id=1, url="u", model={}
    )
    civitai_downloads.downloads[dl.id] = dl
    events.tick(now=0)
    dl.status = "done"
    events.tick(now=0.1)  # within DOWNLOAD_INTERVAL: held back
    events.tick(now=1)
    msgs = _drain(q)
    assert [m["type"] for m in msgs] == ["downloads", "downloads", "invalidate"]
    assert msgs[1]["downloads"][0]["status"] == "done"
    assert msgs[2]["keys"] == ["models", "model-library"]


def test_posted_messages_reach_every_subscriber():
    a, b = _subscriber(), _subscriber()
    events.invalidate("settings", "health")
    events.tick()
    assert _drain(a) == _drain(b) == [{"type": "invalidate", "keys": ["settings", "health"]}]


def test_posted_message_names_the_tab_that_caused_it(monkeypatch):
    from fastapi.testclient import TestClient

    from better_diffusion_ui import auth, server, store

    monkeypatch.setattr(auth, "token", lambda: "secret")
    monkeypatch.setattr(store, "delete", lambda image_id: True)
    client = TestClient(server.app, cookies={auth.COOKIE: "secret"})
    # a sync handler runs in the threadpool, which must still see the requesting tab
    client.delete("/api/images/a", headers={"X-Client-Id": "tab1"})
    client.delete("/api/images/b")
    assert [json.loads(m.removeprefix("data: ")) for m in events._posted] == [
        {"type": "image_deleted", "id": "a", "origin": "tab1"},
        {"type": "image_deleted", "id": "b"},
    ]


def test_unencodable_post_fails_its_caller_and_later_messages_still_go_out():
    q = _subscriber()
    with pytest.raises(TypeError):
        events.post("model_entry", entry={"path": Path("x")})  # a dump without mode="json"
    events.invalidate("settings")
    events.tick()
    assert _drain(q) == [{"type": "invalidate", "keys": ["settings"]}]


def test_full_subscriber_is_dropped_so_it_reconnects():
    slow, ok = _subscriber(size=1), _subscriber()
    events.post("image_deleted", id="1")
    events.post("image_deleted", id="2")
    events.tick()
    assert _drain(slow) == [None]
    assert len(_drain(ok)) == 2
    assert [s.queue for s in events._subscribers] == [ok]


def test_stream_starts_with_a_snapshot_and_ends_on_close_all():
    async def run() -> list[str]:
        events._loop = asyncio.get_running_loop()
        it = events.stream()
        first = await anext(it)
        events.close_all()
        rest = [chunk async for chunk in it]
        return [first, *rest]

    chunks = asyncio.run(run())
    assert chunks[0].startswith("retry: 2000\ndata: ")
    assert json.loads(chunks[0].split("data: ", 1)[1])["type"] == "snapshot"
    # a last message, so clients show offline at once rather than after a reconnect grace period
    assert [json.loads(c.removeprefix("data: ")) for c in chunks[1:]] == [{"type": "shutdown"}]
    assert not events._subscribers
    assert asyncio.run(anext(events.stream(), None)) is None  # later connections end at once
