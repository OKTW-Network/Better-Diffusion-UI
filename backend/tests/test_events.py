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
    job = _job("a", status="running", step=1, previews=["data:a"])

    def ticked() -> list[dict]:
        events.tick()
        return [m["job"] for m in _drain(q)]

    [first] = ticked()
    assert (first["status"], first["step"], first["previews"]) == ("running", 1, ["data:a"])
    assert ticked() == []
    job.step = 2  # a step without new previews must not resend the old ones
    [msg] = ticked()
    assert msg["step"] == 2
    assert "previews" not in msg
    job.previews = ["data:b1", "data:b2"]
    assert ticked()[0]["previews"] == ["data:b1", "data:b2"]
    job.previews, job.step, job.status = [], 3, "done"  # clearing them is a change too
    [final] = ticked()
    assert (final["status"], final["step"], final["previews"]) == ("done", 3, [])
    assert ticked() == []


def test_job_messages_send_images_only_when_changed_and_include_them_in_snapshot():
    from better_diffusion_ui import store

    def meta(image_id: str) -> store.ImageMeta:
        return store.ImageMeta(
            id=image_id,
            created_at="",
            model="sdxl: x",
            architecture="sdxl",
            components={},
            prompt="cat",
            negative_prompt="",
            width=64,
            height=64,
            steps=3,
            cfg=7.0,
            seed=1,
            sampler="Euler",
            duration_sec=0.1,
        )

    q = _subscriber(job="a")
    job = _job("a", status="running", step=1, images=[meta("img1")])
    events.tick()
    [first] = [m["job"] for m in _drain(q)]
    assert [m["id"] for m in first["images"]] == ["img1"]

    job.step = 2  # step-only tick must omit unchanged images
    events.tick()
    [step_msg] = [m["job"] for m in _drain(q)]
    assert step_msg["step"] == 2 and "images" not in step_msg

    # snapshot still carries the full current image list
    snap = events.snapshot(events.Subscriber(job="a"))
    assert [m["id"] for m in snap["jobs"][0]["images"]] == ["img1"]

    job.images = [meta("img1"), meta("img2")]
    events.tick()
    [append_msg] = [m["job"] for m in _drain(q)]
    assert [m["id"] for m in append_msg["images"]] == ["img1", "img2"]

    job.images = [meta("img2")]  # deletion also sends the updated list
    events.tick()
    [del_msg] = [m["job"] for m in _drain(q)]
    assert [m["id"] for m in del_msg["images"]] == ["img2"]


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
    job = _job("a", status="running", step=1, previews=["data:1"], owner="tab1")
    events.tick()
    assert [m["job"]["previews"] for m in _drain(owner) + _drain(follower)] == [["data:1"], ["data:1"]]
    [msg] = _drain(other)
    assert (msg["job"]["step"], "previews" in msg["job"]) == (1, False)
    job.previews = ["data:2"]  # new previews alone: nothing for the other tab
    events.tick()
    assert (len(_drain(owner)), len(_drain(follower)), _drain(other)) == (1, 1, [])
    snaps = [events.snapshot(events.Subscriber(client=c))["jobs"][0]["previews"] for c in ("tab1", "tab3")]
    assert snaps == [["data:2"], []]


def test_snapshot_lists_unfinished_jobs_in_submission_order_with_their_last_preview():
    _job("a", status="running", previews=["data:a"])
    _job("b")
    events.tick()
    _job("c", status="done")
    events.tick()
    snap = events.snapshot(events.Subscriber(job="a"))
    assert [(j["id"], j["previews"]) for j in snap["jobs"]] == [("a", ["data:a"]), ("b", [])]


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
