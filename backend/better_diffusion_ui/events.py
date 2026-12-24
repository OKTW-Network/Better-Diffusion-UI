"""Server-sent events: one stream per browser tab carries job progress, downloads and data changes.

A single broadcaster task diffs jobs and downloads every TICK and fans each message out, encoded once, to every
subscriber. Handlers and worker threads report other changes with `post`, which is thread-safe.
"""

import asyncio
import json
import logging
import time
from collections import deque
from collections.abc import AsyncIterator
from contextvars import ContextVar
from dataclasses import dataclass, field

from starlette.datastructures import Headers

from . import civitai_downloads, jobs

log = logging.getLogger(__name__)
TICK = 0.05
DOWNLOAD_INTERVAL = 0.25
PING_INTERVAL = 5.0
QUEUE_SIZE = 64

# the tab whose request caused a posted message; it has applied the change itself and skips the message
origin: ContextVar[str | None] = ContextVar("events_origin", default=None)


@dataclass(eq=False)
class Subscriber:
    """One open stream: the tab's id and the job it followed when it connected (one submitted before a reload)."""

    client: str | None = None
    job: str | None = None
    queue: asyncio.Queue[str | None] = field(default_factory=lambda: asyncio.Queue(QUEUE_SIZE))

    def follows(self, job: jobs.Job) -> bool:
        """Only a follower gets the job's previews; other tabs never show them."""
        return job.id == self.job or (self.client is not None and job.owner == self.client)


_posted: deque[str] = deque()  # encoded; append and popleft are thread-safe
_subscribers: set[Subscriber] = set()
_loop: asyncio.AbstractEventLoop | None = None
_closed = False

# last message per job id: state without previews/images, sent previews, sent image ids, and dumped images
_UNSENT = object()
_job_state: dict[str, tuple[dict, list[str], tuple[str, ...], list[dict]]] = {}
# ids whose final state went out. shortcut: never pruned, like jobs.jobs; prune both together if that grows too large
_finished: set[str] = set()
_downloads: list[dict] = []
_downloads_at = 0.0


class OriginMiddleware:
    """Take the requesting tab's id from the X-Client-Id header for `post` (sync handlers get a copy of the context)."""

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        token = origin.set(Headers(scope=scope).get("x-client-id"))
        try:
            await self.app(scope, receive, send)
        finally:
            origin.reset(token)


def post(kind: str, **fields: object) -> None:
    """Queue a message for every subscriber; callable from any thread. Fields must be JSON-ready (`mode="json"`
    dumps): encoding here fails the request that posted, not the broadcaster."""
    msg = {"type": kind, **fields}
    if (tab := origin.get()) is not None:
        msg["origin"] = tab
    _posted.append(_encode(msg))


def invalidate(*keys: str) -> None:
    """Tell clients to refetch these query keys of frontend/src/api/queryKeys.ts."""
    post("invalidate", keys=list(keys))


def _encode(msg: dict) -> str:
    return f"data: {json.dumps(msg, separators=(',', ':'), ensure_ascii=False)}\n\n"


def _drop(sub: Subscriber, last: str | None = None) -> None:
    _subscribers.discard(sub)
    while not sub.queue.empty():
        sub.queue.get_nowait()
    if last is not None:
        sub.queue.put_nowait(last)
    sub.queue.put_nowait(None)


def _send(data: str, job: jobs.Job | None = None, others: str | None = None) -> None:
    """Queue encoded data for every subscriber; with `job`, the ones not following it get `others` (None: nothing)."""
    for sub in list(_subscribers):
        out = data if job is None or sub.follows(job) else others
        if out is None:
            continue
        try:
            sub.queue.put_nowait(out)
        except asyncio.QueueFull:  # too slow (e.g. a phone on weak Wi-Fi): it reconnects and resyncs
            _drop(sub)


def _send_jobs() -> None:
    for job in list(jobs.jobs.values()):
        if job.id in _finished:
            continue
        previews = list(job.previews)
        current_images = list(job.images)
        # `final` from the dump, not a separate read: a job cancelled in between would stay in snapshots.
        # A job finishing on the event loop sets images, status and previews without yielding to this tick
        state = job.model_dump(mode="json", exclude={"previews", "images"})
        last, sent_previews, sent_ids, prev_dumped = _job_state.get(job.id, (None, _UNSENT, _UNSENT, []))
        image_ids = tuple(m.id for m in current_images)
        images_changed = image_ids != sent_ids
        if images_changed:
            prev_by_id = {d["id"]: d for d in prev_dumped}
            dumped_images = [prev_by_id.get(m.id) or m.model_dump(mode="json") for m in current_images]
        else:
            dumped_images = prev_dumped
        base = state | {"images": dumped_images} if images_changed else state
        base_changed = state != last or images_changed
        if base_changed or previews != sent_previews:
            # steps, images and previews arrive separately; omitting unchanged previews and images avoids O(N^2) traffic
            followers = _encode(
                {"type": "job", "job": base if previews == sent_previews else base | {"previews": previews}}
            )
            others = _encode({"type": "job", "job": base}) if base_changed else None
            _send(followers, job, others)
            _job_state[job.id] = (state, previews, image_ids, dumped_images)
        if state["status"] in jobs.FINAL:
            _finished.add(job.id)
            _job_state.pop(job.id, None)
            if job.calibrate:
                invalidate("model-library")


def _download_message(now: float) -> dict | None:
    global _downloads, _downloads_at
    if now - _downloads_at < DOWNLOAD_INTERVAL:
        return None
    _downloads_at = now
    current = [d.model_dump(mode="json") for d in civitai_downloads.downloads.values()]
    if current == _downloads:
        return None
    was_done = {d["id"] for d in _downloads if d["status"] == "done"}
    _downloads = current
    if any(d["status"] == "done" and d["id"] not in was_done for d in current):
        invalidate("models", "model-library")  # tick sends posted messages after this downloads message
    return {"type": "downloads", "downloads": current}


def tick(now: float | None = None) -> None:
    """Send what changed since the last tick; runs on the event loop."""
    _send_jobs()
    if (msg := _download_message(time.monotonic() if now is None else now)) is not None:
        _send(_encode(msg))
    while _posted:
        _send(_posted.popleft())


def snapshot(sub: Subscriber) -> dict:
    """Unfinished jobs and downloads as last broadcast, so later diffs apply on top of it."""
    active = []
    for job_id, (state, sent_previews, _ids, dumped_images) in _job_state.items():
        job = jobs.jobs.get(job_id)
        active.append(state | {"images": dumped_images, "previews": sent_previews if job and sub.follows(job) else []})
    return {"type": "snapshot", "jobs": active, "downloads": _downloads, "now": round(time.time(), 2)}


async def broadcaster() -> None:
    global _loop
    _loop = asyncio.get_running_loop()
    while True:
        try:
            tick()
        except Exception:
            # streams keep pinging without it, so clients would never notice live updates stopped
            log.exception("Server events tick failed")
        await asyncio.sleep(TICK)


def _close_all() -> None:
    global _closed
    _closed = True
    # clients show offline at once instead of waiting out their grace period for a reconnect
    bye = _encode({"type": "shutdown"})
    for sub in list(_subscribers):
        _drop(sub, bye)


def close_all() -> None:
    """End every stream so uvicorn's graceful shutdown does not wait on them; callable from any thread."""
    if _loop is not None and not _loop.is_closed():
        _loop.call_soon_threadsafe(_close_all)


async def stream(client: str | None = None, job: str | None = None) -> AsyncIterator[str]:
    if _closed:
        return
    sub = Subscriber(client, job)
    _subscribers.add(sub)
    try:
        yield "retry: 2000\n" + _encode(snapshot(sub))
        while True:
            try:
                data = await asyncio.wait_for(sub.queue.get(), PING_INTERVAL)
            except TimeoutError:
                # a data message, not an SSE comment: the client's watchdog only sees messages;
                # frequent, so a tab notices a lost connection within seconds
                data = _encode({"type": "ping"})
            if data is None:
                return
            yield data
    finally:
        _subscribers.discard(sub)
