import asyncio
import logging
import mimetypes
import os
import stat
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from huggingface_hub.utils._xet import abort_xet_session
from starlette.datastructures import Headers
from starlette.staticfiles import NotModifiedResponse, StaticFiles

from . import auth, engine, jobs, models, settings, store, tags

log = logging.getLogger(__name__)
FRONTEND_DIST = Path(__file__).resolve().parents[2] / "frontend" / "dist"


@asynccontextmanager
async def lifespan(_: FastAPI):
    log.info("Preparing model directories: %s", models.MODELS)
    models.ensure_model_dirs()
    if FRONTEND_DIST.is_dir():
        log.info("Serving web UI from: %s", FRONTEND_DIST)
    task = asyncio.create_task(jobs.worker())
    log.info("Background job worker started.")
    yield
    task.cancel()


app = FastAPI(title="Better Diffusion UI", lifespan=lifespan)
app.add_middleware(auth.TokenMiddleware)


def _job(job_id: str) -> jobs.Job:
    if job := jobs.jobs.get(job_id):
        return job
    raise HTTPException(404, "job not found")


@app.get("/api/health")
def health() -> engine.DeviceInfo:
    return engine.device_info()


@app.get("/api/settings")
def get_settings() -> settings.SystemSettings:
    return settings.load()


@app.put("/api/settings")
def update_settings(body: settings.SystemSettings) -> settings.SystemSettings:
    return settings.save(body)


@app.post("/api/gc", status_code=204)
def collect_garbage() -> None:
    engine.free_memory()


def stop_work() -> None:
    for job in jobs.jobs.values():  # running SSE streams would otherwise block uvicorn's graceful shutdown
        jobs.cancel(job)
    abort_xet_session()


# DELETE, not POST: a cross-site page cannot send it without a CORS preflight, which this app never allows
@app.delete("/api/server", status_code=204)
def shutdown_server(request: Request) -> None:
    srv = getattr(request.app.state, "uvicorn_server", None)
    if srv is None:
        raise HTTPException(503, "shutdown is only available when started via better-diffusion-ui")
    stop_work()
    srv.should_exit = True


@app.get("/api/models")
def list_models() -> models.ModelsCatalog:
    return models.catalog()


def _danbooru_tags(refresh: bool) -> tags.TagList:
    try:
        return tags.danbooru(refresh)
    except OSError as e:  # URLError and HTTPError are OSErrors
        raise HTTPException(502, f"failed to fetch Danbooru tags: {e}") from e


@app.get("/api/tags/danbooru")
def get_danbooru_tags() -> tags.TagList:
    return _danbooru_tags(refresh=False)


@app.post("/api/tags/danbooru")
def refresh_danbooru_tags() -> tags.TagList:
    return _danbooru_tags(refresh=True)


@app.post("/api/jobs")
def create_job(params: engine.GenerateParams) -> jobs.Job:
    try:
        models.resolve_components(params.architecture, params.components, allow_missing_defaults=True)
    except (FileNotFoundError, ValueError) as e:
        raise HTTPException(400, str(e)) from e
    return jobs.submit(params)


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> jobs.Job:
    return _job(job_id)


@app.delete("/api/jobs/{job_id}")
def cancel_job(job_id: str) -> jobs.Job:
    job = _job(job_id)
    jobs.cancel(job)
    # hf_xet ignores exceptions from its progress callback, so a running model download must be aborted here
    if job.status == "running":
        abort_xet_session()
    return job


@app.get("/api/jobs/{job_id}/events", response_class=StreamingResponse)
async def job_events(job_id: str):
    """SSE: push the Job JSON whenever it changes; close once the job is finished."""
    job = _job(job_id)

    async def stream():
        last = None
        while True:
            final = job.status in jobs.FINAL
            data = job.model_dump_json()
            if data != last:
                yield f"data: {data}\n\n"
                last = data
            if final:
                return
            await asyncio.sleep(0.05)

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/images")
def list_images() -> list[store.ImageMeta]:
    return store.list_images()


@app.get("/api/images/{image_id}.png", response_class=FileResponse)
def get_image(image_id: str):
    path = store.path_of(image_id)
    if not path or not path.is_file():
        raise HTTPException(404, "image not found")
    return FileResponse(path, media_type="image/png")


@app.delete("/api/images/{image_id}", status_code=204)
def delete_image(image_id: str) -> None:
    if not store.delete(image_id):
        raise HTTPException(404, "image not found")


_ENCODINGS = (("br", ".br"), ("gzip", ".gz"))
_ENCODING_EXT = dict(_ENCODINGS)


def _accepted_encodings(header: str) -> list[str]:
    """Return supported encodings ('br', 'gzip') sorted by descending q-value (br before gzip on ties)."""
    ranked: list[tuple[float, int, str]] = []
    for item in header.split(","):
        token, *params = [p.strip().lower() for p in item.split(";")]
        if token not in _ENCODING_EXT:
            continue
        q = 1.0
        valid = True
        for param in params:
            if param.startswith("q="):
                try:
                    q = float(param[2:])
                except ValueError:
                    valid = False
                break
        if valid and 0 < q <= 1:
            ranked.append((q, 1 if token == "br" else 0, token))
    ranked.sort(reverse=True)
    seen: set[str] = set()
    return [enc for _, _, enc in ranked if not (enc in seen or seen.add(enc))]


class PrecompressedStaticFiles(StaticFiles):
    def file_response(
        self,
        full_path: str | os.PathLike[str],
        stat_result: os.stat_result,
        scope,
        status_code: int = 200,
    ):
        request_headers = Headers(scope=scope)
        target_path: str | os.PathLike[str] = full_path
        target_stat = stat_result
        headers: dict[str, str] = {"Vary": "Accept-Encoding"}
        media_type: str | None = None

        path_str = os.fspath(full_path)
        if not path_str.endswith((".br", ".gz")):
            for encoding in _accepted_encodings(request_headers.get("accept-encoding", "")):
                candidate = f"{path_str}{_ENCODING_EXT[encoding]}"
                try:
                    candidate_stat = os.stat(candidate)
                except OSError:
                    continue
                if stat.S_ISREG(candidate_stat.st_mode):
                    target_path = candidate
                    target_stat = candidate_stat
                    headers["Content-Encoding"] = encoding
                    media_type = mimetypes.guess_type(path_str)[0] or "application/octet-stream"
                    break

        response = FileResponse(
            target_path,
            status_code=status_code,
            stat_result=target_stat,
            headers=headers,
            media_type=media_type,
        )
        if self.is_not_modified(response.headers, request_headers):
            return NotModifiedResponse(response.headers)
        return response


# In releases the backend serves the built frontend; in development use the Vite dev server
if FRONTEND_DIST.is_dir():
    app.mount("/", PrecompressedStaticFiles(directory=FRONTEND_DIST, html=True))
