import asyncio
import logging
import mimetypes
import os
import stat
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

from fastapi import Body, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, Response, StreamingResponse
from PIL.Image import DecompressionBombError, UnidentifiedImageError
from starlette.datastructures import Headers
from starlette.staticfiles import NotModifiedResponse, StaticFiles

from . import auth, civitai, events, generation, jobs, library, models, settings, store, tags

log = logging.getLogger(__name__)
FRONTEND_DIST = Path(__file__).resolve().parents[2] / "frontend" / "dist"
_IMMUTABLE = {"Cache-Control": "private, max-age=31536000, immutable"}


@asynccontextmanager
async def lifespan(_: FastAPI):
    log.info("Preparing model directories: %s", models.MODELS)
    models.ensure_model_dirs()
    if FRONTEND_DIST.is_dir():
        log.info("Serving web UI from: %s", FRONTEND_DIST)
    tasks = [asyncio.create_task(t) for t in (jobs.worker(), civitai.worker(), events.broadcaster())]
    log.info("Background job worker started.")
    yield
    for task in tasks:
        task.cancel()


app = FastAPI(title="Better Diffusion UI", lifespan=lifespan)
app.add_middleware(events.OriginMiddleware)
app.add_middleware(auth.TokenMiddleware)


def _job(job_id: str) -> jobs.Job:
    if job := jobs.jobs.get(job_id):
        return job
    raise HTTPException(404, "job not found")


@app.get("/api/health")
def health() -> models.DeviceInfo:
    return generation.device_info()


@app.get("/api/settings")
def get_settings() -> settings.SystemSettings:
    return settings.load()


@app.put("/api/settings")
def update_settings(body: settings.SystemSettings) -> settings.SystemSettings:
    saved = settings.save(body)
    events.post("settings", settings=saved.model_dump(mode="json"))
    events.invalidate("health")  # the GPU in use follows device_index
    return saved


@app.post("/api/gc", status_code=204)
def collect_garbage() -> None:
    generation.free_memory()


def stop_work() -> None:
    for job in jobs.jobs.values():
        jobs.cancel(job)
    civitai.shutdown()
    events.close_all()  # open event streams would otherwise block uvicorn's graceful shutdown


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


def _changed_entry(folder: str, target: Path) -> library.ModelEntry:
    """The entry after a change, also sent to other tabs: replacing one entry beats refetching the library."""
    entry = library.entry(folder, target)
    events.post("model_entry", entry=entry.model_dump(mode="json"))
    return entry


def _model(folder: str, name: str) -> Path:
    try:
        return library.resolve(folder, name)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    except FileNotFoundError as e:
        raise HTTPException(404, str(e)) from e


@app.get("/api/models/library")
def model_library() -> list[library.ModelEntry]:
    return library.list_entries()


@app.get("/api/models/header")
def model_header(folder: str, name: str) -> library.HeaderInfo:
    return library.header_info(_model(folder, name))


@app.put("/api/models/meta")
def update_model_meta(folder: str, name: str, body: library.ModelMetaUpdate) -> library.ModelEntry:
    target = _model(folder, name)
    words = [w.strip() for w in body.trigger_words if w.strip()]
    library.update_meta(
        target,
        trigger_words=words,
        default_prompt=body.default_prompt.strip(),
        preferred_weight=body.preferred_weight,
        notes=body.notes,
    )
    return _changed_entry(folder, target)


@app.delete("/api/models", status_code=204)
def delete_model(folder: str, name: str) -> None:
    target = _model(folder, name)
    try:
        library.delete_model(target)
    except OSError as e:
        raise HTTPException(409, f"cannot delete model: {e}") from e
    events.invalidate("models", "model-library")


@app.get("/api/models/cover", response_class=FileResponse)
def model_cover(folder: str, name: str):
    cover = library.cover_path(_model(folder, name))
    if cover is None:
        raise HTTPException(404, "no cover")
    return FileResponse(cover, headers=_IMMUTABLE)


@app.put("/api/models/cover")
async def set_model_cover(request: Request, folder: str, name: str, image_id: str | None = None) -> library.ModelEntry:
    """Cover from a history image (`image_id`) or from an uploaded image in the request body."""
    target = _model(folder, name)
    if image_id is not None:
        path = store.path_of(image_id)
        if not path or not path.is_file():
            raise HTTPException(404, "image not found")
        data = await asyncio.to_thread(path.read_bytes)
    else:
        data = await request.body()
    try:
        await asyncio.to_thread(library.save_cover, target, data)
    except (UnidentifiedImageError, DecompressionBombError, OSError, ValueError) as e:
        raise HTTPException(400, f"not a readable image: {e}") from e
    return _changed_entry(folder, target)


@app.delete("/api/models/cover")
def delete_model_cover(folder: str, name: str) -> library.ModelEntry:
    target = _model(folder, name)
    library.remove_cover(target)
    library.update_meta(target, cover_nsfw=False)
    return _changed_entry(folder, target)


@app.post("/api/models/identify")
def identify_model(folder: str, name: str) -> civitai.IdentifyResult:
    target = _model(folder, name)
    try:
        found = civitai.identify(target)
    except civitai.CivitaiError as e:
        raise HTTPException(502, str(e)) from e
    entry = _changed_entry(folder, target) if found else library.entry(folder, target)
    return civitai.IdentifyResult(found=found, entry=entry)


@app.get("/api/civitai")
def civitai_status() -> civitai.CivitaiStatus:
    return civitai.status()


@app.put("/api/civitai/key")
def set_civitai_key(key: Annotated[str | None, Body(embed=True)] = None) -> civitai.CivitaiStatus:
    civitai.set_api_key(key)
    events.invalidate("civitai-status")
    return civitai.status()


@app.get("/api/civitai/models")
def search_civitai(
    query: str = "",
    types: Annotated[list[str] | None, Query()] = None,
    base_models: Annotated[list[str] | None, Query()] = None,
    sort: str = "Highest Rated",
    nsfw: bool = False,
    cursor: str | None = None,
    period: Literal["AllTime", "Year", "Month", "Week", "Day"] = "AllTime",
) -> civitai.CivitaiSearch:
    try:
        return civitai.search(query, types, base_models, sort, nsfw, cursor, period)
    except civitai.CivitaiError as e:
        raise HTTPException(502, str(e)) from e


# async so they run on the event loop, the only thread that touches civitai.downloads and its queue
@app.get("/api/civitai/downloads")
async def list_downloads() -> list[civitai.Download]:
    return list(civitai.downloads.values())


@app.post("/api/civitai/downloads")
async def start_download(body: civitai.DownloadRequest) -> civitai.Download:
    try:
        return await civitai.submit(body)
    except civitai.CivitaiError as e:
        raise HTTPException(502, str(e)) from e
    except FileExistsError as e:
        raise HTTPException(409, str(e)) from e
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


@app.delete("/api/civitai/downloads/{download_id}")
async def cancel_download(download_id: str) -> civitai.Download:
    """Cancel a running download, or dismiss a finished one from the list."""
    dl = civitai.downloads.get(download_id)
    if dl is None:
        raise HTTPException(404, "download not found")
    if dl.status in civitai.FINAL:
        del civitai.downloads[download_id]
    else:
        civitai.cancel(dl)
    return dl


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
    result = _danbooru_tags(refresh=True)
    events.invalidate("danbooru-tags")
    return result


@app.post("/api/jobs")
def create_job(params: models.GenerateParams) -> jobs.Job:
    try:
        models.resolve_components(params.architecture, params.components, allow_missing_defaults=True)
    except (FileNotFoundError, ValueError) as e:
        raise HTTPException(400, str(e)) from e
    return jobs.submit(params, owner=events.origin.get())


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> jobs.Job:
    return _job(job_id)


@app.delete("/api/jobs/{job_id}")
def cancel_job(job_id: str) -> jobs.Job:
    job = _job(job_id)
    jobs.cancel(job)
    return job


@app.get("/api/events", response_class=StreamingResponse)
async def server_events(client: str | None = None, job: str | None = None):
    """SSE, one JSON message per event: `snapshot` on connect, then `job`, `downloads`, `image_deleted`,
    `model_entry` (one changed library entry), `settings` (the saved settings), `invalidate` (query keys to
    refetch), `ping`, and `shutdown` before the server stops. Messages caused by a request carry its X-Client-Id as `origin`.

    `client` is the tab's X-Client-Id. Previews of a job only go to the tab that submitted it, or that follows
    it as `job` (a job submitted before a reload); a `job` message only includes `preview` when it changed,
    and clients keep the previous one otherwise.
    """
    return StreamingResponse(
        events.stream(client, job),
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
    # ids are never reused and images are never rewritten, so the browser may keep them forever
    return FileResponse(path, media_type="image/png", headers=_IMMUTABLE)


@app.get("/api/images/{image_id}.thumb.webp", response_class=Response)
def get_thumbnail(image_id: str):
    path = store.path_of(image_id)
    if not path or not path.is_file():
        raise HTTPException(404, "image not found")
    try:
        # made on every request, never stored; the browser cache keeps it, so each image is decoded once per browser
        data = store.thumbnail(path)
    except (DecompressionBombError, OSError, ValueError) as e:  # e.g. truncated: the listing reads only the header
        raise HTTPException(404, f"image not readable: {e}") from e
    return Response(data, media_type="image/webp", headers=_IMMUTABLE)


@app.delete("/api/images/{image_id}", status_code=204)
def delete_image(image_id: str) -> None:
    if not store.delete(image_id):
        raise HTTPException(404, "image not found")
    events.post("image_deleted", id=image_id)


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
