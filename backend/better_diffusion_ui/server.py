import asyncio
import logging
import tomllib
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

from fastapi import Body, Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, Response, StreamingResponse
from PIL.Image import DecompressionBombError, UnidentifiedImageError

from . import (
    auth,
    civitai,
    civitai_downloads,
    events,
    jobs,
    library,
    models,
    profiles,
    schemas,
    settings,
    static,
    store,
    tags,
    vram,
    worker_process,
)

log = logging.getLogger(__name__)
VERSION = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8"))[
    "project"
]["version"]
FRONTEND_DIST = Path(__file__).resolve().parents[2] / "frontend" / "dist"
_IMMUTABLE = {"Cache-Control": "private, max-age=31536000, immutable"}


@asynccontextmanager
async def lifespan(_: FastAPI):
    log.info("Preparing model directories: %s", models.MODELS)
    models.ensure_model_dirs()
    profiles.ensure_profiles_dir()
    if FRONTEND_DIST.is_dir():
        log.info("Serving web UI from: %s", FRONTEND_DIST)
    log.info("System settings: %s", settings.format_settings(settings.load()))
    tasks = [asyncio.create_task(t) for t in (jobs.worker(), civitai_downloads.worker(), events.broadcaster())]
    log.info("Background job worker started.")
    yield
    for task in tasks:
        task.cancel()
    log.info("Background workers stopped.")


async def _no_store(response: Response) -> None:
    """Default for JSON routes; FastAPI ignores it when a route returns its own Response."""
    response.headers["Cache-Control"] = "no-store"


app = FastAPI(title="Better Diffusion UI", version=VERSION, lifespan=lifespan, dependencies=[Depends(_no_store)])
app.add_middleware(events.OriginMiddleware)
app.add_middleware(auth.TokenMiddleware)


def _job(job_id: str) -> jobs.Job:
    if job := jobs.jobs.get(job_id):
        return job
    raise HTTPException(404, "job not found")


@app.get("/api/health")
def health() -> schemas.HealthInfo:
    return schemas.HealthInfo(**worker_process.device_info().model_dump(), version=VERSION)


@app.get("/api/settings")
def get_settings() -> settings.SystemSettings:
    return settings.load()


@app.put("/api/settings")
def update_settings(body: settings.SystemSettings) -> settings.SystemSettings:
    saved = settings.save(body)
    events.post("settings", settings=saved.model_dump(mode="json"))
    events.invalidate("health")  # the GPU in use follows device_index
    return saved


@app.get("/api/profiles", response_model=list[profiles.Profile], response_model_exclude_unset=True)
def list_profiles() -> list[profiles.Profile]:
    return profiles.list_profiles()


@app.post("/api/profiles", status_code=201, response_model=profiles.Profile, response_model_exclude_unset=True)
def create_profile(body: profiles.ProfileWrite) -> profiles.Profile:
    created = profiles.create(body)
    events.invalidate("profiles")
    return created


@app.put("/api/profiles/{profile_id}", response_model=profiles.Profile, response_model_exclude_unset=True)
def replace_profile(profile_id: str, body: profiles.ProfileWrite) -> profiles.Profile:
    try:
        updated = profiles.replace(profile_id, body)
    except ValueError as e:
        raise HTTPException(409, str(e)) from e
    if updated is None:
        raise HTTPException(404, "profile not found")
    events.invalidate("profiles")
    return updated


@app.patch("/api/profiles/{profile_id}", response_model=profiles.Profile, response_model_exclude_unset=True)
def patch_profile(profile_id: str, body: profiles.ProfilePatch) -> profiles.Profile:
    try:
        updated = profiles.patch(profile_id, body)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    if updated is None:
        raise HTTPException(404, "profile not found")
    events.invalidate("profiles")
    return updated


@app.delete("/api/profiles/{profile_id}", status_code=204)
def delete_profile(profile_id: str) -> None:
    if not profiles.delete(profile_id):
        raise HTTPException(404, "profile not found")
    events.invalidate("profiles")


@app.post("/api/gc", status_code=204)
def collect_garbage() -> None:
    worker_process.free_memory()


def stop_work() -> None:
    log.info("Stopping active jobs, downloads, and event streams...")
    for job in list(jobs.jobs.values()):
        jobs.cancel(job)
    civitai_downloads.shutdown()
    events.close_all()  # open event streams would otherwise block uvicorn's graceful shutdown


# DELETE, not POST: a cross-site page cannot send it without a CORS preflight, which this app never allows
@app.delete("/api/server", status_code=204)
def shutdown_server(request: Request) -> None:
    srv = getattr(request.app.state, "uvicorn_server", None)
    if srv is None:
        raise HTTPException(503, "shutdown is only available when started via better-diffusion-ui")
    log.info("Server shutdown requested via API")
    stop_work()
    srv.should_exit = True


@app.get("/api/models")
def list_models() -> schemas.ModelsCatalog:
    return models.catalog()


@app.post("/api/vram-estimate")
def estimate_vram(body: vram.VramRequest) -> vram.VramEstimate | None:
    """Memory a generation would need, with the requested or saved settings; null while a component is missing or unreadable."""
    try:
        return vram.estimate(body, body.settings or settings.load())
    except (OSError, ValueError, KeyError, TypeError):  # the last two: a header that is JSON but not safetensors
        return None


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
    updated = library.update_meta(
        target,
        trigger_words=words,
        default_prompt=body.default_prompt.strip(),
        preferred_weight=body.preferred_weight,
        notes=body.notes,
    )
    log.info(
        "Updated metadata for %s/%s: trigger_words=%r, preferred_weight=%s, default_prompt=%r, notes=%r",
        folder,
        name,
        updated.trigger_words,
        updated.preferred_weight,
        updated.default_prompt,
        updated.notes,
    )
    return _changed_entry(folder, target)


@app.delete("/api/models", status_code=204)
def delete_model(folder: str, name: str) -> None:
    target = _model(folder, name)
    try:
        library.delete_model(target)
    except OSError as e:
        log.warning("Failed to delete model %s/%s: %s", folder, name, e)
        raise HTTPException(409, f"cannot delete model: {e}") from e
    log.info("Deleted model %s/%s", folder, name)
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
    target = await asyncio.to_thread(_model, folder, name)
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
    source = f"image {image_id}" if image_id is not None else f"upload ({len(data)} bytes)"
    log.info("Updated cover for %s/%s from %s", folder, name, source)
    return await asyncio.to_thread(_changed_entry, folder, target)


@app.delete("/api/models/cover")
def delete_model_cover(folder: str, name: str) -> library.ModelEntry:
    target = _model(folder, name)
    library.remove_cover(target)
    library.update_meta(target, cover_nsfw=False)
    log.info("Removed cover for %s/%s", folder, name)
    return _changed_entry(folder, target)


@app.delete("/api/models/calibration")
def delete_model_calibration(folder: str, name: str) -> library.ModelEntry:
    """Go back to the built-in cache calibration."""
    target = _model(folder, name)
    library.update_meta(target, calibration=None)
    log.info("Removed cache calibration for %s/%s", folder, name)
    return _changed_entry(folder, target)


@app.post("/api/models/identify")
def identify_model(folder: str, name: str) -> civitai.IdentifyResult:
    target = _model(folder, name)
    try:
        found = civitai.identify(target)
    except civitai.CivitaiError as e:
        log.warning("Failed to identify %s/%s on Civitai: %s", folder, name, e)
        raise HTTPException(502, str(e)) from e
    entry = _changed_entry(folder, target) if found else library.entry(folder, target)
    if found:
        if ref := entry.meta.civitai:
            log.info(
                "Identified %s/%s on Civitai: %s / %s (model=%d, version=%d)",
                folder,
                name,
                ref.model_name,
                ref.version_name,
                ref.model_id,
                ref.version_id,
            )
        else:
            log.info("Identified %s/%s on Civitai", folder, name)
    else:
        log.info("Model %s/%s not found on Civitai", folder, name)
    return civitai.IdentifyResult(found=found, entry=entry)


@app.get("/api/civitai")
def civitai_status() -> civitai.CivitaiStatus:
    return civitai.status()


@app.put("/api/civitai/key")
def set_civitai_key(key: Annotated[str | None, Body(embed=True)] = None) -> civitai.CivitaiStatus:
    civitai.set_api_key(key)
    st = civitai.status()
    log.info("Civitai API key %s", "updated" if st.has_key else "cleared")
    events.invalidate("civitai-status")
    return st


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


# async so they run on the event loop, the only thread that touches civitai_downloads.downloads and its queue
@app.get("/api/civitai/downloads")
async def list_downloads() -> list[civitai_downloads.Download]:
    return list(civitai_downloads.downloads.values())


@app.post("/api/civitai/downloads")
async def start_download(body: civitai_downloads.DownloadRequest) -> civitai_downloads.Download:
    try:
        return await civitai_downloads.submit(body)
    except civitai.CivitaiError as e:
        raise HTTPException(502, str(e)) from e
    except FileExistsError as e:
        raise HTTPException(409, str(e)) from e
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


@app.delete("/api/civitai/downloads/{download_id}")
async def cancel_download(download_id: str) -> civitai_downloads.Download:
    """Cancel a running download, or dismiss a finished one from the list."""
    dl = civitai_downloads.downloads.get(download_id)
    if dl is None:
        raise HTTPException(404, "download not found")
    if dl.status in civitai_downloads.FINAL:
        del civitai_downloads.downloads[download_id]
    else:
        civitai_downloads.cancel(dl)
    return dl


def _danbooru_tags(refresh: bool) -> tags.TagList:
    try:
        return tags.danbooru(refresh)
    except OSError as e:  # URLError and HTTPError are OSErrors
        log.warning("Failed to fetch Danbooru tags: %s", e)
        raise HTTPException(502, f"failed to fetch Danbooru tags: {e}") from e


@app.get("/api/tags/danbooru")
def get_danbooru_tags() -> tags.TagList:
    return _danbooru_tags(refresh=False)


@app.post("/api/tags/danbooru")
def refresh_danbooru_tags() -> tags.TagList:
    result = _danbooru_tags(refresh=True)
    events.invalidate("danbooru-tags")
    return result


# async so they run on the event loop, the only thread that touches jobs.jobs and its queue
@app.post("/api/jobs")
async def create_job(params: models.GenerateParams, calibrate: bool = False) -> jobs.Job:
    """Queue a generation, or with `calibrate` one that fits the model's cache calibration to these settings."""
    if calibrate and params.steps < schemas.MIN_CALIBRATION_STEPS:
        raise HTTPException(400, f"calibration needs at least {schemas.MIN_CALIBRATION_STEPS} steps")
    try:
        await asyncio.to_thread(
            models.resolve_components, params.architecture, params.components, allow_missing_defaults=True
        )
    except (FileNotFoundError, ValueError) as e:
        raise HTTPException(400, str(e)) from e
    return jobs.submit(params, owner=events.origin.get(), calibrate=calibrate)


@app.get("/api/jobs/{job_id}")
async def get_job(job_id: str) -> jobs.Job:
    return _job(job_id)


@app.delete("/api/jobs/{job_id}")
async def cancel_job(job_id: str) -> jobs.Job:
    job = _job(job_id)
    jobs.cancel(job)
    return job


@app.get("/api/events", response_class=StreamingResponse)
async def server_events(client: str | None = None, job: str | None = None):
    """SSE, one JSON message per event: `snapshot` on connect, then `job`, `downloads`, `image_deleted`,
    `model_entry` (one changed library entry), `settings` (the saved settings), `invalidate` (query keys to
    refetch), `ping`, and `shutdown` before the server stops. Messages caused by a request carry its X-Client-Id as `origin`.

    `client` is the tab's X-Client-Id. Previews of a job only go to the tab that submitted it, or that follows
    it as `job` (a job submitted before a reload); a `job` message omits `previews` and `images` when unchanged
    since the previous message, and clients keep their previous values otherwise.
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
    for job in list(jobs.jobs.values()):
        if any(m.id == image_id for m in job.images):
            job.images = [m for m in job.images if m.id != image_id]
    log.info("Deleted image %s", image_id)
    events.post("image_deleted", id=image_id)


# In releases the backend serves the built frontend; in development use the Vite dev server
if FRONTEND_DIST.is_dir():
    app.mount("/", static.PrecompressedStaticFiles(directory=FRONTEND_DIST, html=True))
