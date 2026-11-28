import asyncio
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from . import engine, jobs, models, settings, store

FRONTEND_DIST = Path(__file__).resolve().parents[2] / "frontend" / "dist"


@asynccontextmanager
async def lifespan(_: FastAPI):
    print(f"Preparing model directories: {models.MODELS}", flush=True)
    models.ensure_model_dirs()
    if FRONTEND_DIST.is_dir():
        print(f"Serving web UI from: {FRONTEND_DIST}", flush=True)
    task = asyncio.create_task(jobs.worker())
    print("Background job worker started.", flush=True)
    yield
    task.cancel()


app = FastAPI(title="Better Diffusion UI", lifespan=lifespan)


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


@app.get("/api/models")
def list_models() -> models.ModelsCatalog:
    return models.catalog()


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
    job.cancel = True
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


# In releases the backend serves the built frontend; in development use the Vite dev server
if FRONTEND_DIST.is_dir():
    app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True))


def serve(host: str = "127.0.0.1", port: int = 8765) -> None:
    """Start the uvicorn server for the FastAPI application."""
    print(f"Starting server on http://{host}:{port}...", flush=True)
    # ProactorEventLoop closes the listening socket when a client resets before accept (WinError 64),
    # leaving the server unreachable. Fixed upstream by gh-93821 (first 3.14 release after 3.14.10); drop this once the runtime has it.
    uvicorn.run(app, host=host, port=port, loop="asyncio:SelectorEventLoop")


def run(argv: list[str] | None = None) -> None:
    """Delegate to the lightweight CLI entrypoint for backwards compatibility."""
    from .cli import run as cli_run

    cli_run(argv)
