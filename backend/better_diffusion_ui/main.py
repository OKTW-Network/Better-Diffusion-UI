import argparse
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
    models.ensure_model_dirs()
    task = asyncio.create_task(jobs.worker())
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
        models.resolve_config_dir(params.architecture, params.config)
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


# In releases the backend serves the built frontend; in development use the Vite dev server
if FRONTEND_DIST.is_dir():
    app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True))


def run() -> None:
    ap = argparse.ArgumentParser(prog="better-diffusion-ui")
    ap.add_argument(
        "--host",
        default="127.0.0.1",
        help="use 0.0.0.0 to allow LAN (phone) access; there is no authentication, so only do this on trusted networks",
    )
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    # ProactorEventLoop closes the listening socket when a client resets before accept (WinError 64),
    # leaving the server unreachable. Fixed upstream by gh-93821 (first 3.14 release after 3.14.10); drop this once the runtime has it.
    uvicorn.run(app, host=a.host, port=a.port, loop="asyncio:SelectorEventLoop")
