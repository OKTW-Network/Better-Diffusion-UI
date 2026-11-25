"""Smoke test against a running backend (uses the GPU): uv run python tests/smoke_api.py"""

import json
import time
import urllib.request

from PIL import Image

from better_diffusion_ui import store

BASE = "http://127.0.0.1:8765/api"
MODEL = "hf-internal-testing/tiny-stable-diffusion-xl-pipe"


def call(method, path, body=None):
    req = urllib.request.Request(
        BASE + path,
        method=method,
        data=json.dumps(body).encode() if body else None,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req) as r:
        return json.load(r)


def wait(job_id):
    while (job := call("GET", f"/jobs/{job_id}"))["status"] not in ("done", "error", "cancelled"):
        time.sleep(0.1)
    return job


params = dict(model=MODEL, prompt="太空衣貓咪", negative_prompt="模糊", width=256, height=256, steps=5, cfg=5, seed=1)

job = wait(call("POST", "/jobs", params)["id"])
assert job["status"] == "done", job
with Image.open(store.path_of(job["image"]["id"])) as im:
    assert im.info["parameters"].startswith("太空衣貓咪\nNegative prompt: 模糊\nSteps: 5,"), im.info
    assert json.loads(im.info["better_diffusion_ui"])["seed"] == 1
assert any(m["id"] == job["image"]["id"] for m in call("GET", "/images"))

# Cancel while queued: submit two, cancel the second before it starts; no image should be saved
call("POST", "/jobs", params | {"steps": 50})
queued = call("POST", "/jobs", params)
call("DELETE", f"/jobs/{queued['id']}")
assert wait(queued["id"])["status"] == "cancelled"

# Cancel while running: goes through diffusers' _interrupt
before = len(call("GET", "/images"))
running = call("POST", "/jobs", params | {"steps": 150})
while call("GET", f"/jobs/{running['id']}")["step"] < 2:
    time.sleep(0.01)
call("DELETE", f"/jobs/{running['id']}")
job = wait(running["id"])
assert job["status"] == "cancelled" and job["step"] < 150, job
assert len(call("GET", "/images")) == before

print("smoke ok")
