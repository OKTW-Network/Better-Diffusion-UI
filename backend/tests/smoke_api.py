"""Smoke test against a running backend (uses the GPU): uv run python tests/smoke_api.py"""

import json
import sys
import time
import urllib.request

from PIL import Image

from better_diffusion_ui import auth, store

BASE = "http://127.0.0.1:8765/api"
COOKIE = f"{auth.COOKIE}={auth.token()}"


def call(method, path, body=None):
    req = urllib.request.Request(
        BASE + path,
        method=method,
        data=json.dumps(body).encode() if body else None,
        headers={"Content-Type": "application/json", "Cookie": COOKIE},
    )
    with urllib.request.urlopen(req) as r:
        return json.load(r)


def wait(job_id):
    while (job := call("GET", f"/jobs/{job_id}"))["status"] not in ("done", "error", "cancelled"):
        time.sleep(0.1)
    return job


def pick_local_components(arch, files):
    components = {}
    no_defaults = not any(slot.get("default_files") for slot in arch["slots"])
    for slot in arch["slots"]:
        local_files = files.get(slot["folder"], [])
        defaults = slot.get("default_files", [])
        pick = next((f for f in defaults if f in local_files), None)
        # a checkpoint, or any slot of an architecture without auto-download defaults (MiniMax H3 Image), takes any
        # local file
        if pick is None and (slot["key"] == "checkpoint" or no_defaults) and local_files:
            pick = local_files[0]
        if pick is not None:
            components[slot["key"]] = pick
        elif slot["required"]:
            return None
    return components


catalog = call("GET", "/models")
first_params = None
for arch in catalog["architectures"]:
    components = pick_local_components(arch, catalog["files"])
    if components is None:
        print(f"skip {arch['id']}: missing local component(s)")
        continue

    params = {
        "architecture": arch["id"],
        "components": components,
        "prompt": "太空衣貓咪",
        "negative_prompt": "模糊",
        "width": 256,
        "height": 256,
        "steps": 2,  # fixed-sampling architectures run their own step count
        "cfg": arch["default_cfg"],
        "seed": 1,
    }
    if first_params is None:
        first_params = params

    job = wait(call("POST", "/jobs", params)["id"])
    assert job["status"] == "done", job
    with Image.open(store.path_of(job["image"]["id"])) as im:
        steps = arch["default_steps"] if arch["fixed_sampling"] else 2
        assert im.info["parameters"].startswith(f"太空衣貓咪\nNegative prompt: 模糊\nSteps: {steps},"), im.info
        meta = json.loads(im.info["better_diffusion_ui"])
        assert meta["seed"] == "1" and meta["architecture"] == arch["id"], meta
    assert any(m["id"] == job["image"]["id"] for m in call("GET", "/images"))
    print(f"smoke {arch['id']} ok")

if first_params is None:
    print(f"No architecture has its local .safetensors files ready in {catalog['models_dir']}.")
    sys.exit(1)

# Cancel while queued: submit two, cancel the second before it starts; no image should be saved
blocker = call("POST", "/jobs", first_params | {"steps": 50})
queued = call("POST", "/jobs", first_params)
call("DELETE", f"/jobs/{queued['id']}")
assert wait(queued["id"])["status"] == "cancelled"
assert wait(blocker["id"])["status"] == "done"

# Cancel while running: goes through diffusers' _interrupt
before = len(call("GET", "/images"))
running = call("POST", "/jobs", first_params | {"steps": 150})
while call("GET", f"/jobs/{running['id']}")["step"] < 2:
    time.sleep(0.01)
call("DELETE", f"/jobs/{running['id']}")
job = wait(running["id"])
assert job["status"] == "cancelled" and job["step"] < 150, job
assert len(call("GET", "/images")) == before

print("smoke ok")
