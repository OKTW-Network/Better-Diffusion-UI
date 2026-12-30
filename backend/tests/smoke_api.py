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


def pick_local_components(arch, files, variant=None):
    components = {}
    for slot in arch["slots"]:
        local_files = files.get(slot["folder"], [])
        defaults = (variant or {}).get("default_files", {}).get(slot["key"]) or slot.get("default_files", [])
        other_defaults = {
            f
            for v in arch.get("variants", [])
            if v["id"] != (variant or {}).get("id")
            for f in v.get("default_files", {}).get(slot["key"], [])
            if f not in defaults
        }
        pick = next((f for f in defaults if f in local_files), None)
        if pick is None and slot["required"]:
            pick = next((f for f in local_files if f not in other_defaults), None)
        if pick is not None:
            components[slot["key"]] = pick
        elif slot["required"]:
            return None
    return components


catalog = call("GET", "/models")
first_params = None
for arch in catalog["architectures"]:
    for variant in arch.get("variants") or [None]:
        label = f"{arch['id']} ({variant['id']})" if variant else arch["id"]
        components = pick_local_components(arch, catalog["files"], variant)
        if components is None:
            print(f"skip {label}: missing local component(s)")
            continue

        params = {
            "architecture": arch["id"],
            **({"variant": variant["id"]} if variant else {}),
            "components": components,
            "prompt": "太空衣貓咪",
            "negative_prompt": "模糊",
            "width": 256,
            "height": 256,
            "steps": 2,
            "cfg": variant["default_cfg"] if variant else arch["default_cfg"],
            "seed": 1,
        }
        if first_params is None:
            first_params = params

        job = wait(call("POST", "/jobs", params)["id"])
        assert job["status"] == "done", job
        assert len(job["images"]) == 1, job
        with Image.open(store.path_of(job["images"][0]["id"])) as im:
            assert im.info["parameters"].startswith("太空衣貓咪\nNegative prompt: 模糊\nSteps: 2,"), im.info
            meta = json.loads(im.info["better_diffusion_ui"])
            assert meta["seed"] == "1" and meta["architecture"] == arch["id"], meta
            if variant:
                assert meta["variant"] == variant["id"], meta
            assert "cache" not in meta, meta
        assert any(m["id"] == job["images"][0]["id"] for m in call("GET", "/images"))

        caches = variant["caches"] if variant else arch["caches"]
        for cache in caches:
            cache["warmup"] = 3  # leaves some of the 8 steps to skip
            job = wait(call("POST", "/jobs", params | {"sampler": "Euler", "steps": 8, "cache": cache})["id"])
            assert job["status"] == "done", job
            with Image.open(store.path_of(job["images"][0]["id"])) as im:
                assert json.loads(im.info["better_diffusion_ui"])["cache"] == cache, im.info
        print(f"smoke {label} ok")

if first_params is None:
    print(f"No architecture has its local .safetensors files ready in {catalog['models_dir']}.")
    sys.exit(1)

# Batch generation: batch_size=2, batch_count=2 produces 4 images with incrementing seeds and batch metadata
batch_job = wait(
    call("POST", "/jobs", first_params | {"batch_size": 2, "batch_count": 2, "batch_seed_mode": "increment"})["id"]
)
assert batch_job["status"] == "done" and len(batch_job["images"]) == 4, batch_job
assert [img["seed"] for img in batch_job["images"]] == ["1", "2", "3", "4"], batch_job["images"]
assert [img["batch_pos"] for img in batch_job["images"]] == [0, 1, 2, 3], batch_job["images"]
with Image.open(store.path_of(batch_job["images"][0]["id"])) as im:
    assert "Batch size: 2, Batch count: 2, Batch pos: 0" in im.info["parameters"], im.info
print("smoke batch ok")

# Cancel while queued: submit two, cancel the second before it starts; no image should be saved
blocker = call("POST", "/jobs", first_params | {"steps": 50})
queued = call("POST", "/jobs", first_params)
call("DELETE", f"/jobs/{queued['id']}")
assert wait(queued["id"])["status"] == "cancelled"
assert wait(blocker["id"])["status"] == "done"

# Cancel while running: goes through diffusers' _interrupt
before = len(call("GET", "/images"))
running = call("POST", "/jobs", first_params | {"steps": 150})
while (state := call("GET", f"/jobs/{running['id']}"))["step"] < 2:
    if state["status"] in ("done", "error", "cancelled"):
        break
    time.sleep(0.01)
call("DELETE", f"/jobs/{running['id']}")
job = wait(running["id"])
assert job["status"] == "cancelled" and job["step"] < 150, job
assert len(call("GET", "/images")) == before

print("smoke ok")
