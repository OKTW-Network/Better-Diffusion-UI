import asyncio
import hashlib
import io
import json
import os
import stat
import threading
import urllib.error
import urllib.parse
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from safetensors.numpy import save_file

from better_diffusion_ui import auth, civitai, civitai_downloads, jobs, library, models, server


@pytest.fixture
def model_root(tmp_path, monkeypatch):
    monkeypatch.setattr(models, "MODELS", tmp_path)
    monkeypatch.setattr(civitai, "KEY_PATH", tmp_path / "civitai_token")
    return tmp_path


def _png(color="red", size=(800, 600)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def test_target_folders_maps_type_and_base_model():
    assert civitai.target_folders("LORA", "Illustrious") == ["sdxl/lora"]
    assert civitai.target_folders("Checkpoint", "Pony") == ["sdxl/checkpoint"]
    assert civitai.target_folders("Checkpoint", "Anima") == ["anima/transformer", "anima_3_8b/transformer"]
    assert civitai.target_folders("VAE", "Anima") == ["anima/vae"]
    assert civitai.target_folders("Checkpoint", "MOSS Image") == ["moss_image/transformer"]
    assert civitai.target_folders("LORA", "SD 1.5") == []
    assert civitai.target_folders("TextualInversion", "SDXL 1.0") == []


def test_files_attached_to_a_checkpoint_go_into_their_own_folders():
    files = [
        {"id": i, "name": f"{i}.safetensors", "type": type_, "metadata": {"format": "SafeTensor"}}
        for i, type_ in enumerate(("Model", "Diffusion Model", "VAE", "Text Encoder"))
    ]
    version = civitai.parse_version({"id": 1, "baseModel": "ZImageTurbo", "files": files}, "Checkpoint")
    assert [f.folders for f in version.files] == [
        ["z_image_turbo/transformer"],
        ["z_image_turbo/transformer"],
        ["z_image/vae"],
        ["z_image/text_encoder"],
    ]


def test_unrated_images_count_as_nsfw():
    assert [civitai.nsfw_level(v) for v in (2, 0, None, "X")] == [2, 16, 16, 16]


def test_api_key_is_private_and_blank_removes_it(model_root):
    civitai.KEY_PATH.write_text("old", encoding="utf-8")
    civitai.KEY_PATH.chmod(0o644)
    civitai.set_api_key("  new-key \n")
    assert civitai.api_key() == "new-key"
    if os.name != "nt":
        assert stat.S_IMODE(civitai.KEY_PATH.stat().st_mode) == 0o600
    civitai.set_api_key("   ")
    assert civitai.api_key() is None and not civitai.KEY_PATH.exists()


def test_base_model_filters_send_only_names_civitai_knows(model_root, monkeypatch):
    sent = []
    monkeypatch.setattr(civitai, "get_json", lambda path, params: sent.extend(params))
    for option in civitai.status().base_models:
        civitai.search(base_models=[option])
    assert sorted(v for k, v in sent if k == "baseModels") == sorted(civitai.BASE_MODELS)


def test_search_opens_model_by_url_or_id_and_falls_back_to_text(monkeypatch):
    assert civitai.model_ref("https://civitai.com/models/123/some-name?modelVersionId=456") == (123, 456)
    assert civitai.model_ref(" 123 ") == (123, None)
    assert civitai.model_ref("civitai.green/models/7") == (7, None)
    assert civitai.model_ref("anime style 2") is None

    calls = []

    def fake_urlopen(req, timeout):
        path = urllib.parse.urlsplit(req.full_url).path.removeprefix("/api/v1")
        calls.append(path)
        if path == "/models/123":
            versions = [{"id": 1, "baseModel": "Illustrious"}, {"id": 456, "baseModel": "Illustrious"}]
            return io.BytesIO(json.dumps({"id": 123, "name": "M", "type": "LORA", "modelVersions": versions}).encode())
        if path.startswith("/models/"):
            raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, None)
        return io.BytesIO(json.dumps({"items": [], "metadata": {}}).encode())

    monkeypatch.setattr(civitai.urllib.request, "urlopen", fake_urlopen)
    result = civitai.search("https://civitai.com/models/123?modelVersionId=456")
    assert [v.id for v in result.items[0].versions] == [456, 1]
    assert result.items[0].is_lora is True
    assert civitai.parse_model({"id": 2, "type": "Checkpoint"}).is_lora is False
    assert civitai.parse_model({"id": 3, "type": "DoRA"}).is_lora is True
    assert civitai.search("2077").items == [] and calls[-2:] == ["/models/2077", "/models"]


def test_model_references_from_requests_stay_inside_model_folders(model_root):
    (model_root / "sdxl/lora").mkdir(parents=True)
    (model_root / "sdxl/lora/a.safetensors").write_bytes(b"x")
    (model_root / "sdxl/lora/a.bdui.json").write_text("{}")
    (model_root / "sdxl/lora/.civitai_dl_1_b.safetensors").write_bytes(b"x")
    assert library.resolve("sdxl/lora", "a.safetensors") == model_root / "sdxl/lora/a.safetensors"
    for folder, name in (
        ("sdxl", "lora/a.safetensors"),
        ("sdxl/lora", "../lora/a.safetensors"),
        ("..", "x"),
        ("sdxl/lora", "a.bdui.json"),
        ("sdxl/lora", ".civitai_dl_1_b.safetensors"),
    ):
        with pytest.raises(ValueError):
            library.resolve(folder, name)
    with pytest.raises(FileNotFoundError):
        library.resolve("sdxl/lora", "missing.safetensors")


def test_sha256_is_cached_until_the_file_changes(model_root):
    (model_root / "sdxl/lora").mkdir(parents=True)
    target = model_root / "sdxl/lora/a.safetensors"
    target.write_bytes(b"one")
    assert library.sha256(target) == hashlib.sha256(b"one").hexdigest().upper()
    library.update_meta(target, sha256="CACHED")
    assert library.sha256(target) == "CACHED"
    target.write_bytes(b"two!")
    assert library.sha256(target) == hashlib.sha256(b"two!").hexdigest().upper()


def test_loading_hashes_each_single_file_model_once(model_root, monkeypatch, caplog):
    files = {
        "sdxl/checkpoint": ["m-00001-of-00002.safetensors", "m-00002-of-00002.safetensors"],
        "sdxl/vae": ["same.safetensors"],
        "sdxl/lora": ["same.safetensors"],
    }
    for folder, names in files.items():
        (model_root / folder).mkdir(parents=True)
        for name in names:
            (model_root / folder / name).write_bytes(b"x")
    params = models.GenerateParams(
        components={"checkpoint": "m-00001-of-00002.safetensors", "vae": "same.safetensors"},
        loras=[{"file": "same.safetensors"}],
        prompt="cat",
    )
    vae, lora = (model_root / folder / "same.safetensors" for folder in ("sdxl/vae", "sdxl/lora"))
    assert library.unhashed(params) == {vae: vae, lora: lora} and library.hashes(params) == {}

    reporter = jobs._JobReporter(jobs.Job(id="x", params=params))
    library.update_meta(vae, notes="mine")
    for target, digest in ((vae, "V"), (lora, "L")):
        reporter.model_hash(target, digest, target.stat().st_size, target.stat().st_mtime_ns)
    assert library.read_meta(vae).notes == "mine"
    assert library.unhashed(params) == {} and library.hashes(params) == {"vae": "V", "lora:same": "L"}

    vae.write_bytes(b"replaced")
    lora.unlink()
    assert library.hashes(params) == {}  # an image is saved without them
    assert vae in library.unhashed(params)

    def read_only(*_args, **_kwargs):
        raise PermissionError(13, "Access is denied")

    monkeypatch.setattr(library, "update_meta", read_only)
    reporter.model_hash(vae, "V", 8, 1)
    assert "Access is denied" in caplog.text


def test_saving_a_hash_never_loses_a_sidecar_it_cannot_read(model_root, monkeypatch, caplog):
    (model_root / "sdxl/lora").mkdir(parents=True)
    target = model_root / "sdxl/lora/a.safetensors"
    sidecar = library.sidecar_path(target)
    reporter = jobs._JobReporter(jobs.Job(id="x", params=models.GenerateParams(prompt="cat")))

    for broken in ('{"notes": "mine",}', '{"notes": "mine", "preferred_weight": 5}'):
        sidecar.write_text(broken, encoding="utf-8")
        reporter.model_hash(target, "A", 1, 1)
        assert sidecar.with_name("a.bdui.json.bak").read_text(encoding="utf-8") == broken
        assert library.read_meta(target).sha256 == "A"
    assert "a.bdui.json.bak" in caplog.text

    sidecar.write_text('{"notes": "mine"}', encoding="utf-8")

    def locked(_path):
        raise PermissionError(13, "in use by another process")

    with monkeypatch.context() as m:
        m.setattr(library.Path, "read_bytes", locked)
        reporter.model_hash(target, "B", 1, 1)
    assert library.read_meta(target) == library.ModelMeta(notes="mine")
    assert "in use by another process" in caplog.text


def test_cover_replaces_existing_preview_and_header_tags(model_root):
    (model_root / "sdxl/lora").mkdir(parents=True)
    target = model_root / "sdxl/lora/a.safetensors"
    freq = {"10_style": {"1girl": 5, "solo": 9}, "5_bg": {"1girl": 7}}
    save_file({"w": np.zeros(1)}, target, metadata={"ss_tag_frequency": json.dumps(freq)})
    (model_root / "sdxl/lora/a.preview.png").write_bytes(_png())

    library.save_cover(target, _png("blue"), nsfw=True)
    assert sorted(p.name for p in (model_root / "sdxl/lora").iterdir()) == [
        "a.bdui.json",
        "a.preview.webp",
        "a.safetensors",
    ]
    with Image.open(model_root / "sdxl/lora/a.preview.webp") as im:
        assert max(im.size) == library.COVER_MAX_SIDE
    e = library.entry("sdxl/lora", target)
    assert e.cover is not None and e.meta.cover_nsfw
    assert library.header_info(target).tags == ["1girl", "solo"]
    broken = model_root / "sdxl/lora/broken.safetensors"
    broken.write_bytes(b"garbage!")
    assert library.header_info(broken) == library.HeaderInfo()
    broken.unlink()

    with pytest.raises(OSError):
        library.save_cover(target, b"not an image")
    assert library.cover_path(target) is not None


class _Response(io.BytesIO):
    def __init__(self, body: bytes, status: int, length: int | None = None):
        super().__init__(body)
        self.status = status
        self.headers = {"Content-Length": str(len(body) if length is None else length)}


def test_download_resumes_verifies_hash_and_writes_sidecar(model_root, monkeypatch):
    civitai.set_api_key("secret-key")
    (model_root / "sdxl/lora").mkdir(parents=True)
    payload = b"0123456789" * 1000
    part = model_root / "sdxl/lora/.civitai_dl_7_a.safetensors.part"
    part.write_bytes(payload[:4000])
    version = civitai.CivitaiVersion(
        id=2,
        name="v1",
        base_model="Illustrious",
        trained_words=["style"],
        files=[],
        images=[civitai.CivitaiImage(url="https://img/x.jpeg", nsfw_level=1)],
    )
    requests = []
    drop_at = [6000]  # the first request's connection closes early

    def fake_urlopen(req, timeout):
        requests.append(req)
        if req.full_url == "https://img/x.jpeg":
            return _Response(_png(), 200)
        start = int(req.headers["Range"].removeprefix("bytes=").removesuffix("-"))
        end = drop_at.pop() if drop_at else len(payload)
        return _Response(payload[start:end], 206, len(payload) - start)

    monkeypatch.setattr(civitai.urllib.request, "urlopen", fake_urlopen)

    def make(sha):
        return civitai_downloads.Download(
            id="d",
            folder="sdxl/lora",
            name="a.safetensors",
            model_name="A",
            file_id=7,
            url="https://civitai.com/api/download/models/2",
            sha256=sha,
            version=version,
            model={"id": 1, "name": "A", "type": "LORA"},
        )

    dl = make(hashlib.sha256(payload).hexdigest())
    target = model_root / "sdxl/lora/a.safetensors"
    with pytest.raises(civitai.CivitaiError, match="closed early"):
        civitai_downloads._download(dl)
    assert part.stat().st_size == 6000 and not target.exists()
    civitai_downloads._download(dl)
    assert target.read_bytes() == payload and not part.exists()
    assert requests[1].headers["Range"] == "bytes=6000-"
    # the key must not follow the redirect to the storage host
    assert requests[0].unredirected_hdrs["Authorization"] == "Bearer secret-key"
    assert "Authorization" not in requests[0].headers
    meta = library.read_meta(target)
    assert meta.civitai.version_id == 2 and meta.trigger_words == ["style"] and meta.sha256
    assert library.cover_path(target) is not None

    target.unlink()
    part.write_bytes(payload[:4000])
    with pytest.raises(civitai.CivitaiError, match="SHA-256"):
        civitai_downloads._download(make("0" * 64))
    assert not part.exists() and not target.exists()

    # shutdown keeps the partial file for a later resume; a user cancel removes it
    part.write_bytes(payload[:4000])
    dl = make(None)
    monkeypatch.setattr(civitai_downloads, "downloads", {"d": dl})
    monkeypatch.setattr(civitai_downloads, "_shutting_down", False)
    civitai_downloads.shutdown()
    with pytest.raises(InterruptedError):
        civitai_downloads._download(dl)
    assert part.exists()
    civitai_downloads._shutting_down = False
    with pytest.raises(InterruptedError):
        civitai_downloads._download(dl)
    assert not part.exists()

    # HTTP 416 (partial file already complete) reports 100% while verifying hash and saving metadata.
    part.write_bytes(payload)
    dl_416 = make(hashlib.sha256(payload).hexdigest())

    def fake_416(req, timeout):
        if req.full_url == "https://img/x.jpeg":
            return _Response(_png(), 200)
        raise urllib.error.HTTPError(req.full_url, 416, "Range Not Satisfiable", {}, None)

    monkeypatch.setattr(civitai.urllib.request, "urlopen", fake_416)
    civitai_downloads._download(dl_416)
    assert (dl_416.done, dl_416.total) == (len(payload), len(payload))
    assert target.read_bytes() == payload and not part.exists()

    # Missing Content-Length reconciles total to the actual bytes downloaded instead of staying at rounded sizeKB.
    target.unlink()
    dl_nolength = make(hashlib.sha256(payload).hexdigest())
    dl_nolength.total = len(payload) + 500

    def fake_nolength(req, timeout):
        if req.full_url == "https://img/x.jpeg":
            return _Response(_png(), 200)
        return _Response(payload, 200, length=0)

    monkeypatch.setattr(civitai.urllib.request, "urlopen", fake_nolength)
    civitai_downloads._download(dl_nolength)
    assert (dl_nolength.done, dl_nolength.total) == (len(payload), len(payload))
    assert target.read_bytes() == payload


def test_identify_and_download_endpoints(model_root, monkeypatch):
    monkeypatch.setattr(auth, "token", lambda: "secret")
    client = TestClient(server.app, cookies={auth.COOKIE: "secret"})
    (model_root / "sdxl/lora").mkdir(parents=True)
    (model_root / "sdxl/lora/a.safetensors").write_bytes(b"lora")
    version = {
        "id": 2,
        "modelId": 1,
        "name": "v1",
        "baseModel": "Illustrious",
        "trainedWords": ["@style, ", " , ", ""],
        "model": {"name": "A", "type": "LORA"},
        "images": [],
        "files": [
            {
                "id": 9,
                "name": "b.safetensors",
                "sizeKB": 1,
                "metadata": {"format": "SafeTensor"},
                "downloadUrl": "https://civitai.com/api/download/models/2",
            },
            {"id": 10, "name": "b.pt", "sizeKB": 1, "metadata": {"format": "PickleTensor"}, "downloadUrl": "u"},
        ],
    }

    def fake_urlopen(req, timeout):
        if "/by-hash/" in req.full_url and req.full_url.endswith(hashlib.sha256(b"lora").hexdigest().upper()):
            return io.BytesIO(json.dumps(version).encode())
        if req.full_url.endswith("/model-versions/2"):
            return io.BytesIO(json.dumps(version).encode())
        raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, None)

    monkeypatch.setattr(civitai.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(civitai_downloads, "downloads", {})
    monkeypatch.setattr(civitai_downloads, "_queue", asyncio.Queue())

    res = client.post("/api/models/identify", params={"folder": "sdxl/lora", "name": "a.safetensors"})
    assert res.status_code == 200 and res.json()["found"]
    assert res.json()["entry"]["meta"]["civitai"]["model_name"] == "A"
    assert res.json()["entry"]["meta"]["trigger_words"] == ["@style"]
    (model_root / "sdxl/lora/unknown.safetensors").write_bytes(b"other")
    res = client.post("/api/models/identify", params={"folder": "sdxl/lora", "name": "unknown.safetensors"})
    assert res.status_code == 200 and not res.json()["found"] and res.json()["entry"]["meta"]["civitai"] is None
    assert client.post("/api/models/identify", params={"folder": "sdxl/lora", "name": "../x"}).status_code == 400

    def start(file_id, folder="sdxl/lora"):
        return client.post("/api/civitai/downloads", json={"version_id": 2, "file_id": file_id, "folder": folder})

    assert start(10).status_code == 400  # pickle files are never offered
    assert start(9, "anima/lora").status_code == 400
    elsewhere = model_root / "elsewhere/B.safetensors"
    with monkeypatch.context() as m:  # a shortcut already provides this name, which Windows compares ignoring case
        m.setattr(models, "_shortcuts", lambda folder: [(folder / "b.lnk", elsewhere)])
        assert start(9).status_code == 409
    first = start(9).json()
    assert first["name"] == "b.safetensors"
    assert start(9).status_code == 409
    # the first DELETE cancels, the second dismisses the finished entry
    assert client.delete(f"/api/civitai/downloads/{first['id']}").json()["status"] == "cancelled"
    second = start(9).json()
    assert [d["id"] for d in client.get("/api/civitai/downloads").json()] == [second["id"]]
    client.delete(f"/api/civitai/downloads/{second['id']}")
    client.delete(f"/api/civitai/downloads/{second['id']}")
    assert client.get("/api/civitai/downloads").json() == []


def test_shortcut_checks_stay_off_the_event_loop(model_root, monkeypatch):
    """A target on a sleeping disk blocks until it spins up, which would freeze every other request."""
    weights = model_root / "elsewhere/b.safetensors"
    weights.parent.mkdir()
    weights.write_bytes(b"lora")
    (model_root / "sdxl/lora").mkdir(parents=True)
    file = {"id": 9, "name": "b.safetensors", "sizeKB": 1, "metadata": {"format": "SafeTensor"}, "downloadUrl": "u"}
    version = {"id": 2, "modelId": 1, "name": "v1", "baseModel": "Illustrious", "files": [file]}
    threads = []

    def shortcuts(folder):
        threads.append(threading.get_ident())
        return [(folder / "b.lnk", weights)]

    async def body():
        return _png()

    async def requests():
        with pytest.raises(FileExistsError):
            await civitai_downloads.submit(
                civitai_downloads.DownloadRequest(version_id=2, file_id=9, folder="sdxl/lora")
            )
        await server.set_model_cover(SimpleNamespace(body=body), "sdxl/lora", "b.safetensors")

    monkeypatch.setattr(civitai, "get_json", lambda path: version | {"model": {"name": "A", "type": "LORA"}})
    monkeypatch.setattr(models, "_shortcuts", shortcuts)
    asyncio.run(requests())
    assert threads and threading.get_ident() not in threads


def test_delete_model_and_non_lora_default_prompt(model_root, monkeypatch):
    monkeypatch.setattr(auth, "token", lambda: "secret")
    client = TestClient(server.app, cookies={auth.COOKIE: "secret"})
    (model_root / "sdxl/checkpoint").mkdir(parents=True)
    ckpt = model_root / "sdxl/checkpoint/base.safetensors"
    ckpt.write_bytes(b"ckpt")
    library.write_meta(ckpt, library.ModelMeta())
    (model_root / "sdxl/checkpoint/base.preview.webp").write_bytes(b"img")

    ckpt_version = {
        "id": 5,
        "modelId": 4,
        "name": "v1",
        "baseModel": "SDXL 1.0",
        "trainedWords": ["masterpiece", "best quality"],
        "model": {"name": "Base", "type": "Checkpoint"},
        "images": [],
        "files": [],
    }
    ckpt_hash = hashlib.sha256(b"ckpt").hexdigest().upper()

    def fake_urlopen(req, timeout):
        if req.full_url.endswith(f"/model-versions/by-hash/{ckpt_hash}"):
            return io.BytesIO(json.dumps(ckpt_version).encode())
        raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, None)

    monkeypatch.setattr(civitai.urllib.request, "urlopen", fake_urlopen)

    identified = client.post("/api/models/identify", params={"folder": "sdxl/checkpoint", "name": "base.safetensors"})
    assert identified.status_code == 200 and identified.json()["found"]
    meta = identified.json()["entry"]["meta"]
    assert meta["default_prompt"] == "masterpiece, best quality"
    assert meta["trigger_words"] == []

    updated = client.put(
        "/api/models/meta",
        params={"folder": "sdxl/checkpoint", "name": "base.safetensors"},
        json={"default_prompt": "  1girl, solo  ", "notes": "note"},
    )
    assert updated.status_code == 200
    assert updated.json()["meta"]["default_prompt"] == "1girl, solo"
    assert updated.json()["meta"]["trigger_words"] == []

    # Single file + sidecar + cover deletion
    res = client.delete("/api/models", params={"folder": "sdxl/checkpoint", "name": "base.safetensors"})
    assert res.status_code == 204
    assert not ckpt.exists()
    assert not library.sidecar_path(ckpt).exists()
    assert library.cover_path(ckpt) is None
    assert (
        client.delete("/api/models", params={"folder": "sdxl/checkpoint", "name": "base.safetensors"}).status_code
        == 404
    )

    # Flat shard set deletion
    shard1 = model_root / "sdxl/checkpoint/flat-00001-of-00002.safetensors"
    shard2 = model_root / "sdxl/checkpoint/flat-00002-of-00002.safetensors"
    shard1.write_bytes(b"1")
    shard2.write_bytes(b"2")
    library.write_meta(shard1, library.ModelMeta())
    assert client.delete("/api/models", params={"folder": "sdxl/checkpoint", "name": shard1.name}).status_code == 204
    assert not shard1.exists() and not shard2.exists() and not library.sidecar_path(shard1).exists()

    # Shard directory deletion
    shard_dir = model_root / "sdxl/checkpoint/sharded"
    shard_dir.mkdir()
    for k in (1, 2):
        (shard_dir / f"model-{k:05d}-of-00002.safetensors").write_bytes(b"ok")
    library.write_meta(shard_dir, library.ModelMeta())
    (model_root / "sdxl/checkpoint/sharded.preview.webp").write_bytes(b"img")
    assert client.delete("/api/models", params={"folder": "sdxl/checkpoint", "name": "sharded"}).status_code == 204
    assert not shard_dir.exists()
    assert not library.sidecar_path(shard_dir).exists()
    assert library.cover_path(shard_dir) is None

    # Invalid path / non-model rejection
    assert client.delete("/api/models", params={"folder": "sdxl/checkpoint", "name": "../x"}).status_code == 400
