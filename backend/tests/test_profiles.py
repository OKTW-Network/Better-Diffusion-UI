"""Tests for data/profiles/ persistence, partial null vs omitted semantics, and REST API."""

import json

import pytest
from fastapi.testclient import TestClient

from better_diffusion_ui import auth, models, profiles, server


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(profiles, "PROFILES", tmp_path)
    monkeypatch.setattr(auth, "token", lambda: "secret")
    client = TestClient(server.app, cookies={auth.COOKIE: "secret"})
    return tmp_path, client


def test_crud_and_null_vs_omitted_roundtrip(env):
    tmp_path, client = env

    # Create with explicit null seed and device_index; omit prompt and cpu_offload
    res = client.post(
        "/api/profiles",
        json={
            "name": "  SDXL Portrait  ",
            "notes": "anime defaults",
            "generation": {
                "architecture": "sdxl",
                "components": {"checkpoint": "base.safetensors", "vae": "   "},
                "loras": [{"file": "detail.safetensors", "weight": 0.6}],
                "width": 832,
                "height": 1216,
                "seed": None,
                "cache": {"method": "teacache", "threshold": 0.3},
            },
            "system": {"device_index": None},
        },
    )
    assert res.status_code == 201
    created = res.json()
    assert created["id"] == "SDXL Portrait"
    assert created["name"] == "SDXL Portrait"
    assert created["generation"] == {
        "architecture": "sdxl",
        "components": {"checkpoint": "base.safetensors"},
        "loras": [{"file": "detail.safetensors", "weight": 0.6}],
        "width": 832,
        "height": 1216,
        "seed": None,
        "cache": {"method": "teacache", "threshold": 0.3},
    }
    assert created["system"] == {"device_index": None}
    assert "prompt" not in created["generation"]
    assert "cpu_offload" not in created["system"]

    # On-disk JSON uses the profile name as filename and omits redundant id/name
    disk_file = tmp_path / "SDXL Portrait.json"
    assert disk_file.is_file()
    raw = json.loads(disk_file.read_text(encoding="utf-8"))
    assert "id" not in raw
    assert "name" not in raw
    assert "seed" in raw["generation"] and raw["generation"]["seed"] is None
    assert "prompt" not in raw["generation"]
    assert "device_index" in raw["system"] and raw["system"]["device_index"] is None

    # List returns identical shape
    listed = client.get("/api/profiles").json()
    assert listed == [created]

    # PATCH merges fields, keeps untouched fields, and preserves explicit null writes
    res = client.patch(
        f"/api/profiles/{created['id']}",
        json={
            "generation": {"steps": 28, "seed": "18446744073709551615"},
            "system": {"cpu_offload": "streaming"},
        },
    )
    assert res.status_code == 200
    patched = res.json()
    assert patched["name"] == "SDXL Portrait"
    assert patched["generation"]["width"] == 832
    assert patched["generation"]["steps"] == 28
    assert patched["generation"]["seed"] == "18446744073709551615"
    assert patched["system"] == {"device_index": None, "cpu_offload": "streaming"}

    # PATCH writing null back onto seed works
    res = client.patch(f"/api/profiles/{created['id']}", json={"generation": {"seed": None}})
    assert res.status_code == 200
    assert "seed" in res.json()["generation"] and res.json()["generation"]["seed"] is None

    # PUT replaces the entire payload and renames the file to match the new name
    res = client.put(
        f"/api/profiles/{created['id']}",
        json={
            "name": "Minimal",
            "notes": "",
            "generation": {"prompt": "a cat"},
            "system": {},
        },
    )
    assert res.status_code == 200
    replaced = res.json()
    assert replaced["id"] == "Minimal"
    assert replaced["generation"] == {"prompt": "a cat"}
    assert replaced["system"] == {}
    assert not disk_file.exists()
    renamed_file = tmp_path / "Minimal.json"
    assert renamed_file.is_file()

    # DELETE removes the file
    assert client.delete("/api/profiles/Minimal").status_code == 204
    assert not renamed_file.exists()
    assert client.get("/api/profiles").json() == []


def test_filename_matches_name_unicode_duplicates_and_sanitization(env):
    tmp_path, client = env

    # Unicode/CJK profile name maps directly to filename and round-trips via URL
    res = client.post("/api/profiles", json={"name": "SDXL 人像預設"})
    assert res.status_code == 201
    cjk = res.json()
    assert cjk["id"] == "SDXL 人像預設"
    assert (tmp_path / "SDXL 人像預設.json").is_file()
    assert "name" not in json.loads((tmp_path / "SDXL 人像預設.json").read_text(encoding="utf-8"))
    assert client.patch(f"/api/profiles/{cjk['id']}", json={"generation": {"steps": 28}}).status_code == 200
    assert client.delete(f"/api/profiles/{cjk['id']}").status_code == 204
    assert not (tmp_path / "SDXL 人像預設.json").exists()

    # Duplicate names get a numeric suffix instead of overwriting
    first = client.post("/api/profiles", json={"name": "SDXL Portrait"}).json()
    second = client.post("/api/profiles", json={"name": "SDXL Portrait"}).json()
    assert first["id"] == "SDXL Portrait"
    assert second["id"] == "SDXL Portrait (2)"
    assert (tmp_path / "SDXL Portrait.json").is_file()
    assert (tmp_path / "SDXL Portrait (2).json").is_file()
    # The suffixed file keeps its exact display name on disk
    assert json.loads((tmp_path / "SDXL Portrait (2).json").read_text(encoding="utf-8"))["name"] == "SDXL Portrait"

    # Case-only rename updates casing in place without creating (2)
    lower = client.post("/api/profiles", json={"name": "sdxl"}).json()
    assert lower["id"] == "sdxl"
    renamed = client.put("/api/profiles/sdxl", json={"name": "SDXL"}).json()
    assert renamed["id"] == "SDXL"
    assert renamed["name"] == "SDXL"
    names = [p.name for p in tmp_path.glob("*.json")]
    assert "SDXL.json" in names
    assert "sdxl.json" not in names
    assert not (tmp_path / "SDXL (2).json").exists()

    # Leading/trailing Unicode whitespace adjacent to dots is stripped cleanly (no 500)
    ws_first = client.post("/api/profiles", json={"name": ".\u3000foo"})
    ws_second = client.post("/api/profiles", json={"name": "foo\u3000."})
    assert ws_first.status_code == 201 and ws_first.json()["id"] == "foo"
    assert ws_second.status_code == 201 and ws_second.json()["id"] == "foo (2)"

    # On case-sensitive filesystems, renaming into another file's casing must not overwrite it
    (tmp_path / "case.json").write_text(json.dumps({"notes": "lower"}), encoding="utf-8")
    if not (tmp_path / "CASE.json").exists():
        (tmp_path / "CASE.json").write_text(json.dumps({"notes": "upper"}), encoding="utf-8")
        res = client.put("/api/profiles/case", json={"name": "CASE", "notes": "lower"})
        assert res.status_code == 200
        assert res.json()["id"] == "CASE (2)"
        assert json.loads((tmp_path / "CASE.json").read_text(encoding="utf-8"))["notes"] == "upper"

    # Illegal filename characters are sanitized while preserving the display name
    sanitized = client.post("/api/profiles", json={"name": "SDXL: v1/v2"}).json()
    assert sanitized["id"] == "SDXL_ v1_v2"
    assert sanitized["name"] == "SDXL: v1/v2"
    raw = json.loads((tmp_path / "SDXL_ v1_v2.json").read_text(encoding="utf-8"))
    assert raw["name"] == "SDXL: v1/v2"
    wide = client.post("/api/profiles", json={"name": ".\u3000Wide\u3000. ."})
    assert wide.status_code == 201 and wide.json()["id"] == "Wide"

    # Long CJK names are truncated by UTF-8 byte length so filenames stay under Linux's 255-byte limit
    long_name = "中" * 120
    long_first = client.post("/api/profiles", json={"name": long_name})
    long_second = client.post("/api/profiles", json={"name": long_name})
    assert long_first.status_code == 201
    assert long_second.status_code == 201
    assert long_first.json()["name"] == long_name
    assert long_second.json()["name"] == long_name
    assert len(f"{long_first.json()['id']}.json".encode()) <= 255
    assert len(f"{long_second.json()['id']}.json".encode()) <= 255


def test_patch_rejects_invalid_merged_skip_layer_range(env):
    _, client = env
    created = client.post(
        "/api/profiles",
        json={"name": "Layers", "generation": {"skip_layer_start": 0.2, "skip_layer_stop": 0.8}},
    ).json()
    res = client.patch(
        f"/api/profiles/{created['id']}",
        json={"generation": {"skip_layer_start": 0.9}},
    )
    assert res.status_code == 400
    # Original profile remains intact after rejected patch
    assert client.get("/api/profiles").json()[0]["generation"]["skip_layer_start"] == 0.2

    # GenerateParams still ignores unsupported skip-layer bounds on architectures like SDXL
    sdxl_params = models.GenerateParams(architecture="sdxl", prompt="cat", skip_layer_start=0.9, skip_layer_stop=0.2)
    assert sdxl_params.skip_layer_start is None
    assert sdxl_params.skip_layer_stop is None


def test_validation_and_path_traversal_guards(env):
    _, client = env
    assert client.post("/api/profiles", json={"name": "   "}).status_code == 422
    assert (
        client.post(
            "/api/profiles",
            json={"name": "Dup", "generation": {"loras": [{"file": "a.safetensors"}, {"file": "a.safetensors"}]}},
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/api/profiles", json={"name": "BadComp", "generation": {"components": {"checkpoint": "../x.safetensors"}}}
        ).status_code
        == 422
    )
    assert client.post("/api/profiles", json={"name": "NullSys", "system": {"cpu_offload": None}}).status_code == 422
    assert client.post("/api/profiles", json={"name": "NullGen", "generation": {"steps": None}}).status_code == 422
    assert client.post("/api/profiles", json={"name": "EmptyPrompt", "generation": {"prompt": ""}}).status_code == 201

    assert profiles.path_of("CON") is None
    assert profiles.path_of("../evil") is None
    assert profiles.path_of("a/b") is None
    assert profiles.path_of(".hidden") is None
    assert profiles.path_of("foo.") is None


def test_handwritten_and_corrupt_json_files(env):
    tmp_path, client = env
    # Hand-written file without id, notes, or timestamps loads cleanly using file stem as id
    (tmp_path / "my-preset.json").write_text(
        json.dumps({"name": "Alpha", "system": {"cpu_offload": "off"}}),
        encoding="utf-8",
    )
    (tmp_path / "broken.json").write_text("{not valid json", encoding="utf-8")
    (tmp_path / "not-object.json").write_text("[]", encoding="utf-8")
    (tmp_path / ".hidden.json").write_text(json.dumps({"name": "Hidden"}), encoding="utf-8")

    listed = client.get("/api/profiles").json()
    assert len(listed) == 1
    assert listed[0]["id"] == "my-preset"
    assert listed[0]["name"] == "Alpha"
    assert listed[0]["notes"] == ""
    assert listed[0]["generation"] == {}
    assert listed[0]["system"] == {"cpu_offload": "off"}

    # A single invalid field is dropped instead of hiding the entire profile
    (tmp_path / "partial-bad.json").write_text(
        json.dumps(
            {
                "name": "Beta",
                "generation": {"width": 1024, "steps": 999},
                "system": {"cpu_offload": "off", "vae_tile_size": 9999},
            }
        ),
        encoding="utf-8",
    )
    listed = client.get("/api/profiles").json()
    beta = next(p for p in listed if p["id"] == "partial-bad")
    assert beta["generation"] == {"width": 1024}
    assert beta["system"] == {"cpu_offload": "off"}

    # Model-level validator errors drop only the offending keys, preserving valid fields
    (tmp_path / "bad-skip.json").write_text(
        json.dumps(
            {
                "name": "BadSkip",
                "generation": {"width": 1024, "steps": 30, "skip_layer_start": 0.9, "skip_layer_stop": 0.2},
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "dup-lora.json").write_text(
        json.dumps(
            {
                "name": "DupLora",
                "generation": {
                    "width": 1024,
                    "loras": [{"file": "a.safetensors"}, {"file": "a.safetensors"}],
                },
            }
        ),
        encoding="utf-8",
    )
    listed = client.get("/api/profiles").json()
    bad_skip = next(p for p in listed if p["id"] == "bad-skip")
    dup_lora = next(p for p in listed if p["id"] == "dup-lora")
    assert bad_skip["generation"] == {"width": 1024, "steps": 30}
    assert dup_lora["generation"] == {"width": 1024}

    # UTF-8 BOM files (e.g. written by Windows PowerShell 5.1) load cleanly
    (tmp_path / "bom-preset.json").write_text(
        json.dumps({"name": "BOM Preset", "generation": {"steps": 18}}),
        encoding="utf-8-sig",
    )
    bom = next(p for p in client.get("/api/profiles").json() if p["id"] == "bom-preset")
    assert bom["name"] == "BOM Preset"
    assert bom["generation"] == {"steps": 18}

    # PATCH preserves invalid fields on disk while PUT refuses to overwrite them
    invalid_lora_path = tmp_path / "invalid-lora.json"
    invalid_lora_path.write_text(
        json.dumps(
            {
                "name": "InvalidLora",
                "generation": {"width": 1024, "loras": [{"file": "a.safetensors", "weight": 5}]},
            }
        ),
        encoding="utf-8",
    )
    assert client.patch("/api/profiles/invalid-lora", json={"generation": {"steps": 28}}).status_code == 200
    patched_raw = json.loads(invalid_lora_path.read_text(encoding="utf-8"))
    assert patched_raw["generation"]["steps"] == 28
    assert patched_raw["generation"]["loras"] == [{"file": "a.safetensors", "weight": 5}]

    replace_res = client.put(
        "/api/profiles/invalid-lora",
        json={"name": "InvalidLora", "notes": "", "generation": {"width": 1024}, "system": {}},
    )
    assert replace_res.status_code == 409
    assert json.loads(invalid_lora_path.read_text(encoding="utf-8"))["generation"]["loras"] == [
        {"file": "a.safetensors", "weight": 5}
    ]


def test_put_keeps_unknown_keys_and_never_shortens_notes(env):
    tmp_path, client = env
    path = tmp_path / "manual.json"
    long_notes = "n" * 2500
    path.write_text(
        json.dumps({"notes": long_notes, "author": "me", "system": {"cpu_offload": "off", "future_option": 1}}),
        encoding="utf-8",
    )
    listed = client.get("/api/profiles").json()[0]
    assert listed["notes"] == long_notes
    body = {"name": "Renamed", "notes": long_notes, "generation": {}, "system": {"cpu_offload": "model"}}
    assert client.put("/api/profiles/manual", json=body).status_code == 422
    assert json.loads(path.read_text(encoding="utf-8"))["notes"] == long_notes

    assert client.put("/api/profiles/manual", json={**body, "notes": "short"}).status_code == 200
    assert not path.exists()
    assert json.loads((tmp_path / "Renamed.json").read_text(encoding="utf-8")) == {
        "notes": "short",
        "author": "me",
        "generation": {},
        "system": {"cpu_offload": "model", "future_option": 1},
    }


def test_failed_rename_leaves_the_profile_untouched(env, monkeypatch):
    tmp_path, client = env
    client.post("/api/profiles", json={"name": "Locked", "generation": {"steps": 20}})
    path = tmp_path / "Locked.json"
    before = path.read_text(encoding="utf-8")

    def locked(*_args):
        raise PermissionError("file is in use")

    monkeypatch.setattr(profiles.os, "rename", locked)
    with pytest.raises(PermissionError):
        client.put("/api/profiles/Locked", json={"name": "Other", "generation": {"steps": 40}})
    assert path.read_text(encoding="utf-8") == before


def test_patch_replaces_a_stale_invalid_skip_layer_range(env):
    tmp_path, client = env
    (tmp_path / "stale.json").write_text(
        json.dumps({"generation": {"skip_layer_start": 0.9, "skip_layer_stop": 0.2}}), encoding="utf-8"
    )
    res = client.patch("/api/profiles/stale", json={"generation": {"skip_layer_start": 0.5}})
    assert res.status_code == 200
    assert res.json()["generation"] == {"skip_layer_start": 0.5}
    assert client.get("/api/profiles").json() == [res.json()]


def test_legacy_turbo_architecture_migrates_cleanly(env, caplog):
    tmp_path, client = env
    (tmp_path / "legacy.json").write_text(
        json.dumps({"generation": {"architecture": "krea2_turbo", "steps": 8, "cfg": 1.0}}),
        encoding="utf-8",
    )
    listed = client.get("/api/profiles").json()
    assert listed == [
        {
            "id": "legacy",
            "name": "legacy",
            "notes": "",
            "generation": {"architecture": "krea2", "variant": "turbo", "steps": 8, "cfg": 1.0},
            "system": {},
        }
    ]
    assert "Ignoring invalid" not in caplog.text

    # Non-string architecture drops only architecture, keeping other valid fields
    (tmp_path / "bad_arch.json").write_text(
        json.dumps({"generation": {"architecture": [], "steps": 20}}),
        encoding="utf-8",
    )
    bad = next(p for p in client.get("/api/profiles").json() if p["id"] == "bad_arch")
    assert bad["generation"] == {"steps": 20}

    # Invalid variant alongside legacy architecture drops the bad variant and still migrates to turbo
    (tmp_path / "bad_var.json").write_text(
        json.dumps({"generation": {"architecture": "krea2_turbo", "variant": 123}}),
        encoding="utf-8",
    )
    bad_var = next(p for p in client.get("/api/profiles").json() if p["id"] == "bad_var")
    assert bad_var["generation"] == {"architecture": "krea2", "variant": "turbo"}

    # PATCH variant: null on a legacy profile persists across subsequent GET
    res = client.patch("/api/profiles/legacy", json={"generation": {"variant": None}})
    assert res.status_code == 200
    assert res.json()["generation"] == {"architecture": "krea2", "variant": None, "steps": 8, "cfg": 1.0}
    reloaded = next(p for p in client.get("/api/profiles").json() if p["id"] == "legacy")
    assert reloaded["generation"] == res.json()["generation"]

    # PATCH architecture to a variantless architecture clears stale variant in response and on disk
    res = client.patch("/api/profiles/bad_var", json={"generation": {"architecture": "sdxl"}})
    assert res.status_code == 200
    assert res.json()["generation"] == {"architecture": "sdxl"}
    assert json.loads((tmp_path / "bad_var.json").read_text(encoding="utf-8"))["generation"] == {"architecture": "sdxl"}
