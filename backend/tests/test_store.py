import pytest
from fastapi import HTTPException
from PIL import Image

from better_diffusion_ui import main, store

FIELDS = dict(
    model="sdxl: sdxl-turbo.safetensors",
    architecture="sdxl",
    components={"checkpoint": "sdxl-turbo.safetensors", "vae": "sdxl-vae.safetensors"},
    prompt="太空衣貓咪, a cat",
    negative_prompt="blurry",
    width=64,
    height=64,
    steps=4,
    cfg=0.0,
    seed=42,
    sampler="EulerAncestralDiscreteScheduler",
    duration_sec=1.5,
)


def test_save_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "OUTPUTS", tmp_path)
    meta = store.save(Image.new("RGB", (64, 64)), FIELDS)

    path = store.path_of(meta.id)
    assert path.is_file() and not list(tmp_path.rglob("*.tmp"))
    assert store.read(path) == meta
    assert store.list_images() == [meta]

    with Image.open(path) as im:
        params = im.info["parameters"]
    assert params == (
        "太空衣貓咪, a cat\nNegative prompt: blurry\n"
        "Steps: 4, Sampler: EulerAncestralDiscreteScheduler, CFG scale: 0.0, Seed: 42, "
        "Size: 64x64, Model: sdxl: sdxl-turbo.safetensors, VAE: sdxl-vae.safetensors"
    )


def test_foreign_png_skipped(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "OUTPUTS", tmp_path)
    (tmp_path / "x").mkdir()
    Image.new("RGB", (8, 8)).save(tmp_path / "x" / "other.png")
    (tmp_path / "x" / "broken.png").write_bytes(b"not a png")
    assert store.list_images() == []


def test_path_of_rejects_traversal():
    assert store.path_of("../../etc/passwd") is None
    assert store.path_of("20261125-143012-a1b2/../x") is None
    assert store.path_of("20261125-143012-a1b2").name == "20261125-143012-a1b2.png"


def test_delete_cleans_empty_dir_and_keeps_siblings(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "OUTPUTS", tmp_path)
    first = store.save(Image.new("RGB", (8, 8)), FIELDS)
    second = store.save(Image.new("RGB", (8, 8)), FIELDS)
    if second.id == first.id:
        second = store.save(Image.new("RGB", (8, 8)), FIELDS)

    first_path = store.path_of(first.id)
    second_path = store.path_of(second.id)
    date_dir = first_path.parent
    assert second_path.parent == date_dir

    assert store.delete(first.id) is True
    assert not first_path.exists()
    assert date_dir.is_dir()
    assert store.list_images() == [second]

    assert store.delete(second.id) is True
    assert not date_dir.exists()
    assert store.list_images() == []


def test_delete_missing_and_traversal(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "OUTPUTS", tmp_path)
    assert store.delete("20261125-143012-a1b2") is False
    assert store.delete("../../etc/passwd") is False


def test_delete_image_endpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "OUTPUTS", tmp_path)
    meta = store.save(Image.new("RGB", (8, 8)), FIELDS)

    main.delete_image(meta.id)
    assert not store.path_of(meta.id).exists()

    with pytest.raises(HTTPException) as exc:
        main.delete_image(meta.id)
    assert exc.value.status_code == 404

    with pytest.raises(HTTPException) as exc:
        main.delete_image("../../etc/passwd")
    assert exc.value.status_code == 404
