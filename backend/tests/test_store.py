from PIL import Image

from better_diffusion_ui import store

FIELDS = {
    "model": "sdxl: sdxl-turbo.safetensors",
    "architecture": "sdxl",
    "components": {"checkpoint": "sdxl-turbo.safetensors", "vae": "sdxl-vae.safetensors"},
    "prompt": "太空衣貓咪, a cat",
    "negative_prompt": "blurry",
    "width": 64,
    "height": 64,
    "steps": 4,
    "cfg": 0.0,
    "seed": 42,
    "sampler": "EulerAncestralDiscreteScheduler",
    "duration_sec": 1.5,
}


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


def test_a1111_parameters_sampling_options():
    meta = store.ImageMeta(id="x", created_at="", **FIELDS | {"sampler": "DPM++ 2M"}, scheduler="Karras", clip_skip=2)
    params = store.a1111_parameters(meta)
    assert "Sampler: DPM++ 2M, Schedule type: Karras, CFG scale: 0.0" in params
    assert params.endswith(", Clip skip: 2, VAE: sdxl-vae.safetensors")


def test_seed_json_keeps_64_bit_precision():
    meta = store.ImageMeta(id="x", created_at="", **FIELDS | {"seed": 2**64 - 1})
    dumped = meta.model_dump_json()
    assert '"seed":"18446744073709551615"' in dumped
    assert store.ImageMeta.model_validate_json(dumped).seed == 2**64 - 1
    # PNGs saved before seeds became strings
    assert store.ImageMeta.model_validate_json(dumped.replace('"18446744073709551615"', "42")).seed == 42


def test_foreign_png_skipped(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "OUTPUTS", tmp_path)
    (tmp_path / "x").mkdir()
    Image.new("RGB", (8, 8)).save(tmp_path / "x" / "other.png")
    (tmp_path / "x" / "broken.png").write_bytes(b"not a png")
    assert store.list_images() == []


def test_path_of_rejects_traversal():
    assert store.path_of("../../etc/passwd") is None
    assert store.path_of("20261125-143012-a1b2/../x") is None
    assert store.path_of("20261125-143012-a1b2\n") is None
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
    assert store.delete(first.id) is False
    assert store.delete("../../etc/passwd") is False
