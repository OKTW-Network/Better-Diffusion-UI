import io
import json
from datetime import datetime
from types import SimpleNamespace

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
        raw = json.loads(im.info["better_diffusion_ui"])
    assert all(v is not None for v in raw.values())
    assert {"scheduler", "shift", "batch_id"}.isdisjoint(raw)
    assert raw["cfg"] == 0.0 and raw["loras"] == []
    assert params == (
        "太空衣貓咪, a cat\nNegative prompt: blurry\n"
        "Steps: 4, Sampler: EulerAncestralDiscreteScheduler, CFG scale: 0.0, Seed: 42, "
        "Size: 64x64, Model: sdxl-turbo.safetensors, VAE: sdxl-vae.safetensors"
    )


def test_thumbnail_scales_short_side_never_enlarges_and_keeps_alpha(tmp_path):
    def thumb(source):
        path = tmp_path / "source.png"
        source.save(path)
        im = Image.open(io.BytesIO(store.thumbnail(path)))
        assert im.format == "WEBP"
        return im.convert(source.mode)

    # tiles crop to squares: the width must stay 256; a transparent background must not turn black
    big = thumb(Image.new("RGBA", (832, 1216), (255, 0, 0, 0)))
    assert big.size == (256, 374) and big.getpixel((0, 0))[3] == 0

    small = Image.effect_noise((200, 100), 64).convert("RGB")
    assert thumb(small).tobytes() == small.tobytes()  # not enlarged, and lossless

    small.putalpha(Image.linear_gradient("L").resize(small.size))  # alpha 0 (top) to 255 (bottom)
    # compare as shown on a background: WebP may change the invisible color under alpha 0
    bg = Image.new("RGBA", small.size, (0, 255, 0, 255))
    assert Image.alpha_composite(bg, thumb(small)).tobytes() == Image.alpha_composite(bg, small).tobytes()


def test_a1111_parameters_sampling_options():
    meta = store.ImageMeta(id="x", created_at="", **FIELDS | {"sampler": "DPM++ 2M"}, scheduler="Karras", clip_skip=2)
    params = store.a1111_parameters(meta)
    assert "Sampler: DPM++ 2M, Schedule type: Karras, CFG scale: 0.0" in params
    assert params.endswith(", Clip skip: 2, VAE: sdxl-vae.safetensors")
    assert "Batch size" not in params and "Batch count" not in params and "Batch pos" not in params

    batched = meta.model_copy(update={"batch_size": 2, "batch_count": 3, "batch_pos": 4})
    assert store.a1111_parameters(batched).endswith(", Batch size: 2, Batch count: 3, Batch pos: 4")


def test_a1111_parameters_name_models_by_hash():
    loras = [{"file": f"{name}.safetensors", "weight": 0.5} for name in ("a, b", "no hash", "c")]
    meta = store.ImageMeta(id="x", created_at="", **FIELDS | {"loras": loras})
    digests = {
        "checkpoint": "31E35C80FC48",
        "vae": "AAAAAAAAAAAA",
        "lora:a, b": "FFDB3743C1C8",
        "lora:c": "0123456789AB",
    }
    params = store.a1111_parameters(meta, digests)
    assert ", Model hash: 31e35c80fc, Model: sdxl-turbo.safetensors, " in params
    assert params.endswith(', Lora hashes: "a, b: ffdb3743c1, c: 0123456789"')


def test_cache_is_written_only_when_on(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "OUTPUTS", tmp_path)

    def saved(**fields):
        meta = store.save(Image.new("RGB", (8, 8)), FIELDS | fields)
        with Image.open(store.path_of(meta.id)) as im:
            return store.read(store.path_of(meta.id)), json.loads(im.info["better_diffusion_ui"]), im.info["parameters"]

    off, off_json, off_parameters = saved(cache=None)
    assert off.cache is None and "cache" not in off_json and "Cache" not in off_parameters

    cache = {"method": "seacache", "warmup": 5, "tail": 2, "threshold": 0.35, "beta": 1.5, "order": 1}
    on, on_json, on_parameters = saved(cache=cache)
    assert on.cache.model_dump() == on_json["cache"] == cache
    assert on_parameters.endswith(", Cache: seacache warmup=5 tail=2 threshold=0.35 beta=1.5 order=1")


def test_timings_roundtrip_and_omit_unset_fields(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "OUTPUTS", tmp_path)

    bare = store.save(Image.new("RGB", (8, 8)), FIELDS)
    with Image.open(store.path_of(bare.id)) as im:
        bare_raw = json.loads(im.info["better_diffusion_ui"])
        assert "timings" not in bare_raw and "cpu_offload" not in bare_raw
    bare_read = store.read(store.path_of(bare.id))
    assert bare_read.timings is None and bare_read.cpu_offload is None

    timings = {"loading": 2.5, "generating": 10.2, "decoding": 0.8, "compile": 1.4, "offload": 0.9}
    timed = store.save(Image.new("RGB", (8, 8)), FIELDS | {"timings": timings, "cpu_offload": "streaming"})
    with Image.open(store.path_of(timed.id)) as im:
        raw = json.loads(im.info["better_diffusion_ui"])
    assert raw["timings"] == timings
    assert raw["cpu_offload"] == "streaming"
    timed_read = store.read(store.path_of(timed.id))
    assert timed_read.timings.model_dump(exclude_none=True) == timings
    assert timed_read.cpu_offload == "streaming"

    off = store.save(Image.new("RGB", (8, 8)), FIELDS | {"cpu_offload": "off"})
    with Image.open(store.path_of(off.id)) as im:
        assert json.loads(im.info["better_diffusion_ui"])["cpu_offload"] == "off"
    assert store.read(store.path_of(off.id)).cpu_offload == "off"


def test_save_retries_on_same_second_id_collision(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "OUTPUTS", tmp_path)
    monkeypatch.setattr(
        store,
        "datetime",
        SimpleNamespace(now=lambda: datetime(2026, 12, 24, 12, 0, 0)),
    )
    tokens = iter(["abcd", "abcd", "ef01"])
    monkeypatch.setattr(store.secrets, "token_hex", lambda _n: next(tokens))

    first = store.save(Image.new("RGB", (8, 8), (255, 0, 0)), FIELDS)
    second = store.save(Image.new("RGB", (8, 8), (0, 255, 0)), FIELDS)

    assert first.id != second.id
    assert first.id.endswith("-abcd") and second.id.endswith("-ef01")
    with Image.open(store.path_of(first.id)) as im1, Image.open(store.path_of(second.id)) as im2:
        assert im1.getpixel((0, 0)) == (255, 0, 0)
        assert im2.getpixel((0, 0)) == (0, 255, 0)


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
    fixed = datetime(2026, 11, 26, 12, 0, 0)
    tokens = iter(["0001", "0002"])
    monkeypatch.setattr(store, "datetime", SimpleNamespace(now=lambda: fixed))
    monkeypatch.setattr(store.secrets, "token_hex", lambda _n: next(tokens))

    first = store.save(Image.new("RGB", (8, 8)), FIELDS)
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


def test_read_migrates_legacy_arch_and_skips_corrupt_metadata(tmp_path):
    def write_png(name: str, architecture):
        path = tmp_path / name
        info = store.PngInfo()
        info.add_text(
            "better_diffusion_ui", json.dumps(FIELDS | {"id": "x", "created_at": "", "architecture": architecture})
        )
        Image.new("RGB", (8, 8)).save(path, format="PNG", pnginfo=info)
        return path

    loaded = store.read(write_png("legacy.png", "krea2_turbo"))
    assert loaded is not None and loaded.architecture == "krea2" and loaded.variant == "turbo"
    assert store.read(write_png("bad.png", [])) is None
