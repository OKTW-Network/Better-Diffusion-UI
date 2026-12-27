import mimetypes
from pathlib import Path

from better_diffusion_ui.static import PrecompressedStaticFiles, _accepted_encodings


def _scope(path: str, headers: dict[str, str] | None = None) -> dict:
    raw_headers = [(k.lower().encode(), v.encode()) for k, v in (headers or {}).items()]
    return {"type": "http", "method": "GET", "path": path, "headers": raw_headers}


def test_accepted_encodings_q_values():
    assert _accepted_encodings("gzip, deflate, br") == ["br", "gzip"]
    assert _accepted_encodings("br;q=0, gzip") == ["gzip"]
    assert _accepted_encodings("gzip;q=1.0, br;q=0.5") == ["gzip", "br"]
    assert _accepted_encodings("br;q=invalid, gzip;q=nan, deflate") == []
    assert _accepted_encodings("") == []


def test_precompressed_static_files(tmp_path: Path):
    js_file = tmp_path / "app.js"
    js_br = tmp_path / "app.js.br"
    js_gz = tmp_path / "app.js.gz"
    plain_css = tmp_path / "plain.css"

    js_file.write_bytes(b"console.log('hello');\n" * 100)
    js_br.write_bytes(b"br-bytes")
    js_gz.write_bytes(b"gz-bytes-longer")
    plain_css.write_bytes(b"body { color: red; }")

    static = PrecompressedStaticFiles(directory=tmp_path)
    expected_js_mime = mimetypes.guess_type(str(js_file))[0] or "application/octet-stream"

    # Prefer br over gzip when both are accepted
    resp_br = static.file_response(js_file, js_file.stat(), _scope("/app.js", {"Accept-Encoding": "gzip, deflate, br"}))
    assert resp_br.status_code == 200
    assert Path(resp_br.path) == js_br
    assert resp_br.headers["content-encoding"] == "br"
    assert resp_br.headers["vary"] == "Accept-Encoding"
    assert resp_br.headers["content-length"] == str(len(b"br-bytes"))
    assert resp_br.media_type == expected_js_mime

    # Respect q=0 exclusion
    resp_gz = static.file_response(js_file, js_file.stat(), _scope("/app.js", {"Accept-Encoding": "br;q=0, gzip"}))
    assert Path(resp_gz.path) == js_gz
    assert resp_gz.headers["content-encoding"] == "gzip"
    assert resp_gz.headers["vary"] == "Accept-Encoding"
    assert resp_gz.media_type == expected_js_mime

    # Fall back to uncompressed when Accept-Encoding is absent or sibling files don't exist
    resp_raw = static.file_response(js_file, js_file.stat(), _scope("/app.js"))
    assert Path(resp_raw.path) == js_file
    assert "content-encoding" not in resp_raw.headers
    assert resp_raw.headers["vary"] == "Accept-Encoding"

    resp_plain = static.file_response(
        plain_css, plain_css.stat(), _scope("/plain.css", {"Accept-Encoding": "br, gzip"})
    )
    assert Path(resp_plain.path) == plain_css
    assert "content-encoding" not in resp_plain.headers
    assert resp_plain.headers["vary"] == "Accept-Encoding"

    # Conditional 304 preserves Vary: Accept-Encoding
    resp_304 = static.file_response(
        js_file,
        js_file.stat(),
        _scope("/app.js", {"Accept-Encoding": "br", "If-None-Match": resp_br.headers["etag"]}),
    )
    assert resp_304.status_code == 304
    assert resp_304.headers["vary"] == "Accept-Encoding"


def test_only_hashed_assets_skip_revalidation(tmp_path: Path):
    index = tmp_path / "index.html"
    asset = tmp_path / "assets" / "index-D31_7yuW.js"
    asset.parent.mkdir()
    index.write_bytes(b"<!doctype html>")
    asset.write_bytes(b"raw")
    asset.with_name(asset.name + ".br").write_bytes(b"br")
    static = PrecompressedStaticFiles(directory=tmp_path)

    for headers in ({}, {"Accept-Encoding": "br"}):
        resp = static.file_response(asset, asset.stat(), _scope("/assets/index-D31_7yuW.js", headers))
        assert "immutable" in resp.headers["cache-control"]

    # a stale index.html would keep loading the previous release's assets
    resp = static.file_response(index, index.stat(), _scope("/"))
    assert resp.headers["cache-control"] == "no-cache"
    resp = static.file_response(index, index.stat(), _scope("/", {"If-None-Match": resp.headers["etag"]}))
    assert (resp.status_code, resp.headers["cache-control"]) == (304, "no-cache")
