import io
import json
import urllib.error
import urllib.parse

import pytest

from better_diffusion_ui import tags


def test_fetch_page_retries_rate_limit(monkeypatch):
    sleeps = []
    monkeypatch.setattr(tags.time, "sleep", sleeps.append)
    responses = iter([429, 429, b'[{"name": "a", "category": 0, "post_count": 1}]'])

    def fake_urlopen(req, timeout):
        r = next(responses)
        if isinstance(r, int):
            raise urllib.error.HTTPError(req.full_url, r, "Too Many Requests", {}, None)
        return io.BytesIO(r)

    monkeypatch.setattr(tags.urllib.request, "urlopen", fake_urlopen)
    assert tags._fetch_page(1) == [{"name": "a", "category": 0, "post_count": 1}]
    assert sleeps == [5, 10]

    responses = iter([429] * 4)
    with pytest.raises(urllib.error.HTTPError):
        tags._fetch_page(1)


def test_danbooru_reads_cache_until_refresh(tmp_path, monkeypatch):
    monkeypatch.setattr(tags, "DANBOORU_PATH", tmp_path / "danbooru.json")
    calls = []

    def fake_urlopen(req, timeout):
        page = int(urllib.parse.parse_qs(urllib.parse.urlsplit(req.full_url).query)["page"][0])
        calls.append(page)
        return io.BytesIO(json.dumps([{"name": f"tag_{len(calls)}", "category": 0, "post_count": 5}]).encode())

    monkeypatch.setattr(tags.urllib.request, "urlopen", fake_urlopen)

    assert tags.danbooru().tags == [("tag_1", 0, 5)]
    assert tags.danbooru().tags == [("tag_1", 0, 5)]
    assert calls == [1]  # short first page stops paging; second call came from the cache
    assert tags.danbooru(refresh=True).tags == [("tag_2", 0, 5)]
    assert tags.danbooru().tags == [("tag_2", 0, 5)]
