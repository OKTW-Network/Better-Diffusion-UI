"""Danbooru tag list for prompt autocomplete, fetched once and cached in data/tags/."""

import json
import logging
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

from pydantic import BaseModel

from . import DATA

log = logging.getLogger(__name__)
DANBOORU_PATH = DATA / "tags" / "danbooru.json"
DANBOORU_URL = "https://danbooru.donmai.us/tags.json"
PAGES = 20  # 1000 tags per page, most-used first; page 20 ends around 750 posts per tag
PAGE_INTERVAL = 1.0  # Danbooru asks long sessions to stay around 1 request per second
RETRY_DELAYS = (5, 10, 20)  # seconds to wait before each retry on 429 Too Many Requests
_lock = threading.Lock()


class TagList(BaseModel):
    fetched_at: float
    tags: list[tuple[str, int, int]]  # name, Danbooru category, post count


def _fetch_page(page: int) -> list[dict]:
    query = urllib.parse.urlencode(
        {
            "limit": 1000,
            "page": page,
            "search[order]": "count",
            "search[hide_empty]": "true",
            "only": "name,category,post_count",
        }
    )
    req = urllib.request.Request(f"{DANBOORU_URL}?{query}", headers={"User-Agent": "better-diffusion-ui"})
    for delay in (*RETRY_DELAYS, None):
        try:
            with urllib.request.urlopen(req, timeout=30) as res:
                return json.load(res)
        except urllib.error.HTTPError as e:
            if e.code != 429 or delay is None:
                raise
            log.warning("Danbooru returned 429 on page %d; retrying in %ds", page, delay)
            time.sleep(delay)


def fetch_danbooru() -> TagList:
    tags = []
    for page in range(1, PAGES + 1):
        if page > 1:
            time.sleep(PAGE_INTERVAL)
        rows = _fetch_page(page)
        tags += [(r["name"], r["category"], r["post_count"]) for r in rows]
        if len(rows) < 1000:
            break
    return TagList(fetched_at=time.time(), tags=tags)


def danbooru(refresh: bool = False) -> TagList:
    """Cached tag list; fetched from Danbooru only when missing, unreadable, or refresh is asked for."""
    with _lock:
        if not refresh and DANBOORU_PATH.is_file():
            try:
                return TagList.model_validate_json(DANBOORU_PATH.read_bytes())
            except (OSError, ValueError):
                pass
        log.info("Fetching Danbooru tags (refresh=%s)...", refresh)
        result = fetch_danbooru()
        DANBOORU_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = DANBOORU_PATH.with_suffix(".tmp")
        tmp.write_text(result.model_dump_json(), encoding="utf-8")
        os.replace(tmp, DANBOORU_PATH)
        log.info("Cached %d Danbooru tags at %s", len(result.tags), DANBOORU_PATH)
        return result
