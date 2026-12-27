"""Static file serving with Brotli/gzip sidecar negotiation."""

from __future__ import annotations

import mimetypes
import os
import stat

from fastapi.responses import FileResponse
from starlette.datastructures import Headers
from starlette.staticfiles import NotModifiedResponse, StaticFiles

_ENCODINGS = (("br", ".br"), ("gzip", ".gz"))
_ENCODING_EXT = dict(_ENCODINGS)


def _accepted_encodings(header: str) -> list[str]:
    """Return supported encodings ('br', 'gzip') sorted by descending q-value (br before gzip on ties)."""
    ranked: list[tuple[float, int, str]] = []
    for item in header.split(","):
        token, *params = [p.strip().lower() for p in item.split(";")]
        if token not in _ENCODING_EXT:
            continue
        q = 1.0
        valid = True
        for param in params:
            if param.startswith("q="):
                try:
                    q = float(param[2:])
                except ValueError:
                    valid = False
                break
        if valid and 0 < q <= 1:
            ranked.append((q, 1 if token == "br" else 0, token))
    ranked.sort(reverse=True)
    seen: set[str] = set()
    return [enc for _, _, enc in ranked if not (enc in seen or seen.add(enc))]


class PrecompressedStaticFiles(StaticFiles):
    def file_response(
        self,
        full_path: str | os.PathLike[str],
        stat_result: os.stat_result,
        scope,
        status_code: int = 200,
    ):
        request_headers = Headers(scope=scope)
        target_path: str | os.PathLike[str] = full_path
        target_stat = stat_result
        media_type: str | None = None

        path_str = os.fspath(full_path)
        # Vite puts a content hash in every file name under assets/; the rest keeps its name across releases
        hashed = os.path.basename(os.path.dirname(path_str)) == "assets"
        headers: dict[str, str] = {
            "Vary": "Accept-Encoding",
            "Cache-Control": "public, max-age=31536000, immutable" if hashed else "no-cache",
        }
        if not path_str.endswith((".br", ".gz")):
            for encoding in _accepted_encodings(request_headers.get("accept-encoding", "")):
                candidate = f"{path_str}{_ENCODING_EXT[encoding]}"
                try:
                    candidate_stat = os.stat(candidate)
                except OSError:
                    continue
                if stat.S_ISREG(candidate_stat.st_mode):
                    target_path = candidate
                    target_stat = candidate_stat
                    headers["Content-Encoding"] = encoding
                    media_type = mimetypes.guess_type(path_str)[0] or "application/octet-stream"
                    break

        response = FileResponse(
            target_path,
            status_code=status_code,
            stat_result=target_stat,
            headers=headers,
            media_type=media_type,
        )
        if self.is_not_modified(response.headers, request_headers):
            return NotModifiedResponse(response.headers)
        return response
