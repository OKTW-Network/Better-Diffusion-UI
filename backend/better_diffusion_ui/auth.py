"""Access token for the web UI and API, generated on first start and kept in data/token."""

import logging
import os
import secrets
from functools import cache
from pathlib import Path

from starlette.requests import Request
from starlette.responses import PlainTextResponse, Response

from . import DATA

log = logging.getLogger(__name__)
TOKEN_PATH = DATA / "token"
COOKIE = "bdui_token"


def write_private(path: Path, text: str) -> None:
    """Write a secret readable only by the owner, from the moment the file exists."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    os.chmod(path, 0o600)  # os.open keeps the mode of a file that already existed


@cache
def token() -> str:
    """Return the persisted token, creating it on first use (delete the file to rotate it)."""
    try:
        if saved := TOKEN_PATH.read_text(encoding="utf-8").strip():
            return saved
    except FileNotFoundError:
        pass
    new = secrets.token_urlsafe(16)
    write_private(TOKEN_PATH, new)
    log.info("Generated new access token at %s", TOKEN_PATH)
    return new


def valid(candidate: str | None) -> bool:
    return candidate is not None and secrets.compare_digest(candidate.encode(), token().encode())


class TokenMiddleware:
    """Require the token cookie on /api; POST /api/auth with 'Authorization: Bearer <token>' sets it.

    The web UI itself stays public: the console URL carries the token in #token=, which never reaches the server.
    """

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http" or not scope["path"].startswith("/api/"):
            return await self.app(scope, receive, send)
        request = Request(scope)
        if scope["path"] == "/api/auth":
            client = request.client.host if request.client else "unknown"
            bearer = request.headers.get("authorization", "").removeprefix("Bearer ")
            if valid(bearer):
                log.info("Client authenticated from %s", client)
                response = Response(status_code=204)
                response.set_cookie(COOKIE, bearer, max_age=400 * 86400, httponly=True, samesite="lax")
            else:
                log.warning("Rejected invalid auth token from %s", client)
                response = PlainTextResponse("invalid token", 401)
        elif valid(request.cookies.get(COOKIE)):
            return await self.app(scope, receive, send)
        else:
            response = PlainTextResponse(
                "Unauthorized: open the URL with #token= shown in the Better Diffusion UI console.", 401
            )
        await response(scope, receive, send)
