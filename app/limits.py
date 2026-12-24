"""Upload limits that apply before the request is read (audit N13).

Two problems are closed here:

- Starlette collects the whole multipart body before the endpoint runs, so the 10 MB check in the endpoint came
  too late: a 60 MB file was received in full first. `UploadLimit` refuses the request from its Content-Length, or
  stops reading as soon as the limit is passed when the length is missing or wrong.
- Starlette moves an uploaded file over 1 MB to a temporary file on disk. DermaScan says it does not write images
  to disk, so `keep_uploads_in_memory` raises that threshold above the largest body `UploadLimit` lets through.
"""
from __future__ import annotations

import json

from starlette.formparsers import MultiPartParser

from app.config import MAX_BODY_BYTES, MAX_IMAGE_BYTES

SPOOL_ATTRIBUTES = ("spool_max_size", "max_file_size")  # newer Starlette, and 0.41 (the same setting renamed)


def keep_uploads_in_memory() -> None:
    """Never move an accepted upload to a temporary file. Fails at start-up if Starlette renames the setting."""
    found = [name for name in SPOOL_ATTRIBUTES if hasattr(MultiPartParser, name)]
    if not found:
        raise RuntimeError("Starlette's upload buffer setting was not found, so uploads could be written to disk")
    for name in found:
        setattr(MultiPartParser, name, MAX_BODY_BYTES + 1)


class _TooLarge(Exception):
    pass


class UploadLimit:
    """ASGI middleware: 413 image_too_large (contract C3) for a body over MAX_BODY_BYTES, without reading it all."""

    def __init__(self, app, limit: int = MAX_BODY_BYTES):
        self.app = app
        self.limit = limit

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        length = dict(scope["headers"]).get(b"content-length", b"")
        if length.isdigit() and int(length) > self.limit:
            return await self._refuse(send)

        seen, over, started = 0, False, False

        async def limited_receive():
            nonlocal seen, over
            message = await receive()
            seen += len(message.get("body", b""))
            if seen > self.limit:
                over = True
                raise _TooLarge
            return message

        async def guarded_send(message):
            nonlocal started
            if over and not started:
                return  # the app's own answer to the interrupted read; replaced by the 413 below
            started = True
            await send(message)

        try:
            await self.app(scope, limited_receive, guarded_send)
        except _TooLarge:
            pass
        except Exception:
            if not over:
                raise
        if over and not started:
            await self._refuse(send)

    @staticmethod
    async def _refuse(send) -> None:
        body = json.dumps({"error": "image_too_large",
                           "message": f"Image is over {MAX_IMAGE_BYTES // (1024 * 1024)} MB"}).encode()
        await send({"type": "http.response.start", "status": 413,
                    "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode()),
                                (b"connection", b"close")]})
        await send({"type": "http.response.body", "body": body})
