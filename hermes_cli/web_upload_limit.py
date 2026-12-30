"""Bound chat upload request bodies before FastAPI parses, spools or buffers them."""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any

from fastapi import HTTPException, Request
from fastapi.routing import APIRoute
from starlette.datastructures import Headers, UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser
from starlette.requests import ClientDisconnect
from starlette.responses import JSONResponse, Response
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from hermes_cli.web_server_surface import policy
from hermes_constants import WEBAPP_ATTACHMENT_MAX_BYTES

# The file cap remains exact in the handler; allow ordinary multipart headers
# and boundaries without letting arbitrary extra parts consume unbounded disk.
_FRAMING_MAX_BYTES = 64 * 1024
CHAT_FILE_BODY_MAX_BYTES = WEBAPP_ATTACHMENT_MAX_BYTES + _FRAMING_MAX_BYTES

# Largest decoded image /api/chat/image-upload stores. The image arrives base64-encoded in a JSON
# body, which FastAPI reads whole before the handler checks the image: bound the body to that
# image's base64 length plus room for the JSON around it, so an oversized paste is never buffered.
CHAT_IMAGE_MAX_BYTES = 25 * 1024 * 1024
CHAT_IMAGE_BODY_MAX_BYTES = 4 * -(-CHAT_IMAGE_MAX_BYTES // 3) + 64 * 1024

# Largest decoded audio file or video /api/chat/media-upload stores (OpenAI's per-request audio
# ceiling); its JSON body is bounded the same way as an image's.
CHAT_MEDIA_MAX_BYTES = 64 * 1024 * 1024
CHAT_MEDIA_BODY_MAX_BYTES = 4 * -(-CHAT_MEDIA_MAX_BYTES // 3) + 64 * 1024

_BODY_MAX_BYTES = {
    "/api/chat/file-upload": CHAT_FILE_BODY_MAX_BYTES,
    "/api/chat/image-upload": CHAT_IMAGE_BODY_MAX_BYTES,
    "/api/chat/media-upload": CHAT_MEDIA_BODY_MAX_BYTES,
}


def _declares_more_than(headers: Headers, limit: int) -> bool:
    length = headers.get("content-length", "").lstrip("0") or "0"
    return (length.isascii() and length.isdecimal()
            and (len(length) > len(str(limit)) or int(length) > limit))


def multipart_upload_route(handler: Callable[[Request], Awaitable[dict[str, Any]]]) -> type[APIRoute]:
    """A route class whose ``multipart/form-data`` requests go to *handler*, which streams the file,
    and whose every other request reaches the declared JSON endpoint as before.

    Chosen before FastAPI reads the body, so the JSON contract (its 422s included) is untouched. The
    route's ``dependencies`` do not run for *handler*: use it only on a route that declares none.
    """

    class MultipartUploadRoute(APIRoute):
        def get_route_handler(self) -> Callable[[Request], Awaitable[Response]]:
            json_handler = super().get_route_handler()

            async def route(request: Request) -> Response:
                content_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
                if content_type != "multipart/form-data":
                    return await json_handler(request)
                return JSONResponse(await handler(request))

            return route

    return MultipartUploadRoute


@asynccontextmanager
async def streamed_upload(request: Request, max_bytes: int, too_large: str) -> AsyncIterator[UploadFile]:
    """The request's one ``file`` part, spooled to disk past 1 MiB and closed on exit.

    Refused with 413 *too_large* at once when Content-Length declares more than *max_bytes* plus the
    multipart framing, else at the first chunk past that; the exact cap is checked on the parsed file.
    A body without exactly one file is a 400: a client sends an empty form to learn, without
    uploading anything, that this gateway takes multipart here (one that does not answers 422).
    """
    limit = max_bytes + _FRAMING_MAX_BYTES
    if _declares_more_than(request.headers, limit):
        raise HTTPException(status_code=413, detail=too_large)
    received = 0

    async def body():
        nonlocal received
        async for chunk in request.stream():
            received += len(chunk)
            if received > limit:
                raise MultiPartException(too_large)  # the parser closes its spools on the way out
            yield chunk

    try:
        form = await MultiPartParser(request.headers, body(), max_files=1, max_fields=0).parse()
    except MultiPartException as exc:
        if received > limit:
            raise HTTPException(status_code=413, detail=too_large) from exc
        raise HTTPException(status_code=400, detail=exc.message) from exc
    except ClientDisconnect as exc:
        raise HTTPException(status_code=400, detail="Upload was interrupted") from exc
    try:
        file = form.get("file")
        if not isinstance(file, UploadFile):
            raise HTTPException(status_code=400, detail="Upload needs one file part")
        if (file.size or 0) > max_bytes:
            raise HTTPException(status_code=413, detail=too_large)
        yield file
    finally:
        await form.close()


class ChatFileUploadLimitMiddleware:
    """Refuse a chat file or image upload with 413 once its body passes the route's cap: at once
    when Content-Length declares more, else at the first chunk past it. Only on the surfaces whose
    policy serves the browser's file routes (the Webapp); elsewhere uploads reach their handlers
    as on main."""

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        path = scope.get("path", "")
        root = scope.get("root_path", "")
        if root and path.startswith(root + "/"):
            path = path[len(root) :]
        body_max = _BODY_MAX_BYTES.get(path)
        if (scope["type"] != "http" or scope["method"] != "POST" or body_max is None
                or not policy(getattr(scope.get("app"), "state", None)).browser_files):
            await self.app(scope, receive, send)
            return

        rejection = JSONResponse(status_code=413, content={"detail": "Upload request is too large"})
        if _declares_more_than(Headers(scope=scope), body_max):
            await rejection(scope, receive, send)
            return

        received = 0
        exceeded = False

        async def limited_receive() -> Message:
            nonlocal received, exceeded
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > body_max:
                    exceeded = True
                    # This exception is deliberate: Starlette's multipart parser
                    # closes *all* open spools on MultiPartException, unlike an
                    # HTTPException or cancellation. The rejected chunk never
                    # reaches the parser. Request._get_form converts it to 400,
                    # as FastAPI does for a JSON body whose read fails.
                    raise MultiPartException("Upload request is too large")
            return message

        async def limited_send(message: Message) -> None:
            if not exceeded:
                await send(message)
            elif message["type"] == "http.response.start":
                # Replace the parser's 400 (including its Content-Length) with
                # 413, after its cleanup, and suppress the original body.
                await rejection(scope, receive, send)

        await self.app(scope, limited_receive, limited_send)
