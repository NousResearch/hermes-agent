"""Authenticated file uploads and retrieval for the API server."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from aiohttp import web


def _http_routes(adapter) -> list[tuple[str, str, Any]]:
    def authenticated(handler):
        async def route(request):
            error = adapter._check_auth(request)
            if error is not None:
                return error
            return await handler(adapter, request)
        return route

    return [
        ("POST", "/v1/files", authenticated(_handle_upload_file)),
        ("GET", "/v1/files", authenticated(_handle_list_files)),
        ("GET", "/v1/files/{file_id}", authenticated(_handle_get_file)),
        ("GET", "/v1/files/{file_id}/content", authenticated(_handle_get_file_content)),
        ("DELETE", "/v1/files/{file_id}", authenticated(_handle_delete_file)),
    ]


def _normalize_mime_type(value: Any) -> str:
    """Bare lowercase media type for stored uploads (``text/plain; charset=utf-8`` → ``text/plain``)."""
    media_type = str(value or "").split(";", 1)[0].strip().lower()
    return media_type or "application/octet-stream"


async def _handle_upload_file(adapter, request: web.Request) -> web.Response:
    """POST /v1/files — store raw bytes under ``?filename=`` (default ``"file"``)."""
    from aiohttp import web
    from gateway.platforms.api_server import _error_response
    from gateway.platforms.api_server_attachments import request_body_max_bytes
    from gateway.platforms.api_server_files_store import FilesStore
    from gateway.platforms.base import validate_inbound_media_size
    limit = request_body_max_bytes()
    chunks: list[bytes] = []
    total = 0
    async for chunk in request.content.iter_chunked(64 * 1024):
        total += len(chunk)
        if limit and total > limit:
            return _error_response("Request body too large.", 413, code="body_too_large")
        chunks.append(chunk)
    try:
        validate_inbound_media_size(total)
    except ValueError:
        return _error_response("File too large.", 400, code="file_too_large")
    try:
        record = FilesStore().upload(b"".join(chunks), request.query.get("filename") or "file",
                                     _normalize_mime_type(request.headers.get("Content-Type")))
    except ValueError:
        return _error_response("Could not store file.", 500, code="storage_error")
    return web.json_response(record)


async def _handle_list_files(adapter, request: web.Request) -> web.Response:
    """GET /v1/files — stored file records."""
    from aiohttp import web
    from gateway.platforms.api_server_files_store import FilesStore
    return web.json_response({"data": FilesStore().list_files()})


async def _handle_get_file(adapter, request: web.Request) -> web.Response:
    """GET /v1/files/{file_id} — one stored file record."""
    from aiohttp import web
    from gateway.platforms.api_server import _error_response
    from gateway.platforms.api_server_files_store import FilesStore
    record = FilesStore().get(request.match_info["file_id"])
    if record is None:
        return _error_response("File not found.", 404, code="file_not_found")
    return web.json_response(record)


async def _handle_get_file_content(adapter, request: web.Request) -> web.Response:
    """GET /v1/files/{file_id}/content — the stored bytes."""
    from aiohttp import web
    from gateway.platforms.api_server import _error_response
    from gateway.platforms.api_server_files_store import FilesStore
    store = FilesStore()
    record = store.get(request.match_info["file_id"])
    data = store.read(request.match_info["file_id"]) if record is not None else None
    if record is None or data is None:
        return _error_response("File not found.", 404, code="file_not_found")
    return web.Response(body=data, content_type=record["mime_type"] or "application/octet-stream")


async def _handle_delete_file(adapter, request: web.Request) -> web.Response:
    """DELETE /v1/files/{file_id} — remove a stored file."""
    from aiohttp import web
    from gateway.platforms.api_server import _error_response
    from gateway.platforms.api_server_files_store import FilesStore
    if not FilesStore().delete(request.match_info["file_id"]):
        return _error_response("File not found.", 404, code="file_not_found")
    return web.json_response({"deleted": True})
