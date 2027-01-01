"""Authenticated file uploads and retrieval for the API server."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import logging
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from aiohttp import web

logger = logging.getLogger(__name__)

_STORAGE_EXCEPTIONS = (ValueError, OSError, KeyError, TypeError, AttributeError)


def _storage_error_response(operation: str, message: str, exc: Exception):
    from gateway.platforms.api_server import _error_response

    logger.warning("FilesStore %s failed: %s", operation, type(exc).__name__)
    return _error_response(message, 500, code="storage_error")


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


def _file_object(record: dict) -> dict:
    """OpenAI ``FileObject`` presentation of an internal store record."""
    created_at = datetime.fromisoformat(record["created_at"])
    if created_at.tzinfo is None:
        created_at = created_at.replace(tzinfo=timezone.utc)
    return {
        "id": record["id"],
        "object": "file",
        "bytes": record["size"],
        "filename": record["filename"],
        "purpose": record.get("purpose") or "assistants",
        "created_at": int(created_at.timestamp()),
        "status": "processed",
    }


def _normalize_mime_type(value: Any) -> str:
    """Bare lowercase media type for stored uploads (``text/plain; charset=utf-8`` → ``text/plain``)."""
    media_type = str(value or "").split(";", 1)[0].strip().lower()
    return media_type or "application/octet-stream"


class _SpoolLimitExceeded(Exception):
    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


_SPOOL_DONE = object()
_SPOOL_ABORT = object()
_SPOOL_QUEUE_MAXSIZE = 4


class _SpoolAborted(Exception):
    """Upload was cancelled by the handler while the spool thread was running."""


def _spool_upload(
    chunks: asyncio.Queue, *, loop: asyncio.AbstractEventLoop,
    root: Path, body_limit: int, media_limit: int,
):
    """Spool queued chunks to a 0600 temp file in ``root`` (runs in a thread).

    Caps are checked before each chunk is written; on overflow, abort or any
    stream error the temp file is deleted before the error propagates.
    """
    from gateway.platforms.base import _secure_media_cache_dir, validate_inbound_media_size

    _secure_media_cache_dir(root)
    hasher = hashlib.sha256()
    fd, tmp_name = tempfile.mkstemp(dir=root, prefix=".upload.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    total = 0
    try:
        with os.fdopen(fd, "wb") as handle:
            while True:
                item = asyncio.run_coroutine_threadsafe(chunks.get(), loop).result()
                if item is _SPOOL_DONE:
                    break
                if item is _SPOOL_ABORT:
                    raise _SpoolAborted()
                if isinstance(item, BaseException):
                    raise item
                total += len(item)
                if body_limit and total > body_limit:
                    raise _SpoolLimitExceeded(413, "body_too_large", "Request body too large.")
                try:
                    validate_inbound_media_size(total, max_bytes=media_limit)
                except ValueError:
                    raise _SpoolLimitExceeded(400, "file_too_large", "File too large.") from None
                hasher.update(item)
                handle.write(item)
        return tmp_path, total, hasher.hexdigest()
    except BaseException:
        try:
            tmp_path.unlink()
        except OSError:
            pass
        raise


async def _feed_upload_chunks(request, chunks: asyncio.Queue) -> None:
    """Feed ``request.content.iter_chunked`` into the bounded spool queue.

    ``await chunks.put`` backpressures the HTTP read when the spool thread
    falls behind. A stream error is handed to the spool thread (as an item) so
    it can close and delete the temp file; normal completion sends the sentinel.
    """
    try:
        async for chunk in request.content.iter_chunked(64 * 1024):
            await chunks.put(chunk)
    except Exception as exc:  # health: allow BLE001 -- stream errors are forwarded to the spool thread for cleanup
        await chunks.put(exc)
    else:
        await chunks.put(_SPOOL_DONE)


async def _stop_producer(task: asyncio.Task) -> None:
    if not task.done():
        task.cancel()
    with contextlib.suppress(asyncio.CancelledError, Exception):
        await task


def _discard_queued(chunks: asyncio.Queue) -> None:
    try:
        while True:
            chunks.get_nowait()
    except asyncio.QueueEmpty:
        return


async def _abort_upload(
    producer: asyncio.Task, worker: asyncio.Task, chunks: asyncio.Queue,
    storage: asyncio.Task | None,
) -> None:
    """Join every thread that can own the spool before deleting it."""
    await _stop_producer(producer)
    _discard_queued(chunks)
    chunks.put_nowait(_SPOOL_ABORT)
    await asyncio.gather(worker, return_exceptions=True)
    if storage is not None:
        await asyncio.gather(storage, return_exceptions=True)
    if not worker.cancelled() and worker.exception() is None:
        orphan = worker.result()[0]
        await asyncio.to_thread(orphan.unlink, missing_ok=True)


async def _handle_upload_file(adapter, request: web.Request) -> web.Response:
    """POST /v1/files — store raw bytes under ``?filename=`` (default ``"file"``)."""
    from aiohttp import web
    from gateway.platforms.api_server import _error_response
    from gateway.platforms.api_server_attachments import request_body_max_bytes
    from gateway.platforms.api_server_files_store import FilesStore, _root
    from gateway.platforms.base import get_inbound_media_max_bytes

    filename = request.query.get("filename") or "file"
    mime_type = _normalize_mime_type(request.headers.get("Content-Type"))
    chunks: asyncio.Queue = asyncio.Queue(maxsize=_SPOOL_QUEUE_MAXSIZE)
    loop = asyncio.get_running_loop()
    producer = asyncio.create_task(_feed_upload_chunks(request, chunks))
    worker = asyncio.create_task(asyncio.to_thread(
        _spool_upload, chunks, loop=loop, root=_root(),
        body_limit=request_body_max_bytes(), media_limit=get_inbound_media_max_bytes(),
    ))
    storage = None
    try:
        try:
            tmp_path, size, sha256 = await asyncio.shield(worker)
        except _SpoolLimitExceeded as exc:
            await _stop_producer(producer)
            return _error_response(exc.message, exc.status, code=exc.code)
        except Exception:  # health: allow BLE001 -- route boundary maps any spool failure to a 500 response
            await _stop_producer(producer)
            return _error_response("Could not store file.", 500, code="storage_error")
        if not producer.done():
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await producer
        try:
            storage = asyncio.create_task(asyncio.to_thread(
                FilesStore().upload_file, tmp_path, filename, mime_type,
                size=size, sha256=sha256))
            record = await asyncio.shield(storage)
        except ValueError:
            # upload_file already cleans its spool on failure; belt-and-braces
            # in case a failure path left it behind.
            await asyncio.to_thread(tmp_path.unlink, missing_ok=True)
            return _error_response("Could not store file.", 500, code="storage_error")
        return web.json_response(_file_object(record))
    except asyncio.CancelledError:
        # Cancelling a to_thread wrapper cannot stop the underlying thread.
        cleanup = asyncio.create_task(_abort_upload(producer, worker, chunks, storage))
        while not cleanup.done():
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.shield(cleanup)
        cleanup.result()
        raise


async def _handle_list_files(adapter, request: web.Request) -> web.Response:
    """GET /v1/files — stored file records."""
    from aiohttp import web
    from gateway.platforms.api_server_files_store import FilesStore
    try:
        return web.json_response({"data": [_file_object(r) for r in FilesStore().list_files()]})
    except _STORAGE_EXCEPTIONS as exc:
        return _storage_error_response("list", "Could not list files.", exc)


async def _handle_get_file(adapter, request: web.Request) -> web.Response:
    """GET /v1/files/{file_id} — one stored file record."""
    from aiohttp import web
    from gateway.platforms.api_server import _error_response
    from gateway.platforms.api_server_files_store import FilesStore
    try:
        record = FilesStore().get(request.match_info["file_id"])
        if record is None:
            return _error_response("File not found.", 404, code="file_not_found")
        return web.json_response(_file_object(record))
    except _STORAGE_EXCEPTIONS as exc:
        return _storage_error_response("get", "Could not retrieve file.", exc)


async def _handle_get_file_content(adapter, request: web.Request) -> web.Response:
    """GET /v1/files/{file_id}/content — the stored bytes."""
    from aiohttp import web
    from gateway.platforms.api_server import _error_response
    from gateway.platforms.api_server_files_store import FilesStore
    store = FilesStore()
    try:
        record = store.get(request.match_info["file_id"])
        data = store.read(request.match_info["file_id"]) if record is not None else None
        if record is None or data is None:
            return _error_response("File not found.", 404, code="file_not_found")
        return web.Response(body=data, content_type=record["mime_type"] or "application/octet-stream")
    except _STORAGE_EXCEPTIONS as exc:
        return _storage_error_response("content", "Could not retrieve file.", exc)


async def _handle_delete_file(adapter, request: web.Request) -> web.Response:
    """DELETE /v1/files/{file_id} — remove a stored file."""
    from aiohttp import web
    from gateway.platforms.api_server import _error_response
    from gateway.platforms.api_server_files_store import FilesStore
    try:
        deleted = FilesStore().delete(request.match_info["file_id"])
    except _STORAGE_EXCEPTIONS as exc:
        return _storage_error_response("delete", "Could not delete file.", exc)
    if not deleted:
        return _error_response("File not found.", 404, code="file_not_found")
    return web.json_response({"deleted": True})
