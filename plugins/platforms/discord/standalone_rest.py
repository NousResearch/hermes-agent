"""Discord REST pacing for the out-of-process sender (``hermes send``, the send_message tool, cron).

Without the live client there is no discord.py rate-limit bucket, so a long text sent as many
messages (a reply whose file upload Discord refused) must honour Discord's limits itself: a 429
waits ``retry_after`` and retries, and a bucket left at ``X-RateLimit-Remaining: 0`` waits
``X-RateLimit-Reset-After`` before the next message (#152012). Every standalone POST goes through
here (text, attachment uploads, forum thread posts), so one 429 never drops a payload.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import logging
import time
from typing import Any, Callable, Iterator, Optional

logger = logging.getLogger(__name__)
_MAX_RATE_LIMIT_RETRIES = 5
ERROR_BODY_LIMIT_BYTES = 8 * 1024  # a refusal (429 included) is read only this far
_bucket_open_at: dict[str, float] = {}  # url -> monotonic time its bucket refills


def attachment_warnings(message: dict[str, Any], expected: int) -> list[str]:
    """A caption alone must not suppress the long-reply text fallback."""
    attachments = message.get("attachments")
    if expected and (not isinstance(attachments, list) or len(attachments) < expected
                     or not all(isinstance(item, dict) and item.get("id") for item in attachments)):
        return ["Discord did not confirm all attachments"]
    return []


def forum_result(data: dict[str, Any], chat_id: str, expected: int, warnings: list[str]) -> dict[str, Any]:
    """Discord returns the starter message inside the newly created thread."""
    thread_id = data.get("id")
    starter = data.get("message") or {}
    warnings = warnings + attachment_warnings(starter, expected)
    result = {
        "success": True, "platform": "discord", "chat_id": chat_id,
        "thread_id": thread_id, "message_id": starter.get("id", thread_id),
    }
    if warnings:
        result["warnings"] = warnings
    return result


def api_url(path: str) -> str:
    """``https://discord.com/api/v10/<path>``, from discord.py's ``Route.BASE`` when installed."""
    try:
        from discord.http import Route
        base = Route.BASE
    except ImportError:
        base = "https://discord.com/api/v10"
    return f"{base.rstrip('/')}/{path.lstrip('/')}"


def _seconds(value: Any) -> float:
    try:
        return max(0.0, min(float(value), 60.0))
    except (TypeError, ValueError):
        return 1.0


def close_response(resp: Any) -> None:
    close = getattr(resp, "close", None)
    if callable(close):
        close()
        return
    release = getattr(resp, "release", None)
    if callable(release):
        release()


async def read_bytes_limited(resp: Any, limit_bytes: int) -> tuple[Optional[bytes], bool]:
    """Read at most *limit_bytes*; returns ``(body, truncated)``. ``(None, False)`` when the object
    has no streaming ``content.read`` coroutine (proxy/test double) — callers use ``json()``/``text()``."""
    content = getattr(resp, "content", None)
    read = getattr(content, "read", None)
    if content is None or not inspect.iscoroutinefunction(read):
        return None, False
    try:
        chunks: list[bytes] = []
        total = 0
        while total <= limit_bytes:
            chunk = await read(limit_bytes + 1 - total)
            if not chunk:
                break
            if isinstance(chunk, str):
                chunk = chunk.encode("utf-8", "replace")
            total += len(chunk)
            chunks.append(chunk)
            if total > limit_bytes:
                close_response(resp)
                return b"".join(chunks)[:limit_bytes], True
        return b"".join(chunks), False
    except (TypeError, AttributeError):
        # Quacked like a stream but wasn't — caller uses native json()/text().
        return None, False


async def _retry_after(resp: Any, headers: Any) -> Any:
    """``retry_after`` from a 429's (size-capped) JSON body, else the ``Retry-After`` header."""
    retry_after = headers.get("Retry-After")
    body, truncated = await read_bytes_limited(resp, ERROR_BODY_LIMIT_BYTES)
    if truncated:  # an oversized 429 is not parsed; the header still says how long to wait
        return retry_after
    try:
        if body is None:  # no streaming body (proxy/test double)
            body = await resp.read()
        return json.loads(body or b"{}").get("retry_after", retry_after)
    except (ValueError, AttributeError):  # an unreadable 429 body still waits the header value
        logger.debug("Discord 429 body unreadable; waiting Retry-After %s", retry_after)
        return retry_after


def multipart(aiohttp: Any, payload: Optional[dict], files: list) -> Callable[[], Any]:
    """Factory for ``post_paced(form=...)``: a context manager yielding a fresh ``FormData`` of
    ``payload_json`` (when given) plus ``files`` as ``(field, path, filename)``. Each attempt reopens
    and streams the files and closes them after the request, so a 429 retry re-sends the whole body
    without holding the file in memory."""
    @contextlib.contextmanager
    def build() -> Iterator[Any]:
        with contextlib.ExitStack() as handles:
            form = aiohttp.FormData()
            if payload is not None:
                form.add_field("payload_json", json.dumps(payload), content_type="application/json")
            for field, path, filename in files:
                form.add_field(field, handles.enter_context(open(path, "rb")), filename=filename)
            yield form
    return build


async def post_paced(session: Any, url: str, read: Any, error_prefix: str, *,
                     form: Optional[Callable[[], Any]] = None, **kwargs: Any) -> tuple:
    """``POST url`` once the bucket is open; a 429 sleeps ``retry_after`` and retries. Returns
    ``read(resp, error_prefix)`` (``(data, err)``) of the final answer. ``form`` (see ``multipart``)
    builds a fresh multipart body per attempt: an aiohttp ``FormData`` is consumed by the request
    that sends it."""
    for attempt in range(_MAX_RATE_LIMIT_RETRIES + 1):
        wait = _bucket_open_at.get(url, 0.0) - time.monotonic()
        if wait > 0:
            await asyncio.sleep(wait)
        with form() if form is not None else contextlib.nullcontext() as data:
            body = {"data": data} if form is not None else {}
            async with session.post(url, **kwargs, **body) as resp:
                headers = getattr(resp, "headers", None) or {}
                if str(headers.get("X-RateLimit-Remaining", "")) == "0":
                    _bucket_open_at[url] = time.monotonic() + _seconds(headers.get("X-RateLimit-Reset-After"))
                if resp.status == 429 and attempt < _MAX_RATE_LIMIT_RETRIES:
                    _bucket_open_at[url] = time.monotonic() + _seconds(await _retry_after(resp, headers))
                    continue
                return await read(resp, error_prefix)
    raise AssertionError("unreachable")
