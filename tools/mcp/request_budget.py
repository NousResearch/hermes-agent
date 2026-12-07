"""Opt-in rolling HTTP request budgets shared by one Hermes profile.

The existing on-disk ledger contains only numeric timestamps. Admission
runs before the HTTP transport and never retries the request.
"""
from __future__ import annotations

import asyncio
from contextlib import ExitStack, contextmanager
from email.utils import parsedate_to_datetime
import hashlib
import json
import math
import os
from pathlib import Path
import stat
import time
from urllib.parse import urlsplit

from hermes_constants import get_hermes_home

_MAX_RETRY_AFTER = 86_400
_DEFAULT_RETRY_AFTER = 60
_BUDGET_ENDPOINT = "hermes.mcp_budget_endpoint"
_LOCAL_REJECTION = "hermes.mcp_budget_local"


def endpoint_key(url):
    parsed = urlsplit(str(url))
    return (parsed.scheme.lower(), parsed.hostname, parsed.port, parsed.path.rstrip("/") or "/")


def limits(raw):
    if raw is None:
        return None
    if os.name != "posix":
        raise ValueError("MCP request_budget requires a POSIX host")
    if not isinstance(raw, dict) or set(raw) != {"per_minute", "per_hour"}:
        raise ValueError("MCP request_budget requires per_minute and per_hour")
    minute, hour = raw["per_minute"], raw["per_hour"]
    if type(minute) is not int or type(hour) is not int or not 1 <= minute <= 1000 or not minute <= hour <= 5000:
        raise ValueError("Invalid MCP request_budget limits")
    return minute, hour


@contextmanager
def _lock_file(path, flags):
    import fcntl  # health: allow PLC0415 -- POSIX-only optional request budget

    fd = os.open(path, flags | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    try:
        info = os.fstat(fd)
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()  # windows-footgun: ok — POSIX-only ledger
                or stat.S_IMODE(info.st_mode) != 0o600 or info.st_nlink != 1):
            raise PermissionError("Unsafe MCP quota file")
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield fd
    finally:
        os.close(fd)


@contextmanager
def _locked_state(path):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    parent = path.parent.lstat()
    uid = os.getuid()  # windows-footgun: ok — POSIX-only ledger
    if not stat.S_ISDIR(parent.st_mode) or parent.st_uid != uid or parent.st_mode & 0o022:
        raise PermissionError("Unsafe MCP quota directory")
    # The sidecar serializes first creation so another process cannot see an
    # empty but still-initializing ledger. Keep the ledger lock for older readers.
    with _lock_file(path.with_suffix(".lock"), os.O_CREAT):
        with ExitStack() as locks:
            try:
                fd = locks.enter_context(_lock_file(path, os.O_CREAT | os.O_EXCL))
                fresh = True
            except FileExistsError:
                fd = locks.enter_context(_lock_file(path, 0))
                fresh = False
            yield fd, fresh


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _read_state(fd, now, fresh):
    raw = os.read(fd, 262_145)
    if not raw and fresh:
        return [], 0.0
    try:
        if len(raw) > 262_144:
            raise ValueError("Oversized MCP quota state")
        state = json.loads(raw)
        requests, deadline = state["requests"], state["cooldown_until"]
        if (not isinstance(requests, list) or len(requests) > 5000
                or not _number(deadline) or deadline < 0
                or any(not _number(t) or not 0 <= t <= now + 5 for t in requests)):
            raise ValueError("Invalid MCP quota state")
        return (sorted(t for t in requests if t > now - 3600), min(deadline, now + _MAX_RETRY_AFTER))
    except (OverflowError, TypeError, KeyError, ValueError):
        # Torn writes and a backward wall clock must not create a fresh budget.
        return [], now + 3600


def _write_state(fd, timestamps, deadline):
    data = memoryview(json.dumps({"requests": timestamps, "cooldown_until": deadline},
                                 separators=(",", ":")).encode())
    size = len(data)
    os.lseek(fd, 0, os.SEEK_SET)
    while data:
        written = os.write(fd, data)
        if not written:
            raise OSError("Short MCP quota state write")
        data = data[written:]
    os.ftruncate(fd, size)
    os.fsync(fd)


def reserve(path, per_minute, per_hour, *, now=None, cooldown=0):
    """Reserve one request or report the time until it would be admitted."""
    now = time.time() if now is None else now
    with _locked_state(path) as (fd, fresh):
        times, deadline = _read_state(fd, now, fresh)
        deadline = max(deadline, now + cooldown)
        recent = [t for t in times if t > now - 60]
        wait_until = deadline
        if len(recent) >= per_minute:
            wait_until = max(wait_until, recent[-per_minute] + 60)
        if len(times) >= per_hour:
            wait_until = max(wait_until, times[-per_hour] + 3600)
        wait = max(0, wait_until - now)
        if not wait and not cooldown:
            times.append(now)
        # Persist a provider's cooldown, not a delay derived from the current plan.
        _write_state(fd, times, deadline)
        return wait


def retry_after_seconds(header, *, now=None):
    """Parse an HTTP delay or date into a bounded cooldown."""
    if not header or len(header) > 128:
        return _DEFAULT_RETRY_AFTER
    try:
        if header.strip().isascii() and header.strip().isdigit():
            delay = int(header)
        else:
            now = time.time() if now is None else now
            delay = math.ceil(parsedate_to_datetime(header).timestamp() - now)
    except (AttributeError, OverflowError, OSError, TypeError, ValueError):
        return _DEFAULT_RETRY_AFTER
    return min(_MAX_RETRY_AFTER, max(1, delay))


def build_request_budget(raw, url, httpx_mod, rejection=None):
    budget = limits(raw)
    if budget is None:
        return None
    key = endpoint_key(httpx_mod.URL(url))
    digest = hashlib.sha256(repr(key).encode()).hexdigest()
    path = get_hermes_home() / "cache" / "mcp-request-budgets" / (digest + ".json")

    def in_budget(request):
        target = endpoint_key(request.url)
        return target == key or (target[:3] == key[:3] and request.extensions.get(_BUDGET_ENDPOINT) == key)

    async def admit(request):
        if not in_budget(request):
            return
        # The SDK's native redirect keeps request extensions. Carry only a
        # local marker, never a header, and count same-origin redirects.
        request.extensions[_BUDGET_ENDPOINT] = key
        for attempt in range(3):
            try:
                wait = await asyncio.to_thread(reserve, path, *budget)
                break
            except BlockingIOError:
                if attempt < 2:
                    await asyncio.sleep(0.02)
                wait = 5
            except OSError:
                return local_response(request, 503, "Shared MCP request budget ledger unavailable")
        if not wait:
            return None
        delay = max(1, math.ceil(wait))
        if rejection is not None:
            rejection["budget_retry_at"] = time.monotonic() + delay
        return local_response(request, 429, "Shared MCP request budget cooling down", delay)

    def local_response(request, status, message, delay=None):
        # The v2 SDK binds non-2xx JSON-RPC errors to the original request ID.
        # An exception raised here would instead tear down the whole session.
        headers = {"Retry-After": str(delay)} if delay is not None else None
        return httpx_mod.Response(
            status, request=request, headers=headers, extensions={_LOCAL_REJECTION: True},
            json={"jsonrpc": "2.0", "id": 0, "error": {"code": -32000, "message": message}},
        )

    async def remember_cooldown(response):
        if (response.status_code != 429 or response.extensions.get(_LOCAL_REJECTION)
                or not in_budget(response.request)):
            return
        delay = retry_after_seconds(response.headers.get("Retry-After"))
        if rejection is not None:
            rejection["budget_retry_at"] = time.monotonic() + delay
        for attempt in range(3):
            try:
                await asyncio.to_thread(reserve, path, *budget, cooldown=delay)
                break
            except BlockingIOError:
                if attempt < 2:
                    await asyncio.sleep(0.02)
            except OSError:
                break

    return admit, remember_cooldown
