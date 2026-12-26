"""Local-only smart-approval guardian route: policy, one bounded send, late-verdict fence.

The flagged command text is part of the approval prompt, so the guardian is a data and spend
boundary: it may run only against an explicitly configured local OpenAI-compatible endpoint
(provider ``custom``, loopback or 10.10.20.0/24 ``base_url``, explicit model). Provider
resolution, client caches and discovery lanes are never consulted; any missing or non-local
field escalates to the normal user ask. The guardian gets one monotonic total deadline and one
non-streaming physical send; any late reply is discarded.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import inspect
import ipaddress
import json
import logging
import math
import re
import threading
import time
from collections.abc import Mapping
from typing import Any, Callable, Optional, NamedTuple
from urllib.parse import urlparse

from agent.auxiliary_unavailable import AuxiliaryClientUnavailable
from agent.auxiliary_custom_credentials import _normalize_api_key
from hermes_cli.config_providers import _canonical_api_mode

logger = logging.getLogger(__name__)

_APPROVAL_LOCAL_NETWORK = ipaddress.ip_network("10.10.20.0/24")
_LOCAL_ONLY_AUX_TASKS: frozenset[str] = frozenset({"approval"})


class _ApprovalRoute(NamedTuple):
    provider: str
    base_url: str
    model: str
    api_key: Any
    api_mode: Optional[str]


def _aux():
    """Late-bind the router so this module imports without a cycle and tests keep patching it."""
    from agent import auxiliary_client as aux

    return aux


def _is_local_only_task(task: Optional[str]) -> bool:
    return task in _LOCAL_ONLY_AUX_TASKS


def _approval_remaining(deadline: Optional[float]) -> float:
    """Seconds left before the approval budget expires (0 when no deadline was installed)."""
    if deadline is None:
        return 0.0
    return deadline - time.monotonic()


def _guard_local_only_call(
    task: Optional[str], *, stream: bool = False, provider: Optional[str] = None,
    model: Optional[str] = None, base_url: Optional[str] = None, api_key: Optional[str] = None,
) -> bool:
    """Fail fast before any setup when a local-only task is misconfigured or asks to stream."""
    if not _is_local_only_task(task):
        return False
    if stream:
        raise AuxiliaryClientUnavailable(f"Auxiliary {task}: streaming is not allowed for a local-only task")
    _trusted_approval_route(task, provider=provider, model=model, base_url=base_url, api_key=api_key)
    return True


def _approval_call_deadline(
    task: Optional[str], timeout: Optional[float], passed: Optional[float], *, started: Optional[float] = None,
) -> Optional[float]:
    """One monotonic TOTAL deadline for a local-only task, starting before any setup."""
    if not _is_local_only_task(task):
        return None
    now = time.monotonic() if started is None else float(started)
    budget = _aux()._effective_aux_timeout(str(task), timeout)
    computed = now + budget if isinstance(budget, (int, float)) and budget > 0 else now
    if passed is None:
        return computed
    return min(float(passed), computed)


_APPROVAL_BASE_PATH = "/v1"
_APPROVAL_ALLOWED_BASE_PATHS = frozenset({"/v1", "/v1/"})
_APPROVAL_MAX_HEADER_NAME_BYTES = 256

# Wire-level policy for the approval request: the SDK serializes extra_body at the JSON
# top level and extra_headers over the client defaults, so a reserved key from any merge
# source would silently rewrite the validated model, streaming or route. Fail closed on
# any reserved/routing/auth key; non-reserved extension fields (user, metadata, sampling
# params, reasoning) pass through unchanged.
_APPROVAL_RESERVED_WIRE_KEYS = frozenset({
    "model", "messages", "stream", "stream_options",
    "base_url", "url", "api_base", "api_key", "authorization",
    "headers", "extra_headers", "proxy", "endpoint",
})
_APPROVAL_PROTECTED_HEADERS = frozenset({
    "authorization", "proxy-authorization", "api-key", "x-api-key", "x-goog-api-key",
    "openai-api-key", "host", "x-forwarded-host", "x-forwarded-proto", "x-forwarded-for",
    "forwarded", "origin",
})
_APPROVAL_RESERVED_KWARGS = frozenset({
    "base_url", "url", "api_base", "api_key", "authorization", "headers", "http_client",
    "client", "endpoint", "extra_query", "proxy",
})
_APPROVAL_WAIT_SLICE_SECONDS = 0.05
_APPROVAL_CLOSE_GRACE_SECONDS = 0.05
# Prevalidated in-memory ceiling for one guardian operation (no config/I/O at entry).
# The live configured budget (180 s) fits under it; a fallible config lookup inside the
# isolated worker may only shorten the deadline, never extend it.
_APPROVAL_HARD_BUDGET_SECONDS = 300.0
_APPROVAL_CLEANUP_LIMIT = 4


def _approval_url_key(raw: Any) -> Optional[tuple[str, str, int, str]]:
    """Strict literal-local URL key: IPv4 loopback/10.10.20.0/24, explicit port, path /v1.

    The whole string is matched before parsing: empty delimiters (``/v1;``, ``/v1?``,
    ``/v1#``), embedded whitespace/control characters, alternate paths and implicit
    ports never reach urlparse. A strict regex avoids the parser normalizing them away.
    """
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text or text != raw or "\n" in text or "\r" in text:
        return None
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in text):
        return None
    if any(ch.isspace() for ch in text):
        return None
    match = _APPROVAL_URL_RE.match(text)
    if match is None:
        return None
    parsed = urlparse(text)
    if parsed.geturl() != text:
        return None
    scheme = match.group("scheme")
    host = match.group("host")
    port_text = match.group("port")
    if port_text.startswith("0"):
        return None
    try:
        addr = ipaddress.IPv4Address(host)
        port = int(port_text)
    except ValueError:
        return None
    if not (1 <= port <= 65535):
        return None
    if str(addr) != host:
        return None
    if not (addr.is_loopback or addr in _APPROVAL_LOCAL_NETWORK):
        return None
    if parsed.username is not None or parsed.password is not None:
        return None
    if parsed.query or parsed.fragment or parsed.params or ";" in text or "?" in text or "#" in text:
        return None
    path = parsed.path or ""
    if path not in _APPROVAL_ALLOWED_BASE_PATHS:
        return None
    return scheme, str(addr), port, _APPROVAL_BASE_PATH


_APPROVAL_URL_RE = re.compile(
    r"^(?P<scheme>https?)://(?P<host>\d{1,3}(?:\.\d{1,3}){3}):(?P<port>\d{1,5})(?P<path>/v1/?)$")


def _approval_local_base_url(raw: str) -> Optional[str]:
    key = _approval_url_key(raw)
    if key is None:
        return None
    scheme, host, port, path = key
    return f"{scheme}://{host}:{port}{path}"


def _approval_endpoint_key(url: Any) -> tuple[str, str, int, str]:
    key = _approval_url_key(url)
    return key if key is not None else ("", "", 0, "")


def _approval_request_endpoint_key(url: Any) -> Optional[tuple[str, str, int, str]]:
    """The effective chat-completions request URL key derived from a validated base URL."""
    key = _approval_url_key(url)
    if key is None:
        return None
    scheme, host, port, path = key
    return scheme, host, port, f"{path}/chat/completions"


def _check_header_entry(name: Any, value: Any, *, strict_value: bool) -> str:
    if not isinstance(name, str) or not name:
        raise AuxiliaryClientUnavailable(
            "Auxiliary approval: header names must be non-empty strings")
    if len(name) > _APPROVAL_MAX_HEADER_NAME_BYTES or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in name):
        raise AuxiliaryClientUnavailable("Auxiliary approval: invalid header name")
    if isinstance(value, str):
        if any(ord(ch) < 0x20 and ch not in "\t" or ord(ch) == 0x7F for ch in value):
            raise AuxiliaryClientUnavailable(f"Auxiliary approval: header {name!r} value must be a safe string")
    elif strict_value:
        raise AuxiliaryClientUnavailable(f"Auxiliary approval: header {name!r} value must be a string")
    return name


def _validate_approval_headers(headers: Any, *, route_api_key: Optional[str] = None) -> None:
    if headers is None:
        return
    if not isinstance(headers, Mapping):
        raise AuxiliaryClientUnavailable("Auxiliary approval: headers must be a mapping")
    expected_auth = f"Bearer {route_api_key}" if route_api_key is not None else None
    for name, value in headers.items():
        lower = name.strip().lower().replace("_", "-") if isinstance(name, str) else ""
        protected = (
            lower in _APPROVAL_PROTECTED_HEADERS or "authorization" in lower
            or lower.endswith("api-key") or lower == "apikey"
        )
        # Caller-supplied headers (route_api_key None) must be string name+value; SDK default
        # headers may carry Omit sentinels on unprotected names, which are never serialized.
        _check_header_entry(name, value, strict_value=(route_api_key is None or protected))
        if not protected:
            continue
        if route_api_key is not None and lower == "authorization" and value == expected_auth:
            continue
        raise AuxiliaryClientUnavailable(
            f"Auxiliary approval: protected header {name!r} may not be overridden")


def _fresh_validated_headers(headers: Any, *, route_api_key: Optional[str] = None) -> dict[str, str]:
    """Validate *headers* and return a brand-new plain str->str map (never the caller's dict)."""
    _validate_approval_headers(headers, route_api_key=route_api_key)
    if headers is None:
        return {}
    return {str(name): str(value) for name, value in headers.items()}


def _validate_approval_wire_kwargs(kwargs: dict[str, Any]) -> None:
    """Reject reserved wire/routing/auth keys in the final merged request kwargs."""
    if not isinstance(kwargs, Mapping):
        raise AuxiliaryClientUnavailable("Auxiliary approval: request must be a mapping")
    for key in kwargs:
        if not isinstance(key, str):
            raise AuxiliaryClientUnavailable("Auxiliary approval: request keys must be strings")
        if key.strip().lower() in _APPROVAL_RESERVED_KWARGS:
            raise AuxiliaryClientUnavailable(
                f"Auxiliary approval: request key {key!r} is not allowed")
    if kwargs.get("stream") not in (None, False):
        raise AuxiliaryClientUnavailable("Auxiliary approval: streaming is not allowed")
    if kwargs.get("stream_options") is not None:
        raise AuxiliaryClientUnavailable("Auxiliary approval: stream_options is not allowed")
    extra_body = kwargs.get("extra_body")
    if extra_body is not None:
        if not isinstance(extra_body, Mapping):
            raise AuxiliaryClientUnavailable("Auxiliary approval: extra_body must be a mapping")
        for key in extra_body:
            if not isinstance(key, str):
                raise AuxiliaryClientUnavailable("Auxiliary approval: extra_body keys must be strings")
            if key.strip().lower() in _APPROVAL_RESERVED_WIRE_KEYS:
                raise AuxiliaryClientUnavailable(
                    f"Auxiliary approval: reserved wire key {key!r} is not allowed in extra_body")
    _validate_approval_headers(kwargs.get("extra_headers"))


def _trusted_approval_route(
    task: Optional[str], *, provider: Optional[str] = None, model: Optional[str] = None,
    base_url: Optional[str] = None, api_key: Optional[str] = None,
) -> _ApprovalRoute:
    """Validate the explicit local approval tuple before any provider resolution/cache/discovery."""
    if not _is_local_only_task(task):
        raise AuxiliaryClientUnavailable(f"Auxiliary {task}: not a local-only task")
    for name, value in (("provider", provider), ("model", model), ("base_url", base_url), ("api_key", api_key)):
        if value is not None and str(value).strip():
            raise AuxiliaryClientUnavailable(
                f"Auxiliary {task}: caller-supplied {name} override is not allowed for a local-only task")
    config = _aux()._get_auxiliary_task_config(str(task))
    cfg_provider = str(config.get("provider") or "").strip().lower()
    cfg_model = str(config.get("model") or "").strip()
    cfg_base_url = str(config.get("base_url") or "")
    cfg_api_mode = _canonical_api_mode(str(config.get("api_mode") or "")).lower() or None
    if cfg_provider != "custom":
        raise AuxiliaryClientUnavailable(
            f"Auxiliary {task}: local-only task requires explicit provider 'custom' "
            f"(got {cfg_provider or 'empty'}); refusing auto/discovery routing")
    if not cfg_model or cfg_model.lower() == "auto":
        raise AuxiliaryClientUnavailable(f"Auxiliary {task}: local-only task requires an explicit model")
    if not cfg_base_url:
        raise AuxiliaryClientUnavailable(f"Auxiliary {task}: local-only task requires an explicit local base_url")
    local_base = _approval_local_base_url(cfg_base_url)
    if local_base is None:
        raise AuxiliaryClientUnavailable(
            f"Auxiliary {task}: local-only task requires a literal IPv4 loopback or 10.10.20.0/24 "
            f"base_url with an explicit port and /v1 path (URL redacted)")
    if cfg_api_mode not in (None, "chat_completions"):
        raise AuxiliaryClientUnavailable(
            f"Auxiliary {task}: local-only task requires chat_completions wire (got {cfg_api_mode})")
    cfg_api_key = str(config.get("api_key") or "").strip()
    if not cfg_api_key:
        key_env = str(config.get("key_env") or config.get("api_key_env") or "").strip()
        cfg_api_key = _aux()._scoped_key_env(key_env) if key_env else ""
    return _ApprovalRoute("custom", local_base, cfg_model, _normalize_api_key(cfg_api_key) or "no-key-required", None)


def _raw_client_of(client: Any) -> Any:
    if isinstance(client, _GuardedApprovalClient):
        return client._approval_raw_client()
    return client


def _assert_approval_send_target(client: Any, kwargs: dict[str, Any], route: Optional[_ApprovalRoute]) -> None:
    """Fail closed unless the built client and request still equal the trusted approval tuple."""
    if route is None:
        raise AuxiliaryClientUnavailable("Auxiliary approval: missing trusted local route")
    client = _raw_client_of(client)
    expected_base = _approval_local_base_url(route.base_url)
    actual_base = _approval_local_base_url(str(getattr(client, "base_url", "") or ""))
    if expected_base is None or actual_base is None or actual_base != expected_base:
        raise AuxiliaryClientUnavailable(
            "Auxiliary approval: client endpoint does not match the trusted local route")
    request_model = str(kwargs.get("model") or "")
    if request_model != route.model:
        raise AuxiliaryClientUnavailable(
            f"Auxiliary approval: request model {request_model!r} does not match trusted model {route.model!r}")
    max_retries = getattr(client, "max_retries", 0)
    if max_retries not in (0, None):
        raise AuxiliaryClientUnavailable(f"Auxiliary approval: client retries enabled ({max_retries})")
    inner = getattr(client, "_client", None)
    if inner is not None and getattr(inner, "follow_redirects", False):
        raise AuxiliaryClientUnavailable("Auxiliary approval: client redirects enabled")
    client_key_value = getattr(client, "api_key", None)
    if client_key_value is not None and str(client_key_value) != str(route.api_key):
        raise AuxiliaryClientUnavailable("Auxiliary approval: client credentials do not match trusted route")
    _validate_approval_headers(getattr(client, "default_headers", None), route_api_key=str(route.api_key))
    _validate_approval_wire_kwargs(kwargs)


def _validate_serialized_approval_request(request: Any, route: _ApprovalRoute) -> None:
    """Validate the ACTUAL serialized outgoing HTTP request before any socket write."""
    if getattr(request, "method", None) != "POST":
        raise AuxiliaryClientUnavailable("Auxiliary approval: only POST is allowed")
    route_key = _approval_url_key(route.base_url)
    if route_key is None:
        raise AuxiliaryClientUnavailable("Auxiliary approval: invalid trusted route")
    scheme, host, port, base_path = route_key
    url = request.url
    effective_port = url.port if url.port is not None else (443 if url.scheme == "https" else 80)
    expected_path = f"{base_path}/chat/completions"
    if (
        url.scheme != scheme
        or url.host != host
        or effective_port != port
        or url.userinfo
        or url.path != expected_path
        or url.raw_path.split(b"?", 1)[0] != expected_path.encode("ascii")
        or url.query
        or url.fragment
    ):
        raise AuxiliaryClientUnavailable("Auxiliary approval: outgoing request URL is not the trusted route")
    authority = url.netloc.decode("ascii")
    host_values = request.headers.get_list("host")
    if host_values != [authority]:
        raise AuxiliaryClientUnavailable("Auxiliary approval: outgoing Host header is not pinned")
    expected_auth = f"Bearer {route.api_key}"
    if request.headers.get_list("authorization") != [expected_auth]:
        raise AuxiliaryClientUnavailable("Auxiliary approval: outgoing Authorization header is not pinned")
    for name in request.headers.keys():
        lower = name.lower()
        if lower in _APPROVAL_PROTECTED_HEADERS and lower not in ("authorization", "host"):
            raise AuxiliaryClientUnavailable(
                f"Auxiliary approval: protected outgoing header {name!r} is not allowed")
    try:
        body = json.loads(request.content.decode("utf-8"), object_pairs_hook=_reject_duplicate_keys)
    except (UnicodeDecodeError, ValueError) as exc:
        raise AuxiliaryClientUnavailable("Auxiliary approval: outgoing body is not valid JSON") from exc
    if not isinstance(body, dict):
        raise AuxiliaryClientUnavailable("Auxiliary approval: outgoing body must be a JSON object")
    if body.get("model") != route.model:
        raise AuxiliaryClientUnavailable("Auxiliary approval: outgoing body model is not pinned")
    if "stream" in body and body["stream"] is not False:
        raise AuxiliaryClientUnavailable("Auxiliary approval: streaming is not allowed")
    if "stream_options" in body:
        raise AuxiliaryClientUnavailable("Auxiliary approval: stream_options is not allowed")


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


class _ApprovalTransportGuard:
    """Final HTTP boundary: validate the serialized request and enforce one attempt per operation."""

    def __init__(self, transport: Any, route: _ApprovalRoute, fence: _ApprovalFence):
        self._transport = transport
        self._route = route
        self._fence = fence

    def _preflight(self, request: Any) -> None:
        _validate_serialized_approval_request(request, self._route)
        self._fence.transport_checkpoint()
        self._fence.begin_transport_attempt()

    def handle_request(self, request: Any) -> Any:
        self._preflight(request)
        return self._transport.handle_request(request)

    async def handle_async_request(self, request: Any) -> Any:
        self._preflight(request)
        return await self._transport.handle_async_request(request)

    def close(self) -> Any:
        close = getattr(self._transport, "close", None)
        return close() if callable(close) else None

    async def aclose(self) -> Any:
        aclose = getattr(self._transport, "aclose", None)
        if callable(aclose):
            return await aclose()
        close = getattr(self._transport, "close", None)
        return close() if callable(close) else None

    def __enter__(self) -> _ApprovalTransportGuard:
        enter = getattr(self._transport, "__enter__", None)
        if callable(enter):
            enter()
        return self

    def __exit__(self, *exc_info: object) -> Any:
        exit_fn = getattr(self._transport, "__exit__", None)
        return exit_fn(*exc_info) if callable(exit_fn) else None

    async def __aenter__(self) -> _ApprovalTransportGuard:
        enter = getattr(self._transport, "__aenter__", None)
        if callable(enter):
            await enter()
        return self

    async def __aexit__(self, *exc_info: object) -> Any:
        exit_fn = getattr(self._transport, "__aexit__", None)
        return await exit_fn(*exc_info) if callable(exit_fn) else None


def _install_transport_guard(http_client: Any, route: _ApprovalRoute, fence: _ApprovalFence) -> None:
    transport = getattr(http_client, "_transport", None)
    if transport is None:
        raise AuxiliaryClientUnavailable("Auxiliary approval: HTTP client has no transport to guard")
    if not isinstance(transport, _ApprovalTransportGuard):
        http_client._transport = _ApprovalTransportGuard(transport, route, fence)


def _build_approval_client(
    route: _ApprovalRoute, *, async_mode: bool, timeout: float, fence: _ApprovalFence,
) -> Any:
    """Build one dedicated non-discovering client: no redirects, no env proxy, no SDK retries."""
    import httpx

    budget = _validate_approval_budget(timeout, "client timeout")
    timeout_config = httpx.Timeout(max(0.001, budget))
    client_cls = httpx.AsyncClient if async_mode else httpx.Client
    http_client = client_cls(
        follow_redirects=False,
        trust_env=False,
        timeout=timeout_config,
        limits=httpx.Limits(max_keepalive_connections=2, max_connections=2),
    )
    # Until SDK construction succeeds the builder owns the underlying HTTP client.
    fence._partial_http = http_client
    _install_transport_guard(http_client, route, fence)
    return _aux()._create_openai_client(
        api_key=route.api_key,
        base_url=route.base_url,
        async_mode=async_mode,
        max_retries=0,
        timeout=timeout_config,
        http_client=http_client,
    )


def _close_approval_client(client: Any, *, async_mode: bool = False) -> None:
    """Close a dedicated approval client (or neuter an async one unwound from sync code)."""
    if client is None:
        return
    close = getattr(client, "close", None)
    if callable(close):
        try:
            result = close()
        except Exception:
            logger.debug("Auxiliary approval: closing client failed", exc_info=True)
            result = None
        if inspect.isawaitable(result):
            with contextlib.suppress(Exception):
                result.close()
            _force_close(client)
        return
    _force_close(client)


def _force_close(client: Any) -> None:
    http_client = getattr(client, "_client", None)
    close_http = getattr(http_client, "close", None)
    if callable(close_http):
        with contextlib.suppress(Exception):
            close_http()


async def _aclose_approval_client(client: Any) -> None:
    if client is None:
        return
    close = getattr(client, "close", None) or getattr(client, "aclose", None)
    if callable(close):
        try:
            result = close()
            if inspect.isawaitable(result):
                await result
        except Exception:
            logger.debug("Auxiliary approval: async client close failed", exc_info=True)
    else:
        _force_close(client)


def _approval_wire_request(
    client: Any, request: dict[str, Any], route: Optional[_ApprovalRoute],
    deadline: Optional[float] = None, fence: Optional[_ApprovalFence] = None,
) -> dict[str, Any]:
    """Validate and sanitize the exact final kwargs immediately before a physical send.

    Always returns fresh dicts (headers/extra_body copied) so a caller mutating its
    input after validation cannot change what the SDK serializes.
    """
    _assert_approval_send_target(client, request, route)
    if deadline is None and fence is not None:
        deadline = fence.deadline
    if fence is not None:
        fence.checkpoint("send")
    sanitized: dict[str, Any] = {}
    for key, value in request.items():
        if key in ("stream", "stream_options"):
            continue
        if key == "extra_headers":
            headers = _fresh_validated_headers(value)
            if headers:
                sanitized[key] = headers
            continue
        if key == "extra_body":
            if not isinstance(value, Mapping):
                raise AuxiliaryClientUnavailable("Auxiliary approval: extra_body must be a mapping")
            sanitized[key] = dict(value)
            continue
        sanitized[key] = value
    _assert_approval_send_target(client, sanitized, route)
    if fence is not None:
        fence.checkpoint("send")
    remaining: Optional[float] = None
    if deadline is not None:
        remaining = _approval_remaining(deadline)
        if remaining <= 0:
            raise TimeoutError("Auxiliary approval guardian timed out before send")
    if remaining is not None:
        configured = sanitized.get("timeout")
        bound = float(remaining)
        if isinstance(configured, (int, float)) and not isinstance(configured, bool) and configured > 0:
            bound = min(bound, float(configured))
        sanitized["timeout"] = max(0.001, bound)
    return sanitized


_ACTIVE_APPROVAL_OPERATION: contextvars.ContextVar = contextvars.ContextVar(
    "hermes_approval_operation", default=None)

_CLEANUP_LOCK = threading.Lock()
_cleanup_slots: set[object] = set()
_cleanup_threads: set[threading.Thread] = set()
_cleanup_tasks: set[Any] = set()


def _validate_approval_budget(value: Any, what: str) -> float:
    if isinstance(value, bool) or value is None:
        raise AuxiliaryClientUnavailable(
            f"Auxiliary approval: {what} must be a finite positive number of seconds")
    try:
        budget = float(value)
    except (TypeError, ValueError) as exc:
        raise AuxiliaryClientUnavailable(
            f"Auxiliary approval: {what} must be a finite positive number of seconds") from exc
    if not math.isfinite(budget) or budget <= 0:
        raise AuxiliaryClientUnavailable(
            f"Auxiliary approval: {what} must be a finite positive number of seconds")
    return budget


def _approval_cleanup_snapshot() -> dict[str, int]:
    with _CLEANUP_LOCK:
        return {
            "active": len(_cleanup_slots),
            "threads": len(_cleanup_threads),
            "tasks": len(_cleanup_tasks),
            "limit": _APPROVAL_CLEANUP_LIMIT,
        }


def _approval_cleanup_capacity_available() -> bool:
    with _CLEANUP_LOCK:
        return len(_cleanup_slots) < _APPROVAL_CLEANUP_LIMIT


def _reserve_cleanup_slot() -> object:
    with _CLEANUP_LOCK:
        if len(_cleanup_slots) >= _APPROVAL_CLEANUP_LIMIT:
            raise AuxiliaryClientUnavailable("Auxiliary approval: cleanup capacity exhausted")
        slot = object()
        _cleanup_slots.add(slot)
        return slot


def _release_cleanup_slot(slot: object) -> None:
    with _CLEANUP_LOCK:
        _cleanup_slots.discard(slot)


class _CleanupLaunch:
    """Per-launch ownership state: pending -> running (worker) or revoked (startup failure)."""

    __slots__ = ("state",)

    def __init__(self) -> None:
        self.state = "pending"


def _cleanup_thread_entry(client: Any, async_mode: bool, slot: object, launch: Optional[_CleanupLaunch] = None) -> None:
    current = threading.current_thread()
    try:
        with _CLEANUP_LOCK:
            if launch is not None:
                if launch.state != "pending":
                    # Startup revoked this launch before the worker claimed it: no close, no release.
                    return
                launch.state = "running"
        try:
            if async_mode:
                asyncio.run(_aclose_approval_client(client))
            else:
                _close_approval_client(client, async_mode=False)
        except BaseException:  # health: allow BLE001 -- cleanup boundary: release the slot even if close fails
            logger.debug("Auxiliary approval: cleanup close failed", exc_info=True)
    finally:
        release = False
        with _CLEANUP_LOCK:
            if launch is None or launch.state in ("pending", "running"):
                if launch is not None and launch.state == "pending":
                    # The claim itself was interrupted: take ownership so the reservation is not stranded.
                    launch.state = "running"
                release = True
            _cleanup_threads.discard(current)
        if release:
            _release_cleanup_slot(slot)


def _start_sync_cleanup(client: Any, slot: object, *, join_grace: float = 0.0, async_mode: bool = False) -> None:
    """Consume the client's existing cleanup reservation."""
    thread = None
    launch = None
    try:
        launch = _CleanupLaunch()
        args = (client, async_mode, slot, launch)
        try:
            from agent.memory_provider import spawn_context_thread
        except ImportError:
            # Keep the same tracked owner and reservation even without the helper.
            thread = threading.Thread(
                target=contextvars.copy_context().run, args=(_cleanup_thread_entry, *args),
                name="hermes-approval-close", daemon=True)
        else:
            thread = spawn_context_thread(_cleanup_thread_entry, name="hermes-approval-close", args=args)
        with _CLEANUP_LOCK:
            _cleanup_threads.add(thread)
        thread.start()
    except BaseException:
        revoked = False
        with _CLEANUP_LOCK:
            if launch is None or launch.state == "pending":
                if launch is not None:
                    launch.state = "revoked"
                if thread is not None:
                    _cleanup_threads.discard(thread)
                revoked = True
        # A running worker owns the release; a revoked/unstarted launch releases here exactly once.
        if revoked:
            _release_cleanup_slot(slot)
        raise
    if join_grace > 0:
        thread.join(timeout=max(0.0, join_grace))


async def _await_close_result(awaitable: Any) -> None:
    try:
        await awaitable
    except Exception:
        logger.debug("Auxiliary approval: async client close failed", exc_info=True)


def _track_async_cleanup_task(loop: Any, client: Any, slot: object) -> Any:
    """Transfer the client's reservation to one observed close on its owning loop."""
    try:
        task = loop.create_task(_aclose_approval_client(client))
    except BaseException:
        _release_cleanup_slot(slot)
        raise
    with _CLEANUP_LOCK:
        _cleanup_tasks.add(task)

    def _done(done_task: Any) -> None:
        with _CLEANUP_LOCK:
            _cleanup_tasks.discard(done_task)
        if not done_task.cancelled():
            with contextlib.suppress(BaseException):
                done_task.exception()
        _release_cleanup_slot(slot)

    task.add_done_callback(_done)
    return task


class _ApprovalFence:
    """One monotonic deadline, one abandonment token, one attempt and bounded close per operation."""

    def __init__(self, deadline: float, *, async_mode: bool = False):
        from tools.context import acting_for_tid

        self._interrupt_sources = (threading.get_ident(), acting_for_tid.get())
        self._lock = threading.Lock()
        self.deadline = float(deadline)
        self.async_mode = async_mode
        self.ready = threading.Event()
        self.abandoned = threading.Event()
        self.result: Any = None
        self.error: Optional[BaseException] = None
        self._attempts = 0
        self._client: Any = None
        self._building = False
        self._partial_http: Any = None
        self._cleanup_slot: object
        self._close_owner: Optional[str] = None
        self._owning_loop: Any = None
        self._close_task: Any = None
        self._close_error: Optional[BaseException] = None

    @property
    def attempts(self) -> int:
        with self._lock:
            return self._attempts

    def remaining(self) -> float:
        with self._lock:
            return self.deadline - time.monotonic()

    def shorten(self, deadline: float) -> None:
        """Only ever move the deadline earlier (config lookup may shorten, never extend)."""
        try:
            candidate = float(deadline)
        except (TypeError, ValueError):
            return
        if not math.isfinite(candidate):
            return
        with self._lock:
            self.deadline = min(self.deadline, candidate)

    def interrupted(self) -> bool:
        from tools.context import interrupt_admission

        with interrupt_admission(*self._interrupt_sources) as interrupted:
            return interrupted

    def expired(self) -> bool:
        return self.abandoned.is_set() or self.remaining() <= 0 or self.interrupted()

    def accept_result(self) -> Any:
        """Commit ready delivery under both locks; runners abandon after unwinding."""
        from tools.context import interrupt_admission

        with self._lock, interrupt_admission(*self._interrupt_sources) as interrupted:
            if not self.abandoned.is_set() and not interrupted and time.monotonic() < self.deadline:
                return self.result
        raise TimeoutError("Auxiliary approval guardian timed out or cancelled before result acceptance")

    def checkpoint(self, what: str) -> None:
        if self.abandoned.is_set() or self.interrupted():
            raise TimeoutError(f"Auxiliary approval guardian was abandoned before {what}")
        if self.remaining() <= 0:
            raise TimeoutError(f"Auxiliary approval guardian timed out before {what}")

    def transport_checkpoint(self) -> None:
        self.checkpoint("transport")

    def begin_transport_attempt(self) -> None:
        """The increment commits the send; neither lock is held during transport I/O."""
        from tools.context import interrupt_admission

        with self._lock, interrupt_admission(*self._interrupt_sources) as interrupted:
            if self.abandoned.is_set() or interrupted:
                raise TimeoutError("Auxiliary approval guardian was abandoned before transport")
            if self.deadline - time.monotonic() <= 0:
                raise TimeoutError("Auxiliary approval guardian timed out before transport")
            if self._attempts >= 1:
                raise AuxiliaryClientUnavailable(
                    "Auxiliary approval: only one send attempt is allowed per operation")
            self._attempts += 1

    def bind_loop(self, loop: Any) -> None:
        with self._lock:
            if self._owning_loop is None:
                self._owning_loop = loop

    def build_client(
        self, route: _ApprovalRoute, *, async_mode: bool, timeout: float, resolved: bool = False,
    ) -> Any:
        """Reserve before constructing. Abandonment cannot free a builder's slot early."""
        with self._lock:
            if self.abandoned.is_set():
                raise TimeoutError("Auxiliary approval: abandoned before construction")
            if self._building or self._client is not None:
                raise AuxiliaryClientUnavailable("Auxiliary approval: only one client per operation")
            self._cleanup_slot = slot = _reserve_cleanup_slot()
            self._building = True
        client = None
        try:
            client = _build_approval_client(route, async_mode=async_mode, timeout=timeout, fence=self)
            if client is None:
                raise AuxiliaryClientUnavailable("Auxiliary approval: no client constructed")
            # Keep the SDK private through validation and all wrapper construction.
            self.checkpoint("client setup")
            _assert_approval_send_target(client, {"model": route.model}, route)
            guarded = _GuardedApprovalClient(client, route, async_mode=async_mode, fence=self)
            result = (_aux()._ResolvedAuxRoute(guarded, route.model, route.provider, route.provider)
                      if resolved else guarded)
            with self._lock:
                if self.abandoned.is_set():
                    raise TimeoutError("Auxiliary approval guardian was abandoned before client setup")
                self._building = False
                self._partial_http = None
                self._client = client
        except BaseException:
            # Only a never-published standalone async client can be detached.
            detached = async_mode and _ACTIVE_APPROVAL_OPERATION.get() is not self
            with self._lock:
                self._building = False
                if client is not None:
                    self.abandoned.set()
                unused = client if client is not None else self._partial_http
                self._partial_http = None
                self._client = unused
                if unused is not None and detached:
                    self._close_owner = "thread"
            if unused is None:
                _release_cleanup_slot(slot)
            elif detached:
                _start_sync_cleanup(unused, slot, async_mode=True)
            else:
                self._schedule_close()
            raise
        if self.abandoned.is_set():
            self._schedule_close()
        return result

    def claim_client_for_close(self, owner: str) -> Any:
        with self._lock:
            if self._close_owner is not None or self._client is None:
                return None
            self._close_owner = owner
            return self._client

    def _schedule_close(self) -> None:
        with self._lock:
            if self._close_owner is not None or self._client is None:
                return
            loop = self._owning_loop
            self._close_owner = "async-pending" if loop is not None else "thread"
            client = self._client
        if loop is not None:
            try:
                loop.call_soon_threadsafe(self._ensure_async_close_task)
                return
            except RuntimeError:
                with self._lock:
                    if self._close_owner != "async-pending":
                        return
                    self._close_owner = "thread"
                logger.warning("Auxiliary approval: client loop already closed")
        _start_sync_cleanup(client, self._cleanup_slot, async_mode=self.async_mode or loop is not None)

    def _ensure_async_close_task(self) -> Any:
        """Create the close task on the owning loop (idempotent; loop thread only)."""
        with self._lock:
            if self._close_owner == "async":
                return self._close_task
            if self._close_owner != "async-pending":
                return None
            # Consume the pending claim before calling out to the loop's task factory.
            self._close_owner = "async"
            client = self._client
        try:
            task = _track_async_cleanup_task(asyncio.get_running_loop(), client, self._cleanup_slot)
        except RuntimeError as exc:
            with self._lock:
                self._close_error = exc
            return None
        with self._lock:
            self._close_task = task
        return task

    def finish_sync_close(self, grace: float = _APPROVAL_CLOSE_GRACE_SECONDS) -> Optional[BaseException]:
        client = self.claim_client_for_close("thread")
        if client is None:
            with self._lock:
                return self._close_error
        _start_sync_cleanup(client, self._cleanup_slot, join_grace=grace)
        return None

    def finish_async_close(self) -> tuple[Any, Optional[BaseException]]:
        self.claim_client_for_close("async-pending")
        task = self._ensure_async_close_task()
        with self._lock:
            return task, self._close_error

    def abandon(self) -> None:
        with self._lock:
            self.abandoned.set()
        self._schedule_close()


def new_approval_operation(
    task: Optional[str] = None, *, budget: Optional[float] = None, deadline: Optional[float] = None,
    async_mode: bool = False,
) -> _ApprovalFence:
    """Create the single operation token from a prevalidated in-memory budget (no I/O)."""
    raw_budget = _APPROVAL_HARD_BUDGET_SECONDS if budget is None else budget
    hard_budget = _validate_approval_budget(raw_budget, "guardian budget")
    now = time.monotonic()
    computed = now + hard_budget
    if deadline is not None:
        if isinstance(deadline, bool):
            raise AuxiliaryClientUnavailable("Auxiliary approval: deadline must be a finite number")
        try:
            candidate = float(deadline)
        except (TypeError, ValueError) as exc:
            raise AuxiliaryClientUnavailable("Auxiliary approval: deadline must be a finite number") from exc
        if not math.isfinite(candidate):
            raise AuxiliaryClientUnavailable("Auxiliary approval: deadline must be a finite number")
        computed = min(computed, candidate)
    if computed - now <= 0:
        raise TimeoutError(f"Auxiliary {task or 'approval'}: approval guardian budget already expired")
    if not _approval_cleanup_capacity_available():
        raise AuxiliaryClientUnavailable(
            "Auxiliary approval: cleanup capacity exhausted; refusing a new guardian operation")
    return _ApprovalFence(computed, async_mode=async_mode)


def _entry_approval_fence(
    task: Optional[str], *, timeout: Optional[float] = None, deadline: Optional[float] = None,
    fence: Optional[_ApprovalFence] = None, async_mode: bool = False,
) -> _ApprovalFence:
    """Validate in-memory budgets and return the one operation fence (no config/I/O)."""
    active = _ACTIVE_APPROVAL_OPERATION.get()
    if active is not None:
        if fence is not None and fence is not active:
            raise AuxiliaryClientUnavailable("Auxiliary approval: nested operation must reuse the active token")
        return active
    if fence is not None:
        return fence
    effective_deadline = deadline
    if deadline is not None:
        try:
            candidate_deadline = float(deadline)
        except (TypeError, ValueError) as exc:
            raise AuxiliaryClientUnavailable("Auxiliary approval: deadline must be a finite number") from exc
        if not math.isfinite(candidate_deadline):
            raise AuxiliaryClientUnavailable("Auxiliary approval: deadline must be a finite number")
        effective_deadline = candidate_deadline
    if timeout is not None:
        budget = _validate_approval_budget(timeout, "explicit timeout")
        candidate = time.monotonic() + budget
        effective_deadline = candidate if effective_deadline is None else min(effective_deadline, candidate)
    return new_approval_operation(task, deadline=effective_deadline, async_mode=async_mode)


def _apply_approval_timeout(
    fence: _ApprovalFence, task: Optional[str], explicit_timeout: Optional[float], started: float,
) -> float:
    """Resolve the fallible timeout/config INSIDE the isolated worker; only shorten the deadline."""
    raw = explicit_timeout
    if raw is None:
        config = _aux()._get_auxiliary_task_config(str(task))
        if not isinstance(config, Mapping):
            raise AuxiliaryClientUnavailable("Auxiliary approval: task config is not a mapping")
        raw = config.get("timeout")
        if raw is None:
            raw = _DEFAULT_AUX_TIMEOUT
    budget = _validate_approval_budget(raw, "configured timeout")
    fence.shorten(float(started) + budget)
    if fence.remaining() <= 0:
        raise TimeoutError("Auxiliary approval guardian timed out before config budget elapsed")
    return budget


def _guard_local_only_entry(
    task: Optional[str], *, stream: bool = False, provider: Optional[str] = None,
    model: Optional[str] = None, base_url: Optional[str] = None, api_key: Optional[str] = None,
) -> bool:
    """In-memory entry checks for a local-only task (no config/I/O)."""
    if not _is_local_only_task(task):
        return False
    if stream:
        raise AuxiliaryClientUnavailable(f"Auxiliary {task}: streaming is not allowed for a local-only task")
    for name, value in (("provider", provider), ("model", model), ("base_url", base_url), ("api_key", api_key)):
        if value is not None and str(value).strip():
            raise AuxiliaryClientUnavailable(
                f"Auxiliary {task}: caller-supplied {name} override is not allowed for a local-only task")
    return True


def _acquire_approval_sync_slot(task: Optional[str], fence: _ApprovalFence) -> Any:
    """Look up and wait for the task's sync concurrency slot INSIDE the isolated worker."""
    sem = _aux()._acquire_sync_aux_semaphore(task)
    if sem is None:
        return None
    remaining = fence.remaining()
    if remaining <= 0 or not sem.acquire(timeout=max(0.0, remaining)):
        raise TimeoutError(f"Auxiliary {task}: approval guardian timed out waiting for a concurrency slot")
    return sem


async def _acquire_approval_async_slot(task: Optional[str], fence: _ApprovalFence) -> Any:
    sem = _aux()._acquire_async_aux_semaphore(task)
    if sem is None:
        return None
    remaining = fence.remaining()
    if remaining <= 0:
        raise TimeoutError(f"Auxiliary {task}: approval guardian timed out waiting for a concurrency slot")
    try:
        await asyncio.wait_for(sem.acquire(), timeout=remaining)
    except TimeoutError as exc:
        raise TimeoutError(
            f"Auxiliary {task}: approval guardian timed out waiting for a concurrency slot") from exc
    return sem


def _caller_interrupted() -> bool:
    try:
        from tools.context import is_interrupted
    except ImportError:
        return False
    return bool(is_interrupted())


def _snapshot_aux_hooks() -> tuple[Any, Any, Any]:
    aux = _aux()
    return (
        getattr(aux._aux_progress, "hook", None),
        getattr(aux._aux_dispatch, "hook", None),
        getattr(aux._aux_provider_response, "hook", None),
    )


def _run_with_aux_hooks_sync(hooks: tuple[Any, Any, Any], fn: Callable[[], Any]) -> Any:
    aux = _aux()
    with (
        aux._aux_thread_local_hook(aux._aux_progress, hooks[0]),
        aux._aux_thread_local_hook(aux._aux_dispatch, hooks[1]),
        aux._aux_thread_local_hook(aux._aux_provider_response, hooks[2]),
    ):
        return fn()


async def _run_with_aux_hooks_async(hooks: tuple[Any, Any, Any], fn: Callable[[], Any]) -> Any:
    aux = _aux()
    with (
        aux._aux_thread_local_hook(aux._aux_progress, hooks[0]),
        aux._aux_thread_local_hook(aux._aux_dispatch, hooks[1]),
        aux._aux_thread_local_hook(aux._aux_provider_response, hooks[2]),
    ):
        return await fn()


def _approval_worker_sync(
    fence: _ApprovalFence, work: Callable[[_ApprovalFence], Any], hooks: tuple[Any, Any, Any],
) -> None:
    try:
        result = _run_with_aux_hooks_sync(hooks, lambda: work(fence))
        if fence.expired():
            raise TimeoutError("Auxiliary approval guardian expired before result")
        fence.result = result
    except BaseException as exc:  # health: allow BLE001 -- worker boundary stores it for the bounded caller, then cleans up
        fence.error = exc
    close_error = fence.finish_sync_close()
    if close_error is not None and fence.error is None and not fence.abandoned.is_set():
        fence.result = None
        fence.error = close_error
    elif close_error is not None:
        logger.debug("Auxiliary approval: cleanup did not close the client: %s", close_error)
    fence.ready.set()


def _worker_entry_sync(
    fence: _ApprovalFence, work: Callable[[_ApprovalFence], Any], hooks: tuple[Any, Any, Any],
) -> None:
    token = _ACTIVE_APPROVAL_OPERATION.set(fence)
    try:
        _approval_worker_sync(fence, work, hooks)
    finally:
        _ACTIVE_APPROVAL_OPERATION.reset(token)


def run_isolated_approval_sync(
    task: Optional[str], deadline: Optional[float], work: Callable[[_ApprovalFence], Any],
    *, fence: Optional[_ApprovalFence] = None, budget: Optional[float] = None,
) -> Any:
    """Run the whole guardian operation in one bounded worker; nested runners reuse the token."""
    active = _ACTIVE_APPROVAL_OPERATION.get()
    operation = active or fence or new_approval_operation(task, deadline=deadline, budget=budget)
    try:
        operation.checkpoint("worker start")
        if active is not None:
            if fence is not None and fence is not active:
                raise AuxiliaryClientUnavailable("Auxiliary approval: nested operation must reuse the active token")
            return work(active)
        return _wait_sync(task, operation, work)
    except BaseException:
        operation.abandon()
        raise


def _wait_sync(task, fence, work):
    from agent.memory_provider import spawn_context_thread

    hooks = _snapshot_aux_hooks()
    thread = spawn_context_thread(
        _worker_entry_sync, name="hermes-approval-guardian", args=(fence, work, hooks))
    fence.checkpoint("worker launch")
    thread.start()
    while True:
        remaining = fence.remaining()
        if remaining <= 0:
            raise TimeoutError(f"Auxiliary {task}: approval guardian timed out")
        if _caller_interrupted() or fence.interrupted():
            raise TimeoutError(f"Auxiliary {task}: approval guardian cancelled")
        if fence.ready.wait(min(remaining, _APPROVAL_WAIT_SLICE_SECONDS)):
            break
    if fence.error is not None:
        raise fence.error
    if _caller_interrupted():
        raise TimeoutError(f"Auxiliary {task}: approval guardian cancelled")
    return fence.accept_result()


async def _approval_worker_async(
    fence: _ApprovalFence, work: Callable[[_ApprovalFence], Any], hooks: tuple[Any, Any, Any],
    deliver: Callable[[], None],
) -> None:
    fence.bind_loop(asyncio.get_running_loop())
    try:
        result = await _run_with_aux_hooks_async(hooks, lambda: work(fence))
        if fence.expired():
            raise TimeoutError("Auxiliary approval guardian expired before result")
        fence.result = result
    except BaseException as exc:  # health: allow BLE001 -- worker boundary stores it for the bounded caller, then cleans up
        fence.error = exc
    close_task, close_error = fence.finish_async_close()
    if close_error is not None and fence.error is None and not fence.abandoned.is_set():
        fence.result = None
        fence.error = close_error
    elif close_error is not None:
        logger.debug("Auxiliary approval: cleanup did not close the client: %s", close_error)
    if close_task is not None:
        done, _ = await asyncio.wait({close_task}, timeout=_APPROVAL_CLOSE_GRACE_SECONDS)
        if close_task in done:
            with contextlib.suppress(BaseException):
                close_task.result()
    fence.ready.set()
    deliver()
    if close_task is not None and not close_task.done():
        # Keep the owning loop alive until the bounded cleanup task finishes (or its gate releases).
        with contextlib.suppress(BaseException):
            await close_task


async def _worker_entry_async(
    fence: _ApprovalFence, work: Callable[[_ApprovalFence], Any], hooks: tuple[Any, Any, Any],
    deliver: Callable[[], None],
) -> None:
    token = _ACTIVE_APPROVAL_OPERATION.set(fence)
    try:
        await _approval_worker_async(fence, work, hooks, deliver)
    finally:
        _ACTIVE_APPROVAL_OPERATION.reset(token)


async def run_isolated_approval_async(
    task: Optional[str], deadline: Optional[float], work: Callable[[_ApprovalFence], Any],
    *, fence: Optional[_ApprovalFence] = None, budget: Optional[float] = None,
) -> Any:
    """Async twin of :func:`run_isolated_approval_sync`: worker thread owns its own event loop."""
    active = _ACTIVE_APPROVAL_OPERATION.get()
    operation = active or fence or new_approval_operation(task, deadline=deadline, budget=budget, async_mode=True)
    try:
        operation.checkpoint("worker start")
        if active is not None:
            if fence is not None and fence is not active:
                raise AuxiliaryClientUnavailable("Auxiliary approval: nested operation must reuse the active token")
            try:
                return await work(active)
            except BaseException:
                active.abandon()  # before awaiting cleanup on a temporary loop
                raise
            finally:
                # A temporary loop nested in a sync guardian must drain before asyncio.run exits.
                if not active.async_mode and active._owning_loop is asyncio.get_running_loop():
                    close_task, error = active.finish_async_close()
                    if error:
                        raise error
                    if close_task is not None:
                        await asyncio.shield(close_task)
        return await _wait_async(task, operation, work)
    except BaseException:
        operation.abandon()
        raise


async def _wait_async(task, fence, work):
    from agent.memory_provider import spawn_context_thread

    loop = asyncio.get_running_loop()
    hooks = _snapshot_aux_hooks()
    future: Any = loop.create_future()

    def _deliver() -> None:
        if future.done():
            return
        future.set_result(None)  # wakeup only: no unobserved exception on caller cancellation

    def _deliver_threadsafe() -> None:
        if loop.is_closed():
            return
        with contextlib.suppress(RuntimeError):
            loop.call_soon_threadsafe(_deliver)

    def _thread_main() -> None:
        try:
            asyncio.run(_worker_entry_async(fence, work, hooks, _deliver_threadsafe))
        except BaseException as exc:  # health: allow BLE001 -- worker boundary stores it for the bounded caller, then cleans up
            fence.error = fence.error or exc
            fence.ready.set()
            _deliver_threadsafe()

    thread = spawn_context_thread(_thread_main, name="hermes-approval-guardian-async")
    fence.checkpoint("worker launch")
    thread.start()
    while not future.done():
        if _caller_interrupted():
            raise TimeoutError(f"Auxiliary {task}: approval guardian cancelled")
        if fence.expired():
            raise TimeoutError(f"Auxiliary {task}: approval guardian timed out")
        await asyncio.wait({future}, timeout=min(fence.remaining(), _APPROVAL_WAIT_SLICE_SECONDS))
    if fence.error is not None:
        raise fence.error
    if _caller_interrupted():
        raise TimeoutError(f"Auxiliary {task}: approval guardian cancelled")
    return fence.accept_result()


class _GuardedApprovalNamespace:
    __slots__ = ("_children",)

    def __init__(self, children: dict[str, Any]):
        self._children = children

    def __getattr__(self, name: str):
        if name.startswith("_"):
            raise AttributeError(name)
        child = self._children.get(name)
        if child is None:
            raise AuxiliaryClientUnavailable(
                f"Auxiliary approval: guarded approval client does not expose {name}")
        return child

    def __dir__(self) -> list[str]:
        return sorted(self._children)


class _GuardedApprovalClient:
    """Facade over the dedicated approval client exposing only guarded create/close/metadata."""

    __slots__ = ("_async_mode", "_chat", "_create", "_fence", "_raw", "_route")

    def __init__(
        self, client: Any, route: _ApprovalRoute, *, async_mode: bool = False,
        fence: Optional[_ApprovalFence] = None,
    ):
        self._raw = client
        self._route = route
        self._async_mode = async_mode
        if fence is None:
            fence = new_approval_operation(
                "approval", budget=_APPROVAL_HARD_BUDGET_SECONDS, async_mode=async_mode)
        self._fence = fence
        if async_mode:
            async def _create(**kwargs):
                request = _approval_wire_request(self._raw, kwargs, self._route, fence=self._fence)
                return await self._raw.chat.completions.create(**request)
        else:
            def _create(**kwargs):
                request = _approval_wire_request(self._raw, kwargs, self._route, fence=self._fence)
                return self._raw.chat.completions.create(**request)
        self._create = _create
        self._chat = _GuardedApprovalNamespace({
            "completions": _GuardedApprovalNamespace({"create": _create}),
        })

    @property
    def chat(self):
        return self._chat

    @property
    def base_url(self):
        return getattr(self._raw, "base_url", None)

    @property
    def api_key(self):
        return getattr(self._raw, "api_key", None)

    @property
    def max_retries(self):
        return getattr(self._raw, "max_retries", 0)

    @property
    def default_headers(self):
        return getattr(self._raw, "default_headers", None)

    def close(self):
        if self._async_mode:
            return self._close_async()
        client = self._fence.claim_client_for_close("facade")
        if client is not None:
            try:
                return client.close()
            finally:
                _release_cleanup_slot(self._fence._cleanup_slot)

    async def _close_async(self):
        task, error = self._fence.finish_async_close()
        if error:
            raise error
        if task is not None:
            await asyncio.shield(task)

    def _approval_raw_client(self):
        return self._raw

    def __getattr__(self, name: str):
        if name.startswith("_"):
            raise AttributeError(name)
        raise AuxiliaryClientUnavailable(
            f"Auxiliary approval: guarded approval client does not expose {name}")


def _send_approval_sync_once(
    client: Any, request: dict[str, Any], deadline: Optional[float], route: Optional[_ApprovalRoute],
    fence: Optional[_ApprovalFence] = None,
) -> Any:
    if fence is not None:
        deadline = fence.deadline
    request = _approval_wire_request(client, request, route, deadline, fence)
    if fence is not None:
        fence.checkpoint("send")
    if deadline is None or _approval_remaining(deadline) <= 0:
        raise TimeoutError("Auxiliary approval guardian timed out before send")
    response = client.chat.completions.create(**request)
    if fence is not None and fence.expired():
        raise TimeoutError("Auxiliary approval guardian timed out after send")
    if deadline is not None and _approval_remaining(deadline) <= 0:
        raise TimeoutError("Auxiliary approval guardian timed out after send")
    return response


async def _send_approval_async_once(
    client: Any, request: dict[str, Any], deadline: Optional[float], route: Optional[_ApprovalRoute],
    fence: Optional[_ApprovalFence] = None,
) -> Any:
    if fence is not None:
        deadline = fence.deadline
    request = _approval_wire_request(client, request, route, deadline, fence)
    if fence is not None:
        fence.checkpoint("send")
    remaining = _approval_remaining(deadline) if deadline is not None else 0.0
    if remaining <= 0:
        raise TimeoutError("Auxiliary approval guardian timed out before send")
    task = asyncio.ensure_future(client.chat.completions.create(**request))

    def _consume(done_task: Any) -> None:
        with contextlib.suppress(BaseException):
            done_task.exception()

    task.add_done_callback(_consume)
    done, _ = await asyncio.wait({task}, timeout=max(0.0, remaining))
    if task not in done:
        task.cancel()
        with contextlib.suppress(BaseException):
            await task
        raise TimeoutError("Auxiliary approval guardian request timed out")
    if fence is not None and fence.expired():
        raise TimeoutError("Auxiliary approval guardian timed out after send")
    if deadline is not None and _approval_remaining(deadline) <= 0:
        raise TimeoutError("Auxiliary approval guardian timed out after send")
    return task.result()


def get_local_only_text_auxiliary_client(task: str) -> tuple[Optional[Any], Optional[str]]:
    """Local-only tasks expose only a dedicated, guarded client for the trusted config tuple."""
    try:
        fence = new_approval_operation(task, budget=_APPROVAL_HARD_BUDGET_SECONDS, async_mode=False)
        route = _trusted_approval_route(task)
    except AuxiliaryClientUnavailable as exc:
        logger.warning("Auxiliary %s: %s", task, exc)
        return None, None
    timeout = max(0.001, fence.remaining())
    try:
        client = fence.build_client(route, async_mode=False, timeout=timeout)
    except BaseException as exc:
        fence.abandon()
        if not isinstance(exc, Exception):
            raise
        logger.warning("Auxiliary %s: local-only client setup failed; refusing a fallback route", task, exc_info=True)
        return None, None
    return client, route.model


def resolve_local_only_client(
    task: Optional[str], *, provider: Optional[str], model: Optional[str], base_url: Optional[str],
    api_key: Optional[str], async_mode: bool, deadline: Optional[float],
    fence: Optional[_ApprovalFence] = None,
) -> Any:
    """Build the single dedicated client for a local-only task from the trusted config tuple."""
    if fence is None:
        fence = new_approval_operation(task, deadline=deadline, async_mode=async_mode)
    if async_mode:
        with contextlib.suppress(RuntimeError):
            fence.bind_loop(asyncio.get_running_loop())
    route = _trusted_approval_route(task, provider=provider, model=model, base_url=base_url, api_key=api_key)
    deadline = fence.deadline
    fence.checkpoint("client setup")
    remaining = fence.remaining()
    if remaining <= 0:
        raise TimeoutError(f"Auxiliary {task}: approval guardian timed out before client setup")
    return fence.build_client(route, async_mode=async_mode, timeout=remaining, resolved=True)


def prepare_approval_request(
    task: Optional[str], *, provider: Optional[str], model: Optional[str], base_url: Optional[str],
    api_key: Optional[str], messages: list, temperature: Optional[float], max_tokens: Optional[int],
    tools: Optional[list], timeout: Optional[float], extra_body: Optional[dict],
    reasoning_config: Optional[dict], extra_headers: Optional[dict[str, str]], api_mode: Optional[str],
    route_info: Optional[dict[str, str]], async_mode: bool, deadline: Optional[float],
    fence: Optional[_ApprovalFence] = None,
) -> Any:
    """Prepare a local-only (approval) request from the trusted tuple; never resolves/discovery-routes."""
    if api_mode is not None and str(api_mode).strip() and _canonical_api_mode(str(api_mode)).lower() != "chat_completions":
        raise AuxiliaryClientUnavailable(
            f"Auxiliary {task}: caller-supplied api_mode override is not allowed for a local-only task")
    if fence is not None:
        fence.checkpoint("request preparation")
        deadline = fence.deadline
    route = _trusted_approval_route(task, provider=provider, model=model, base_url=base_url, api_key=api_key)
    resolved = resolve_local_only_client(
        task, provider=provider, model=model, base_url=base_url, api_key=api_key,
        async_mode=async_mode, deadline=deadline, fence=fence)
    client, final_model = resolved.client, resolved.final_model or route.model
    try:
        if fence is not None:
            fence.checkpoint("request preparation")
        effective_extra_body = _get_task_extra_body(str(task))
        effective_extra_body.update(extra_body or {})
        aux = _aux()
        aux._set_relay_auxiliary_route("custom", final_model, None)
        aux._record_route_info(route_info, "custom", final_model)
        base_info = str(getattr(client, "base_url", "") or route.base_url)
        if not async_mode:
            logger.info("Auxiliary %s: using custom (%s) at %s", task, final_model, base_info)
        remaining = _approval_remaining(deadline)
        if remaining <= 0:
            raise TimeoutError(f"Auxiliary {task}: approval guardian timed out before request build")
        kwargs = aux._build_call_kwargs(
            "custom", final_model, messages, temperature=temperature, max_tokens=max_tokens,
            tools=tools, timeout=remaining, extra_body=effective_extra_body,
            reasoning_config=reasoning_config, base_url=base_info or route.base_url, task=task,
        )
        aux.layer_caller_headers(kwargs, extra_headers)
        if "extra_headers" in kwargs:
            cleaned_headers = _fresh_validated_headers(kwargs.get("extra_headers"))
            if cleaned_headers:
                kwargs["extra_headers"] = cleaned_headers
            else:
                kwargs.pop("extra_headers", None)
        aux._prepare_aux_media(kwargs, "custom", str(getattr(client, "base_url", "") or ""))
        _assert_approval_send_target(client, kwargs, route)
        if fence is not None:
            fence.checkpoint("request validation")
        return aux._PreparedAuxRequest(
            client, final_model, kwargs, route.provider, "custom", route.model, route.base_url,
            route.api_key, route.api_mode, remaining, effective_extra_body, base_info, route)
    except BaseException:
        if fence is None:
            client._fence.abandon()
        raise


def dispatch_approval_chat(
    client: Any, kwargs: dict[str, Any], task: Optional[str],
    approval_route: Optional[_ApprovalRoute], approval_deadline: Optional[float],
    approval_fence: Optional[_ApprovalFence] = None,
) -> Any:
    """One ordinary non-streaming physical send on the trusted local approval route, deadline-bounded."""
    aux = _aux()
    _assert_approval_send_target(client, kwargs, approval_route)
    if approval_fence is not None:
        approval_fence.checkpoint("send")
    aux._notify_aux_dispatch()
    response = _send_approval_sync_once(
        client, kwargs, approval_deadline, approval_route, approval_fence)
    aux._notify_aux_provider_response()
    return response


async def adispatch_approval_chat(
    client: Any, kwargs: dict[str, Any], task: Optional[str],
    approval_route: Optional[_ApprovalRoute], approval_deadline: Optional[float],
    approval_fence: Optional[_ApprovalFence] = None,
) -> Any:
    """Async twin of :func:`dispatch_approval_chat`: one ordinary non-streaming send, deadline-bounded."""
    aux = _aux()
    _assert_approval_send_target(client, kwargs, approval_route)
    if approval_fence is not None:
        approval_fence.checkpoint("send")
    aux._notify_aux_dispatch()
    response = await _send_approval_async_once(
        client, kwargs, approval_deadline, approval_route, approval_fence)
    aux._notify_aux_provider_response()
    return response


def execute_approval_sync(
    task: Optional[str], req: Any, request_provider: str, deadline: Optional[float],
    fence: Optional[_ApprovalFence] = None,
) -> Any:
    """One bounded non-streaming approval attempt on the dedicated client; always escalate on failure."""
    aux = _aux()
    client = req.client
    if fence is not None:
        deadline = fence.deadline
        fence.checkpoint("send")
    _assert_approval_send_target(client, req.kwargs, req.approval_route)
    if deadline is None or _approval_remaining(deadline) <= 0:
        raise TimeoutError(f"Auxiliary {task}: approval guardian timed out before send")

    def _primary() -> Any:
        response = aux._relay_sync_completion(
            client, req.kwargs, provider=request_provider, api_mode=req.resolved_api_mode,
            create=lambda request: aux._create_with_progress(
                client, request, task, provider=request_provider, force_stream=False,
                approval_route=req.approval_route, approval_deadline=deadline,
                approval_fence=fence),
        )
        if fence is not None:
            fence.checkpoint("verdict validation")
        if _approval_remaining(deadline) <= 0:
            raise TimeoutError(f"Auxiliary {task}: approval guardian timed out before verdict validation")
        response = aux._validate_llm_response(
            response, task, provider=request_provider, base_url=req.base_info, client=client)
        if fence is not None:
            fence.checkpoint("verdict validation")
        return response

    resp, exc = aux._outcome(_primary)
    if exc is None:
        return resp
    failure = aux._primary_failure(req, exc)
    logger.warning(
        "Auxiliary %s: local-only task; one attempt on %s failed (%s), no retry or provider fallback",
        task, req.base_info or req.resolved_provider, failure.error)
    aux._raise_single_attempt_failure(client, failure)


async def execute_approval_async(
    task: Optional[str], req: Any, request_provider: str, deadline: Optional[float],
    fence: Optional[_ApprovalFence] = None,
) -> Any:
    """Async twin of :func:`execute_approval_sync`: one bounded non-streaming attempt."""
    aux = _aux()
    client = req.client
    if fence is not None:
        deadline = fence.deadline
        fence.checkpoint("send")
    _assert_approval_send_target(client, req.kwargs, req.approval_route)
    if deadline is None or _approval_remaining(deadline) <= 0:
        raise TimeoutError(f"Auxiliary {task}: approval guardian timed out before send")

    async def _acreate(_kwargs: dict[str, Any]) -> Any:
        return await aux._acreate_with_progress(
            client, _kwargs, task, force_stream=False, provider=request_provider,
            approval_route=req.approval_route, approval_deadline=deadline, approval_fence=fence)

    async def _primary() -> Any:
        response = await aux._relay_async_completion(
            client, req.kwargs, provider=request_provider, api_mode=req.resolved_api_mode,
            create=_acreate)
        if fence is not None:
            fence.checkpoint("verdict validation")
        if _approval_remaining(deadline) <= 0:
            raise TimeoutError(f"Auxiliary {task}: approval guardian timed out before verdict validation")
        response = aux._validate_llm_response(
            response, task, provider=request_provider, base_url=req.base_info, client=client)
        if fence is not None:
            fence.checkpoint("verdict validation")
        return response

    resp, exc = await aux._aoutcome(_primary())
    if exc is None:
        return resp
    failure = aux._primary_failure(req, exc)
    logger.warning(
        "Auxiliary %s (async): local-only task; one attempt on %s failed (%s), no retry or provider fallback",
        task, req.base_info or req.resolved_provider, failure.error)
    aux._raise_single_attempt_failure(client, failure, " (async)")


def _with_custom_endpoint_extra_body(
    extra_body: Optional[dict], provider: str, model: Optional[str], base_url: Optional[str],
) -> Optional[dict]:
    """Layer the destination custom provider's ``extra_body`` UNDER the task/caller body.

    The main agent merges a ``custom_providers`` / ``providers:`` entry's ``extra_body`` into every
    request to that endpoint (``agent_init._merge_custom_provider_extra_body``); an aux request routed
    to the same entry must carry it too, or a proxy that 400s without e.g. a ``user`` field breaks
    smart approval, titles and compression (#103738). Resolved per destination with the agent's own
    matcher, so a fallback to another provider never inherits it; ``auxiliary.<task>.extra_body`` and
    caller keys win on conflict, as request_overrides win over the entry on the main path."""
    if not base_url:
        return extra_body
    try:
        from agent.agent_init import _custom_provider_extra_body_for_agent
        from hermes_cli.config import get_compatible_custom_providers, load_config_readonly
        inherited = _custom_provider_extra_body_for_agent(
            provider=provider or "", model=model or "", base_url=str(base_url),
            custom_providers=get_compatible_custom_providers(load_config_readonly()),
        )
    except Exception:
        logger.debug("custom provider extra_body lookup failed for aux request", exc_info=True)
        return extra_body
    if not inherited:
        return extra_body
    return {**inherited, **(extra_body or {})}


def _get_task_extra_body(task: str) -> dict[str, Any]:
    """Shallow copy of ``auxiliary.<task>.extra_body`` with ``reasoning_effort`` folded into
    ``reasoning`` unless one is configured (more specific wins). MoA tasks are excluded: their
    reasoning depth is per-slot in the preset."""
    task_config = _aux()._get_auxiliary_task_config(task)
    raw = task_config.get("extra_body")
    result = dict(raw) if isinstance(raw, dict) else {}
    if "reasoning" in result:
        return result
    effort = task_config.get("reasoning_effort")
    if effort is None or effort == "":
        return result
    if task in ("moa_reference", "moa_aggregator"):
        logger.warning(
            "auxiliary.%s.reasoning_effort is not supported — MoA reasoning depth is per-slot: set reasoning_effort "
            "on the preset's reference_models entries / aggregator instead (moa.presets.<name>...). Ignoring.",
            task,
        )
        return result
    from hermes_constants import parse_reasoning_effort
    parsed = parse_reasoning_effort(effort)
    if parsed is not None:
        result["reasoning"] = parsed
    else:
        logger.warning(
            "auxiliary.%s.reasoning_effort %r is not a valid level (none, minimal, low, medium, high, xhigh, max, ultra) — ignoring",
            task, effort,
        )
    return result


_DEFAULT_AUX_TIMEOUT = 30.0


_AUX_STREAM_NO_PROGRESS_TIMEOUT_SECONDS = 60.0


def _get_task_no_progress_timeout(task: str) -> Optional[float]:
    """``auxiliary.<task>.no_progress_timeout`` from config, or None when unset/invalid
    (the Codex and chat-stream watchdogs then keep the built-in ``_AUX_STREAM_NO_PROGRESS_TIMEOUT_SECONDS``
    default). Lets an operator widen the substantive-progress window independently of the
    overall request timeout — see #108104."""
    if not task:
        return None
    raw = _aux()._get_auxiliary_task_config(task).get("no_progress_timeout")
    if raw is None:
        return None
    try:
        value = float(raw)
    except (ValueError, TypeError):
        value = 0.0
    if isinstance(raw, bool) or value <= 0:
        # Fail clearly: a typo here silently leaving the 60s default is exactly the
        # "why did my 600s request abort after 60s" confusion the key exists to remove.
        logger.warning(
            "auxiliary.%s.no_progress_timeout=%r is not a positive number of seconds; "
            "using the built-in %.0fs default", task, raw, _AUX_STREAM_NO_PROGRESS_TIMEOUT_SECONDS)
        return None
    return value


def _get_task_timeout(task: str, default: float = _DEFAULT_AUX_TIMEOUT) -> float:
    """``auxiliary.<task>.timeout`` from config, else *default*."""
    if not task:
        return default
    raw = _aux()._get_auxiliary_task_config(task).get("timeout")
    if raw is not None:
        with contextlib.suppress(ValueError, TypeError):
            return float(raw)
    return default


def _get_task_max_concurrency(task: Optional[str]) -> Optional[int]:
    """``auxiliary.<task>.max_concurrency`` as a positive int, or None. Vision uses this key for
    its encode/resize CPU pool; its LLM calls stay concurrent."""
    if not task or task == "vision":
        return None
    try:
        value = int(_aux()._get_auxiliary_task_config(task).get("max_concurrency"))
    except (TypeError, ValueError):  # missing (None) or malformed
        return None
    return value if value > 0 else None


_aux_sync_semaphores: dict[tuple[str, str], tuple[int, threading.BoundedSemaphore]] = {}
_aux_async_semaphores: dict[Any, dict] = {}  # loop -> {(home, task): (limit, sem)} until closed: cache_bounds.live_loop_table
_aux_sem_lock = threading.Lock()


def _cached_semaphore(store: dict, key: Any, limit: int, factory: Callable[[int], Any]) -> Any:
    """Return the cached semaphore for ``key``, rebuilding it when the limit changed."""
    with _aux_sem_lock:
        entry = store.get(key)
        if entry is None or entry[0] != limit:
            store[key] = entry = (limit, factory(limit))
        return entry[1]


def _acquire_sync_aux_semaphore(task: Optional[str]) -> Optional[threading.BoundedSemaphore]:
    """Get a per-task sync semaphore, rebuilding it after a config change."""
    limit = _aux()._get_task_max_concurrency(task)
    if limit is None:
        return None
    from hermes_constants import hermes_home_key
    return _cached_semaphore(_aux_sync_semaphores, (hermes_home_key(), task), limit, threading.BoundedSemaphore)


def _acquire_async_aux_semaphore(task: Optional[str]):
    """Get a per-task, per-event-loop async semaphore after config lookup."""
    limit = _aux()._get_task_max_concurrency(task)
    if limit is None:
        return None
    import asyncio
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return None
    from agent.cache_bounds import live_loop_table
    from hermes_constants import hermes_home_key
    tables = live_loop_table(_aux_async_semaphores, loop, _aux_sem_lock)
    return _cached_semaphore(tables, (hermes_home_key(), task), limit, asyncio.Semaphore)


def _reset_aux_semaphores() -> None:
    """Drop cached semaphores (test helper)."""
    with _aux_sem_lock:
        _aux_sync_semaphores.clear()
        _aux_async_semaphores.clear()


def _raise_single_attempt_failure(client: Any, failure: Any, tag: str = "") -> None:
    """End a local-only task's call after its one primary attempt (evicting a poisoned client)."""
    if failure.verdict.error_context.get("transport"):
        try:
            _aux()._evict_cached_client_instance(client)
        except Exception:
            logger.debug("Auxiliary%s: cache eviction after connection error failed", tag, exc_info=True)
    raise failure.error


def _local_only_sync_call(
    task: str | None = None, *, stream: bool = False, provider: str | None = None,
    model: str | None = None, base_url: str | None = None, api_key: str | None = None,
    main_runtime: Optional[dict[str, Any]] = None, messages: list, temperature: Optional[float] = None,
    max_tokens: int | None = None, tools: list | None = None, timeout: float | None = None,
    extra_body: dict | None = None, reasoning_config: Optional[dict] = None,
    extra_headers: Optional[dict[str, str]] = None, api_mode: str | None = None,
    route_info: Optional[dict[str, str]] = None, started_at: Optional[float] = None,
    _deadline: Optional[float] = None, fence: Any = None,
) -> Any:
    """Local-only sync entry: bind the operation token, then do all fallible lookups in the worker."""
    aux = _aux()
    _guard_local_only_entry(
        task, stream=stream, provider=provider, model=model, base_url=base_url, api_key=api_key)
    started = time.monotonic() if started_at is None else started_at
    operation = _entry_approval_fence(
        task, timeout=timeout, deadline=_deadline, fence=fence, async_mode=False)

    def _work(active_fence: Any) -> Any:
        _apply_approval_timeout(active_fence, task, timeout, started)
        semaphore = _acquire_approval_sync_slot(task, active_fence)
        try:
            req = aux._plan_aux_call(
                task, async_mode=False, provider=provider, model=model, base_url=base_url, api_key=api_key,
                main_runtime=main_runtime, messages=messages, temperature=temperature, max_tokens=max_tokens,
                tools=tools, timeout=timeout, extra_body=extra_body, reasoning_config=reasoning_config,
                extra_headers=extra_headers, api_mode=api_mode, route_info=route_info,
                deadline=active_fence.deadline, fence=active_fence)[0]
            return execute_approval_sync(
                task, req, req.request_provider, active_fence.deadline, fence=active_fence)
        finally:
            if semaphore is not None:
                semaphore.release()

    return run_isolated_approval_sync(task, operation.deadline, _work, fence=operation)


async def _local_only_async_call(
    task: str | None = None, *, provider: str | None = None, model: str | None = None,
    base_url: str | None = None, api_key: str | None = None,
    main_runtime: Optional[dict[str, Any]] = None, messages: list, temperature: Optional[float] = None,
    max_tokens: int | None = None, tools: list | None = None, timeout: float | None = None,
    extra_body: dict | None = None, reasoning_config: Optional[dict] = None,
    route_info: Optional[dict[str, str]] = None, started_at: Optional[float] = None,
    _deadline: Optional[float] = None, fence: Any = None,
) -> Any:
    """Async twin of :func:`_local_only_sync_call`."""
    aux = _aux()
    _guard_local_only_entry(task, provider=provider, model=model, base_url=base_url, api_key=api_key)
    started = time.monotonic() if started_at is None else started_at
    operation = _entry_approval_fence(
        task, timeout=timeout, deadline=_deadline, fence=fence, async_mode=True)

    async def _work(active_fence: Any) -> Any:
        _apply_approval_timeout(active_fence, task, timeout, started)
        semaphore = await _acquire_approval_async_slot(task, active_fence)
        try:
            req = aux._plan_aux_call(
                task, async_mode=True, provider=provider, model=model, base_url=base_url, api_key=api_key,
                main_runtime=main_runtime, messages=messages, temperature=temperature, max_tokens=max_tokens,
                tools=tools, timeout=timeout, extra_body=extra_body, reasoning_config=reasoning_config,
                extra_headers=None, api_mode=None, route_info=route_info,
                deadline=active_fence.deadline, fence=active_fence)[0]
            return await execute_approval_async(
                task, req, req.request_provider, active_fence.deadline, fence=active_fence)
        finally:
            if semaphore is not None:
                semaphore.release()

    return await run_isolated_approval_async(task, operation.deadline, _work, fence=operation)
