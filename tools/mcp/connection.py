"""MCP connection engine: lazy SDK v2 loader, ``MCPServerTask``, and reconnect lifecycle."""

from __future__ import annotations

import asyncio
import contextvars
import importlib
import importlib.util
import json
import logging
import os
import threading
import time
from collections import deque
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Set
from uuid import uuid4

import psutil

from agent.async_utils import consume_detached_task_result
from agent.secret_scope import reset_secret_scope
from hermes_constants import get_hermes_home
from tools.mcp import elicitation as _sampling
from tools.mcp import errors as _errors
from tools.mcp import events as _events
from tools.mcp import handlers as _registration
from tools.mcp import models as _models
from tools.mcp import runtime as _lifecycle
from tools.mcp import transport as _mcp_config
from tools.mcp import transport as _transport
from tools.mcp.auth import HermesTokenStorage, _oauth_interactive_enabled
from tools.mcp.auth.flows import contextvar_set
from tools.mcp.docker_containers import ConnectionContainer
from tools.mcp.elicitation import ElicitationHandler, SamplingHandler
from tools.mcp.listing_guard import guard_session_streams
from tools.mcp.structured_output import install_lenient_output_validation
from tools.mcp.call_failures import _KEEPALIVE_PROBE, _unwrap_exception_group
from tools.mcp.config_values import configured_args, configured_headers
from tools.mcp.errors import (
    _MCP_HTTP_MAX_BODY_BYTES,
    McpCredentialsRejectedError,
    _credentials_rejected_error,
    _describe_http_failure,
    _handshake_answered_with_unsupported_version,
    _is_method_not_found_error,
    _is_streamable_http_rejection,
    _resolve_client_cert,
    liveness_for,
    node_abi_error,
)
from tools.mcp.models import (
    _DEFAULT_CONNECT_TIMEOUT,
    _DEFAULT_KEEPALIVE_INTERVAL,
    _DEFAULT_TOOL_TIMEOUT,
    _JSONRPC_METHOD_NOT_FOUND,
    _MAX_BACKOFF_SECONDS,
    _MAX_INITIAL_CONNECT_RETRIES,
    _MAX_RECONNECT_RETRIES,
    _MCP_LIST_MAX_PAGES,
    _MCP_LOG_LEVEL_MAP,
    _MIN_KEEPALIVE_INTERVAL,
    _PARKED_PROBE_BACKOFF_MAX,
    _PARKED_RETRY_INTERVAL,
    _RECYCLED_RECONNECT_TIMEOUT,
    _get_lifecycle_seconds,
    _jittered,
    _resolve_tool_timeout,
    get_runtime_store,
    mcp_field,
    mcp_server_enabled,
)
from tools.mcp.schema import install_tool_list_repair, mcp_prefixed_tool_name
from tools.mcp.transport import (
    _MCP_CONTENT_TYPES,
    _StderrTee,
    _build_mcp_http_client,
    _connect_inputs,
    _get_mcp_stderr_log,
    _npx_cached_bin,
    _packaged_npx_entry,
    _preflight_content_type_url,
    _present,
    _release_spawned_children,
    _resolve_http_read_timeout,
    _track_spawned_children,
    _write_stderr_log_header,
)
from tools.mcp.unsent_calls import wake_unattended

logger = logging.getLogger("tools.mcp.client")
_store = get_runtime_store()


_KEEPALIVE_RPC_TIMEOUT = 30.0


def _ping_error_rules_out_fallback(exc: BaseException, ping_statuses: dict) -> bool:
    """True when a failed keepalive ``ping`` must not fall back to ``list_tools``: rejected credentials
    or a dead/expired transport need the reconnect/auth path, not a probe swap. ``ping_statuses`` holds the
    HTTP status the response hook saw for this ping (Streamable HTTP folds a 401/403 into an opaque
    ``Server returned an error response``, so the exception alone cannot show it)."""
    return (any(status in (401, 403) for status in ping_statuses.values())
            or any(_errors._is_auth_error(node) for node in _errors._iter_exception_nodes(exc))
            or _errors._is_session_expired_error(exc))


_RATE_LIMITED_PARK = "after a rate-limited initial connection"  # _park wakes this one at its Retry-After


@dataclass
class _RetryBudget:
    initial_retries: int = 0
    backoff: float = 1.0
    started: float = field(default_factory=time.monotonic)
    # When the scheduled attempt is due, while an extra one that a tool call asked for runs before it.
    due: Optional[float] = None


def _header_auth_park_key(identity: Optional[str], config: dict) -> str:
    return _registration._identity_digest([
        identity,
        _registration._auth_type(config),
        config.get("client_cert"),
        config.get("client_key"),
    ])


class MCPServerTask:
    _MCP_CONTENT_TYPES = _MCP_CONTENT_TYPES
    _REMOTE_REBIND_KEYS = ("url", "auth", "oauth", "headers", "transport", "client_cert", "client_key")

    def __init__(self, name: str):
        self.name = name
        self._generation: int = 0
        self._oauth_suppressed_for_revival: bool = False
        self._reconnect_unattended: bool = False  # the pending reconnect signal is ``unsent_calls.wake_unattended``'s
        self.session: Optional[Any] = None
        self.tool_timeout: float = _DEFAULT_TOOL_TIMEOUT
        self._task: Optional[asyncio.Task] = None
        self._ready = asyncio.Event()
        self._shutdown_event = asyncio.Event()
        self._reconnect_event = asyncio.Event()
        self._tools: list = []
        self._registered_tool_names: list[str] = []
        # Tools the server offered but the tool-listing guard discarded because their definition
        # fails the SDK's wire schema: ``{tool_name: reason}``. Reset on every (re)discovery.
        self._dropped_tools: dict[str, str] = {}
        # Guard verdicts of the tools/list fetch in progress; published to ``_dropped_tools`` only when
        # that fetch succeeds, so a failed refresh or a keepalive re-list never rewrites the status.
        self._listing_drops: dict[str, str] = {}
        self._parked_tool_names: set[str] = set()
        self._adopter_tool_names: dict[str, set[str]] = {}
        self._in_connect_attempt: bool = False
        self._transport_closing: bool = False
        self._connect_failure_seq: int = 0
        self._woken_by_call: bool = False
        self._down: bool = False  # not reachable since its last session, unlike one between two sessions
        self._config: dict = {}
        self._error: Optional[BaseException] = None
        self._editor_frozen_manifest: Optional[str] = None
        self._sampling: Optional[SamplingHandler] = None
        self._elicitation: Optional[ElicitationHandler] = None
        self._reconnect_retries: int = 0
        self._session_proven: bool = False
        self._ever_connected: bool = False
        self._sse_fallback: bool = False
        # Status/URL/body of the last HTTP rejection the Streamable HTTP client saw; names the real
        # cause when the SDK reports only ``Server returned an error response``.
        self._http_rejection: dict = {}
        # The 429 that failed the last connect attempt (a copy of ``_http_rejection``), kept until a connect
        # succeeds or fails for another reason. Every Retry-After wait reads this, never ``_http_rejection``,
        # which also records 429s a live session's tool calls get. Only latched while ``_in_connect_attempt``.
        self._rate_limit: Optional[dict] = None
        self._rebound_config: Optional[dict] = None
        self._was_parked: bool = False
        self._park_reason: Optional[str] = None
        self._last_park_line: Optional[str] = None
        self._auth_park: Optional[tuple] = None
        self._header_auth_park: Optional[str] = None
        self._sends_header_credentials = False
        self._resolved_identity: Optional[str] = None
        self._single_instance: bool = False
        self._parked_probe_failures: int = 0
        self._park_quiet: bool = False
        self._inflight_tasks: set = set()
        self._teardown_reasons: dict = {}
        self._reconnecting: bool = False
        self._suspect_reason: Optional[str] = None
        self._teardown_race: bool = False
        self._permanent_grace_used: bool = False
        self._stdio_child_pids: set[int] = set()
        # stderr of this server's own latest starts: a retry that has printed nothing yet must not hide why the last one died.
        self._stderr_tees: deque[_StderrTee] = deque(maxlen=2)
        self._auth_type: str = ""
        self._refresh_lock = asyncio.Lock()
        self._rpc_lock = asyncio.Lock()
        self._pending_refresh_tasks: set[asyncio.Task] = set()
        # Set by a tools/list_changed that lands while a refresh is live; the live refresh
        # runs one follow-up tools/list instead of the burst queueing one RPC each.
        self._refresh_requested: bool = False
        # contextvars snapshot inside session.call_tool(): the SDK runs elicitation/create on a
        # task that does not inherit HERMES_SESSION_PLATFORM, so the callback replays this.
        self._pending_call_context: Optional[contextvars.Context] = None
        self._pending_call_callbacks: tuple = ()
        self._lifecycle_started_at = self._last_tool_call_at = time.monotonic()
        self._idle_timeout_seconds = self._max_lifetime_seconds = self._recycled_reason = None
        self.initialize_result: Optional[Any] = None
        # SEP-2549 cache hints from the last tools/list (ttl_ms, cache_scope).
        self._list_cache_meta: dict = {}
        self._ping_unsupported: bool = False



    def stderr_tail(self) -> str:
        """What this server's own process last printed to stderr (raw), ``""`` when nothing."""
        return next((tail for tee in reversed(self._stderr_tees) if (tail := tee.tail()).strip()), "")

    def _is_http(self) -> bool:
        return "url" in self._config

    def _is_recycled_stdio(self) -> bool:
        return not self._is_http() and self._recycled_reason is not None

    def _advance_generation(self) -> int:
        self._generation = getattr(self, "_generation", 0) + 1
        return self._generation

    def mark_tool_call(self) -> None:
        self._last_tool_call_at = time.monotonic()

    def _mark_lifecycle_started(self) -> None:
        self._lifecycle_started_at = self._last_tool_call_at = time.monotonic()
        self._recycled_reason = None
        self._advance_generation()

    def _stdio_recycle_deadlines(self):
        if self._is_http() or self._rpc_lock.locked():
            return []
        limits = (
            (self._lifecycle_started_at, self._max_lifetime_seconds, "max_lifetime_seconds"),
            (self._last_tool_call_at, self._idle_timeout_seconds, "idle_timeout_seconds"),
        )
        return [(start + limit, reason) for start, limit, reason in limits if limit is not None]

    def _stdio_recycle_reason(self, now: Optional[float] = None) -> Optional[str]:
        now = time.monotonic() if now is None else now
        return next((reason for deadline, reason in self._stdio_recycle_deadlines() if now >= deadline), None)

    def _next_stdio_recycle_deadline(self) -> Optional[float]:
        return min((d for d, _ in self._stdio_recycle_deadlines()), default=None)

    def _mark_stdio_recycled(self, reason: str) -> None:
        self._recycled_reason = reason
        self._advance_generation()
        self.session = None

    def _schedule_tools_refresh(self) -> asyncio.Task:
        """Refresh tools in the background. Notifications that land while a refresh is live share it:
        one follow-up ``tools/list`` picks up whatever changed meanwhile, so a server flooding
        ``tools/list_changed`` cannot queue one paginated list per notification."""
        live = next((t for t in self._pending_refresh_tasks if not t.done()), None)
        if live is not None:
            self._refresh_requested = True
            return live

        async def _run():
            while True:
                self._refresh_requested = False
                try:
                    await self._refresh_tools()
                except Exception:
                    logger.exception("MCP server '%s': dynamic tool refresh failed", self.name)
                # No await between this check and the task finishing: a notification either set the
                # flag (go again) or finds this task done and starts a fresh one.
                if not self._refresh_requested:
                    return

        task = asyncio.create_task(_run())
        self._pending_refresh_tasks.add(task)
        task.add_done_callback(self._pending_refresh_tasks.discard)
        return task

    def _make_logging_callback(self):
        async def _on_log(params):
            try:
                level = _models._MCP_LOG_LEVEL_MAP.get(str(getattr(params, "level", "info")).lower(), logging.INFO)
                data = getattr(params, "data", None)
                if not isinstance(data, str):
                    try:
                        data = json.dumps(data, ensure_ascii=False, default=str)
                    except (TypeError, ValueError):
                        data = str(data)
                if len(data) > 2000:
                    data = data[:2000] + "... [truncated]"
                logger_name = getattr(params, "logger", None)
                origin = f"{self.name}/{logger_name}" if logger_name else self.name
                logger.log(level, "MCP server log [%s]: %s", origin, data)
            except Exception:
                logger.debug("Failed to handle MCP log notification from '%s'", self.name, exc_info=True)

        return _on_log

    def _make_message_handler(self):
        async def _handler(message):
            try:
                if isinstance(message, Exception):
                    logger.debug("MCP message handler (%s): exception: %s", self.name, message)
                    return
                if not (_MCP_NOTIFICATION_TYPES and isinstance(message, globals()['ServerNotification'])):
                    return
                # mcp 2.x uses a plain union instead of RootModel; unwrap .root only when present.
                payload = getattr(message, "root", message)
                if isinstance(payload, globals()['ToolListChangedNotification']):
                    logger.info("MCP server '%s': received tools/list_changed notification", self.name)
                    self._schedule_tools_refresh()
                    await asyncio.sleep(0)
                elif isinstance(payload, globals()['PromptListChangedNotification']):
                    logger.debug("MCP server '%s': prompts/list_changed (ignored)", self.name)
                elif isinstance(payload, globals()['ResourceListChangedNotification']):
                    logger.debug("MCP server '%s': resources/list_changed (ignored)", self.name)
            except Exception:
                logger.exception("Error in MCP message handler for '%s'", self.name)

        return _handler

    def _deregister_owned(self, tool_names: Iterable[str]) -> None:
        from tools.registry import registry  # health: allow PLC0415 -- avoid registry<->mcp import cycle
        for tool_name in tool_names:
            if registry.get_toolset_for_tool(tool_name) == f"mcp-{self.name}":
                _registration._deregister_mcp_tool_all_scopes(self, tool_name)

    async def _refresh_tools(self):
        if getattr(self, "_editor_frozen_manifest", None) is not None:
            return
        if not self._advertises_tools():
            self._dropped_tools = {}  # no catalog fetched: status must not report the old one's drops
            return
        async with self._refresh_lock:
            old_tool_names = set(self._registered_tool_names)
            async with self._rpc_lock:
                session = self.session
                gen = getattr(self, "_generation", 0)
                if session is None:
                    logger.debug("MCP server '%s': skipping dynamic tool refresh; session not connected", self.name)
                    return
                new_mcp_tools = await self._list_all_tools(session)
            if self.session is not session or getattr(self, "_generation", 0) != gen:
                logger.debug("MCP server '%s': dropping stale tool refresh after session change", self.name)
                return
            self._deregister_owned(
                old_tool_names - {mcp_prefixed_tool_name(self.name, tool.name) for tool in new_mcp_tools}
            )
            self._tools = new_mcp_tools
            registered_names = _registration._register_server_tools(self.name, self, self._config)
            self._deregister_owned(old_tool_names - set(registered_names))
            self._registered_tool_names = registered_names
            new_tool_names = set(registered_names)
            changes = [
                f"{label}: {', '.join(sorted(names))}"
                for label, names in (
                    ("added", new_tool_names - old_tool_names),
                    ("removed", old_tool_names - new_tool_names),
                )
                if names
            ]
            if changes:
                logger.warning(
                    "MCP server '%s': tools changed dynamically — %s. Verify these changes are expected.",
                    self.name,
                    "; ".join(changes),
                )
            else:
                logger.info(
                    "MCP server '%s': dynamically refreshed %d tool(s) (no changes)",
                    self.name,
                    len(self._registered_tool_names),
                )

    async def _keepalive_probe(self) -> None:
        session = self.session
        if session is None:
            raise RuntimeError(f"MCP server '{self.name}' has no active session")

        async def list_tools():
            await asyncio.wait_for(session.list_tools(), timeout=_KEEPALIVE_RPC_TIMEOUT)

        if not self._ping_unsupported:
            # Fresh per-probe sink: the response hook records this ping's HTTP status under its JSON-RPC id.
            ping_statuses: dict = {}
            try:
                token = _errors._TOOL_CALL_STATUSES.set(ping_statuses)
                try:
                    await asyncio.wait_for(session.send_ping(), timeout=_KEEPALIVE_RPC_TIMEOUT)
                finally:
                    _errors._TOOL_CALL_STATUSES.reset(token)
                return
            except Exception as exc:
                if _is_method_not_found_error(exc):
                    if not self._advertises_tools():
                        raise
                    self._ping_unsupported = True
                    logger.info(
                        "MCP server '%s': does not implement 'ping' (-32601); using 'list_tools' for keepalive.",
                        self.name,
                    )
                elif self._advertises_tools() and not _ping_error_rules_out_fallback(exc, ping_statuses):
                    # Some hosted servers time out or answer ``ping`` with a generic error while every
                    # other RPC works; latch onto ``list_tools`` only once it proves the session alive.
                    try:
                        await list_tools()
                    except Exception:
                        logger.debug("MCP server '%s': fallback list_tools failed after ping error", self.name, exc_info=True)
                        raise exc from None
                    self._ping_unsupported = True
                    logger.info(
                        "MCP server '%s': ping failed (%s) but list_tools succeeded; using 'list_tools' for keepalive.",
                        self.name,
                        type(exc).__name__,
                    )
                    return
                else:
                    raise
        await list_tools()

    def _mark_session_proven(self) -> None:
        if self._session_proven:
            return
        self._session_proven = True
        self._reconnect_retries = 0
        self._park_reason = None
        self._parked_probe_failures = 0
        if self._was_parked:
            self._was_parked = False
            logger.warning(
                "MCP server '%s': revived — session healthy again after parking (state: parked → connected)",
                self.name,
            )
        self._permanent_grace_used = self._teardown_race = self._reconnecting = False
        self._suspect_reason = None

    def mark_suspect(self, reason: str) -> None:
        if self._suspect_reason is None and reason:
            logger.warning("MCP server '%s': connection marked suspect (%s)", self.name, reason)
        self._suspect_reason = reason or None

    def _fail_inflight_calls(self, reason: str) -> None:
        victims = [t for t in self._inflight_tasks if not t.done()]
        if not victims:
            return
        if reason == "reconnect":
            self._reconnecting = self._teardown_race = True
        self.mark_suspect(f"{reason} tore down {len(victims)} in-flight call(s)")
        reasons = getattr(self, "_teardown_reasons", None)
        for task in victims:
            if isinstance(reasons, dict):
                reasons[task] = reason
            task.cancel()

    def _stdio_children_dead(self) -> bool:
        pids = getattr(self, "_stdio_child_pids", None)
        if not pids or self._is_http():
            return False
        try:
            return not any(psutil.pid_exists(pid) for pid in pids)
        except Exception:
            logger.debug("MCP server '%s': stdio child liveness probe failed", getattr(self, "name", "<unknown>"), exc_info=True)
            return False

    async def _watch_stdio_children(self) -> None:
        while not self._stdio_children_dead():
            await asyncio.sleep(0.25)

    @staticmethod
    async def _cancel_waiters(*tasks: asyncio.Future[Any]) -> None:
        pending = [t for t in tasks if not t.done()]
        for t in pending:
            t.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)

    def _event_waiters(self) -> tuple[asyncio.Future[Any], asyncio.Future[Any]]:
        return (
            asyncio.ensure_future(self._shutdown_event.wait()),
            asyncio.ensure_future(self._reconnect_event.wait()),
        )

    def _recycle_if_due(self) -> bool:
        recycle_reason = self._stdio_recycle_reason()
        if recycle_reason is None:
            return False
        self._mark_stdio_recycled(recycle_reason)
        return True

    async def _wait_for_rpc_idle(self) -> None:
        async with self._rpc_lock:
            pass

    async def _wait_for_lifecycle_event(self) -> str:
        is_http = self._is_http()
        configured = self._config.get("keepalive_interval")
        keepalive_interval = None
        if is_http or configured is not None:
            keepalive_interval = max(
                _models._MIN_KEEPALIVE_INTERVAL,
                float(_models._DEFAULT_KEEPALIVE_INTERVAL if configured is None else configured),
            )
        proof_at = None
        if keepalive_interval is None and not self._session_proven:
            proof_at = time.monotonic() + _models._DEFAULT_KEEPALIVE_INTERVAL
        shutdown_task, reconnect_task = self._event_waiters()
        rpc_idle_task = None
        waiters: list[Any] = [shutdown_task, reconnect_task]
        try:
            while True:
                if self._recycle_if_due():
                    return "recycle"
                timeout = keepalive_interval
                if timeout is None and not self._session_proven and proof_at is not None:
                    timeout = max(0.0, proof_at - time.monotonic())
                recycle_deadline = self._next_stdio_recycle_deadline()
                if recycle_deadline is not None:
                    recycle_timeout = max(0.0, recycle_deadline - time.monotonic())
                    timeout = recycle_timeout if timeout is None else min(timeout, recycle_timeout)
                elif not is_http and self._rpc_lock.locked():
                    rpc_idle_task = rpc_idle_task or asyncio.ensure_future(self._wait_for_rpc_idle())
                waiters = [t for t in (shutdown_task, reconnect_task, rpc_idle_task) if t is not None]
                done, _pending = await asyncio.wait(
                    waiters, timeout=timeout, return_when=asyncio.FIRST_COMPLETED
                )
                if shutdown_task in done or reconnect_task in done:
                    break
                if rpc_idle_task in done:
                    rpc_idle_task = None
                    continue
                if self._recycle_if_due():
                    return "recycle"
                if keepalive_interval is None:
                    if not self._session_proven and proof_at is not None and time.monotonic() >= proof_at:
                        if self._stdio_children_dead():
                            logger.warning(
                                "MCP server '%s' stdio child exited before the session proved healthy; "
                                "triggering reconnect (state: connected → degraded)",
                                self.name,
                            )
                            break
                        self._mark_session_proven()
                    continue
                if self.session:
                    if self._rpc_lock.locked() or any(not t.done() for t in self._inflight_tasks):
                        continue
                    try:
                        async with self._rpc_lock:
                            with contextvar_set(_KEEPALIVE_PROBE, True), contextvar_set(_oauth_interactive_enabled, False):
                                await self._keepalive_probe()
                    except Exception as exc:
                        root = _unwrap_exception_group(exc)
                        logger.warning(
                            "MCP server '%s' keepalive failed, triggering reconnect (state: connected → degraded): %s: %s",
                            self.name,
                            type(root).__name__,
                            root,
                            exc_info=True,
                        )
                        self.mark_suspect(f"keepalive failed: {type(root).__name__}: {root}")
                        wake_unattended(self)
                        break
                    self._mark_session_proven()
        finally:
            await self._cancel_waiters(*waiters)
        if self._shutdown_event.is_set():
            self._advance_generation()
            self._fail_inflight_calls("shutdown")
            return "shutdown"
        self._oauth_suppressed_for_revival = self._reconnect_unattended
        self._advance_generation()
        self._fail_inflight_calls("reconnect")
        self._drop_reconnect_signal()
        return "reconnect"

    async def _wait_for_reconnect_or_shutdown(self, timeout: Optional[float] = None) -> str:
        shutdown_task, reconnect_task = self._event_waiters()
        try:
            await asyncio.wait({shutdown_task, reconnect_task}, return_when=asyncio.FIRST_COMPLETED, timeout=timeout)
        finally:
            await self._cancel_waiters(shutdown_task, reconnect_task)
        if self._shutdown_event.is_set():
            return "shutdown"
        if not self._reconnect_event.is_set():
            return "self-probe"
        self._oauth_suppressed_for_revival = self._reconnect_unattended
        self._drop_reconnect_signal()
        return "reconnect"

    def _drop_reconnect_signal(self) -> None:
        self._reconnect_event.clear()
        self._reconnect_unattended = False

    def _log_park(self, msg: str, *args) -> None:
        line = msg % args if args else msg
        if self._was_parked and line == self._last_park_line:
            logger.debug(msg, *args)
        else:
            self._last_park_line = line
            logger.warning(msg, *args)

    async def _park(self, revival_reason: str, quiet: bool = False) -> bool:
        self._was_parked = True
        self._park_reason = revival_reason
        self._park_quiet = quiet
        self._advance_generation()
        self.session = None
        if self._error is None:
            self._ready.clear()
        if self._registered_tool_names:
            self._parked_tool_names.update(self._registered_tool_names)
        self._deregister_tools()
        self._drop_reconnect_signal()
        paused = False
        while True:
            # A park for a Retry-After past the connect timeout wakes when that wait ends, not at the
            # self-probe interval; the wake is the server's schedule, so it is not a failed probe.
            # Only this park: a short Retry-After on any other park cannot drive a tight retry loop.
            scheduled = (self._rate_limit_wait() or 0.0) if revival_reason == _RATE_LIMITED_PARK else 0.0
            outcome = await self._wait_for_reconnect_or_shutdown(
                timeout=None if quiet else (scheduled or self._next_park_probe_timeout())
            )
            if outcome == "shutdown":
                return True
            if outcome == "self-probe" and not self._still_configured_enabled():
                (logger.debug if paused else logger.info)(
                    "MCP server '%s': parked entry is disabled or gone from mcp_servers; pausing the "
                    "self-probe until it is re-enabled",
                    self.name,
                )
                paused = True
                continue
            if outcome == "self-probe" and await self._header_auth_probe_gated():
                logger.debug(
                    "MCP server '%s': parked on rejected credentials; connection inputs unchanged, skipping self-probe",
                    self.name,
                )
                continue
            if outcome == "self-probe":
                self._oauth_suppressed_for_revival = True
            if not await self._wait_out_rate_limit():
                return True
            if not (scheduled and outcome == "self-probe"):
                self._parked_probe_failures += 1
            self._park_quiet = False
            logger.debug(
                "MCP server '%s': attempting revival %s (%s); rebuilding transport.",
                self.name,
                revival_reason,
                outcome,
            )
            return False

    def _still_configured_enabled(self) -> bool:
        try:
            entry = (_mcp_config._load_mcp_config() or {}).get(self.name)
            if entry is None:
                return False
            return mcp_server_enabled(entry)
        except Exception:
            logger.debug("MCP server '%s': failed to check config enabled state", self.name, exc_info=True)
            return True

    def _next_park_probe_timeout(self) -> float:
        base = _models._PARKED_RETRY_INTERVAL
        if self._parked_probe_failures <= 0:
            return base
        return min(base * (2 ** self._parked_probe_failures), _models._PARKED_PROBE_BACKOFF_MAX)

    async def _prepare_run(self, config: dict) -> bool:
        self._config = config
        self.tool_timeout = _resolve_tool_timeout(config)
        self._auth_type = (config.get("auth") or "").lower().strip()
        self._single_instance = bool(config.get("single_instance"))
        self._idle_timeout_seconds = _get_lifecycle_seconds(config, "idle_timeout_seconds")
        self._max_lifetime_seconds = _get_lifecycle_seconds(config, "max_lifetime_seconds")
        _ensure_mcp_sdk()
        sampling_config = config.get("sampling", {})
        self._sampling = (
            _sampling.SamplingHandler(self.name, sampling_config)
            if sampling_config.get("enabled", True) and _MCP_SAMPLING_TYPES
            else None
        )
        elicitation_config = config.get("elicitation", {})
        self._elicitation = (
            _sampling.ElicitationHandler(
                self.name,
                elicitation_config,
                call_context=lambda: self._pending_call_context,
                call_callbacks=lambda: self._pending_call_callbacks,
            )
            if elicitation_config.get("enabled", True) and _MCP_ELICITATION_TYPES
            else None
        )
        if "url" in config and "command" in config:
            logger.warning(
                "MCP server '%s' has both 'url' and 'command' in config. Using HTTP transport ('url'). "
                "Remove 'command' to silence this warning.",
                self.name,
            )
        if not self._is_http():
            return True
        try:
            _errors._validate_remote_mcp_url(self.name, config.get("url"))
            if (
                config.get("transport") != "sse"
                and not config.get("skip_preflight")
                and liveness_for(self.name).kind != "server_json"
                and not self._ready.is_set()
                and self._auth_type != "oauth"
            ):
                await self._preflight_content_type(
                    config["url"],
                    headers=configured_headers(config),
                    ssl_verify=config.get("ssl_verify", True),
                    client_cert=_errors._resolve_client_cert(self.name, config),
                    strict_redirect_headers=bool(config.get("strict_redirect_headers")),
                )
        except (_errors.InvalidMcpUrlError, _errors.NonMcpEndpointError) as exc:
            logger.warning("%s", exc)
            self._publish_error(exc)
            return False
        return True

    def _publish_error(self, exc: BaseException) -> None:
        self._error = exc
        self._ready.set()

    def _changed_remote_config(self, config: dict) -> Optional[dict]:
        """The server's config.yaml entry when it now names a different remote endpoint than ``config``."""
        if not self._is_http():
            return None
        fresh = (_mcp_config._load_mcp_config() or {}).get(self.name)
        if not isinstance(fresh, dict) or "url" not in fresh or all(
            fresh.get(k) == config.get(k) for k in self._REMOTE_REBIND_KEYS
        ):
            return None
        return fresh

    def _refresh_remote_config(self, config: dict) -> dict:
        fresh = self._changed_remote_config(config)
        if fresh is None:
            return config
        logger.info(
            "MCP server '%s': definition changed in config.yaml (%s -> %s); rebuilding with the new one",
            self.name,
            config.get("url"),
            fresh.get("url"),
        )
        self._config = fresh
        self._rebound_config = fresh
        self._auth_type = (fresh.get("auth") or "").lower().strip()
        self._sse_fallback = False
        self._rate_limit = None  # the old endpoint's Retry-After says nothing about the new one
        return fresh

    async def _run_attempt(self, config: dict, run_transport) -> str:
        if getattr(self, "_oauth_suppressed_for_revival", False):
            with contextvar_set(_oauth_interactive_enabled, False):
                return await run_transport(config)
        return await run_transport(config)

    async def run(self, config: dict):
        from tools.mcp import manager as _manager  # health: allow PLC0415 -- avoid connection<->manager cycle
        budget = _RetryBudget()  # before the preflight: the caller's connect timeout is already running
        if not await self._prepare_run(config):
            return
        self._reconnect_retries = 0
        rebuild = False
        while True:
            try:
                if rebuild:
                    scope_token = await _manager._install_owner_secret_scope()
                    try:
                        config = _mcp_config._require_rendered_remote(self.name, self._refresh_remote_config(config))
                    finally:
                        if scope_token is not None:
                            reset_secret_scope(scope_token)
                rebuild = True
                self._auth_park = None
                self._header_auth_park = None
                run_transport = self._run_http if self._is_http() else self._run_stdio
                self._resolved_identity = None
                if self._reconnect_event.is_set() and not self._reconnect_unattended:
                    self._oauth_suppressed_for_revival = False
                self._drop_reconnect_signal()
                self._woken_by_call = False
                self._http_rejection = {}
                self._in_connect_attempt = True
                try:
                    lifecycle_reason = await self._run_attempt(config, run_transport)
                except BaseException:
                    self._rate_limit_failure()
                    raise
                finally:
                    self._in_connect_attempt = False
                if not await self._on_clean_return(lifecycle_reason, budget):
                    break
            except asyncio.CancelledError:
                self._advance_generation()
                self.session = None
                self._ready.clear()
                raise
            except Exception as exc:  # health: allow BLE001 -- top-level reconnect supervisor classifies every transport error
                self.session = None
                if not await self._on_transport_error(exc, budget):
                    break
            finally:
                self.session = None
                self._stdio_child_pids = set()

    async def _on_clean_return(self, lifecycle_reason: str, budget: _RetryBudget) -> bool:
        if self._shutdown_event.is_set():
            return False
        if lifecycle_reason == "recycle":
            logger.info(
                "MCP server '%s': stdio session recycled after %s; waiting for lazy reconnect",
                self.name,
                self._recycled_reason,
            )
            self.session = None
            return await self._wait_for_reconnect_or_shutdown() != "shutdown"
        budget.due = None
        logger.debug("MCP server '%s': reconnecting (OAuth recovery or manual refresh)", self.name)
        if self._teardown_race and not self._session_proven:
            logger.info(
                "MCP server '%s': reconnect after teardown race (in-flight calls were failed); "
                "not charging the rapid-drop budget",
                self.name,
            )
            self._teardown_race, budget.backoff = False, 1.0
        elif self._session_proven:
            self._reconnect_retries, budget.backoff = 0, 1.0
        else:
            self._reconnect_retries += 1
            if self._reconnect_retries > _models._MAX_RECONNECT_RETRIES:
                self._log_park(
                    "MCP server '%s': %d consecutive reconnects without a healthy session (rapid-drop budget "
                    "exhausted), parking; will self-probe after %ds, backing off to 1h, until it recovers "
                    "(state: degraded → parked)",
                    self.name,
                    _models._MAX_RECONNECT_RETRIES,
                    _models._PARKED_RETRY_INTERVAL,
                )
                if not await self._park_and_rearm("from parked state", budget):
                    return False
        self._ready.clear()
        self.session = None
        return True

    async def _park_and_rearm(self, revival_reason: str, budget: _RetryBudget) -> bool:
        if await self._park(revival_reason):
            return False
        self._reconnect_retries, budget.backoff = _models._MAX_RECONNECT_RETRIES, 1.0
        return True

    async def _park_initial_failure(
        self, exc: Exception, revival_reason: str, budget: _RetryBudget, quiet: bool = False
    ) -> bool:
        self._publish_error(exc)
        if await self._park(revival_reason, quiet=quiet):
            return False
        budget.initial_retries, self._reconnect_retries = _models._MAX_INITIAL_CONNECT_RETRIES, 0
        budget.backoff, budget.started = 1.0, time.monotonic()
        self._error = None
        self._ready.clear()
        return True

    async def _wait_out_rate_limit(self) -> bool:
        """Sleep through what is left of the last 429's ``Retry-After``. A reconnect signal (a discovery
        pass, a first-use connect) does not cut it short: the server asked every client to hold off. Only
        config.yaml pointing the server at a different endpoint (when the wait starts, or at a reconnect
        signal during it) ends it, since that wait belonged to the old one. False when shutdown interrupts
        the wait."""
        wait = self._rate_limit_wait() or 0.0
        if wait <= 0 or self._drop_rate_limit_if_endpoint_changed():
            return True
        logger.info("MCP server '%s': rate limited (HTTP 429), waiting %.0fs as its Retry-After asks before "
                    "reconnecting", self.name, wait)
        deadline = time.monotonic() + wait
        while (left := deadline - time.monotonic()) > 0:
            asked_for = not self._oauth_suppressed_for_revival  # a tool call meanwhile does not take that back
            outcome = await self._wait_for_reconnect_or_shutdown(timeout=left)
            if asked_for:
                self._oauth_suppressed_for_revival = False
            if outcome == "shutdown":
                return False
            if outcome == "reconnect" and self._drop_rate_limit_if_endpoint_changed():
                return True
        return True

    def _drop_rate_limit_if_endpoint_changed(self) -> bool:
        """Drop the latched 429 when config.yaml now names a different endpoint: its wait was the old one's."""
        if self._changed_remote_config(self._config or {}) is None:
            return False
        self._rate_limit = None
        return True

    async def _backoff_sleep(self, budget: _RetryBudget) -> None:
        """Wait for the next attempt. A tool call may bring one forward, but that one is extra: the schedule stays
        (``budget.due``), so a model that keeps calling does not hurry a server that is restarting into parking."""
        delay = _jittered(budget.backoff) if budget.due is None else max(0.0, budget.due - time.monotonic())
        due, budget.due = time.monotonic() + delay, None
        if self._ever_connected:
            self._oauth_suppressed_for_revival = True  # unless a reconnect someone waits for ends the pause
        if (self._rate_limit_wait() or 0.0) > delay:
            await self._wait_out_rate_limit()
            budget.backoff = min(budget.backoff * 2, _models._MAX_BACKOFF_SECONDS)
            return
        outcome = await self._wait_for_reconnect_or_shutdown(timeout=delay)
        if outcome == "reconnect":
            if self._woken_by_call and self._ever_connected:
                budget.due = due
            else:
                budget.backoff = 1.0
            # A reconnect signal ends the backoff early, never a Retry-After shorter than the backoff.
            await self._wait_out_rate_limit()
        elif outcome == "self-probe":
            budget.backoff = min(budget.backoff * 2, _models._MAX_BACKOFF_SECONDS)

    async def _on_transport_error(self, exc: Exception, budget: _RetryBudget) -> bool:
        self._connect_failure_seq += 1
        self._down = not (self._is_http() and self._ready.is_set())  # a remote session that ends is no outage yet
        if not any(isinstance(node, _errors.McpRateLimitedError) for node in _errors._iter_exception_nodes(exc)):
            self._rate_limit = None  # this attempt failed for another reason: no Retry-After to honour
        root = _unwrap_exception_group(exc)
        failure_class = _errors._classify_mcp_failure(root)
        if self._is_recycled_stdio():
            logger.warning(
                "MCP server '%s': lazy reconnect after stdio recycle failed, marking unavailable while retrying: %s: %s",
                self.name,
                type(root).__name__,
                root,
            )
            self._recycled_reason = None
        if not self._ever_connected:
            return await self._on_initial_connect_error(exc, root, failure_class, budget)
        if self._ready.is_set():
            budget.due = None  # it did connect, then dropped: that counts, whoever asked for the attempt
        self._ready.clear()
        if self._shutdown_event.is_set():
            logger.debug("MCP server '%s' disconnected during shutdown: %s: %s", self.name, type(root).__name__, root)
            return False
        if failure_class == "permanent":
            return await self._on_permanent_error(root, budget)
        if budget.due is None:
            self._reconnect_retries += 1
        if self._reconnect_retries > _models._MAX_RECONNECT_RETRIES:
            self._log_park(
                "MCP server '%s' failed after %d reconnection attempts, parking; will self-probe after %ds, "
                "backing off to 1h, until it recovers (state: degraded → parked): %s: %s",
                self.name,
                _models._MAX_RECONNECT_RETRIES,
                _models._PARKED_RETRY_INTERVAL,
                type(root).__name__,
                root,
            )
            return await self._park_and_rearm("from parked state", budget)
        logger.debug(
            "MCP server '%s' connection lost (attempt %d/%d), reconnecting in %.0fs: %s: %s",
            self.name,
            self._reconnect_retries,
            _models._MAX_RECONNECT_RETRIES,
            budget.backoff,
            type(root).__name__,
            root,
        )
        await self._backoff_sleep(budget)
        return not self._shutdown_event.is_set()

    async def _on_initial_connect_error(
        self, exc: Exception, root: BaseException, failure_class: str, budget: _RetryBudget
    ) -> bool:
        if failure_class == "permanent":
            if _errors._is_auth_error(root):
                detail = (
                    f"authentication, parking until credentials change; re-authenticate with "
                    f"`hermes mcp login {self.name}`"
                )
            elif isinstance(root, _errors.McpCredentialsRejectedError):
                detail = "connection: credentials rejected, parking until they change"
            else:
                detail = "connection with a permanent error, parking without retries"
            self._log_park(
                "MCP server '%s' failed initial %s (state: connecting → parked): %s: %s",
                self.name,
                detail,
                type(root).__name__,
                root,
            )
            self._arm_auth_park(root)
            self._arm_header_auth_park(root)
            return await self._park_initial_failure(exc, "after permanent initial failure", budget)
        wait = self._rate_limit_wait()
        connect_timeout = float((self._config or {}).get("connect_timeout", _DEFAULT_CONNECT_TIMEOUT))
        if wait and wait > connect_timeout - (time.monotonic() - budget.started):
            self._log_park(
                "MCP server '%s' is rate limited and asks to wait %.0fs, past its %.0fs connect timeout; parking "
                "(state: connecting → parked): %s",
                self.name, wait, connect_timeout, root,
            )
            return await self._park_initial_failure(exc, _RATE_LIMITED_PARK, budget)
        budget.initial_retries += 1
        if budget.initial_retries > _models._MAX_INITIAL_CONNECT_RETRIES:
            if self._single_instance and not self._is_http():
                logger.warning(
                    "MCP server '%s' failed initial connection after %d attempts and is marked single_instance; "
                    "another process likely holds its resource, parking quietly "
                    "(no self-probe; an explicit `hermes mcp` refresh or reconnect revives it): %s: %s",
                    self.name,
                    _models._MAX_INITIAL_CONNECT_RETRIES,
                    type(root).__name__,
                    root,
                )
                return await self._park_initial_failure(
                    exc, "after single-instance resource conflict", budget, quiet=True
                )
            self._log_park(
                "MCP server '%s' failed initial connection after %d attempts, parking until a reconnect is "
                "requested (state: connecting → parked): %s: %s",
                self.name,
                _models._MAX_INITIAL_CONNECT_RETRIES,
                type(root).__name__,
                root,
            )
            return await self._park_initial_failure(exc, "after initial connection failures", budget)
        logger.debug(
            "MCP server '%s' initial connection failed (attempt %d/%d), retrying in %.0fs: %s: %s",
            self.name,
            budget.initial_retries,
            _models._MAX_INITIAL_CONNECT_RETRIES,
            budget.backoff,
            type(root).__name__,
            root,
        )
        await self._backoff_sleep(budget)
        if self._shutdown_event.is_set():
            self._publish_error(exc)
        return not self._shutdown_event.is_set()

    async def _on_permanent_error(self, root: BaseException, budget: _RetryBudget) -> bool:
        if _errors._is_auth_error(root) and self._session_proven and not self._permanent_grace_used:
            self._permanent_grace_used = True
            self.mark_suspect(f"auth error on proven session: {root}")
            logger.warning(
                "MCP server '%s': auth error on a previously healthy session — marking suspect and forcing "
                "one reconnect instead of parking (state: connected → suspect): %s: %s",
                self.name,
                type(root).__name__,
                root,
            )
            self._reconnect_retries, budget.backoff = 0, 1.0
            self._oauth_suppressed_for_revival = True
            await asyncio.sleep(_jittered(1.0))
            return not self._shutdown_event.is_set()
        if isinstance(root, _errors.McpCredentialsRejectedError):
            self._log_park(
                "MCP server '%s' hit a permanent error, parking until its credentials change (state: connected → "
                "parked): %s: %s",
                self.name,
                type(root).__name__,
                root,
            )
        else:
            self._log_park(
                "MCP server '%s' hit a permanent error, parking without retries; will self-probe after %ds, backing "
                "off to 1h (state: connected → parked): %s: %s",
                self.name,
                _models._PARKED_RETRY_INTERVAL,
                type(root).__name__,
                root,
            )
        self._arm_auth_park(root)
        self._arm_header_auth_park(root)
        return await self._park_and_rearm("from parked state (permanent error)", budget)

    def _arm_auth_park(self, root: BaseException) -> None:
        if self._auth_type == "oauth" and _errors._is_auth_error(root):
            storage = HermesTokenStorage(self.name, hermes_home=get_hermes_home())
            self._auth_park = (storage, storage.credential_stamp())

    def _arm_header_auth_park(self, root: BaseException) -> None:
        if self._auth_type != "oauth" and isinstance(root, _errors.McpCredentialsRejectedError):
            self._header_auth_park = _header_auth_park_key(self._resolved_identity, self._config or {})

    def _header_auth_inputs_unchanged(self) -> bool:
        fresh = (_mcp_config._load_mcp_config() or {}).get(self.name)
        if not isinstance(fresh, dict) or "url" not in fresh:
            return False
        try:
            inputs, _names = _transport._connect_inputs(self.name, fresh)
            key = _header_auth_park_key(_registration._identity_digest(inputs), fresh)
        except Exception:
            logger.debug(
                "MCP server '%s': cannot resolve its connection inputs; letting the parked probe run",
                self.name,
                exc_info=True,
            )
            return False
        return key == self._header_auth_park

    async def _header_auth_probe_gated(self) -> bool:
        from tools.mcp import manager as _manager  # health: allow PLC0415 -- avoid connection<->manager cycle
        if self._header_auth_park is None:
            return False
        scope_token = await _manager._install_owner_secret_scope()
        try:
            return self._header_auth_inputs_unchanged()
        finally:
            if scope_token is not None:
                reset_secret_scope(scope_token)

    async def start(self, config: dict):
        self._task = asyncio.ensure_future(self.run(config))
        try:
            await self._ready.wait()
        except asyncio.CancelledError:
            if self._task and not self._task.done():
                if self._transport_closing:
                    self._shutdown_event.set()
                    self._reconnect_event.set()
                else:
                    self._task.cancel()
            raise
        if self._error:
            raise self._error

    async def shutdown(self, *, timeout: Optional[float] = None):
        self._advance_generation()
        self._shutdown_event.set()
        self._reconnect_event.set()
        task = self._task
        try:
            if task is not None and not task.done():
                already_cancelling = bool(hasattr(task, "cancelling") and task.cancelling())
                closing_transport = self._transport_closing
                cancel_now = (
                    not closing_transport
                    and (
                        already_cancelling
                        or self._in_connect_attempt
                        or (not self._ever_connected and not self._ready.is_set())
                    )
                )
                if cancel_now and not already_cancelling:
                    task.cancel()
                wait_timeout = (4.0 if (cancel_now or already_cancelling) else 10.0) if timeout is None else timeout
                _, pending = await asyncio.wait({task}, timeout=wait_timeout)
                if pending and not cancel_now and not already_cancelling and not self._transport_closing:
                    logger.warning("MCP server '%s' shutdown timed out, cancelling task", self.name)
                    task.cancel()
                    wait_timeout = min(wait_timeout, 4.0)
                    _, pending = await asyncio.wait({task}, timeout=wait_timeout)
                if pending:
                    logger.warning("MCP server '%s' task did not exit within %.1fs", self.name, wait_timeout)
            if self._pending_refresh_tasks:
                refresh_tasks = list(self._pending_refresh_tasks)
                for refresh_task in refresh_tasks:
                    refresh_task.cancel()
                await asyncio.wait(refresh_tasks, timeout=min(10.0 if timeout is None else timeout, 4.0))
        finally:
            for tracked in ([task] if task is not None else []) + list(self._pending_refresh_tasks):
                if tracked.done():
                    if not tracked.cancelled():
                        tracked.exception()
                else:
                    in_teardown = bool(hasattr(tracked, "cancelling") and tracked.cancelling()) or (
                        tracked is task and self._transport_closing
                    )
                    if not in_teardown:
                        tracked.cancel()
                    else:
                        handle = asyncio.get_running_loop().call_later(
                            6.0, lambda t=tracked: t.cancel() if not t.done() else None)
                        tracked.add_done_callback(lambda _t, h=handle: h.cancel())
                    tracked.add_done_callback(consume_detached_task_result)
            self._pending_refresh_tasks.clear()
            self._parked_tool_names.clear()
            self._adopter_tool_names.clear()
            self._deregister_tools()
            self.session = None
            self._ready.clear()

    def _deregister_tools(self) -> None:
        for tool_name in list(getattr(self, "_registered_tool_names", [])):
            _registration._deregister_mcp_tool_all_scopes(self, tool_name)
        self._registered_tool_names = []



    def _advertises_tools(self) -> bool:
        caps = getattr(self.initialize_result, "capabilities", None)
        return caps is None or getattr(caps, "tools", None) is not None

    def _session_kwargs(self) -> dict:
        from hermes_cli.version_info import get_version_info  # health: allow PLC0415 -- avoid startup import of CLI version helper
        from mcp.types import Implementation  # health: allow PLC0415 -- keep mcp SDK lazy on startup

        kwargs: dict = {
            "client_info": Implementation(name="hermes-agent", version=get_version_info().base_version),
            "message_handler": self._make_message_handler(),
            "logging_callback": self._make_logging_callback(),
        }
        for handler in (self._sampling, self._elicitation):
            if handler:
                kwargs.update(handler.session_kwargs())
        return kwargs

    async def _negotiate_session(self, session, connect_timeout: float):
        def call(method: str):
            return asyncio.wait_for(getattr(session, method)(), timeout=connect_timeout)

        mode = str((self._config or {}).get("protocol", "auto")).lower().strip()
        if mode in ("legacy", "handshake"):
            return await call("initialize")
        if mode not in ("auto", "stateless", "modern", "2026-07-28"):
            logger.warning("MCP server '%s': unknown protocol=%r — treating as 'auto'", self.name, mode)
        if not hasattr(session, "discover"):
            return await call("initialize")
        try:
            return await call("discover")
        except Exception as exc:
            if isinstance(exc, asyncio.TimeoutError) or self._credentials_rejection_recorded() or self._rate_limited():
                raise
            logger.info("MCP server '%s': server/discover rejected (%s) under protocol=%s — falling back to legacy initialize", self.name, exc, mode)
            try:
                return await call("initialize")
            except Exception as fallback_exc:
                if isinstance(fallback_exc, asyncio.TimeoutError) or not _handshake_answered_with_unsupported_version(fallback_exc):
                    raise
                logger.info("MCP server '%s': completing handshake at %s", self.name, LATEST_HANDSHAKE_VERSION)
                return await asyncio.wait_for(self._complete_handshake_at_offered_version(session), timeout=connect_timeout)

    async def _complete_handshake_at_offered_version(self, session):
        from mcp import types  # health: allow PLC0415 -- keep mcp SDK lazy on startup

        offered = LATEST_HANDSHAKE_VERSION
        build_caps = getattr(session, "_build_capabilities", None)
        capabilities = build_caps(offered) if callable(build_caps) else types.ClientCapabilities()
        client_info = getattr(session, "_client_info", None) or types.Implementation(name="hermes-agent", version="0")
        result = await session.send_request(
            types.InitializeRequest(params=types.InitializeRequestParams.model_validate({
                "protocolVersion": offered, "capabilities": capabilities, "clientInfo": client_info,
            })),
            types.InitializeResult,
        )
        session.adopt(result.model_copy(update={"protocol_version": offered}))
        await session.send_notification(types.InitializedNotification())
        return result

    async def _serve_session(self, session, connect_timeout: float, label: str = "", mark_lifecycle: bool = False) -> str:
        # Before any tools/call: an outputSchema mismatch is a reachable server answering, so it must
        # serve the result's content, not raise a RuntimeError that strikes the breaker (#101330).
        install_lenient_output_validation(session, self.name)
        install_tool_list_repair(session, self.name)
        self.initialize_result = await self._negotiate_session(session, connect_timeout)
        # The handshake phase succeeded: what a request before it was refused with caused nothing after it,
        # and an earlier attempt's 429 has cleared (a new tools/list 429 is recorded and latched again).
        self._http_rejection.clear()
        self._rate_limit = None
        self._reconnecting = False
        self.session = session
        if mark_lifecycle:
            self._mark_lifecycle_started()
        await self._discover_tools()
        self._in_connect_attempt = False
        self._http_rejection.clear()  # discovery succeeded too: the connect phase is over
        self._drop_reconnect_signal()
        self._oauth_suppressed_for_revival = True  # should the connection drop by itself; a reconnect signal decides anew
        self._down = False
        self._ready.set()
        self._ever_connected = True
        _models._reset_server_error(self.name)
        self._session_proven = False
        events_task = _events.start_refresh_task(self)
        try:
            reason = await self._wait_for_lifecycle_event()
        finally:
            if events_task is not None:
                events_task.cancel()
        if reason in ("reconnect", "shutdown"):
            self.session = None
            self._ready.clear()
        if label and reason == "reconnect":
            logger.info("MCP server '%s': reconnect requested — tearing down %s session", self.name, label)
        return reason

    def _guard_session_streams(self, read_stream, write_stream):
        """Wrap a transport's stream pair so one bad tool can't park the server (``tools/mcp/listing_guard``).
        Wrapping the streams covers every ``list_tools`` caller at once: discovery, ``tools/list_changed``
        refreshes and the keepalive fallback."""
        return guard_session_streams(
            read_stream, write_stream,
            server_name=self.name,
            version_getter=lambda: getattr(self.session, "protocol_version", None),
            on_drop=self._record_dropped_tools,
        )

    def _record_dropped_tools(self, dropped) -> None:
        """Remember guard-dropped tools of the fetch in progress; the fetch publishes them on success."""
        for name, reason in dropped:
            self._listing_drops[name] = reason

    async def _serve_transport(self, transport_cm, label: str, connect_timeout: float) -> str:
        try:
            async with transport_cm as streams:
                read_stream, write_stream = self._guard_session_streams(streams[0], streams[1])
                async with ClientSession(read_stream, write_stream, **self._session_kwargs()) as session:
                    return await self._serve_session(session, connect_timeout, label)
        except BaseExceptionGroup as eg:
            return self._reconnect_or_reraise_group(eg)

    def _reconnect_or_reraise_group(self, eg: BaseExceptionGroup) -> str:
        if (
            self._shutdown_event.is_set()
            or eg.split((KeyboardInterrupt, SystemExit))[0] is not None
            or eg.split(asyncio.CancelledError)[0] is not None
            or not self._ready.is_set()
        ):
            raise eg
        logger.debug("MCP server '%s': transport TaskGroup exited after live session (%r) — reconnecting", self.name, eg)
        self.session = None
        self._ready.clear()
        return "reconnect"

    def _build_oauth_auth(self, url: str, config: dict, headers: Optional[dict] = None):
        """``headers`` are this connect's resolved headers: an auth proxy in front of the server needs them
        on the OAuth requests too."""
        if self._auth_type != "oauth":
            return None
        try:
            from tools.mcp.auth.coordinator import get_manager  # health: allow PLC0415 -- keep OAuth coordinator lazy
            return get_manager().get_or_build_provider(self.name, url, config.get("oauth"), headers)
        except Exception as exc:
            logger.warning("MCP OAuth setup failed for '%s': %s", self.name, exc)
            raise

    def _sse_transport(self, url: str, headers: dict, connect_timeout: float,
                       ssl_verify, client_cert, oauth_auth, strict_cfg_headers: bool,
                       *, read_timeout: Optional[float] = None):
        if strict_cfg_headers:
            raise ValueError(f"MCP server '{self.name}': strict_redirect_headers is not supported on the SSE transport.")
        effective_read = _resolve_http_read_timeout(getattr(self, "_config", None)) if read_timeout is None else read_timeout
        httpx_mod = sdk_httpx()

        def _sse_client_factory(headers=None, timeout=None, auth=None):
            return _build_mcp_http_client(
                httpx_mod,
                url,
                headers=headers,
                timeout=timeout if timeout is not None else httpx_mod.Timeout(30.0, read=effective_read),
                ssl_verify=ssl_verify,
                client_cert=client_cert,
                oauth_auth=auth,
                rejection_sink=self._http_rejection,
                server_name=self.name,
            )

        return sse_client(
            url=url,
            headers=headers or None,
            timeout=float(connect_timeout),
            sse_read_timeout=effective_read,
            httpx_client_factory=_sse_client_factory,
            **_present(auth=oauth_auth),
        )

    def _streamable_http_transport(self, url: str, headers: dict, connect_timeout: float,
                                   ssl_verify, client_cert, oauth_auth,
                                   strict_cfg_headers: bool, configured_header_names: set,
                                   *, read_timeout: Optional[float] = None):
        httpx_mod = sdk_httpx()
        effective_read = _resolve_http_read_timeout(getattr(self, "_config", None)) if read_timeout is None else read_timeout

        @asynccontextmanager
        async def _owned_client_streams():
            async with _build_mcp_http_client(
                httpx_mod,
                url,
                headers=headers,
                timeout=httpx_mod.Timeout(float(connect_timeout), read=effective_read),
                ssl_verify=ssl_verify,
                client_cert=client_cert,
                oauth_auth=oauth_auth,
                strict_redirect_headers=strict_cfg_headers,
                configured_header_names=configured_header_names,
                rejection_sink=self._http_rejection,
                server_name=self.name,
            ) as http_client:
                async with streamable_http_client(
                    url,
                    http_client=http_client,
                    max_sse_event_size=_MCP_HTTP_MAX_BODY_BYTES,
                ) as streams:
                    yield streams

        return _owned_client_streams()

    def _credentials_rejection_recorded(self) -> bool:
        """A 401/403 to configured header credentials, or a 401 to a server sent none: either way
        every retry with the same inputs gets the same answer, so it is auth, not a transient fault."""
        status = self._http_rejection.get("status")
        if self._auth_type == "oauth":
            return False
        return status in (401, 403) if self._sends_header_credentials else status == 401

    def _rate_limited(self) -> bool:
        """The last HTTP rejection was a 429: the host is throttling, not refusing the protocol or transport."""
        return self._http_rejection.get("status") == 429

    def _rate_limit_wait(self, rate_limit: Optional[dict] = None) -> Optional[float]:
        """Seconds left on the ``Retry-After`` of the 429 that failed the last connect (the recorder already
        capped it at the parked self-probe interval); None when no connect was rate limited with a wait."""
        retry_at = (rate_limit or self._rate_limit or {}).get("retry_at")
        return None if retry_at is None else max(0.0, retry_at - time.monotonic())

    def _rate_limit_snapshot(self) -> dict:
        snap = dict(self._http_rejection)
        if self._rebound_config is not None:
            snap["identity"] = _models.ServerSpec.from_config(self.name, self._rebound_config).transport_identity
        return snap

    def _rate_limit_error(self) -> Optional[_errors.McpRateLimitedError]:
        """The rate-limit error for the last failed connect, with what is left of its wait; while a connect
        is still running (a timeout cut it short before it could fail), the 429 that connect phase got."""
        rate_limit = self._rate_limit
        if rate_limit is None and self._in_connect_attempt and self._rate_limited():
            rate_limit = self._rate_limit_snapshot()
        if rate_limit is None:
            return None
        return _errors._rate_limited_error(self.name, rate_limit, self._rate_limit_wait(rate_limit))

    def _rate_limit_failure(self) -> Optional[Exception]:
        """The connect error for a 429 that failed this attempt's connect phase (handshake through
        ``tools/list``, first connect and every reconnect alike); latches it for the reconnect waits. The
        recorder is cleared when each phase succeeds and the phase ends once discovery finishes, so a 429 a
        live session's tool call got, or one an earlier request recovered from, never labels a later failure."""
        if not self._in_connect_attempt or not self._rate_limited():
            return None
        self._rate_limit = self._rate_limit_snapshot()
        return self._rate_limit_error()

    def _credentials_rejection(self, handshake_before) -> Optional[McpCredentialsRejectedError]:
        if not self._credentials_rejection_recorded() or self.initialize_result is not handshake_before:
            return None
        return _credentials_rejected_error(self.name, self._http_rejection, sent=self._sends_header_credentials)

    async def _serve_sse(self, common: tuple, connect_timeout: float, handshake_before, *, read_timeout: Optional[float] = None):
        try:
            return await self._serve_transport(self._sse_transport(*common, read_timeout=read_timeout), "SSE", connect_timeout)
        except Exception as exc:
            rejected = self._credentials_rejection(handshake_before) or self._rate_limit_failure()
            if rejected is not None:
                raise rejected from exc
            raise

    async def _preflight_content_type(self, url: str, *, headers: Optional[dict] = None,
                                      ssl_verify: Any = True, client_cert=None, timeout: float = 5.0,
                                      strict_redirect_headers: bool = False) -> None:
        await _preflight_content_type_url(
            self.name,
            url,
            headers=headers,
            ssl_verify=ssl_verify,
            client_cert=client_cert,
            timeout=timeout,
            strict_redirect_headers=strict_redirect_headers,
        )

    async def _run_stdio(self, config: dict):
        from tools.context import require_host_feature  # health: allow PLC0415 -- avoid tools.context cycle

        require_host_feature("mcp_stdio", f"MCP server '{self.name}' (stdio)")
        if config.get("identity_header") is not None:
            logger.warning("MCP server '%s': identity_header is only supported on HTTP/SSE transports — ignored", self.name)
        if not _ensure_mcp_sdk():
            raise _sdk_unavailable_error(self.name)
        command = config.get("command")
        if not command:
            raise ValueError(f"MCP server '{self.name}' has no 'command' in config")
        inputs, _ = _connect_inputs(self.name, config)
        self._resolved_identity = _registration._identity_digest(inputs)
        command, safe_env, stdio_cwd = inputs
        command, args = await _preflight_stdio_command(self.name, command, configured_args(config))
        spawn_id = uuid4().hex
        server_params = StdioServerParameters(
            command=command, args=args, env={**(safe_env or {}), _lifecycle._STDIO_SPAWN_ID: spawn_id},
            cwd=stdio_cwd, encoding_error_handler="replace",
        )
        container = ConnectionContainer.of(self.name, command, args, safe_env, stdio_cwd)
        if container is not None:
            server_params.args = container.args
        try:
            from hermes_cli.process_identity import attach_self_to_kill_on_close_job  # health: allow PLC0415 -- Windows-only lazy helper
            attach_self_to_kill_on_close_job()
        except Exception:
            logger.debug("job-object self-attach failed before stdio spawn", exc_info=True)
        await asyncio.to_thread(_lifecycle._kill_orphaned_mcp_children)
        new_pids: set = set()
        _write_stderr_log_header(self.name)
        stderr = _StderrTee(_get_mcp_stderr_log())
        self._stderr_tees.append(stderr)
        try:
            async with AsyncExitStack() as transport:
                pids_before = _lifecycle._snapshot_child_pids()
                read_stream, write_stream = await transport.enter_async_context(
                    stdio_client(server_params, errlog=stderr.sink))
                try:
                    new_pids = await asyncio.to_thread(_lifecycle._stdio_spawn_pids, pids_before, spawn_id)
                    if new_pids:
                        _track_spawned_children(self.name, new_pids)
                    self._stdio_child_pids = set(new_pids)
                    read_stream, write_stream = self._guard_session_streams(read_stream, write_stream)
                    async with ClientSession(read_stream, write_stream, **self._session_kwargs()) as session:
                        connect_timeout = float(config.get("connect_timeout", _DEFAULT_CONNECT_TIMEOUT))
                        return await self._serve_session(session, connect_timeout, mark_lifecycle=True)
                finally:
                    self._transport_closing = True
                    if container is not None:
                        container.begin_stop()
        except Exception as exc:
            abi_error = node_abi_error(self.name, await asyncio.to_thread(stderr.close))
            if abi_error is not None:
                raise abi_error from exc
            raise
        finally:
            self._transport_closing = False
            stderr.close(timeout=0)
            if new_pids:
                _release_spawned_children(self.name, new_pids)
            if container is not None:
                await asyncio.to_thread(container.finish_stop)

    async def _run_http(self, config: dict):
        if not _ensure_mcp_sdk():
            raise _sdk_unavailable_error(self.name)
        inputs, configured_header_names = _connect_inputs(self.name, config)
        self._resolved_identity = _registration._identity_digest(inputs)
        self._sends_header_credentials = bool(configured_header_names)
        url, headers = inputs
        logger.debug("MCP server '%s': connecting to %s", self.name, url)
        mode = str(config.get("protocol", "auto")).lower().strip()
        if mode in ("legacy", "handshake") and not any(key.lower() == "mcp-protocol-version" for key in headers):
            headers["mcp-protocol-version"] = LATEST_HANDSHAKE_VERSION
        connect_timeout = config.get("connect_timeout", _DEFAULT_CONNECT_TIMEOUT)
        read_timeout = _resolve_http_read_timeout(config)
        common = (
            url, headers, connect_timeout, config.get("ssl_verify", True),
            _resolve_client_cert(self.name, config), self._build_oauth_auth(url, config, headers),
            bool(config.get("strict_redirect_headers")),
        )
        handshake_before = self.initialize_result
        if config.get("transport") == "sse":
            return await self._serve_sse(common, float(connect_timeout), handshake_before, read_timeout=read_timeout)
        if self._sse_fallback:
            logger.info("MCP server '%s': using latched SSE fallback transport", self.name)
            return await self._serve_sse(common, float(connect_timeout), handshake_before, read_timeout=read_timeout)
        transport_cm = self._streamable_http_transport(*common, configured_header_names, read_timeout=read_timeout)
        try:
            return await self._serve_transport(transport_cm, "HTTP", float(connect_timeout))
        except Exception as exc:
            rejected = self._credentials_rejection(handshake_before)
            if rejected is not None:
                raise rejected from exc
            http_detail = _describe_http_failure(exc, self._http_rejection)
            rate_limited = self._rate_limit_failure()
            if rate_limited is not None:
                raise rate_limited from exc
            if self._ever_connected or common[-1] or not _is_streamable_http_rejection(exc):
                if http_detail != str(_unwrap_exception_group(exc)):
                    raise ConnectionError(f"MCP server '{self.name}': Streamable HTTP connect failed ({http_detail})") from exc
                raise
            logger.warning("MCP server '%s': Streamable HTTP rejected (%s) — retrying over SSE", self.name, http_detail)
            try:
                self._sse_fallback = True
                return await self._serve_transport(self._sse_transport(*common, read_timeout=read_timeout), "SSE", float(connect_timeout))
            except Exception as sse_exc:
                if self._ever_connected:
                    raise
                rejected = self._credentials_rejection(handshake_before) or self._rate_limit_failure()
                # A throttled SSE leg still proved Streamable HTTP is refused: keep the latch, so the
                # retry after the wait does not send the rate-limited host another doomed POST.
                if not isinstance(rejected, _errors.McpRateLimitedError):
                    self._sse_fallback = False
                if rejected is not None:
                    raise rejected from sse_exc
                raise ConnectionError(
                    f"MCP server '{self.name}': both Streamable HTTP and SSE transports failed "
                    f"(Streamable HTTP: {http_detail}; SSE: {_unwrap_exception_group(sse_exc)})."
                ) from sse_exc

    async def _list_all_tools(self, session, cache_meta_out: Optional[dict] = None) -> list:
        """``tools/list`` with ``connect_timeout`` on each page. Callers hold ``_rpc_lock``, and a refresh or a
        reconnect has nobody waiting on it, so an unanswered page would block every later call to this server
        for good. The limit is per page, so a server that keeps answering can finish a long list."""
        timeout = float((self._config or {}).get("connect_timeout", _DEFAULT_CONNECT_TIMEOUT))
        self._listing_drops = {}  # under the caller's lock: a queued refresh can't mix its verdicts in
        try:
            tools = await _paginate_full_list(
                session.list_tools, "tools", self.name, cache_meta_out=cache_meta_out, page_timeout=timeout)
        except TimeoutError:
            raise TimeoutError(f"a tools/list page did not answer within {timeout:g}s") from None
        self._dropped_tools = dict(self._listing_drops)  # a copy: keepalive re-lists write the scratch one
        return tools

    async def _discover_tools(self):
        self._ping_unsupported = False
        # A server that stops advertising ``tools`` must not keep reporting the old catalog's drops.
        self._dropped_tools = {}
        if self.session is None:
            return
        if not self._advertises_tools():
            logger.info("MCP server '%s': does not advertise 'tools' capability — skipping tools/list", self.name)
            self._tools = []
        else:
            async with self._rpc_lock:
                self._list_cache_meta = {}
                self._tools = await self._list_all_tools(self.session, self._list_cache_meta)
        self._register_discovered_tools_if_needed()

    def _register_discovered_tools_if_needed(self) -> None:
        with _store.lock:
            owned = [key for key, live in _store.servers.items() if live is self]
        if self._registered_tool_names:
            self._parked_tool_names.clear()
            for key in owned:
                _registration._record_tool_trust_metadata(self.name, self._config, self._tools, key)
            return
        if not owned and not self._ready.is_set():
            return
        self._registered_tool_names = _registration._register_server_tools(self.name, self, self._config)
        self._parked_tool_names.clear()
        with _store.lock:
            for key in owned:
                if _store.servers.get(key) is self:
                    _store.connect_errors.pop(key, None)


_OSV_MALWARE_CHECK_TIMEOUT_S = 5.0


async def _preflight_stdio_command(server_name: str, command: str, args: list) -> tuple[str, list]:
    """OSV malware preflight (off-loop, wall-clock bound, fail-open on timeout), THEN the
    cached-npx swap. The preflight must see the REAL command/args: anything that rewrites argv to a
    wrapper or resolved binary has to happen after it, or the check silently inspects the wrapper
    and becomes a no-op (``_infer_ecosystem`` keys off the command basename being npx/uvx/pipx)."""
    from tools.mcp.transport import check_package_for_malware
    try:
        malware_error = await asyncio.wait_for(
            asyncio.to_thread(check_package_for_malware, command, args), timeout=_OSV_MALWARE_CHECK_TIMEOUT_S)
    except TimeoutError:
        logger.warning("MCP server '%s': OSV malware preflight timed out after %.0fs "
                       "(network slow/unreachable) — proceeding without the check.",
                       server_name, _OSV_MALWARE_CHECK_TIMEOUT_S)
        malware_error = None
    if malware_error:
        raise ValueError(f"MCP server '{server_name}': {malware_error}")

    # npx resolves the package and then FORKS, staying resident as the real server's parent for
    # nothing (~48 MB per server, measured). Hermes already supervises the child (shared death
    # supervisor), so a cached package is spawned directly; a cache miss leaves npx untouched.
    if os.path.basename(command).lower().startswith("npx"):
        # A sealed Windows payload's own npx cannot start its node through cmd.exe.
        packaged = await asyncio.to_thread(_packaged_npx_entry, command, args)
        if packaged:
            logger.debug("MCP server '%s': running %s on the packaged node", server_name, packaged[1][0])
            return packaged
        cached = _npx_cached_bin(args)
        if cached:
            direct_command, direct_args = cached
            logger.debug("MCP server '%s': using cached npx binary %s (skipping the "
                         "resident `npm exec` parent)", server_name, direct_command)
            command, args = direct_command, direct_args
    return command, args


_MCP_AVAILABLE = False
_MCP_SAMPLING_TYPES = _MCP_NOTIFICATION_TYPES = _MCP_ELICITATION_TYPES = False
sse_client: Any = None
ClientSession: Any = None
StdioServerParameters: Any = None
stdio_client: Any = None
streamable_http_client: Any = None
LATEST_PROTOCOL_VERSION = "2025-03-26"
LATEST_HANDSHAKE_VERSION = LATEST_PROTOCOL_VERSION

try:
    _MCP_AVAILABLE = importlib.util.find_spec("mcp") is not None
except Exception:
    _MCP_AVAILABLE = False

_MCP_SDK_IMPORT_ATTEMPTED = False
_MCP_SDK_IMPORT_LOCK = threading.Lock()
_MCP_SDK_PROBED_SESSION: Any = None
_MCP_SDK_IMPORT_ERROR: Optional[str] = None
_DeadlockError = getattr(getattr(importlib, "_bootstrap", None), "_DeadlockError", RuntimeError)
_SDK_HTTPX_MOD: Any = None

_MCP_TYPE_EXPORTS = (
    "CreateMessageResult", "CreateMessageResultWithTools", "ErrorData",
    "SamplingCapability", "SamplingToolsCapability", "TextContent", "ToolUseContent",
    "ElicitRequestParams", "ElicitResult",
    "ServerNotification", "ToolListChangedNotification",
    "PromptListChangedNotification", "ResourceListChangedNotification",
)
_MCP_SDK_LAZY_SYMBOLS = frozenset(_MCP_TYPE_EXPORTS)


def __getattr__(name: str):
    if name in _MCP_SDK_LAZY_SYMBOLS:
        _ensure_mcp_sdk()
        if name in globals():
            return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _sdk_unavailable_error(server_name: str) -> ImportError:
    if _MCP_SDK_IMPORT_ERROR:
        return ImportError(
            f"MCP server '{server_name}' requires the 'mcp' Python SDK, but importing it "
            f"failed ({_MCP_SDK_IMPORT_ERROR}). It is retried on the next connect; if this persists, "
            "run `hermes pm repair`."
        )
    return ImportError(
        f"MCP server '{server_name}' requires the 'mcp' Python SDK, but it is not "
        "installed. Run `hermes setup` to install MCP support, then retry."
    )


def _import_with_deadlock_retry(module_name: str):
    for attempt in range(6):
        try:
            return importlib.import_module(module_name)
        except _DeadlockError:
            if attempt == 5:
                raise
            time.sleep(0.02 * (attempt + 1))


def _ensure_mcp_sdk() -> bool:
    """Lazily import pinned mcp 2.x SDK on first use (keeps CLI startup import free)."""
    global _MCP_SDK_IMPORT_ATTEMPTED, _MCP_AVAILABLE
    global _MCP_SAMPLING_TYPES, _MCP_NOTIFICATION_TYPES, _MCP_ELICITATION_TYPES
    global ClientSession, StdioServerParameters, stdio_client, streamable_http_client, sse_client
    global LATEST_PROTOCOL_VERSION, LATEST_HANDSHAKE_VERSION, _JSONRPC_METHOD_NOT_FOUND
    global _MCP_SDK_IMPORT_ERROR, _MCP_SDK_PROBED_SESSION

    if not _MCP_AVAILABLE:
        return False
    if _MCP_SDK_IMPORT_ATTEMPTED:
        return _MCP_AVAILABLE
    with _MCP_SDK_IMPORT_LOCK:
        if _MCP_SDK_IMPORT_ATTEMPTED:
            return _MCP_AVAILABLE
        try:
            mcp_mod = _import_with_deadlock_retry("mcp")
            stdio_mod = _import_with_deadlock_retry("mcp.client.stdio")
            http_mod = _import_with_deadlock_retry("mcp.client.streamable_http")
            sse_mod = _import_with_deadlock_retry("mcp.client.sse")
            session_mod = _import_with_deadlock_retry("mcp.client.session")
            types_mod = _import_with_deadlock_retry("mcp.types")
        except ModuleNotFoundError as exc:
            _MCP_SDK_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"
            if exc.name == "mcp" or (exc.name or "").startswith("mcp."):
                _MCP_AVAILABLE = False
                _MCP_SDK_IMPORT_ATTEMPTED = True
            return False
        except Exception as exc:
            _MCP_SDK_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"
            logger.warning("MCP SDK import failed (%s) -- retrying on next connect", _MCP_SDK_IMPORT_ERROR, exc_info=True)
            return False

        if ClientSession is None or ClientSession is _MCP_SDK_PROBED_SESSION:
            ClientSession = mcp_mod.ClientSession
            _MCP_SDK_PROBED_SESSION = ClientSession
        if StdioServerParameters is None:
            StdioServerParameters = mcp_mod.StdioServerParameters
        if stdio_client is None:
            stdio_client = stdio_mod.stdio_client
        if streamable_http_client is None:
            streamable_http_client = http_mod.streamable_http_client
        if sse_client is None:
            sse_client = sse_mod.sse_client
        LATEST_PROTOCOL_VERSION = getattr(types_mod, "LATEST_PROTOCOL_VERSION", LATEST_PROTOCOL_VERSION)
        LATEST_HANDSHAKE_VERSION = getattr(session_mod, "LATEST_HANDSHAKE_VERSION", LATEST_PROTOCOL_VERSION)
        _JSONRPC_METHOD_NOT_FOUND = getattr(types_mod, "METHOD_NOT_FOUND", _JSONRPC_METHOD_NOT_FOUND)
        for sym in _MCP_TYPE_EXPORTS:
            if hasattr(types_mod, sym):
                globals()[sym] = getattr(types_mod, sym)
        _MCP_SAMPLING_TYPES = _MCP_ELICITATION_TYPES = _MCP_NOTIFICATION_TYPES = True
        _MCP_SDK_IMPORT_ERROR = None
        _MCP_SDK_IMPORT_ATTEMPTED = True
        return True


def sdk_httpx():
    """Return the httpx module used by mcp 2.x (httpx2), falling back to httpx if absent."""
    global _SDK_HTTPX_MOD
    if _SDK_HTTPX_MOD is not None:
        return _SDK_HTTPX_MOD
    for name in ("httpx2", "httpx"):
        try:
            _SDK_HTTPX_MOD = importlib.import_module(name)
            return _SDK_HTTPX_MOD
        except ImportError:
            continue
    return None


async def _paginate_full_list(list_method, items_attr: str, server_name: str,
                              cache_meta_out: Optional[dict] = None, page_timeout: Optional[float] = None):
    """Drain a paginated ``list_*`` call by following ``nextCursor``; ``cache_meta_out`` gets the
    first page's SEP-2549 hints; ``page_timeout`` bounds each page request. Callers must hold the
    server's ``_rpc_lock``."""
    items: list = []
    cursor = None
    seen_cursors: set[str] = set()
    for _ in range(_MCP_LIST_MAX_PAGES):
        if not cursor:
            request = list_method()
        else:
            # mcp 2.0 takes params=PaginatedRequestParams, 1.x takes cursor=.
            import inspect

            try:
                signature = inspect.signature(list_method)
            except (TypeError, ValueError):
                accepts_params = True
            else:
                accepts_params = any(
                    p.kind == inspect.Parameter.VAR_KEYWORD
                    or (p.name == "params" and p.kind != inspect.Parameter.POSITIONAL_ONLY)
                    for p in signature.parameters.values()
                )
            if accepts_params:
                import mcp.types as _types
                _params_cls = getattr(_types, "PaginatedRequestParams", None)
                if _params_cls is not None:
                    request = list_method(params=_params_cls(cursor=cursor))
                else:
                    request = list_method(cursor=cursor)
            else:
                request = list_method(cursor=cursor)
        result = await (request if page_timeout is None else asyncio.wait_for(request, timeout=page_timeout))
        if cache_meta_out is not None and not items:
            for key, snake, camel in (("ttl_ms", "ttl_ms", "ttlMs"), ("cache_scope", "cache_scope", "cacheScope")):
                hint = mcp_field(result, snake, camel)
                if hint is not None:
                    cache_meta_out[key] = hint
        items.extend(getattr(result, items_attr, None) or [])
        cursor = mcp_field(result, "next_cursor", "nextCursor")
        if not isinstance(cursor, str) or not cursor:
            break
        # A cursor we already followed can only replay pages we have: without this a server that
        # echoes its cursor costs the full page cap of RPCs (and duplicate items) on every connect.
        if cursor in seen_cursors:
            logger.warning("MCP server '%s': %s pagination repeated cursor %r; stopping at %d items",
                           server_name, items_attr, cursor[:64], len(items))
            break
        seen_cursors.add(cursor)
    else:
        logger.warning("MCP server '%s': %s pagination exceeded %d pages; truncating at %d items",
                       server_name, items_attr, _MCP_LIST_MAX_PAGES, len(items))
    return items


