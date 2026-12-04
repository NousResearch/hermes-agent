from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass
from typing import Any, Iterable, Optional

import psutil

from hermes_constants import get_hermes_home
from agent.secret_scope import reset_secret_scope
from tools.mcp import config as _mcp_config
from tools.mcp import discovery as _discovery
from tools.mcp import errors as _errors
from tools.mcp import registration as _registration
from tools.mcp import sampling as _sampling
from tools.mcp import transport as _transport
from tools.mcp.auth.flows import contextvar_set
from tools.mcp.state import (
    _core,
    _get_lifecycle_seconds,
    _jittered,
    _resolve_tool_timeout,
    mcp_server_enabled,
)
from tools.mcp.errors import _is_method_not_found_error
from tools.mcp.liveness import liveness_for
from tools.mcp.auth import HermesTokenStorage, _oauth_interactive_enabled
from tools.mcp.schema import mcp_prefixed_tool_name

logger = logging.getLogger("tools.mcp.client")

_KEEPALIVE_RPC_TIMEOUT = 30.0


def _is_shutdown_scheduling_error(exc: BaseException) -> bool:
    """True when the transport could not even be *scheduled* because the interpreter / thread pool is
    being torn down — not evidence about MCP server health.

    Delegates to ``agent.interpreter_shutdown`` so both CPython message variants (``cannot schedule new
    futures after shutdown`` and ``... after interpreter shutdown``) plus ``sys.is_finalizing()`` are
    recognized here exactly as at the other covered sites (cron delivery, tool submission, conversation
    retry — the bug class behind #55924/#58720).
    """
    from agent.interpreter_shutdown import interpreter_shutting_down

    return interpreter_shutting_down(exc)


@dataclass
class _RetryBudget:
    initial_retries: int = 0
    backoff: float = 1.0


def _header_auth_park_key(identity: Optional[str], config: dict) -> str:
    return _registration._identity_digest([
        identity,
        _registration._auth_type(config),
        config.get("client_cert"),
        config.get("client_key"),
    ])


class MCPConnectionLifecycle:
    _REMOTE_REBIND_KEYS = ("url", "auth", "oauth", "headers", "transport", "client_cert", "client_key")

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
        async def _run():
            try:
                await self._refresh_tools()
            except Exception:
                logger.exception("MCP server '%s': dynamic tool refresh failed", self.name)

        task = asyncio.create_task(_run())
        self._pending_refresh_tasks.add(task)
        task.add_done_callback(self._pending_refresh_tasks.discard)
        return task

    def _make_logging_callback(self):
        async def _on_log(params):
            try:
                level = _core._MCP_LOG_LEVEL_MAP.get(str(getattr(params, "level", "info")).lower(), logging.INFO)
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
                if not (_core._MCP_NOTIFICATION_TYPES and isinstance(message, _core.ServerNotification)):
                    return
                # mcp 2.x uses a plain union instead of RootModel; unwrap .root only when present.
                payload = getattr(message, "root", message)
                if isinstance(payload, _core.ToolListChangedNotification):
                    logger.info("MCP server '%s': received tools/list_changed notification", self.name)
                    self._schedule_tools_refresh()
                    await asyncio.sleep(0)
                elif isinstance(payload, _core.PromptListChangedNotification):
                    logger.debug("MCP server '%s': prompts/list_changed (ignored)", self.name)
                elif isinstance(payload, _core.ResourceListChangedNotification):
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
            return
        async with self._refresh_lock:
            old_tool_names = set(self._registered_tool_names)
            async with self._rpc_lock:
                session = self.session
                gen = getattr(self, "_generation", 0)
                if session is None:
                    logger.debug("MCP server '%s': skipping dynamic tool refresh; session not connected", self.name)
                    return
                new_mcp_tools = await _core._paginate_full_list(session.list_tools, "tools", self.name)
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
        async def list_tools():
            await asyncio.wait_for(self.session.list_tools(), timeout=_KEEPALIVE_RPC_TIMEOUT)

        if not self._ping_unsupported:
            try:
                await asyncio.wait_for(self.session.send_ping(), timeout=_KEEPALIVE_RPC_TIMEOUT)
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
                elif isinstance(exc, (TimeoutError, asyncio.TimeoutError)) and self._advertises_tools():
                    try:
                        await list_tools()
                    except Exception:
                        logger.debug("MCP server '%s': fallback list_tools failed after ping timeout", self.name, exc_info=True)
                        raise exc from None
                    self._ping_unsupported = True
                    logger.info(
                        "MCP server '%s': ping timed out but list_tools succeeded; using 'list_tools' for keepalive.",
                        self.name,
                    )
                    return
                else:
                    raise
        await list_tools()

    def _mark_session_proven(self) -> None:
        if self._session_proven:
            return
        self._session_proven = True
        self._oauth_suppressed_for_revival = False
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
    async def _cancel_waiters(*tasks: asyncio.Task) -> None:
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
                _core._MIN_KEEPALIVE_INTERVAL,
                float(_core._DEFAULT_KEEPALIVE_INTERVAL if configured is None else configured),
            )
        proof_at = None
        if keepalive_interval is None and not self._session_proven:
            proof_at = time.monotonic() + _core._DEFAULT_KEEPALIVE_INTERVAL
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
                            await self._keepalive_probe()
                    except Exception as exc:
                        root = _errors._unwrap_exception_group(exc)
                        logger.warning(
                            "MCP server '%s' keepalive failed, triggering reconnect (state: connected → degraded): %s: %s",
                            self.name,
                            type(root).__name__,
                            root,
                            exc_info=True,
                        )
                        self.mark_suspect(f"keepalive failed: {type(root).__name__}: {root}")
                        self._reconnect_event.set()
                        break
                    self._mark_session_proven()
        finally:
            await self._cancel_waiters(*waiters)
        if self._shutdown_event.is_set():
            self._advance_generation()
            self._fail_inflight_calls("shutdown")
            return "shutdown"
        self._oauth_suppressed_for_revival = False
        self._advance_generation()
        self._fail_inflight_calls("reconnect")
        self._reconnect_event.clear()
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
        self._reconnect_event.clear()
        return "reconnect"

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
        self._deregister_tools()
        self._reconnect_event.clear()
        paused = False
        while True:
            outcome = await self._wait_for_reconnect_or_shutdown(
                timeout=None if quiet else self._next_park_probe_timeout()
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
            self._oauth_suppressed_for_revival = outcome == "self-probe"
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
        base = _core._PARKED_RETRY_INTERVAL
        if self._parked_probe_failures <= 0:
            return base
        return min(base * (2 ** self._parked_probe_failures), _core._PARKED_PROBE_BACKOFF_MAX)

    async def _prepare_run(self, config: dict) -> bool:
        self._config = config
        self.tool_timeout = _resolve_tool_timeout(config)
        self._auth_type = (config.get("auth") or "").lower().strip()
        self._single_instance = bool(config.get("single_instance"))
        self._idle_timeout_seconds = _get_lifecycle_seconds(config, "idle_timeout_seconds")
        self._max_lifetime_seconds = _get_lifecycle_seconds(config, "max_lifetime_seconds")
        _core._ensure_mcp_sdk()
        sampling_config = config.get("sampling", {})
        self._sampling = (
            _sampling.SamplingHandler(self.name, sampling_config)
            if sampling_config.get("enabled", True) and _core._MCP_SAMPLING_TYPES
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
            if elicitation_config.get("enabled", True) and _core._MCP_ELICITATION_TYPES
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
                    headers=dict(config.get("headers") or {}),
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

    def _refresh_remote_config(self, config: dict) -> dict:
        if not self._is_http():
            return config
        fresh = (_mcp_config._load_mcp_config() or {}).get(self.name)
        if not isinstance(fresh, dict) or "url" not in fresh or all(
            fresh.get(k) == config.get(k) for k in self._REMOTE_REBIND_KEYS
        ):
            return config
        logger.info(
            "MCP server '%s': definition changed in config.yaml (%s -> %s); rebuilding with the new one",
            self.name,
            config.get("url"),
            fresh.get("url"),
        )
        self._config = fresh
        self._auth_type = (fresh.get("auth") or "").lower().strip()
        self._sse_fallback = False
        return fresh

    async def _run_attempt(self, config: dict, run_transport) -> str:
        if getattr(self, "_oauth_suppressed_for_revival", False):
            with contextvar_set(_oauth_interactive_enabled, False):
                return await run_transport(config)
        return await run_transport(config)

    async def run(self, config: dict):
        if not await self._prepare_run(config):
            return
        self._reconnect_retries = 0
        budget = _RetryBudget()
        rebuild = False
        while True:
            try:
                if rebuild:
                    scope_token = await _discovery._install_owner_secret_scope()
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
                lifecycle_reason = await self._run_attempt(config, run_transport)
                if not await self._on_clean_return(lifecycle_reason, budget):
                    break
            except asyncio.CancelledError:
                self._advance_generation()
                self.session = None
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
            if self._reconnect_retries > _core._MAX_RECONNECT_RETRIES:
                self._log_park(
                    "MCP server '%s': %d consecutive reconnects without a healthy session (rapid-drop budget "
                    "exhausted), parking; will self-probe after %ds, backing off to 1h, until it recovers "
                    "(state: degraded → parked)",
                    self.name,
                    _core._MAX_RECONNECT_RETRIES,
                    _core._PARKED_RETRY_INTERVAL,
                )
                if not await self._park_and_rearm("from parked state", budget):
                    return False
        self._ready.clear()
        self.session = None
        return True

    async def _park_and_rearm(self, revival_reason: str, budget: _RetryBudget) -> bool:
        if await self._park(revival_reason):
            return False
        self._reconnect_retries, budget.backoff = _core._MAX_RECONNECT_RETRIES, 1.0
        return True

    async def _park_initial_failure(
        self, exc: Exception, revival_reason: str, budget: _RetryBudget, quiet: bool = False
    ) -> bool:
        self._publish_error(exc)
        if await self._park(revival_reason, quiet=quiet):
            return False
        budget.initial_retries, self._reconnect_retries = _core._MAX_INITIAL_CONNECT_RETRIES, 0
        budget.backoff = 1.0
        self._error = None
        self._ready.clear()
        return True

    async def _backoff_sleep(self, budget: _RetryBudget) -> None:
        await asyncio.sleep(_jittered(budget.backoff))
        budget.backoff = min(budget.backoff * 2, _core._MAX_BACKOFF_SECONDS)

    async def _on_transport_error(self, exc: Exception, budget: _RetryBudget) -> bool:
        root = _errors._unwrap_exception_group(exc)
        if _is_shutdown_scheduling_error(root):
            # The transport could not even be scheduled: the interpreter (or the pool backing the
            # reconnect) is being torn down. That is an EXIT signal, never a health signal — charging the
            # ladder here parked every managed server with a ``degraded → parked`` WARNING during one
            # gateway restart (7 servers × 5 futile retries each), which then reads as a real outage in
            # the error log. Mirrors the ``_shutdown_event`` branch below: log DEBUG and stop the loop.
            logger.debug(
                "MCP server '%s' disconnected during shutdown: %s: %s", self.name, type(root).__name__, root
            )
            return False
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
        if self._shutdown_event.is_set():
            logger.debug("MCP server '%s' disconnected during shutdown: %s: %s", self.name, type(root).__name__, root)
            return False
        if failure_class == "permanent":
            return await self._on_permanent_error(root, budget)
        self._reconnect_retries += 1
        if self._reconnect_retries > _core._MAX_RECONNECT_RETRIES:
            self._log_park(
                "MCP server '%s' failed after %d reconnection attempts, parking; will self-probe after %ds, "
                "backing off to 1h, until it recovers (state: degraded → parked): %s: %s",
                self.name,
                _core._MAX_RECONNECT_RETRIES,
                _core._PARKED_RETRY_INTERVAL,
                type(root).__name__,
                root,
            )
            return await self._park_and_rearm("from parked state", budget)
        logger.debug(
            "MCP server '%s' connection lost (attempt %d/%d), reconnecting in %.0fs: %s: %s",
            self.name,
            self._reconnect_retries,
            _core._MAX_RECONNECT_RETRIES,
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
        budget.initial_retries += 1
        if budget.initial_retries > _core._MAX_INITIAL_CONNECT_RETRIES:
            if self._single_instance and not self._is_http():
                logger.warning(
                    "MCP server '%s' failed initial connection after %d attempts and is marked single_instance; "
                    "another process likely holds its resource, parking quietly "
                    "(no self-probe; an explicit `hermes mcp` refresh or reconnect revives it): %s: %s",
                    self.name,
                    _core._MAX_INITIAL_CONNECT_RETRIES,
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
                _core._MAX_INITIAL_CONNECT_RETRIES,
                type(root).__name__,
                root,
            )
            return await self._park_initial_failure(exc, "after initial connection failures", budget)
        logger.debug(
            "MCP server '%s' initial connection failed (attempt %d/%d), retrying in %.0fs: %s: %s",
            self.name,
            budget.initial_retries,
            _core._MAX_INITIAL_CONNECT_RETRIES,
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
                _core._PARKED_RETRY_INTERVAL,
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
        if self._header_auth_park is None:
            return False
        scope_token = await _discovery._install_owner_secret_scope()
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
                self._task.cancel()
            raise
        if self._error:
            raise self._error

    async def shutdown(self):
        self._advance_generation()
        self._shutdown_event.set()
        self._reconnect_event.set()
        if self._task and not self._task.done():
            try:
                await asyncio.wait_for(self._task, timeout=10)
            except TimeoutError:
                logger.warning("MCP server '%s' shutdown timed out, cancelling task", self.name)
                self._task.cancel()
                try:
                    await self._task
                except asyncio.CancelledError:
                    pass
        if self._pending_refresh_tasks:
            for task in list(self._pending_refresh_tasks):
                task.cancel()
            await asyncio.gather(*self._pending_refresh_tasks, return_exceptions=True)
            self._pending_refresh_tasks.clear()
        self._deregister_tools()
        self.session = None

    def _deregister_tools(self) -> None:
        for tool_name in list(getattr(self, "_registered_tool_names", [])):
            _registration._deregister_mcp_tool_all_scopes(self, tool_name)
        self._registered_tool_names = []
