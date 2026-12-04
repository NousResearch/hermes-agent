"""MCP connection engine: lazy SDK v2 loader, ``MCPServerTask``, and reconnect lifecycle."""

from __future__ import annotations

import asyncio
import contextvars
import importlib
import importlib.util
import inspect
import json
import logging
import os
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Set

import psutil

from agent.secret_scope import reset_secret_scope
from hermes_constants import get_hermes_home
from tools.mcp import elicitation as _sampling
from tools.mcp import errors as _errors
from tools.mcp import handlers as _registration
from tools.mcp import models as _models
from tools.mcp import transport as _mcp_config
from tools.mcp import transport as _transport
from tools.mcp.auth import HermesTokenStorage, _oauth_interactive_enabled
from tools.mcp.auth.flows import contextvar_set
from tools.mcp.elicitation import ElicitationHandler, SamplingHandler
from tools.mcp.errors import _is_method_not_found_error, liveness_for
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
    _STDIO_RESPAWN_WAIT_SEC,
    _get_lifecycle_seconds,
    _jittered,
    _resolve_tool_timeout,
    get_runtime_store,
    mcp_field,
    mcp_server_enabled,
)
from tools.mcp.schema import mcp_prefixed_tool_name
from tools.mcp.transport import MCPServerTransportMixin, _npx_cached_bin, _packaged_npx_entry

logger = logging.getLogger("tools.mcp.client")
_store = get_runtime_store()


_KEEPALIVE_RPC_TIMEOUT = 30.0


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
            return
        async with self._refresh_lock:
            old_tool_names = set(self._registered_tool_names)
            async with self._rpc_lock:
                session = self.session
                gen = getattr(self, "_generation", 0)
                if session is None:
                    logger.debug("MCP server '%s': skipping dynamic tool refresh; session not connected", self.name)
                    return
                new_mcp_tools = await _paginate_full_list(session.list_tools, "tools", self.name)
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
        from tools.mcp import manager as _manager  # health: allow PLC0415 -- avoid connection<->manager cycle
        if not await self._prepare_run(config):
            return
        self._reconnect_retries = 0
        budget = _RetryBudget()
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
        budget.backoff = 1.0
        self._error = None
        self._ready.clear()
        return True

    async def _backoff_sleep(self, budget: _RetryBudget) -> None:
        await asyncio.sleep(_jittered(budget.backoff))
        budget.backoff = min(budget.backoff * 2, _models._MAX_BACKOFF_SECONDS)

    async def _on_transport_error(self, exc: Exception, budget: _RetryBudget) -> bool:
        root = _errors._unwrap_exception_group(exc)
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


_OSV_MALWARE_CHECK_TIMEOUT_S = 12.0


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


# ---- Optional MCP SDK: availability probe now, symbol import on first use ----

_MCP_AVAILABLE = _MCP_HTTP_AVAILABLE = _MCP_NEW_HTTP = _MCP_LEGACY_HTTP = False
_MCP_SAMPLING_TYPES = _MCP_NOTIFICATION_TYPES = _MCP_ELICITATION_TYPES = False
_MCP_MESSAGE_HANDLER_SUPPORTED = _MCP_LOGGING_CALLBACK_SUPPORTED = False
sse_client = None
# Fallback for SDKs without LATEST_PROTOCOL_VERSION (Streamable HTTP arrived with 2025-03-26).
LATEST_PROTOCOL_VERSION = "2025-03-26"
# Newest revision ``ClientSession.initialize()`` speaks; from 2026-07-28 the handshake is a
# per-request envelope so this can be OLDER than LATEST_PROTOCOL_VERSION, and the
# MCP-Protocol-Version header must be seeded from THIS one.
LATEST_HANDSHAKE_VERSION = LATEST_PROTOCOL_VERSION

# Importing ``mcp`` costs ~260ms, so it is deferred to first use (_ensure_mcp_sdk); availability
# is decided now via find_spec so every ``if not _MCP_AVAILABLE`` gate / patch / skipif holds.
try:
    _MCP_AVAILABLE = importlib.util.find_spec("mcp") is not None
except Exception:
    _MCP_AVAILABLE = False
if not _MCP_AVAILABLE:
    logger.debug("mcp package not installed -- MCP tool support disabled")

ClientSession: Any = None
# True once the probe settled: every SDK import either loaded or is genuinely absent from this
# SDK build. A transient failure (a concurrent import's _DeadlockError, a partially initialized
# module, a dependency mid-swap during an update) leaves it False so the next call probes again.
_MCP_SDK_IMPORT_ATTEMPTED = False
_MCP_SDK_IMPORT_LOCK = threading.Lock()
# The ClientSession the probe itself published; any other non-None value is a pre-installed mock.
_MCP_SDK_PROBED_SESSION: Any = None
# Why the HTTP transport did not load (shown in the "requires HTTP transport" error); None if it did.
_MCP_HTTP_IMPORT_ERROR: Optional[str] = None
# Why the core SDK import failed on the last probe (shown in connect errors); None if it loaded.
_MCP_SDK_IMPORT_ERROR: Optional[str] = None
# CPython raises this (a RuntimeError, not an ImportError) when two threads import modules of a
# circular package such as ``mcp.client`` at once. It clears once the other thread finishes, so
# the probe retries it in place a few times before treating the import as failed for this call.
_DeadlockError = getattr(getattr(importlib, "_bootstrap", None), "_DeadlockError", RuntimeError)
_SDK_DEADLOCK_RETRIES, _SDK_DEADLOCK_RETRY_DELAY = 5, 0.02

# Optional SDK type families (module, names, debug message when absent), bound in this order to
# _MCP_SAMPLING_TYPES / _MCP_ELICITATION_TYPES / _MCP_NOTIFICATION_TYPES; an older SDK only
# loses that feature, not MCP.
_OPTIONAL_TYPE_FAMILIES = (
    ("mcp.types", ("CreateMessageResult", "CreateMessageResultWithTools", "ErrorData", "SamplingCapability",
                   "SamplingToolsCapability", "TextContent", "ToolUseContent"),
     "MCP sampling types not available -- sampling disabled"),
    ("mcp.types", ("ElicitRequestParams", "ElicitResult"),
     "MCP elicitation types not available -- elicitation disabled"),
    ("mcp.types", ("ServerNotification", "ToolListChangedNotification", "PromptListChangedNotification",
                   "ResourceListChangedNotification"),
     "MCP notification types not available -- dynamic tool discovery disabled"),
)
# Bound by _ensure_mcp_sdk(); module __getattr__ (PEP 562) imports the SDK on first external
# access so mock.patch("tools.mcp.client.stdio_client") sees a real original, never clobbered.
_MCP_SDK_LAZY_SYMBOLS = frozenset(
    {"StdioServerParameters", "stdio_client", "streamablehttp_client", "streamable_http_client"}
    | {n for _mod, names, _msg in _OPTIONAL_TYPE_FAMILIES for n in names})


def __getattr__(name: str):
    if name in _MCP_SDK_LAZY_SYMBOLS:
        _ensure_mcp_sdk()
        try:
            return globals()[name]
        except KeyError:
            pass  # SDK missing or symbol absent on this SDK build
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _load_sdk_names(module: str, names: tuple) -> tuple[Optional[dict], Optional[BaseException], bool]:
    """``(values, None, _)`` for ``names`` from SDK ``module``, else ``(None, error, definitive)``.
    ``definitive`` means this SDK build lacks the module or name (safe to remember); anything
    else -- a dependency missing mid-update, a partially initialized module -- is retried by the
    next probe. Nothing is published: the probe binds every value at once after its flags, so a
    concurrent caller never observes a half-probed SDK. A racing import's ``_DeadlockError`` is
    retried briefly in place, since it clears as soon as the other thread finishes the module."""
    for attempt in range(_SDK_DEADLOCK_RETRIES + 1):
        partial = None  # stays None when the import itself raised
        try:
            mod = importlib.import_module(module)
            # Read before the lookups: a module still initializing may not have bound the name yet,
            # and the other thread can finish it before the failure is classified.
            partial = bool(getattr(getattr(mod, "__spec__", None), "_initializing", False))
            return {n: getattr(mod, n) for n in names}, None, True
        except _DeadlockError as exc:
            if attempt == _SDK_DEADLOCK_RETRIES:
                return None, exc, False
            time.sleep(_SDK_DEADLOCK_RETRY_DELAY * (attempt + 1))
        except ModuleNotFoundError as exc:
            missing = exc.name
            return None, exc, missing is not None and (module == missing or module.startswith(missing + "."))
        except AttributeError as exc:  # definitive only for a name missing from a finished module
            return None, exc, partial is False
        except ImportError as exc:  # partially initialized module / broken dependency: transient
            return None, exc, False
    return None, None, False  # pragma: no cover — the loop always returns


def _describe_import_error(exc: Optional[BaseException]) -> Optional[str]:
    return f"{type(exc).__name__}: {exc}" if exc is not None else None


def _ensure_mcp_sdk() -> bool:
    """Import the optional ``mcp`` SDK on first use; return availability. Thread-safe: callers
    block on the lock until the holder has published every flag. A transient import failure is
    reported for that call and retried on the next one; only a definitive outcome is remembered.
    Honors a test-patched ``_MCP_AVAILABLE=False`` (no import) and pre-installed mocks (a
    ``ClientSession`` the probe did not bind means no re-import)."""
    global _MCP_SDK_IMPORT_ATTEMPTED, _MCP_AVAILABLE, _MCP_HTTP_AVAILABLE, _MCP_NEW_HTTP, _MCP_LEGACY_HTTP
    global _MCP_SAMPLING_TYPES, _MCP_NOTIFICATION_TYPES, _MCP_ELICITATION_TYPES, sse_client
    global _MCP_MESSAGE_HANDLER_SUPPORTED, _MCP_LOGGING_CALLBACK_SUPPORTED, LATEST_HANDSHAKE_VERSION
    global _JSONRPC_METHOD_NOT_FOUND, _MCP_SDK_PROBED_SESSION, _MCP_HTTP_IMPORT_ERROR, _MCP_SDK_IMPORT_ERROR
    if not _MCP_AVAILABLE:
        return False
    if _MCP_SDK_IMPORT_ATTEMPTED or (ClientSession is not None and ClientSession is not _MCP_SDK_PROBED_SESSION):
        return _MCP_AVAILABLE
    with _MCP_SDK_IMPORT_LOCK:
        if _MCP_SDK_IMPORT_ATTEMPTED or (ClientSession is not None and ClientSession is not _MCP_SDK_PROBED_SESSION):
            return _MCP_AVAILABLE
        # A re-probe (an earlier pass was unsettled) only ever upgrades: a value a previous pass
        # bound stays bound even if this pass's import of it fails transiently.
        reprobe = ClientSession is not None
        settled = True
        bound: dict = {}
        errors: dict = {}

        def load(module: str, names: tuple, missing_msg: Optional[str] = None) -> bool:
            nonlocal settled
            values, exc, definitive = _load_sdk_names(module, names)
            if values is not None:
                bound.update(values)
                return True
            errors.setdefault(module, exc)
            if not definitive:
                settled = False
                logger.debug("MCP SDK import of %s failed transiently (%s) -- will retry",
                             module, _describe_import_error(exc))
            elif missing_msg:
                logger.debug(missing_msg)
            return False

        if not (load("mcp", ("ClientSession", "StdioServerParameters"))
                and load("mcp.client.stdio", ("stdio_client",))):
            if reprobe:
                return True  # an earlier pass already bound a working core SDK
            _MCP_SDK_IMPORT_ERROR = _describe_import_error(errors.get("mcp") or errors.get("mcp.client.stdio"))
            if settled:
                logger.debug("mcp package not installed -- MCP tool support disabled")
                _MCP_AVAILABLE = False
                _MCP_SDK_IMPORT_ATTEMPTED = True
            else:
                logger.warning("MCP SDK import failed (%s) -- MCP servers are unavailable until it "
                               "imports; retrying on the next connect", _MCP_SDK_IMPORT_ERROR)
            return False
        # mcp >= 1.24 ships streamable_http_client; 2.0 dropped the deprecated
        # streamablehttp_client alias. Either one gives HTTP.
        new_http = load("mcp.client.streamable_http", ("streamable_http_client",)) or (reprobe and _MCP_NEW_HTTP)
        legacy_http = (load("mcp.client.streamable_http", ("streamablehttp_client",))
                       or (reprobe and _MCP_LEGACY_HTTP))
        http_error = None
        if not (new_http or legacy_http):
            http_error = (_describe_import_error(errors.get("mcp.client.streamable_http"))
                          or "the SDK exports no streamable HTTP client")
        load("mcp.types", ("LATEST_PROTOCOL_VERSION",),
             "mcp.types.LATEST_PROTOCOL_VERSION not available -- using fallback protocol version")
        has_handshake = load("mcp.client.session", ("LATEST_HANDSHAKE_VERSION",))
        has_sse = load("mcp.client.sse", ("sse_client",),
                       "mcp.client.sse.sse_client not available -- SSE transport disabled")
        type_families = [load(*family) or (reprobe and bool(previous)) for family, previous in
                         zip(_OPTIONAL_TYPE_FAMILIES,
                             (_MCP_SAMPLING_TYPES, _MCP_ELICITATION_TYPES, _MCP_NOTIFICATION_TYPES))]
        values, _exc, _definitive = _load_sdk_names("mcp.types", ("METHOD_NOT_FOUND",))

        # Publish: flags first, then symbols, ClientSession last (it gates the mock fast path).
        _MCP_NEW_HTTP, _MCP_LEGACY_HTTP = new_http, legacy_http
        _MCP_HTTP_AVAILABLE, _MCP_HTTP_IMPORT_ERROR = new_http or legacy_http, http_error
        _MCP_SAMPLING_TYPES, _MCP_ELICITATION_TYPES, _MCP_NOTIFICATION_TYPES = type_families
        _MCP_SDK_IMPORT_ERROR = None
        if values is not None:
            _JSONRPC_METHOD_NOT_FOUND = values["METHOD_NOT_FOUND"]
        session = bound.pop("ClientSession")
        globals().update(bound)
        if not has_handshake and not reprobe:
            # Pre-2.x SDKs: newest revision IS the handshake revision.
            LATEST_HANDSHAKE_VERSION = LATEST_PROTOCOL_VERSION
        if not has_sse and not reprobe:
            sse_client = None
        _MCP_SDK_PROBED_SESSION = session
        globals()["ClientSession"] = session
        _MCP_MESSAGE_HANDLER_SUPPORTED = _client_session_accepts("message_handler")
        if not _MCP_MESSAGE_HANDLER_SUPPORTED:
            logger.debug("MCP SDK does not support message_handler -- dynamic tool discovery disabled")
        _MCP_LOGGING_CALLBACK_SUPPORTED = _client_session_accepts("logging_callback")
        _MCP_SDK_IMPORT_ATTEMPTED = settled
        return True


_SDK_HTTPX_MOD = None


def sdk_httpx():
    """The httpx module the *installed* MCP SDK is built against (mcp 2.0 moved to ``httpx2``).
    Every object crossing the SDK boundary (AsyncClient, OAuth Request, exception classes) must
    come from the module the SDK itself imports or it fails at the transport layer. Resolved
    from the SDK's transport module, else the newest present; ``None`` if neither imports."""
    global _SDK_HTTPX_MOD
    if _SDK_HTTPX_MOD is not None:
        return _SDK_HTTPX_MOD
    try:
        _transport = importlib.import_module("mcp.client.streamable_http")
        found = getattr(_transport, "httpx2", None) or getattr(_transport, "httpx", None)
    except (ImportError, _DeadlockError):  # absent transport, or a racing import (a RuntimeError)
        found = None
    if found is not None:
        _SDK_HTTPX_MOD = found  # only the SDK's own answer is cached
        return found
    # Fallback: not cached, so the SDK's own module wins once its transport imports.
    for fallback in ("httpx2", "httpx"):
        try:
            return importlib.import_module(fallback)
        except ImportError:
            pass
    return None


def _client_session_accepts(kwarg: str) -> bool:
    """Whether this SDK's ``ClientSession.__init__`` takes ``kwarg`` (older SDKs lack
    ``message_handler`` and ``logging_callback``)."""
    if not _MCP_AVAILABLE:
        return False
    try:
        return kwarg in inspect.signature(ClientSession).parameters
    except (TypeError, ValueError):
        return False


# MCP logging levels (RFC 5424 syslog severities) -> Python logging levels.
# Port of anomalyco/opencode#34529's serverLog mapping.

# ---- Reconnect / keepalive tuning ----

# Parked servers (tools deregistered) self-probe on this cadence: nothing else can revive them.
# Cap for the parked self-probe backoff: each consecutive still-failed probe doubles the wait from
# _PARKED_RETRY_INTERVAL up to this ceiling, so a server whose failure is provably persistent (a
# duplicate stdio instance holding a single-writer lock) stops re-spawning a doomed child forever.
# Bounded wait for a respawned stdio child when a call finds it dead (gateway restarts kill
# every MCP child); bounded so a broken server still parks via run()'s rapid-drop budget.
# Remote clients MUST ping faster than the server's idle-session TTL (short-TTL servers need a
# smaller configured ``keepalive_interval``); stdio only opts in explicitly because local pipes
# have no remote session TTL. The floor stops a tiny interval busy-looping.
# One bounded cancellation cycle at final shutdown so resistant tasks cannot hang exit.
# JSON-RPC 2.0 "method not found" (server without optional ``ping``); _ensure_mcp_sdk()
# overrides it from mcp.types once loaded.
# nextCursor pagination cap so a forever-cursor cannot spin discovery (50 pages = thousands).


async def _paginate_full_list(list_method, items_attr: str, server_name: str,
                              cache_meta_out: Optional[dict] = None):
    """Drain a paginated ``list_*`` call by following ``nextCursor``; ``cache_meta_out`` gets the
    first page's SEP-2549 hints. Callers must hold the server's ``_rpc_lock``."""
    items: list = []
    cursor = None
    for _ in range(_MCP_LIST_MAX_PAGES):
        if not cursor:
            result = await list_method()
        else:
            # mcp 2.0 takes params=PaginatedRequestParams, 1.x takes cursor=.
            # Inspect before awaiting: an internal TypeError is not a signature mismatch.
            import inspect

            try:
                signature = inspect.signature(list_method)
            except (TypeError, ValueError):
                accepts_params = True  # Opaque callables use the current SDK convention.
            else:
                accepts_params = any(
                    p.kind == inspect.Parameter.VAR_KEYWORD
                    or (p.name == "params" and p.kind != inspect.Parameter.POSITIONAL_ONLY)
                    for p in signature.parameters.values()
                )
            if accepts_params:
                import mcp.types as _types  # late: keeps the SDK import lazy
                _params_cls = getattr(_types, "PaginatedRequestParams", None)
                if _params_cls is not None:
                    result = await list_method(params=_params_cls(cursor=cursor))
                else:
                    result = await list_method(cursor=cursor)
            else:
                result = await list_method(cursor=cursor)
        if cache_meta_out is not None and not items:
            for key, snake, camel in (("ttl_ms", "ttl_ms", "ttlMs"), ("cache_scope", "cache_scope", "cacheScope")):
                hint = mcp_field(result, snake, camel)
                if hint is not None:
                    cache_meta_out[key] = hint
        items.extend(getattr(result, items_attr, None) or [])
        cursor = mcp_field(result, "next_cursor", "nextCursor")
        # Cursor is an opaque string; anything else (incl. mocks) = last page.
        if not isinstance(cursor, str) or not cursor:
            break
    else:
        logger.warning("MCP server '%s': %s pagination exceeded %d pages; truncating at %d items",
                       server_name, items_attr, _MCP_LIST_MAX_PAGES, len(items))
    return items


# ---- Server task -- each MCP server lives in one long-lived asyncio Task ----

class MCPServerTask(MCPConnectionLifecycle, MCPServerTransportMixin):
    def __init__(self, name: str):
        self.name = name
        self._generation: int = 0
        self._oauth_suppressed_for_revival: bool = False
        self.session: Optional[Any] = None
        self.tool_timeout: float = _DEFAULT_TOOL_TIMEOUT
        self._task: Optional[asyncio.Task] = None
        self._ready = asyncio.Event()
        self._shutdown_event = asyncio.Event()
        # Set -> _run_http/_run_stdio exit cleanly and run() re-enters the transport.
        self._reconnect_event = asyncio.Event()
        self._tools: list = []
        self._registered_tool_names: list[str] = []
        self._config: dict = {}
        self._error: Optional[Exception] = None
        self._sampling: Optional[SamplingHandler] = None
        self._elicitation: Optional[ElicitationHandler] = None
        self._reconnect_retries: int = 0
        # Rapid-drop budget: a session is UNPROVEN until it survives a keepalive interval or a
        # successful call; only a proven session clears the budget, so a post-handshake flapper
        # still parks.
        # Rapid-drop budget (#62212): a freshly (re)established session is UNPROVEN until it demonstrates
        # real health — it survived at least one full keepalive interval (keepalive success path) or served
        # at least one successful tool call. Only a proven session clears the reconnect budget; a transport
        # that flaps right after the handshake keeps getting charged and still reaches the park instead of
        # hot-cycling respawns forever.
        self._session_proven: bool = False
        # Never cleared (unlike _ready): separates first-connect from reconnect failures.
        self._ever_connected: bool = False
        # Latched when the Streamable HTTP -> SSE fallback connects: reconnects reuse SSE directly.
        self._sse_fallback: bool = False
        # Status/URL/body of the last HTTP rejection the Streamable HTTP client saw; names the real
        # cause when the SDK reports only ``Server returned an error response``.
        self._http_rejection: dict = {}
        # True from park until proven healthy again; logs the revival once.
        self._was_parked: bool = False
        # Why the server is parked (the revival_reason handed to _park), None once healthy again.
        # Lets cron preflight tell a network-blip park (recovering) from a permanent-error park
        # (revoked credentials, dead endpoint) that must not run the job tool-less forever.
        self._park_reason: Optional[str] = None
        self._last_park_line: Optional[str] = None  # last park WARNING text; identical re-parks log at DEBUG
        # (token storage, credential stamp) while parked on an OAuth failure; see _arm_auth_park.
        self._auth_park: Optional[tuple] = None
        # Digest of the connection inputs (URL, headers, auth mode, client certificate) a header-authenticated
        # HTTP server got 401/403 with; while set,
        # unattended park wakes are skipped as long as the inputs on disk are unchanged (see _arm_header_auth_park).
        self._header_auth_park: Optional[str] = None
        self._sends_header_credentials = False  # whether the current HTTP attempt carries configured headers
        # Digest of the resolved inputs the transport last connected with; a cross-profile adopter
        # must resolve the same digest in its own scope. None until the transport publishes it.
        self._resolved_identity: Optional[str] = None
        # True when this stdio server must have exactly ONE live child system-wide (a single-writer
        # datastore). A non-owner that finds the resource taken parks quietly instead of self-probing.
        self._single_instance: bool = False
        # Consecutive park revivals that came back still-broken; drives the parked-probe backoff.
        self._parked_probe_failures: int = 0
        # True while parked with no timed self-probe (single_instance conflict).
        self._park_quiet: bool = False
        # In-flight RPC tasks so a deliberate teardown fails them fast; _reconnecting is True
        # during that teardown so _track_inflight_rpc turns the cancel into a retryable error.
        # In-flight RPC bookkeeping (#48069 salvage): user-visible requests registered while running so a
        # reconnect/shutdown teardown can fail them fast instead of orphaning them on a dying transport.
        self._inflight_tasks: set = set()
        self._teardown_reasons: dict = {}
        self._reconnecting: bool = False
        # Latched by races (teardown-vs-keepalive, auth-lock corruption).
        # See #77765, #81051, #84132.
        self._suspect_reason: Optional[str] = None
        # Teardown that failed in-flight calls => next reconnect is RACE RECOVERY, not a
        # budget charge.
        self._teardown_race: bool = False
        # One-time grace: auth/permanent failure on a PROVEN session gets one suspect+reconnect
        # cycle before parking.
        self._permanent_grace_used: bool = False
        # Children of the current stdio transport: in-flight calls fail FAST when one dies.
        # PIDs of the stdio subprocess spawned for the current transport (captured in _run_stdio). Used to
        # fail in-flight calls FAST when the child dies instead of waiting out the full tool timeout
        # (#81995).
        self._stdio_child_pids: set[int] = set()
        self._auth_type: str = ""
        self._refresh_lock = asyncio.Lock()
        # A stdio session is one JSON-RPC stream (a concurrent list_tools can wedge a tool
        # call): serialize client-initiated RPCs per server (HTTP too, for ordering).
        self._rpc_lock = asyncio.Lock()
        self._pending_refresh_tasks: set[asyncio.Task] = set()
        # contextvars snapshot inside session.call_tool(): the SDK runs elicitation/create on a
        # task that does not inherit HERMES_SESSION_PLATFORM, so the callback replays this.
        self._pending_call_context: Optional[contextvars.Context] = None
        # Same-call threading.local prompt callbacks (approval/sudo/vault) for the elicitation
        # consent hop — asyncio.to_thread carries neither contextvars nor thread locals.
        self._pending_call_callbacks: tuple = ()
        self._lifecycle_started_at = self._last_tool_call_at = time.monotonic()
        self._idle_timeout_seconds = self._max_lifetime_seconds = self._recycled_reason = None
        # Handshake InitializeResult: the server's REAL advertised capabilities.
        # Captures the ``InitializeResult`` returned by ``await session.initialize()`` so downstream code
        # can inspect the server's real advertised capabilities (``.capabilities.resources``,
        # ``.capabilities.prompts``) instead of assuming every ``ClientSession`` method attribute
        # corresponds to a supported server method. See #18051.
        self.initialize_result: Optional[Any] = None
        # SEP-2549 cache hints from the last tools/list (ttl_ms, cache_scope).
        self._list_cache_meta: dict = {}
        # Latched when ``ping`` returns -32601; keepalives then use list_tools. Reset per connect.
        self._ping_unsupported: bool = False

    # Content types a real Streamable-HTTP endpoint may return on the initial POST/GET;
    # anything else on a 2xx means the URL is not an MCP endpoint.
    _MCP_CONTENT_TYPES = ("application/json", "text/event-stream")


