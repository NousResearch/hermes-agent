from __future__ import annotations

import asyncio
import contextvars
import json
import logging
import threading
from collections.abc import Coroutine, Mapping
from pathlib import Path
from typing import Any, Literal, TypeVar

from agent.memory_provider import spawn_context_thread
from hermes_constants import get_hermes_home, hermes_home_key
from tools.mcp.auth.coordinator import OAuthCoordinator
from tools.mcp.auth.store import CredentialStore, FileCredentialStore
from tools.mcp.connection import MCPConnection
from tools.mcp.costs import pending_charge
from tools.mcp.models import (
    AccessDecision,
    CallAuthRequired,
    CallCompleted,
    CallNotSent,
    CallOutcome,
    CallOutcomeUncertain,
    NoticeKind,
    ReconcileDiff,
    RuntimeNotice,
    ServerSpec,
    ServerStatus,
    ToolMeta,
    parse_server_spec,
)
from tools.mcp.policy import evaluate_tool_call, tool_allowed_by_filter

logger = logging.getLogger("tools.mcp.manager")

_T = TypeVar("_T")


class _ManagerLoop:
    def __init__(self, name: str) -> None:
        self._name = name
        self._lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None

    def _ensure(self) -> asyncio.AbstractEventLoop:
        with self._lock:
            if self._loop is not None and not self._loop.is_closed():
                return self._loop
            ready = threading.Event()
            created: list[asyncio.AbstractEventLoop] = []

            def _runner() -> None:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                created.append(loop)
                ready.set()
                try:
                    loop.run_forever()
                finally:
                    pending = [t for t in asyncio.all_tasks(loop) if not t.done()]
                    for task in pending:
                        task.cancel()
                    if pending:
                        loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
                    loop.close()

            self._thread = spawn_context_thread(target=_runner, name=f"mcp-mgr-{self._name}", daemon=True)
            self._thread.start()
            ready.wait(timeout=5.0)
            self._loop = created[0]
            return self._loop

    def run(self, coro: Coroutine[Any, Any, _T], *, timeout: float | None = None) -> _T:
        loop = self._ensure()
        ctx = contextvars.copy_context()

        async def _in_context() -> _T:
            return await coro

        fut = asyncio.run_coroutine_threadsafe(ctx.run(_in_context), loop)
        return fut.result(timeout=timeout)

    def stop(self) -> None:
        with self._lock:
            loop = self._loop
            thread = self._thread
            self._loop = None
            self._thread = None
        if loop is not None and not loop.is_closed():
            loop.call_soon_threadsafe(loop.stop)
        if thread is not None and thread.is_alive():
            thread.join(timeout=5.0)


class MCPManager:
    def __init__(
        self,
        hermes_home: Path,
        *,
        credentials: CredentialStore | None = None,
        default_auto_mode: str = "legacy",
    ) -> None:
        self.home = Path(hermes_home).resolve()
        self.credentials: CredentialStore = credentials or FileCredentialStore(self.home)
        self.auth = OAuthCoordinator(self.credentials)
        self._default_auto_mode = default_auto_mode

        self._lock = threading.RLock()
        self._loop = _ManagerLoop(self.home.name)
        self._specs_by_source: dict[str, dict[str, ServerSpec]] = {
            "plugin": {},
            "config": {},
            "session": {},
        }
        self._connections: dict[str, MCPConnection] = {}
        self._pending_notices: list[RuntimeNotice] = []

    def _effective_specs(self) -> dict[str, ServerSpec]:
        merged: dict[str, ServerSpec] = {}
        for source in ("plugin", "config", "session"):
            merged.update(self._specs_by_source[source])
        return merged

    def drain_notices(self) -> list[RuntimeNotice]:
        with self._lock:
            out = list(self._pending_notices)
            self._pending_notices.clear()
            return out

    def status(self, name: str | None = None) -> list[ServerStatus]:
        with self._lock:
            conns = list(self._connections.values())
        if name is not None:
            return [c.peek_status() for c in conns if c.spec.name == name]
        return [c.peek_status() for c in sorted(conns, key=lambda c: c.spec.name)]

    def list_tools(self, *, server_name: str | None = None, session_id: str | None = None) -> list[ToolMeta]:
        with self._lock:
            conns = list(self._connections.values())
        tools: list[ToolMeta] = []
        for conn in conns:
            spec = conn.spec
            if server_name is not None and spec.name != server_name:
                continue
            if spec.session_id is not None and spec.session_id != session_id:
                continue
            if not spec.view.enabled:
                continue
            for meta in conn.tools:
                if meta.is_utility or tool_allowed_by_filter(meta.raw_name, spec.view.tool_policy):
                    tools.append(meta)
        return tools

    def register_raw_configs(
        self,
        raw_servers: Mapping[str, Mapping[str, Any]],
        *,
        source: Literal["config", "plugin", "session"] = "config",
        session_id: str | None = None,
    ) -> ReconcileDiff:
        parsed: dict[str, ServerSpec] = {}
        for name, raw in raw_servers.items():
            try:
                parsed[name] = parse_server_spec(name, raw, source=source, session_id=session_id)
            except ValueError as exc:
                logger.warning("Skipping invalid MCP server '%s': %s", name, exc)
        return self.reconcile_source(parsed, source=source)

    def reconcile_source(
        self,
        specs: Mapping[str, ServerSpec],
        *,
        source: Literal["config", "plugin", "session"] = "config",
    ) -> ReconcileDiff:
        with self._lock:
            self._specs_by_source[source] = dict(specs)
            target = self._effective_specs()
        return self._loop.run(self._reconcile_async(target))

    def detach_session(self, session_id: str) -> ReconcileDiff:
        with self._lock:
            self._specs_by_source["session"] = {
                name: spec
                for name, spec in self._specs_by_source["session"].items()
                if spec.session_id != session_id
            }
            target = self._effective_specs()
        return self._loop.run(self._reconcile_async(target))

    async def _reconcile_async(self, target: Mapping[str, ServerSpec]) -> ReconcileDiff:
        wanted = {name: spec for name, spec in target.items() if spec.view.enabled}
        with self._lock:
            existing = dict(self._connections)

        to_remove = [name for name in existing if name not in wanted]
        to_add: list[ServerSpec] = []
        to_restart: list[ServerSpec] = []
        view_updated: list[str] = []
        unchanged: list[str] = []

        for name, spec in wanted.items():
            conn = existing.get(name)
            if conn is None:
                to_add.append(spec)
            elif conn.spec.identity != spec.identity:
                to_restart.append(spec)
            elif conn.spec.view != spec.view:
                conn.update_view(spec.view)
                view_updated.append(name)
            else:
                unchanged.append(name)

        stop_names = [*to_remove, *(s.name for s in to_restart)]
        if stop_names:
            await asyncio.gather(*(existing[n].stop() for n in stop_names), return_exceptions=True)
            with self._lock:
                for n in to_remove:
                    self._connections.pop(n, None)

        notices: list[RuntimeNotice] = []
        for name in sorted(to_remove):
            notices.append(
                RuntimeNotice(
                    key=f"mcp:{name}",
                    kind=NoticeKind.DISCONNECTED,
                    body=f"MCP server `{name}` was disconnected and its tools are no longer available.",
                )
            )

        start_specs = [*to_add, *to_restart]
        if start_specs:
            new_conns = [
                MCPConnection(
                    spec,
                    credentials=self.credentials,
                    default_auto_mode=self._default_auto_mode,
                )
                for spec in start_specs
            ]
            with self._lock:
                for conn in new_conns:
                    self._connections[conn.spec.name] = conn
            results = await asyncio.gather(*(conn.start() for conn in new_conns), return_exceptions=True)
            for conn, ok in zip(new_conns, results):
                st = conn.peek_status()
                if ok is True and st.connected:
                    notices.append(
                        RuntimeNotice(
                            key=f"mcp:{conn.spec.name}",
                            kind=NoticeKind.CONNECTED,
                            body=(
                                f"MCP server `{conn.spec.name}` connected with {st.tool_count} tool(s). "
                                "Use `tool_search` to discover and call them."
                            ),
                        )
                    )
                elif st.auth_required:
                    notices.append(
                        RuntimeNotice(
                            key=f"mcp:{conn.spec.name}",
                            kind=NoticeKind.AUTH_REQUIRED,
                            body=f"MCP server `{conn.spec.name}` requires authentication (`hermes mcp login {conn.spec.name}`).",
                        )
                    )
                else:
                    notices.append(
                        RuntimeNotice(
                            key=f"mcp:{conn.spec.name}",
                            kind=NoticeKind.FAILED,
                            body=f"MCP server `{conn.spec.name}` failed to connect: {st.last_error or 'unknown error'}",
                            trust="untrusted",
                        )
                    )

        if notices:
            with self._lock:
                self._pending_notices.extend(notices)

        return ReconcileDiff(
            added=tuple(sorted(s.name for s in to_add)),
            restarted=tuple(sorted(s.name for s in to_restart)),
            view_updated=tuple(sorted(view_updated)),
            removed=tuple(sorted(to_remove)),
            unchanged=tuple(sorted(unchanged)),
            notices=tuple(notices),
        )

    def call_tool(
        self,
        server_name: str,
        raw_name: str,
        arguments: dict[str, Any],
        *,
        session_key: str | None = None,
    ) -> CallOutcome:
        with self._lock:
            conn = self._connections.get(server_name)
        if conn is None:
            return CallNotSent(reason=f"MCP server '{server_name}' is not connected", code="unknown_server")

        tool = next((t for t in conn.tools if t.raw_name == raw_name), None)
        if tool is None:
            return CallNotSent(reason=f"MCP tool '{raw_name}' not found on '{server_name}'", code="unknown_tool")

        verdict = evaluate_tool_call(conn.spec, tool)
        if verdict.decision is AccessDecision.DENY:
            return CallNotSent(reason=verdict.reason or "denied by policy", code="policy_denied")

        charge = pending_charge(
            (str(self.home), server_name),
            server_name,
            raw_name,
            session_key,
        )
        booked = False
        if charge is not None:
            booked = charge.book()
            if not booked:
                return CallNotSent(reason=f"spend limit reached for MCP server '{server_name}'", code="spend_limit")

        outcome = self._loop.run(
            conn.call_tool(
                raw_name,
                arguments,
                retry_safe=verdict.retry_safe,
                timeout_s=conn.spec.view.timeout_s,
            )
        )
        if booked and charge is not None and isinstance(outcome, (CallNotSent, CallAuthRequired)):
            charge.refund()
        return outcome

    def call_tool_json(
        self,
        server_name: str,
        raw_name: str,
        arguments: dict[str, Any],
        *,
        session_key: str | None = None,
    ) -> str:
        outcome = self.call_tool(server_name, raw_name, arguments, session_key=session_key)
        if isinstance(outcome, CallCompleted):
            return json.dumps({"error": outcome.text}) if outcome.is_error else json.dumps({"result": outcome.text})
        if isinstance(outcome, CallAuthRequired):
            return json.dumps(
                {
                    "error": f"MCP server '{outcome.server_name}' requires authentication",
                    "auth_required": True,
                    "challenge": outcome.challenge,
                }
            )
        if isinstance(outcome, CallOutcomeUncertain):
            return json.dumps({"error": outcome.reason, "outcome_uncertain": True})
        return json.dumps({"error": outcome.reason, "code": outcome.code})

    def shutdown(self, *, names: set[str] | None = None) -> None:
        with self._lock:
            if names is None:
                targets = list(self._connections.values())
                self._connections.clear()
                for src in self._specs_by_source:
                    self._specs_by_source[src].clear()
            else:
                targets = [self._connections.pop(n) for n in list(names) if n in self._connections]
                for src in self._specs_by_source:
                    for n in names:
                        self._specs_by_source[src].pop(n, None)

        if targets:
            async def _stop_all() -> None:
                await asyncio.gather(*(c.stop() for c in targets), return_exceptions=True)

            try:
                self._loop.run(_stop_all(), timeout=10.0)
            except Exception as exc:
                logger.warning("MCPManager shutdown error for %s: %s", self.home, exc, exc_info=True)

        if names is None:
            self.auth.reset_for_loop_shutdown()
            self._loop.stop()


_MANAGERS_LOCK = threading.Lock()
_MANAGERS: dict[str, MCPManager] = {}


def get_manager(hermes_home: Path | None = None, *, default_auto_mode: str = "legacy") -> MCPManager:
    home = Path(hermes_home).resolve() if hermes_home is not None else get_hermes_home().resolve()
    key = str(home) if hermes_home is not None else hermes_home_key()
    with _MANAGERS_LOCK:
        mgr = _MANAGERS.get(key)
        if mgr is None:
            mgr = MCPManager(home, default_auto_mode=default_auto_mode)
            _MANAGERS[key] = mgr
        return mgr


def shutdown_all_managers() -> None:
    with _MANAGERS_LOCK:
        managers = list(_MANAGERS.values())
        _MANAGERS.clear()
    for mgr in managers:
        mgr.shutdown()
