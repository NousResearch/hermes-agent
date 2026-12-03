from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Awaitable, Callable
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import replace
from typing import Any

import httpx2
from mcp import types as mcp_types
from mcp.client import CacheConfig, Client
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.client.streamable_http import create_mcp_http_client, streamable_http_client

from agent.proxy_bypass import is_loopback_host, should_bypass_proxy
from terminal_backends.local import build_subprocess_env
from tools.mcp.auth.store import CredentialStore
from tools.mcp.content import (
    _cache_mcp_audio_block,
    _cache_mcp_image_block,
    _render_mcp_resource_block,
    _truncate_mcp_text_result,
)
from tools.mcp.errors import _is_auth_error
from tools.mcp.models import (
    CallAuthRequired,
    CallCompleted,
    CallNotSent,
    CallOutcome,
    CallOutcomeUncertain,
    CircuitPhase,
    ConnectionState,
    ServerSpec,
    ServerStatus,
    TimeoutPolicy,
    ToolAnnotations,
    ToolMeta,
    ViewPolicy,
)
from tools.mcp.schema import MCP_TOOL_NAME_PREFIX, sanitize_mcp_name_component

logger = logging.getLogger("tools.mcp.connection")


def _extract_annotations(raw_tool: Any) -> ToolAnnotations:
    ann = getattr(raw_tool, "annotations", None)
    if ann is None:
        return ToolAnnotations()
    if isinstance(ann, dict):
        return ToolAnnotations(
            read_only_hint=ann.get("readOnlyHint", ann.get("read_only_hint")),
            destructive_hint=ann.get("destructiveHint", ann.get("destructive_hint")),
            idempotent_hint=ann.get("idempotentHint", ann.get("idempotent_hint")),
            open_world_hint=ann.get("openWorldHint", ann.get("open_world_hint")),
            title=ann.get("title"),
        )
    return ToolAnnotations(
        read_only_hint=getattr(ann, "readOnlyHint", getattr(ann, "read_only_hint", None)),
        destructive_hint=getattr(ann, "destructiveHint", getattr(ann, "destructive_hint", None)),
        idempotent_hint=getattr(ann, "idempotentHint", getattr(ann, "idempotent_hint", None)),
        open_world_hint=getattr(ann, "openWorldHint", getattr(ann, "open_world_hint", None)),
        title=getattr(ann, "title", None),
    )


def _public_tool_name(server_name: str, raw_name: str) -> str:
    safe_server = sanitize_mcp_name_component(server_name)
    safe_tool = sanitize_mcp_name_component(raw_name)
    return f"{MCP_TOOL_NAME_PREFIX}{safe_server}__{safe_tool}"


def _parse_tool_meta(server_name: str, raw_tool: Any) -> ToolMeta | None:
    raw_name = getattr(raw_tool, "name", None)
    if not isinstance(raw_name, str) or not raw_name.strip():
        return None
    input_schema = getattr(raw_tool, "inputSchema", None) or getattr(raw_tool, "input_schema", None)
    output_schema = getattr(raw_tool, "outputSchema", None) or getattr(raw_tool, "output_schema", None)
    return ToolMeta(
        server_name=server_name,
        raw_name=raw_name,
        public_name=_public_tool_name(server_name, raw_name),
        description=str(getattr(raw_tool, "description", "") or ""),
        input_schema=dict(input_schema) if isinstance(input_schema, dict) else {"type": "object", "properties": {}},
        output_schema=dict(output_schema) if isinstance(output_schema, dict) else None,
        annotations=_extract_annotations(raw_tool),
    )


def _render_text_block(block: Any, _server_name: str) -> str | None:
    txt = getattr(block, "text", None) if not isinstance(block, dict) else block.get("text")
    return str(txt) if txt is not None else None


def _render_image_block(block: Any, _server_name: str) -> str:
    return _cache_mcp_image_block(block)


def _render_audio_block(block: Any, _server_name: str) -> str:
    return _cache_mcp_audio_block(block)


def _render_resource_entry(block: Any, server_name: str) -> str:
    return _render_mcp_resource_block(block, server_name=server_name)


_CONTENT_BLOCK_RENDERERS: dict[str, Callable[[Any, str], str | None]] = {
    "text": _render_text_block,
    "image": _render_image_block,
    "audio": _render_audio_block,
    "resource": _render_resource_entry,
    "resource_link": _render_resource_entry,
}


def _format_call_result(server_name: str, result: Any) -> tuple[str, bool]:
    is_error = bool(getattr(result, "isError", False) or getattr(result, "is_error", False))
    structured = getattr(result, "structuredContent", None)
    if structured is None:
        structured = getattr(result, "structured_content", None)
    content = getattr(result, "content", None) or []
    parts: list[str] = []
    for block in content:
        btype = getattr(block, "type", None) or (block.get("type") if isinstance(block, dict) else None)
        renderer = _CONTENT_BLOCK_RENDERERS.get(str(btype or ""))
        rendered_block = renderer(block, server_name) if renderer is not None else str(block)
        if rendered_block is not None:
            parts.append(rendered_block)
    if structured is not None:
        is_redundant_wrapper = (
            isinstance(structured, dict)
            and set(structured.keys()) == {"result"}
            and len(parts) == 1
            and str(structured["result"]) == parts[0]
        )
        if not is_redundant_wrapper:
            rendered = structured if isinstance(structured, str) else json.dumps(structured, ensure_ascii=False)
            if rendered and rendered not in parts:
                parts.append(rendered)
    text = _truncate_mcp_text_result("\n".join(parts)) if parts else ("MCP tool returned an error" if is_error else "")
    return text, is_error


class _CircuitBreaker:
    def __init__(self, *, threshold: int = 3, reset_s: float = 60.0) -> None:
        self._threshold = threshold
        self._reset_s = reset_s
        self.phase: CircuitPhase = CircuitPhase.CLOSED
        self._failures: int = 0
        self._opened_at: float = 0.0

    def allow_call(self) -> bool:
        if self.phase is CircuitPhase.CLOSED:
            return True
        if self.phase is CircuitPhase.OPEN:
            if (time.monotonic() - self._opened_at) >= self._reset_s:
                self.phase = CircuitPhase.HALF_OPEN
                return True
            return False
        return False

    def record_success(self) -> None:
        self._failures = 0
        self.phase = CircuitPhase.CLOSED

    def record_failure(self) -> None:
        self._failures += 1
        if self._failures >= self._threshold:
            self.phase = CircuitPhase.OPEN
            self._opened_at = time.monotonic()


def _is_session_expired_error(exc: BaseException) -> bool:
    text = str(exc).lower()
    return "404" in text or ("session" in text and any(tok in text for tok in ("expired", "not found", "terminated")))


def _is_insufficient_scope_error(exc: BaseException) -> bool:
    text = str(exc).lower()
    return "403" in text and "insufficient_scope" in text


class MCPConnection:
    def __init__(
        self,
        spec: ServerSpec,
        *,
        credentials: CredentialStore,
        timeouts: TimeoutPolicy | None = None,
        default_auto_mode: str = "legacy",
        on_tools_changed: Callable[[str, int], Awaitable[None]] | None = None,
    ) -> None:
        self._spec = spec
        self._credentials = credentials
        self._timeouts = timeouts or TimeoutPolicy(call_s=spec.view.timeout_s)
        self._default_auto_mode = default_auto_mode
        self._on_tools_changed = on_tools_changed

        self._state: ConnectionState = ConnectionState.STOPPED
        self._generation: int = 0
        self._tools: tuple[ToolMeta, ...] = ()
        self._tools_revision: int = 0
        self._protocol_version: str | None = None
        self._last_error: str | None = None
        self._breaker = _CircuitBreaker()

        self._client: Client | None = None
        self._owner_task: asyncio.Task[None] | None = None
        self._ready_event: asyncio.Event | None = None
        self._stop_event: asyncio.Event | None = None
        self._connect_error: BaseException | None = None
        self._listen_task: asyncio.Task[None] | None = None

    @property
    def spec(self) -> ServerSpec:
        return self._spec

    @property
    def generation(self) -> int:
        return self._generation

    @property
    def state(self) -> ConnectionState:
        return self._state

    @property
    def tools(self) -> tuple[ToolMeta, ...]:
        return self._tools

    @property
    def tools_revision(self) -> int:
        return self._tools_revision

    def update_view(self, view: ViewPolicy) -> None:
        self._spec = replace(self._spec, view=view)
        self._timeouts = TimeoutPolicy(call_s=view.timeout_s)

    def peek_status(self) -> ServerStatus:
        return ServerStatus(
            name=self._spec.name,
            source=self._spec.source,
            transport=self._spec.identity.transport,
            state=self._state,
            connected=self._state is ConnectionState.READY,
            tool_count=len(self._tools),
            generation=self._generation,
            protocol_version=self._protocol_version,
            last_error=self._last_error,
            auth_required=self._state is ConnectionState.AUTH_REQUIRED,
            enabled=self._spec.view.enabled,
        )

    def _resolve_connect_mode(self) -> str:
        proto = self._spec.identity.protocol
        if proto == "2026-07-28":
            return "2026-07-28"
        if proto == "2025-11-25":
            return "legacy"
        return self._default_auto_mode

    def _build_stdio_env(self) -> dict[str, str]:
        env = build_subprocess_env()
        for key, value in self._spec.raw_env.items():
            env[str(key)] = str(value)
        return env

    @asynccontextmanager
    async def _open_transport(self):
        if self._spec.identity.transport == "stdio":
            params = StdioServerParameters(
                command=self._spec.identity.command or "",
                args=list(self._spec.identity.args),
                env=self._build_stdio_env(),
                cwd=self._spec.identity.cwd,
            )
            async with stdio_client(params) as streams:
                yield streams
            return

        url = self._spec.identity.url or ""
        headers = self._credentials.resolve_static_headers(self._spec)
        if self._spec.identity.auth_mode == "oauth":
            record = self._credentials.get_oauth(self._spec.name)
            if record is not None:
                headers.setdefault("Authorization", f"{record.token_type} {record.access_token}")

        timeout = httpx2.Timeout(self._timeouts.connect_s, read=self._timeouts.http_read_s)
        bypass = is_loopback_host(url) or should_bypass_proxy(url)
        client_kwargs: dict[str, Any] = {"headers": headers, "timeout": timeout}
        if bypass:
            client_kwargs["trust_env"] = False
        async with create_mcp_http_client(**client_kwargs) as http_client:
            async with streamable_http_client(url, http_client=http_client) as streams:
                yield streams

    async def start(self) -> bool:
        await self.stop()
        self._generation += 1
        gen = self._generation
        self._state = ConnectionState.CONNECTING
        self._last_error = None
        self._connect_error = None
        self._ready_event = asyncio.Event()
        self._stop_event = asyncio.Event()

        self._owner_task = asyncio.create_task(self._run_owner(gen), name=f"mcp-conn-{self._spec.name}-{gen}")
        try:
            await asyncio.wait_for(self._ready_event.wait(), timeout=self._timeouts.connect_s)
        except TimeoutError:
            self._last_error = f"connection timed out after {self._timeouts.connect_s:.0f}s"
            self._state = ConnectionState.FAILED
            await self.stop()
            return False

        if self._connect_error is not None:
            return False
        return self._state is ConnectionState.READY

    async def _run_owner(self, gen: int) -> None:
        assert self._ready_event is not None and self._stop_event is not None
        stack = AsyncExitStack()
        try:
            async with stack:
                transport_cm = self._open_transport()
                client = Client(
                    transport_cm,
                    mode=self._resolve_connect_mode(),  # type: ignore[arg-type]
                    read_timeout_seconds=self._timeouts.http_read_s,
                    message_handler=lambda msg: self._handle_server_message(gen, msg),
                    cache=CacheConfig(),
                )
                entered = await stack.enter_async_context(client)
                if gen != self._generation:
                    return
                self._client = entered
                self._protocol_version = entered.protocol_version
                await self._refresh_tools_locked(gen, entered)
                if gen != self._generation:
                    return
                self._state = ConnectionState.READY
                self._breaker.record_success()
                self._ready_event.set()
                self._start_listen_loop(gen, entered)
                await self._stop_event.wait()
        except BaseException as exc:
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            if gen == self._generation:
                logger.debug("MCP '%s' owner task ended: %s", self._spec.name, exc, exc_info=True)
                self._connect_error = exc
                if _is_auth_error(exc) or _is_insufficient_scope_error(exc):
                    self._state = ConnectionState.AUTH_REQUIRED
                else:
                    self._state = ConnectionState.FAILED
                self._last_error = str(exc)
                self._ready_event.set()
        finally:
            if self._listen_task is not None and not self._listen_task.done():
                self._listen_task.cancel()
                await asyncio.gather(self._listen_task, return_exceptions=True)
            self._listen_task = None
            if gen == self._generation:
                self._client = None
                if self._state is ConnectionState.DRAINING:
                    self._state = ConnectionState.STOPPED

    async def _refresh_tools_locked(self, gen: int, client: Client) -> None:
        result = await asyncio.wait_for(client.list_tools(), timeout=self._timeouts.catalog_s)
        if gen != self._generation:
            return
        parsed: list[ToolMeta] = []
        for raw_tool in getattr(result, "tools", []) or []:
            meta = _parse_tool_meta(self._spec.name, raw_tool)
            if meta is not None:
                parsed.append(meta)
        self._tools = tuple(parsed)
        self._tools_revision += 1

    async def _handle_server_message(self, gen: int, message: Any) -> None:
        if gen != self._generation or self._client is None:
            return
        root = getattr(message, "root", message)
        if isinstance(root, mcp_types.ToolListChangedNotification):
            try:
                await self._refresh_tools_locked(gen, self._client)
                if self._on_tools_changed is not None and gen == self._generation:
                    await self._on_tools_changed(self._spec.name, gen)
            except Exception as exc:
                logger.warning("MCP '%s': list_changed refresh failed: %s", self._spec.name, exc, exc_info=True)

    def _start_listen_loop(self, gen: int, client: Client) -> None:
        if client.protocol_version != "2026-07-28":
            return

        async def _listen() -> None:
            try:
                async with client.listen(tools_list_changed=True) as sub:
                    async for _event in sub:
                        if gen != self._generation:
                            return
                        await self._refresh_tools_locked(gen, client)
                        if self._on_tools_changed is not None and gen == self._generation:
                            await self._on_tools_changed(self._spec.name, gen)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.debug("MCP '%s': subscriptions/listen ended", self._spec.name, exc_info=True)
                return

        self._listen_task = asyncio.create_task(_listen(), name=f"mcp-listen-{self._spec.name}-{gen}")

    async def stop(self) -> None:
        self._generation += 1
        self._state = ConnectionState.DRAINING
        if self._stop_event is not None:
            self._stop_event.set()
        task = self._owner_task
        self._owner_task = None
        if task is not None and not task.done():
            try:
                await asyncio.wait_for(asyncio.shield(task), timeout=5.0)
            except TimeoutError:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.debug("MCP '%s': owner task raised during stop", self._spec.name, exc_info=True)
        self._client = None
        self._state = ConnectionState.STOPPED

    async def call_tool(
        self,
        raw_name: str,
        arguments: dict[str, Any],
        *,
        retry_safe: bool,
        timeout_s: float | None = None,
    ) -> CallOutcome:
        if self._state is ConnectionState.AUTH_REQUIRED:
            return CallAuthRequired(server_name=self._spec.name, challenge=self._last_error or "")
        if not self._breaker.allow_call():
            return CallNotSent(reason=f"MCP server '{self._spec.name}' circuit breaker open", code="circuit_open")
        if self._client is None or self._state is not ConnectionState.READY:
            reconnected = await self.start()
            if not reconnected or self._client is None:
                if self._state is ConnectionState.AUTH_REQUIRED:
                    return CallAuthRequired(server_name=self._spec.name, challenge=self._last_error or "")
                return CallNotSent(reason=self._last_error or "server unavailable", code="not_connected")

        effective_timeout = timeout_s if timeout_s is not None else self._timeouts.call_s
        try:
            result = await asyncio.wait_for(
                self._client.call_tool(raw_name, arguments),
                timeout=effective_timeout,
            )
            self._breaker.record_success()
            text, is_error = _format_call_result(self._spec.name, result)
            return CallCompleted(text=text, is_error=is_error, payload=result)
        except TimeoutError:
            self._breaker.record_failure()
            return CallOutcomeUncertain(reason=f"tool '{raw_name}' timed out after {effective_timeout:.0f}s")
        except Exception as exc:
            logger.debug("MCP '%s' tool '%s' call raised: %s", self._spec.name, raw_name, exc, exc_info=True)
            if _is_auth_error(exc) or _is_insufficient_scope_error(exc):
                self._state = ConnectionState.AUTH_REQUIRED
                self._last_error = str(exc)
                return CallAuthRequired(server_name=self._spec.name, challenge=str(exc))

            if _is_session_expired_error(exc) or self._owner_task is None or self._owner_task.done():
                self._breaker.record_failure()
                if retry_safe:
                    reconnected = await self.start()
                    if reconnected and self._client is not None:
                        try:
                            retry_res = await asyncio.wait_for(
                                self._client.call_tool(raw_name, arguments),
                                timeout=effective_timeout,
                            )
                            self._breaker.record_success()
                            text, is_error = _format_call_result(self._spec.name, retry_res)
                            return CallCompleted(text=text, is_error=is_error, payload=retry_res)
                        except Exception as retry_exc:
                            logger.debug("MCP '%s' retry failed: %s", self._spec.name, retry_exc, exc_info=True)
                            return CallOutcomeUncertain(reason=str(retry_exc))
                return CallOutcomeUncertain(reason=f"connection dropped during '{raw_name}': {exc}")

            self._breaker.record_failure()
            return CallCompleted(text=f"MCP error calling '{raw_name}': {exc}", is_error=True)
