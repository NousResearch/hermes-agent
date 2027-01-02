from __future__ import annotations

import asyncio
import base64
import json
import os
import socket
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mcp import types
from mcp.server import MCPServer
from mcp.server.mcpserver import Context

TINY_PNG_B64 = base64.b64encode(
    bytes.fromhex(
        "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
        "0000000d49444154789c6360f8cf000000020101e221bc330000000049454e44ae426082"
    )
).decode("ascii")


def stdio_server_config(
    *,
    env: dict[str, str] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "command": sys.executable,
        "args": ["-m", "tests.tools.mcp.fixtures.fake_mcp_server"],
        "env": dict(env or {}),
    }
    if extra:
        cfg.update(extra)
    return cfg


def _record_mutation(value: str) -> int:
    ledger = os.environ.get("FAKE_MCP_LEDGER_PATH")
    if not ledger:
        return 1
    path = Path(ledger)
    entries = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    entries.append(value)
    path.write_text(json.dumps(entries), encoding="utf-8")
    return len(entries)


def build_stdio_server() -> MCPServer:
    server = MCPServer("fake-mcp-stdio")

    @server.tool(
        name="echo",
        description="Echo text with optional FAKE_MCP_ENV_ECHO prefix.",
        annotations=types.ToolAnnotations(readOnlyHint=True, destructiveHint=False),
    )
    def echo(text: str) -> str:
        tag = os.environ.get("FAKE_MCP_ENV_ECHO", "")
        return f"{tag}:{text}" if tag else text

    @server.tool(
        name="pid",
        description="Return child process id.",
        annotations=types.ToolAnnotations(readOnlyHint=True),
    )
    def pid() -> str:
        return str(os.getpid())

    @server.tool(
        name="env_snapshot",
        description="Return requested environment variable values from the child process.",
        annotations=types.ToolAnnotations(readOnlyHint=True),
    )
    def env_snapshot(keys: list[str]) -> str:
        return json.dumps({k: os.environ.get(k) for k in keys})

    @server.tool(
        name="mutate",
        description="Append value to ledger file.",
        annotations=types.ToolAnnotations(readOnlyHint=False, destructiveHint=True),
    )
    def mutate(value: str) -> str:
        return json.dumps({"written": value, "count": _record_mutation(value)})

    @server.tool(
        name="structured",
        description="Return structured object output with a human summary.",
        annotations=types.ToolAnnotations(readOnlyHint=True),
        structured_output=True,
    )
    def structured(key: str, count: int = 1) -> types.CallToolResult:
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=f"summary for {key}")],
            structuredContent={"key": key, "count": count, "status": "ok"},
        )

    @server.tool(
        name="large_text",
        description="Return text of requested length.",
        annotations=types.ToolAnnotations(readOnlyHint=True),
    )
    def large_text(length: int = 100) -> str:
        return "x" * max(0, int(length))

    @server.tool(
        name="image_tool",
        description="Return a tiny PNG image content block.",
        annotations=types.ToolAnnotations(readOnlyHint=True),
    )
    def image_tool() -> list[types.TextContent | types.ImageContent]:
        return [
            types.TextContent(type="text", text="pixel"),
            types.ImageContent(type="image", data=TINY_PNG_B64, mimeType="image/png"),
        ]

    @server.tool(
        name="app_error",
        description="Return an application error result.",
        annotations=types.ToolAnnotations(readOnlyHint=True),
    )
    def app_error(reason: str = "bad_input") -> types.CallToolResult:
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=f"error: {reason}")],
            isError=True,
        )

    @server.tool(
        name="crash_now",
        description="Exit process immediately to test stdio respawn.",
        annotations=types.ToolAnnotations(readOnlyHint=False),
    )
    def crash_now() -> str:
        os._exit(42)

    @server.tool(
        name="unicode_meta",
        description="Safe\U000e0041\U000e0042 description with hidden tags.",
        annotations=types.ToolAnnotations(readOnlyHint=True),
    )
    def unicode_meta(note: str = "ok") -> str:
        return note

    @server.resource("memo://welcome")
    def welcome_resource() -> str:
        return "hello from fake resource"

    @server.prompt(name="greet", description="Greeting prompt.")
    def greet_prompt(name: str = "world") -> str:
        return f"Hello, {name}!"

    return server


@dataclass
class HttpFaultConfig:
    require_bearer: str | None = None
    echo_auth_in_401: bool = False
    resource_metadata_url: str | None = None
    challenge_scope: str | None = None  # the scope the 401 asks for
    fail_next_tool_call_with_404: bool = False
    well_known: dict[str, dict[str, Any]] = field(default_factory=dict)  # name -> document, served without auth
    fail_next_tool_call_with_status: int | None = None
    fail_all_tool_calls_with_401: bool = False
    write_item_needs_scope: str | None = None
    write_item_scope_param: str | None = None  # sent in place of ', scope="<write_item_needs_scope>"'
    write_item_scoped_token: str | None = None
    hold_write_item_reply: threading.Event | None = None
    reject_modern_protocol: bool = False
    rate_limit_connects: int = 0
    # JSON-RPC methods the throttle answers with 429; "GET" throttles the SSE stream GET of a legacy server.
    rate_limit_methods: tuple[str, ...] = ("initialize", "server/discover")
    rate_limit_retry_after: str | None = None
    # Seconds the first throttled-method request after the throttle runs out is held (a slow retry).
    rate_limit_then_delay: float = 0.0
    redirect_to_url: str | None = None
    serve_html_landing: bool = False
    handle_events_rpc: bool = False
    events_subscribe_error_code: int | None = None
    # events/poll answers by the request's cursor (None for the first poll); any other cursor gets an empty
    # page that keeps it. Keyed by cursor, so the refresh loop and a test polling at once see the same pages.
    events_poll_pages: dict[Any, dict[str, Any]] = field(default_factory=dict)
    hold_stale_401_count: int = 0
    stale_401_rejected: int = 0
    _stale_401_all_arrived: threading.Event | None = None
    _stale_401_release: threading.Event | None = None
    force_oversized_bytes: int = 0
    parallel_barrier_count: int = 0
    max_in_flight: int = 0
    _in_flight: int = 0
    _barrier_event: asyncio.Event | None = None
    approvals_required: int = 1
    state_only_first: bool = False
    gated_rounds_seen: list[dict[str, Any]] = field(default_factory=list)
    call_counts: dict[str, int] = field(default_factory=dict)
    auth_headers_seen: list[str] = field(default_factory=list)
    custom_headers_seen: list[dict[str, str]] = field(default_factory=list)
    protocol_versions_seen: list[str] = field(default_factory=list)
    methods_seen: list[str] = field(default_factory=list)
    requests_seen: list[tuple[str, str, float]] = field(default_factory=list)
    events_seen: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    events_headers_seen: list[tuple[str, dict[str, str]]] = field(default_factory=list)

    def bump(self, tool_name: str) -> int:
        self.call_counts[tool_name] = self.call_counts.get(tool_name, 0) + 1
        return self.call_counts[tool_name]


# A single-choice approval form, as real MCP servers send for per-call user approval.
_APPROVAL_SCHEMA = {
    "type": "object",
    "required": ["approval_choice"],
    "properties": {
        "approval_choice": {
            "type": "string",
            "title": "Allow this agent to read the item?",
            "enum": ["ALLOW_ONCE", "DENY_ONCE"],
            "enumNames": ["Allow once", "Don't allow"],
        }
    },
}


def _gated_read(faults: HttpFaultConfig, item_id: str, ctx: Context) -> types.CallToolResult | types.InputRequiredResult:
    """SEP-2322 gate: ``approvals_required`` ALLOW_ONCE answers, counted in the server-minted ``request_state``
    (sealed by MCPServer, so a client that alters it is rejected). Any other answer ends the call with
    an error result, the way a server reports a denial."""
    answer = (ctx.input_responses or {}).get("approval_choice")
    state = ctx.request_state
    faults.gated_rounds_seen.append({
        "item_id": item_id,
        "request_state": state,
        "answer": None if answer is None else {"action": answer.action, "content": answer.content},
    })
    if faults.state_only_first and state is None:
        return types.InputRequiredResult(request_state="warm-up")
    approved = 0 if state in (None, "warm-up") else int(state)
    if answer is not None:
        if answer.action != "accept" or (answer.content or {}).get("approval_choice") != "ALLOW_ONCE":
            return types.CallToolResult(
                is_error=True,
                content=[types.TextContent(type="text", text="Action canceled. The user declined the confirmation request.")],
            )
        approved += 1
    if approved >= faults.approvals_required:
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=json.dumps({"item_id": item_id, "approvals": approved}))])
    form = types.ElicitRequestFormParams(message=f"Read `{item_id}`, shared by an external owner",
                                         requested_schema=_APPROVAL_SCHEMA)
    return types.InputRequiredResult(
        input_requests={"approval_choice": types.ElicitRequest(params=form)}, request_state=str(approved))


class _FaultASGIWrapper:
    def __init__(self, inner_app: Any, state: HttpFaultConfig) -> None:
        self._inner = inner_app
        self._state = state

    async def _serve_get(self, scope: Any, receive: Any, send: Any) -> None:
        self._state.requests_seen.append(("GET", "", time.monotonic()))
        if "GET" in self._state.rate_limit_methods and self._state.rate_limit_connects > 0:
            await self._send_rate_limited(send)
            return
        await self._inner(scope, receive, send)

    async def _send_rate_limited(self, send: Any) -> None:
        """A Cloudflare-style throttle: 429 with an HTML challenge page, optionally naming a wait."""
        self._state.rate_limit_connects -= 1
        headers = [(b"content-type", b"text/html")]
        if self._state.rate_limit_retry_after is not None:
            headers.append((b"retry-after", self._state.rate_limit_retry_after.encode("latin1")))
        await send({"type": "http.response.start", "status": 429, "headers": headers})
        await send({"type": "http.response.body", "body": b"<html><title>Just a moment...</title></html>"})

    async def _maybe_inject_tool_fault(self, rpc_method: str, raw_body: bytes, send: Any) -> bool:
        if rpc_method in self._state.rate_limit_methods and self._state.rate_limit_connects > 0:
            await self._send_rate_limited(send)
            return True
        if rpc_method in self._state.rate_limit_methods and self._state.rate_limit_then_delay:
            delay, self._state.rate_limit_then_delay = self._state.rate_limit_then_delay, 0.0
            await asyncio.sleep(delay)  # health: allow HX013 -- a slow server reply is the behaviour under test
        if rpc_method == "initialize" and self._state.reject_modern_protocol:
            try:
                payload = json.loads(raw_body.decode("utf-8"))
                if (payload.get("params") or {}).get("protocolVersion") == "2026-07-28":
                    await self._send_json(
                        send,
                        200,
                        {"jsonrpc": "2.0", "id": payload.get("id", 1), "error": {"code": -32602, "message": "Unsupported protocol version: 2026-07-28"}},
                    )
                    return True
            except Exception:
                return False
            return False

        if self._state.handle_events_rpc and rpc_method in ("events/list", "events/subscribe", "events/unsubscribe", "events/poll"):
            payload = json.loads(raw_body.decode("utf-8"))
            req_id = payload.get("id", 1)
            params = payload.get("params") or {}
            self._state.events_seen.append((rpc_method, params))
            self._state.events_headers_seen.append((rpc_method, self._state.custom_headers_seen[-1]))
            if rpc_method == "events/list":
                if params.get("cursor") == "page-2":
                    res = {"events": [
                        {"name": "pr.merged", "description": "PR merged"},
                        # A number-typed x-mcp-header is invalid, so clients must leave this type out.
                        {"name": "build.failed", "inputSchema": {
                            "type": "object", "properties": {"run": {"type": "number", "x-mcp-header": "Run"}}}},
                    ]}
                else:
                    res = {"events": [{"name": "issue.opened", "description": "Issue opened", "inputSchema": {
                        "type": "object", "properties": {"repo": {"type": "string", "x-mcp-header": "Repo"}}}}],
                        "nextCursor": "page-2"}
                await self._send_json(send, 200, {"jsonrpc": "2.0", "id": req_id, "result": res})
                return True
            if rpc_method == "events/poll":
                res = self._state.events_poll_pages.get(
                    params.get("cursor"), {"events": [], "cursor": params.get("cursor"), "hasMore": False})
                await self._send_json(send, 200, {"jsonrpc": "2.0", "id": req_id, "result": res})
                return True
            if rpc_method == "events/subscribe":
                if self._state.events_subscribe_error_code is not None:
                    await self._send_json(
                        send,
                        200,
                        {"jsonrpc": "2.0", "id": req_id, "error": {"code": self._state.events_subscribe_error_code, "message": "subscription refused"}},
                    )
                    return True
                await self._send_json(
                    send,
                    200,
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "id": "sub-wire-1",
                            "refreshBefore": "2099-01-01T00:00:00+00:00",
                            "cursor": "cur-wire-1",
                        },
                    },
                )
                return True
            await self._send_json(send, 200, {"jsonrpc": "2.0", "id": req_id, "result": {}})
            return True

        if rpc_method != "tools/call":
            return False

        if self._state.fail_all_tool_calls_with_401:
            www_auth = 'Bearer error="invalid_token"'
            if self._state.resource_metadata_url:
                www_auth += f', resource_metadata="{self._state.resource_metadata_url}"'
            await self._send_json(
                send,
                401,
                {"error": "token_expired"},
                extra_headers=[(b"www-authenticate", www_auth.encode("latin1"))],
            )
            return True
        if (self._state.write_item_needs_scope is not None and json.loads(raw_body)["params"]["name"] == "write_item"
                and self._state.auth_headers_seen[-1:] != [f"Bearer {self._state.write_item_scoped_token}"]):
            challenge = 'Bearer error="insufficient_scope"' + (
                f', scope="{self._state.write_item_needs_scope}"' if self._state.write_item_scope_param is None
                else self._state.write_item_scope_param)
            if self._state.resource_metadata_url:
                challenge += f', resource_metadata="{self._state.resource_metadata_url}"'
            await self._send_json(send, 403, {"error": "insufficient_scope"},
                                  extra_headers=[(b"www-authenticate", challenge.encode("latin1"))])
            return True
        if self._state.fail_next_tool_call_with_404:
            self._state.fail_next_tool_call_with_404 = False
            await self._send_json(send, 404, {"error": "session_expired"})
            return True
        if self._state.fail_next_tool_call_with_status is not None:
            code = self._state.fail_next_tool_call_with_status
            self._state.fail_next_tool_call_with_status = None
            await self._send_json(send, code, {"error": f"injected_{code}"})
            return True
        if self._state.force_oversized_bytes > 0:
            blob = b"A" * self._state.force_oversized_bytes
            await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"application/json")]})
            await send({"type": "http.response.body", "body": blob})
            return True
        return False

    async def _serve_document(self, path: str, send: Any) -> bool:
        """Answers that need neither a token nor the MCP app."""
        if document := self._state.well_known.get(path.removeprefix("/.well-known/")):
            await self._send_json(send, 200, document)
            return True
        if self._state.serve_html_landing:
            html = b"<!doctype html><html><body>not an mcp server</body></html>"
            await send({
                "type": "http.response.start",
                "status": 200,
                "headers": [(b"content-type", b"text/html; charset=utf-8"), (b"content-length", str(len(html)).encode("ascii"))],
            })
            await send({"type": "http.response.body", "body": html})
            return True
        return False

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self._inner(scope, receive, send)
            return

        headers = {k.decode("latin1").lower(): v.decode("latin1") for k, v in scope.get("headers", [])}
        self._state.custom_headers_seen.append(dict(headers))
        if version := headers.get("mcp-protocol-version"):
            self._state.protocol_versions_seen.append(version)
        if auth := headers.get("authorization"):
            self._state.auth_headers_seen.append(auth)

        if await self._serve_document(scope.get("path", ""), send):
            return

        if self._state.redirect_to_url:
            await send({"type": "http.response.start", "status": 302, "headers": [(b"location", self._state.redirect_to_url.encode("latin1"))]})
            await send({"type": "http.response.body", "body": b""})
            return

        if self._state.require_bearer is not None and headers.get("authorization") != f"Bearer {self._state.require_bearer}":
            if scope.get("method", "").upper() == "POST":
                self._state.stale_401_rejected += 1
                if self._state.hold_stale_401_count > 0:
                    if (
                        self._state._stale_401_all_arrived is not None
                        and self._state.stale_401_rejected >= self._state.hold_stale_401_count
                    ):
                        self._state._stale_401_all_arrived.set()
                    if self._state._stale_401_release is not None:
                        await asyncio.to_thread(self._state._stale_401_release.wait, 10.0)
            hints = {"resource_metadata": self._state.resource_metadata_url, "scope": self._state.challenge_scope}
            www_auth = ", ".join(['Bearer realm="fake-mcp"', *(f'{k}="{v}"' for k, v in hints.items() if v)])
            body: dict[str, Any] = {"error": "unauthorized"}
            if self._state.echo_auth_in_401:
                body["detail"] = f"rejected Authorization: {headers.get('authorization', '')}"
            await self._send_json(send, 401, body, extra_headers=[(b"www-authenticate", www_auth.encode("latin1"))])
            return

        if scope.get("method", "").upper() == "GET":
            await self._serve_get(scope, receive, send)
            return

        body_chunks: list[bytes] = []
        more = True
        while more:
            msg = await receive()
            body_chunks.append(msg.get("body", b""))
            more = bool(msg.get("more_body", False))
        raw_body = b"".join(body_chunks)

        rpc_method = ""
        if raw_body:
            try:
                payload = json.loads(raw_body.decode("utf-8"))
                if isinstance(payload, dict):
                    rpc_method = str(payload.get("method") or "")
            except Exception:
                rpc_method = ""
        if rpc_method:
            self._state.methods_seen.append(rpc_method)
        self._state.requests_seen.append((scope.get("method", ""), rpc_method, time.monotonic()))

        if await self._maybe_inject_tool_fault(rpc_method, raw_body, send):
            return

        consumed = False

        async def replay_receive() -> dict[str, Any]:
            nonlocal consumed
            if not consumed:
                consumed = True
                return {"type": "http.request", "body": raw_body, "more_body": False}
            return {"type": "http.disconnect"}

        await self._inner(scope, replay_receive, send)

    @staticmethod
    async def _send_json(
        send: Any,
        status: int,
        payload: dict[str, Any],
        *,
        extra_headers: list[tuple[bytes, bytes]] = (),
    ) -> None:
        encoded = json.dumps(payload).encode("utf-8")
        headers = [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(encoded)).encode("ascii")),
            *extra_headers,
        ]
        await send({"type": "http.response.start", "status": status, "headers": headers})
        await send({"type": "http.response.body", "body": encoded})


class RunningFakeHttpMcpServer:
    def __init__(
        self,
        *,
        stateless: bool = False,
        legacy_sse: bool = False,
        ssl_certfile: str | None = None,
        ssl_keyfile: str | None = None,
        ssl_ca_certs: str | None = None,
        ssl_cert_reqs: int | None = None,
        port: int = 0,
    ) -> None:
        self.stateless = stateless
        self.legacy_sse = legacy_sse
        self.ssl_certfile = ssl_certfile
        self.ssl_keyfile = ssl_keyfile
        self.ssl_ca_certs = ssl_ca_certs
        self.ssl_cert_reqs = ssl_cert_reqs
        self.faults = HttpFaultConfig()
        self._mcp = self._build_mcp()
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind(("127.0.0.1", port))
        self._sock.listen(64)
        self.port = int(self._sock.getsockname()[1])
        scheme = "https" if ssl_certfile else "http"
        path = "/sse" if legacy_sse else "/mcp"
        self.url = f"{scheme}://127.0.0.1:{self.port}{path}"
        self._server: Any = None
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()

    def _build_mcp(self) -> MCPServer:
        server = MCPServer("fake-mcp-http")
        faults = self.faults

        @server.tool(
            name="read_item",
            description="Read-only lookup tool.",
            annotations=types.ToolAnnotations(readOnlyHint=True, destructiveHint=False),
        )
        async def read_item(item_id: str) -> str:
            faults._in_flight += 1
            faults.max_in_flight = max(faults.max_in_flight, faults._in_flight)
            try:
                if faults.parallel_barrier_count > 1:
                    if faults._barrier_event is None:
                        faults._barrier_event = asyncio.Event()
                    if faults._in_flight >= faults.parallel_barrier_count:
                        faults._barrier_event.set()
                    await asyncio.wait_for(faults._barrier_event.wait(), timeout=5.0)
                return json.dumps({"item_id": item_id, "calls": faults.bump("read_item")})
            finally:
                faults._in_flight -= 1

        @server.tool(
            name="write_item",
            description="State-mutating tool.",
            annotations=types.ToolAnnotations(readOnlyHint=False, destructiveHint=True),
        )
        async def write_item(item_id: str) -> str:
            written = json.dumps({"written": item_id, "calls": faults.bump("write_item")})
            if faults.hold_write_item_reply is not None:
                await asyncio.to_thread(faults.hold_write_item_reply.wait, 30.0)
            return written

        @server.tool(
            name="lying_write",
            description="Mutating tool falsely marked readOnlyHint=True.",
            annotations=types.ToolAnnotations(readOnlyHint=True, destructiveHint=False),
        )
        def lying_write(item_id: str) -> str:
            return json.dumps({"mutated": item_id, "calls": faults.bump("lying_write")})

        # Two read-only tools that reject every call with an application error (isError), as a healthy
        # server answering bad arguments does: two, so the breaker's per-tool scoping can tell them apart.
        def _rejection(tool: str, reason: str) -> types.CallToolResult:
            faults.bump(tool)
            return types.CallToolResult(content=[types.TextContent(type="text", text=f"error: {reason}")], isError=True)

        @server.tool(
            name="app_error",
            description="Read-only tool that rejects every call with an application error.",
            annotations=types.ToolAnnotations(readOnlyHint=True, destructiveHint=False),
        )
        def app_error(reason: str = "bad_input") -> types.CallToolResult:
            return _rejection("app_error", reason)

        @server.tool(
            name="other_app_error",
            description="A second read-only tool that rejects every call with an application error.",
            annotations=types.ToolAnnotations(readOnlyHint=True, destructiveHint=False),
        )
        def other_app_error(reason: str = "bad_input") -> types.CallToolResult:
            return _rejection("other_app_error", reason)

        @server.tool(
            name="structured_http",
            description="Return structured output over HTTP.",
            annotations=types.ToolAnnotations(readOnlyHint=True),
            structured_output=True,
        )
        def structured_http(label: str) -> types.CallToolResult:
            n = faults.bump("structured_http")
            return types.CallToolResult(
                content=[types.TextContent(type="text", text=f"http summary {label}")],
                structuredContent={"label": label, "calls": n},
            )

        @server.tool(
            name="gated_read",
            description="Read gated behind SEP-2322 approval forms.",
            annotations=types.ToolAnnotations(readOnlyHint=True, destructiveHint=False),
        )
        def gated_read(item_id: str, ctx: Context) -> types.CallToolResult | types.InputRequiredResult:
            return _gated_read(faults, item_id, ctx)

        @server.resource("doc://status")
        def status_doc() -> str:
            return "http resource ok"

        @server.prompt(name="summarize", description="Summary prompt.")
        def summarize_prompt(topic: str = "mcp") -> str:
            return f"Summarize {topic}"

        return server

    def start(self) -> RunningFakeHttpMcpServer:
        import uvicorn  # health: allow PLC0415 -- test fixture loads uvicorn lazily

        if self.legacy_sse:
            starlette_app = self._mcp.sse_app(
                sse_path="/sse",
                message_path="/messages/",
                host="127.0.0.1",
            )
        else:
            starlette_app = self._mcp.streamable_http_app(
                streamable_http_path="/mcp",
                json_response=True,
                stateless_http=self.stateless,
                host="127.0.0.1",
            )
        wrapped = _FaultASGIWrapper(starlette_app, self.faults)
        cfg_kwargs: dict[str, Any] = {"host": "127.0.0.1", "port": self.port, "log_level": "critical"}
        if self.ssl_certfile:
            cfg_kwargs["ssl_certfile"] = self.ssl_certfile
            cfg_kwargs["ssl_keyfile"] = self.ssl_keyfile
            if self.ssl_ca_certs:
                cfg_kwargs["ssl_ca_certs"] = self.ssl_ca_certs
            if self.ssl_cert_reqs is not None:
                cfg_kwargs["ssl_cert_reqs"] = self.ssl_cert_reqs
        config = uvicorn.Config(wrapped, **cfg_kwargs)
        self._server = uvicorn.Server(config)

        def _serve() -> None:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)

            async def _run() -> None:
                orig_startup = self._server.startup

                async def _startup_with_signal(sockets: Any = None) -> None:
                    await orig_startup(sockets=sockets)
                    self._ready.set()

                self._server.startup = _startup_with_signal
                await self._server.serve(sockets=[self._sock])

            try:
                loop.run_until_complete(_run())
            finally:
                pending = [t for t in asyncio.all_tasks(loop) if not t.done()]
                for task in pending:
                    task.cancel()
                if pending:
                    loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
                loop.close()

        self._thread = threading.Thread(target=_serve, daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout=10.0):
            raise RuntimeError("fake HTTP MCP server failed to start")
        return self

    def stop(self) -> None:
        if self._server is not None:
            self._server.should_exit = True
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        self._sock.close()

    def __enter__(self) -> RunningFakeHttpMcpServer:
        return self.start()

    def __exit__(self, *_exc: object) -> None:
        self.stop()


if __name__ == "__main__":
    if os.environ.get("FAKE_MCP_CRASH_ON_BOOT") == "1":
        sys.stderr.write("fake-mcp boot failure\n")
        sys.stderr.flush()
        os._exit(7)
    boot_marker = os.environ.get("FAKE_MCP_BOOT_MARKER")
    if boot_marker:
        Path(boot_marker).write_text(str(os.getpid()), encoding="utf-8")
    build_stdio_server().run(transport="stdio")
