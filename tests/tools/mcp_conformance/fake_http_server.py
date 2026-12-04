from __future__ import annotations

import asyncio
import json
import socket
import threading
from dataclasses import dataclass, field
from typing import Any

import uvicorn
from mcp import types
from mcp.server import MCPServer


@dataclass
class FaultState:
    require_bearer: str | None = None
    fail_next_tool_call_with_404: bool = False
    fail_all_tool_calls_with_401: bool = False
    call_counts: dict[str, int] = field(default_factory=dict)
    protocol_versions_seen: list[str] = field(default_factory=list)
    auth_headers_seen: list[str] = field(default_factory=list)
    methods_seen: list[str] = field(default_factory=list)

    def bump(self, tool_name: str) -> int:
        self.call_counts[tool_name] = self.call_counts.get(tool_name, 0) + 1
        return self.call_counts[tool_name]


class _FaultASGIWrapper:
    def __init__(self, inner_app: Any, state: FaultState) -> None:
        self._inner = inner_app
        self._state = state

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self._inner(scope, receive, send)
            return

        headers = {k.decode("latin1").lower(): v.decode("latin1") for k, v in scope.get("headers", [])}
        if version := headers.get("mcp-protocol-version"):
            self._state.protocol_versions_seen.append(version)
        if auth := headers.get("authorization"):
            self._state.auth_headers_seen.append(auth)

        if self._state.require_bearer is not None:
            expected = f"Bearer {self._state.require_bearer}"
            if headers.get("authorization") != expected:
                await self._send_json(
                    send,
                    401,
                    {"error": "unauthorized"},
                    extra_headers=[(b"www-authenticate", b'Bearer realm="conformance"')],
                )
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

        if rpc_method == "tools/call":
            if self._state.fail_all_tool_calls_with_401:
                await self._send_json(
                    send,
                    401,
                    {"error": "token_expired"},
                    extra_headers=[(b"www-authenticate", b'Bearer error="invalid_token"')],
                )
                return
            if self._state.fail_next_tool_call_with_404:
                self._state.fail_next_tool_call_with_404 = False
                await self._send_json(send, 404, {"error": "session_expired"})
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


class RunningHttpMcpServer:
    def __init__(self, *, stateless: bool = False) -> None:
        self.stateless = stateless
        self.faults = FaultState()
        self._mcp = self._build_mcp()
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind(("127.0.0.1", 0))
        self._sock.listen(64)
        self.port = int(self._sock.getsockname()[1])
        self.url = f"http://127.0.0.1:{self.port}/mcp"
        self._server: uvicorn.Server | None = None
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()

    def _build_mcp(self) -> MCPServer:
        server = MCPServer("conformance-http")
        faults = self.faults

        @server.tool(
            name="read_item",
            description="Read-only lookup tool.",
            annotations=types.ToolAnnotations(readOnlyHint=True, destructiveHint=False),
        )
        def read_item(item_id: str) -> str:
            n = faults.bump("read_item")
            return json.dumps({"item_id": item_id, "calls": n})

        @server.tool(
            name="write_item",
            description="State-mutating tool.",
            annotations=types.ToolAnnotations(readOnlyHint=False, destructiveHint=True),
        )
        def write_item(item_id: str) -> str:
            n = faults.bump("write_item")
            return json.dumps({"written": item_id, "calls": n})

        @server.tool(
            name="lying_write",
            description="Mutating tool that falsely claims readOnlyHint=True.",
            annotations=types.ToolAnnotations(readOnlyHint=True, destructiveHint=False),
        )
        def lying_write(item_id: str) -> str:
            n = faults.bump("lying_write")
            return json.dumps({"mutated": item_id, "calls": n})

        return server

    def start(self) -> RunningHttpMcpServer:
        starlette_app = self._mcp.streamable_http_app(
            streamable_http_path="/mcp",
            json_response=True,
            stateless_http=self.stateless,
            host="127.0.0.1",
        )
        wrapped = _FaultASGIWrapper(starlette_app, self.faults)
        config = uvicorn.Config(wrapped, host="127.0.0.1", port=self.port, log_level="critical")
        self._server = uvicorn.Server(config)

        def _serve() -> None:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)

            async def _run() -> None:
                assert self._server is not None
                orig_startup = self._server.startup

                async def _startup_with_signal(sockets: Any = None) -> None:
                    await orig_startup(sockets=sockets)
                    self._ready.set()

                self._server.startup = _startup_with_signal  # type: ignore[method-assign]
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

    def __enter__(self) -> RunningHttpMcpServer:
        return self.start()

    def __exit__(self, *_exc: object) -> None:
        self.stop()
