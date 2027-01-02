"""The dashboard's HTTP gates run the app inline: same order, answers and contexts as under
``BaseHTTPMiddleware``, without a task and message channel per gate."""
from __future__ import annotations

import asyncio
from contextvars import ContextVar

import pytest
from fastapi import FastAPI, Request, WebSocket
from fastapi.testclient import TestClient
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse, StreamingResponse

from hermes_cli import web_server
from hermes_cli.inline_http_middleware import InlineHTTPMiddleware, serve_with_headers


def _get_scope(path: str = "/x", method: str = "GET") -> dict:
    return {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": method, "scheme": "http",
            "path": path, "raw_path": path.encode(), "query_string": b"", "headers": [(b"host", b"testserver")],
            "client": ("127.0.0.1", 1), "server": ("testserver", 80)}


def test_dashboard_gates_keep_their_order_and_only_the_boundary_layer_owns_a_task():
    stack = web_server.app.user_middleware
    owns_task = [m.kwargs["dispatch"].__name__ for m in stack if issubclass(m.cls, BaseHTTPMiddleware)]
    assert owns_task == ["_dashboard_health_middleware"]
    names = [m.kwargs["dispatch"].__name__ if "dispatch" in m.kwargs else m.cls.__name__ for m in stack]
    assert names == [  # outermost first
        "_LocalOriginCORSMiddleware", "_dashboard_health_middleware", "_token_auth_seam", "auth_middleware",
        "_dashboard_auth_gate", "PluginApiWebSocketGate", "_plugin_api_runtime_gate", "host_header_middleware",
        "_requested_profile_secrets", "_NegotiatedGZipMiddleware", "ChatFileUploadLimitMiddleware",
        "AuthBodyLimitMiddleware"]


def test_body_read_by_a_gate_still_reaches_the_handler():
    app = FastAPI()

    async def gate(request: Request, call_next):
        assert (await request.json())["profile"] == "a"
        return await call_next(request)

    app.add_middleware(InlineHTTPMiddleware, dispatch=gate)

    @app.post("/x")
    async def handler(payload: dict):
        return payload

    assert TestClient(app).post("/x", json={"profile": "a", "n": 1}).json() == {"profile": "a", "n": 1}


def test_header_edit_runs_in_the_gates_context_and_keeps_every_cookie():
    home: ContextVar[str] = ContextVar("home", default="launch")
    seen = []

    async def app(scope, receive, send):
        home.set("other-profile")  # a route that answers inside another profile's scope
        response = JSONResponse({"ok": True})
        response.set_cookie("route", "1")
        await response(scope, receive, send)

    async def gate(request, call_next):
        def finish(response):
            seen.append(home.get())
            response.set_cookie("gate", "2")
        return await serve_with_headers(request, call_next, finish)

    response = TestClient(InlineHTTPMiddleware(app, gate)).get("/x")
    assert seen == ["launch"]
    assert dict(response.cookies) == {"route": "1", "gate": "2"}
    assert response.json() == {"ok": True}


def test_serve_with_headers_works_under_starlettes_call_next():
    async def app(scope, receive, send):
        await JSONResponse({"ok": True})(scope, receive, send)

    async def gate(request, call_next):
        return await serve_with_headers(request, call_next, lambda r: r.headers.update({"x-gate": "1"}))

    assert TestClient(BaseHTTPMiddleware(app, dispatch=gate)).get("/x").headers["x-gate"] == "1"


def test_refusal_never_reaches_the_app_and_a_late_response_fails_loudly():
    reached = []

    async def app(scope, receive, send):
        reached.append(scope["path"])
        await JSONResponse({"ok": True})(scope, receive, send)

    async def refuse(request, call_next):
        return JSONResponse({"detail": "no"}, status_code=401)

    async def replace(request, call_next):
        await call_next(request)
        return JSONResponse({"detail": "late"}, status_code=500)

    assert TestClient(InlineHTTPMiddleware(app, refuse)).get("/x").status_code == 401
    assert reached == []
    with pytest.raises(RuntimeError, match="after the request was served"):
        TestClient(InlineHTTPMiddleware(app, replace)).get("/x")


def test_stream_chunks_pass_through_in_the_requests_own_task():
    tasks, sent = set(), []

    async def body():
        for i in range(3):
            tasks.add(asyncio.current_task())
            yield f"{i}"

    async def app(scope, receive, send):
        await StreamingResponse(body())(scope, receive, send)

    async def gate(request, call_next):
        return await call_next(request)

    async def run():
        async def receive():
            await asyncio.Event().wait()

        async def send(message):
            sent.append(message)

        stacked = InlineHTTPMiddleware(InlineHTTPMiddleware(app, gate), gate)
        # spec 2.4: StreamingResponse itself then adds no disconnect-listener task.
        await stacked({**_get_scope(), "asgi": {"version": "3.0", "spec_version": "2.4"}}, receive, send)
        assert tasks == {asyncio.current_task()}

    asyncio.run(run())
    assert [(m["body"], m["more_body"]) for m in sent[1:]] == [(b"0", True), (b"1", True), (b"2", True), (b"", False)]


def test_websockets_skip_the_gate():
    app = FastAPI()

    async def refuse(request, call_next):
        raise AssertionError("an HTTP gate saw a WebSocket")

    app.add_middleware(InlineHTTPMiddleware, dispatch=refuse)

    @app.websocket("/ws")
    async def ws(socket: WebSocket):
        await socket.accept()
        await socket.send_text("hi")
        await socket.close()

    with TestClient(app).websocket_connect("/ws") as socket:
        assert socket.receive_text() == "hi"


def test_context_a_route_binds_never_reaches_the_servers_send():
    """uvicorn starts a connection's next pipelined request from inside ``send``, so a home or secret
    scope still bound there would carry over to a different request."""
    home: ContextVar[str] = ContextVar("home", default="launch")
    seen = []
    app = FastAPI(middleware=web_server.app.user_middleware)

    @app.get("/auth/login")
    async def route():
        home.set("other-profile")
        return {"ok": True}

    async def run():
        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(message):
            seen.append((message["type"], home.get()))

        await app({**_get_scope("/auth/login"), "headers": [(b"host", b"127.0.0.1")]}, receive, send)
        assert home.get() == "launch"

    asyncio.run(run())
    assert {value for _type, value in seen} == {"launch"}
    assert seen[0][0] == "http.response.start"


def test_a_stream_that_fails_part_way_is_counted_as_before_and_closed(monkeypatch):
    health = web_server.DashboardHealth()
    monkeypatch.setattr(web_server, "DASHBOARD_HEALTH", health)
    sent = []
    app = FastAPI(middleware=web_server.app.user_middleware)

    @app.get("/auth/login")
    async def route():
        async def body():
            yield b"part"
            raise ValueError("mid-body")
        return StreamingResponse(body())

    async def run():
        async def receive():
            await asyncio.Event().wait()

        async def send(message):
            sent.append(message)

        with pytest.raises(ValueError, match="mid-body"):
            await app({**_get_scope("/auth/login"), "headers": [(b"host", b"127.0.0.1")]}, receive, send)

    asyncio.run(run())
    assert [m.get("body") for m in sent] == [None, b"part", b""]
    assert sent[-1]["more_body"] is False
    assert health.recent_error_count() == 0
