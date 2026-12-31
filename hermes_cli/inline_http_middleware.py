"""``(request, call_next)`` HTTP middleware that runs the app in the request's own task.

Starlette's ``BaseHTTPMiddleware`` (``@app.middleware("http")``) gives every layer its own task,
task group and message channel, and every body chunk crosses each of them. The dashboard stacks
several gates that only decide whether a request goes on, so :class:`InlineHTTPMiddleware` calls the
rest of the app directly instead. ``call_next`` therefore returns once the response has been SENT: a
dispatch function must return its value unchanged, and one that adds response headers passes the code
that adds them to :func:`serve_with_headers`.

Nothing here isolates context: what a gate or route binds is still bound when the server's ``send``
runs. Keep one task-owning layer outside these (``web_server._dashboard_health_middleware``).
"""
from __future__ import annotations

from contextvars import copy_context
from typing import Any, Awaitable, Callable, Optional

from starlette.requests import Request
from starlette.responses import Response
from starlette.types import ASGIApp, Message, Receive, Scope, Send

OnResponse = Callable[[Response], None]


class _Served:
    """What the inline ``call_next`` returns. It has no response attributes, so a dispatch function
    that still reads or edits the response after the fact fails instead of being ignored."""

    __slots__ = ()


_SERVED: Any = _Served()


def _replay_body(request: Request, receive: Receive) -> Receive:
    """*receive*, preceded by the body when the dispatch function already read it off the socket."""
    body = getattr(request, "_body", None)
    if body is None:
        return receive
    replayed = False

    async def replay() -> Message:
        nonlocal replayed
        if replayed:
            return await receive()
        replayed = True
        return {"type": "http.request", "body": body, "more_body": False}

    return replay


def _edit_headers(send: Send, on_response: OnResponse) -> Send:
    """*send*, with *on_response* applied to the response headers just before they go out.

    It runs in the caller's context, not the route's: a route may be answering inside another
    profile's home scope, which the gate's cookies and audit records must not pick up."""
    context = copy_context()

    async def edited(message: Message) -> None:
        if message["type"] == "http.response.start":
            response = Response(status_code=message["status"])
            response.raw_headers = list(message.get("headers", []))
            context.run(on_response, response)
            message = {**message, "headers": response.raw_headers}
        await send(message)

    return edited


class _InlineNext:
    def __init__(self, app: ASGIApp, scope: Scope, receive: Receive, send: Send) -> None:
        self._app, self._scope, self._receive, self._send = app, scope, receive, send
        self.called = False

    async def __call__(self, request: Request, on_response: Optional[OnResponse] = None) -> Response:
        self.called = True
        send = self._send if on_response is None else _edit_headers(self._send, on_response)
        await self._app(self._scope, _replay_body(request, self._receive), send)
        return _SERVED


async def serve_with_headers(
        request: Request, call_next: Callable[[Request], Awaitable[Response]], on_response: OnResponse) -> Response:
    """Serve *request*, running *on_response* on the response before its headers are sent, under
    either kind of ``call_next``."""
    if isinstance(call_next, _InlineNext):
        return await call_next(request, on_response)
    response = await call_next(request)
    on_response(response)
    return response


class InlineHTTPMiddleware:
    """Runs *dispatch* for each HTTP request; other scopes (WebSocket, lifespan) pass through."""

    def __init__(self, app: ASGIApp, dispatch: Callable[..., Awaitable[Response]]) -> None:
        self.app = app
        self.dispatch = dispatch

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        call_next = _InlineNext(self.app, scope, receive, send)
        response = await self.dispatch(Request(scope, receive, send), call_next)
        if response is _SERVED:
            return
        if call_next.called:
            raise RuntimeError("HTTP middleware returned a new response after the request was served")
        await response(scope, receive, send)
