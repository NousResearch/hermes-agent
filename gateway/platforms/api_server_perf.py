"""Perf-telemetry middleware for the OpenAI-compatible aiohttp listener (ADR-293, Decision 6).

One middleware appended innermost to the api_server chain: it times request→response for the
whole OpenAI-compatible surface. A stream contributes ONE aggregate record at close (ttfb +
total ms + frame count, Decision 2 — never a record per frame). The wrap CANNOT be installed
after ``await handler(request)`` returns: the real SSE handlers (``_prepare_sse_response`` →
``response.write`` per frame, ``api_server_runs`` too) call ``prepare()`` and write every frame
INSIDE the handler, so by handler return the stream is already over — the round-1 review
measured ``frames=0`` with that shape. Instead the middleware parks a per-request state box on
``request``, and ``build_api_app`` registers :func:`_on_prepare` on ``app.on_response_prepare``
— the hook aiohttp fires inside ``StreamResponse._start``, after the head is prepared and
before any byte reaches the wire — where ``write``/``write_eof`` are wrapped in time to count
every frame. The surface is ALWAYS installed (ADR-293 Decision 7, always-on stream metrics):
the state box and wrap exist whether or not the raw-log knob is on; the knob drops only the
log record, inside ``perf_telemetry.emit``.

Lives in its own module because ``api_server.py`` sits above the FILE_LINES cap and may not
grow; the ``on_response_prepare`` signal freezes at app startup, so the registration rides the
app construction through :func:`build_api_app` rather than a new line in ``connect()``.
The dashboard proxies HTTP into internal gateway RPC (hermes_cli/gateway_connection.py) and the
api_server dispatches into runner RPC: the same work can appear as an ``http`` record here and a
``ws``/``stdio`` RPC record from the tui_gateway seam — deliberate, the two surfaces measure
different legs (per the ADR's documented overlap), not a double-count to hide.
"""

from __future__ import annotations

import time
from typing import Any

from aiohttp import web

import perf_telemetry

# Per-request state box key (aiohttp request storage takes str keys). Namespaced so a handler
# key can never collide with it.
_STATE_KEY = "_herme…etry"


def _op_of(request: web.Request) -> str:
    """Matched route template (``/v1/chat/completions``, ``/p/{profile}/...`` folded), else the
    normalized raw path — route templates keep ``op`` cardinality bounded by the route table."""
    route = getattr(getattr(request, "match_info", None), "route", None)
    resource = getattr(route, "resource", None)
    canonical = getattr(resource, "canonical", None)
    if isinstance(canonical, str) and canonical:
        if canonical.startswith("/p/{profile}"):
            canonical = "/p/*" + canonical[len("/p/{profile}"):]
        return perf_telemetry.normalize_op(canonical)
    return perf_telemetry.normalize_op(request.path)


def _conn_of(request: web.Request) -> str:
    return str(getattr(request, "remote", None) or "unknown")


def build_api_app(**kwargs: Any) -> web.Application:
    """Construct the api_server's aiohttp Application, registering the prepare hook.

    Called from ``ApiServerAdapter.connect()`` in place of ``web.Application(...)`` (that file
    may not grow). ``on_response_prepare`` freezes at startup, so this is the only moment the
    hook can attach. Registered UNCONDITIONALLY (ADR-293 Decision 7, always-on metrics): the
    stream families need ttfb/frames regardless of the raw-log knob; the knob drops only the
    log line, inside ``perf_telemetry.emit``.
    """
    app = web.Application(**kwargs)
    app.on_response_prepare.append(_on_prepare)
    return app


def _wrap_stream(state: dict, response: web.StreamResponse) -> None:
    """Count frames on the live response. Runs from the prepare hook: the head and every frame
    written from here on pass through the wrappers."""
    original_write = response.write
    original_eof = response.write_eof

    async def counted_write(data):
        if state["first_s"] is None:
            state["first_s"] = time.monotonic() - state["t0"]
        state["frames"] += 1
        return await original_write(data)

    async def counted_eof(*args: Any, **kwargs: Any):
        try:
            return await original_eof(*args, **kwargs)
        finally:
            if not state["done"]:
                state["done"] = True
                # The middleware's finally has run by the time the protocol calls write_eof:
                # re-bind the minted rid (never mint a second one) so the stream aggregate
                # answers to the same request as the entry line (card t_9b6e840a).
                rid_token = perf_telemetry.bind_rid(state.get("rid"))
                try:
                    perf_telemetry.finish_stream(state["t0"], proto="http", surface="api_server",
                                                 op=state["op"], conn=state["conn"],
                                                 first_byte_s=state["first_s"],
                                                 frames=state["frames"])
                finally:
                    perf_telemetry.reset_rid(rid_token)

    response.write = counted_write  # type: ignore[method-assign]
    response.write_eof = counted_eof  # type: ignore[method-assign]


async def _on_prepare(request: web.Request, response: web.StreamResponse) -> None:
    """``app.on_response_prepare`` receiver: the only point that sees an SSE stream before its
    first frame (``StreamResponse._start`` sends this after ``_prepare_headers``, before the
    head is written)."""
    state = request.get(_STATE_KEY)
    if not isinstance(state, dict) or state["done"] or state["wrapped"]:
        return
    if response.content_type == "text/event-stream":
        state["wrapped"] = True
        _wrap_stream(state, response)


@web.middleware
async def api_perf_middleware(request: web.Request, handler):
    """One record per completed exchange on the api_server listener; a stream → one aggregate
    at its ``write_eof`` (emitted by the prepare-time wrapper, never here).

    The wrap is ALWAYS installed (ADR-293 Decision 7): the state box and frame counter are
    the metrics half's only window into a stream, and the always-on half does not consult
    the raw-log knob. The knob still drops the log record itself (inside ``emit``).
    """
    t0 = perf_telemetry.now()

    state = {"t0": t0, "first_s": None, "frames": 0, "wrapped": False, "done": False,
             "op": _op_of(request), "conn": _conn_of(request)}
    request[_STATE_KEY] = state

    def _finish(*, status) -> None:
        # Exactly-one guarantee: an errored stream is recorded here as its failed exchange
        # (aggregate fields kept — a fast-but-failing stream is still a hotspot); the eof
        # wrapper then sees ``done`` and stays quiet.
        state["done"] = True
        if state["wrapped"]:
            perf_telemetry.finish_stream(state["t0"], proto="http", surface="api_server",
                                         op=state["op"], conn=state["conn"],
                                         first_byte_s=state["first_s"],
                                         frames=state["frames"], status=status)
            return
        perf_telemetry.finish_http(t0, surface="api_server", path=request.path,
                                   route=state["op"], conn=state["conn"], status=status)

    # rid (card t_9b6e840a): minted at method entry. The state box carries the id to the
    # eof wrapper, which closes a wrapped stream's aggregate AFTER this middleware has
    # returned — it re-binds so that late record still names its request.
    rid_token = perf_telemetry.begin_request(proto="http", surface="api_server",
                                             op=state["op"], conn=state["conn"])
    state["rid"] = perf_telemetry.current_rid()
    try:
        try:
            response = await handler(request)
        except web.HTTPException as exc:  # aiohttp raises 4xx/5xx as exceptions
            _finish(status=exc.status)
            raise
        except Exception:
            _finish(status="error")
            raise
        if state["wrapped"]:
            # Headers flushed inside the handler: the aggregate lands at write_eof — the protocol
            # closes even a handler that forgot to. A stream-shaped response never prepared stays
            # unwrapped and records as a plain request: honest, there was no streamed body to time.
            return response
        _finish(status=response.status)
        return response
    finally:
        perf_telemetry.end_request(rid_token)
