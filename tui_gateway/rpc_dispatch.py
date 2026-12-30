"""JSON-RPC admission and worker dispatch. Rebound onto the server namespace."""

from __future__ import annotations

import contextvars

from .method_ctx import bind_module
from .methods_projects import _TREE_RPC_METHODS, _tree_pool


_undo_origin: contextvars.ContextVar[tuple | None] = contextvars.ContextVar("undo_origin", default=None)


def _capture_undo_origin(params):
    # An inline submit can finish while undo waits for a pool worker. Never rewind that newer turn.
    sid = params.get("session_id")
    session = _sessions.get(sid) if isinstance(sid, str) else None  # ty: ignore[unresolved-reference]  # server binding
    _undo_origin.set((session, session.get("history_version", 0) if session else None,
                      bool(session and session.get("running"))))


def _undo_target_error(rid, session, busy):
    # Under history_lock: close can detach the record while undo waits for agent readiness.
    if session.get("_closing") or session.get("_finalized"):
        return _err(rid, 4001, "session not found")  # ty: ignore[unresolved-reference]  # server binding
    if session.get("running"):
        return busy
    if (origin := _undo_origin.get()) is not None:
        original, version, was_running = origin
        if original is not session or was_running or version != session.get("history_version", 0):
            return busy
    return None


def handle_request(req: dict) -> dict | None:
    from hermes_cli.backend_retirement import retirement

    with retirement.work() as admitted:
        if not admitted:
            return _err(req.get("id"), 5035, "backend is retiring; reconnect to continue")
        return _handle_admitted_request(req)


def _handle_admitted_request(req: dict) -> dict | None:
    normalized = _normalize_request(req)
    if isinstance(normalized, dict):
        return normalized
    rid, method, params = normalized
    if not (fn := _methods.get(method)):
        return _err(rid, -32601, _contracts.unknown_method_message(method))
    # Test doubles register straight into ``_methods`` without a contract; every production
    # handler comes through ``register_method`` and therefore has one.
    contract = _contracts.METHODS.get(method)
    if contract is not None:
        params, problem = _contracts.validate_params(contract, params)
        if problem is not None:
            return _err(rid, 4000, problem)
    from hermes_cli.config_backend import ConfigBackendUnavailable, ConfigIgnoredError

    token = _current_rpc_method.set(method)
    try:
        response = fn(rid, params)
    except ProfileUnavailableError as exc:
        return _err(rid, 4064, str(exc))
    except SessionNotOwned as exc:  # an off-turn transcript writer lost its idle-released chat: nothing written
        return _session_not_owned_err(rid, exc)
    except ConfigBackendUnavailable as exc:
        # A SystemExit on purpose (readers must not fall back to defaults), so no ``except
        # Exception`` below catches it: this request still owes its caller one answer.
        return _err(rid, 4064, str(exc.code))
    except ConfigIgnoredError as exc:
        return _err(rid, 4001, str(exc))
    finally:
        _current_rpc_method.reset(token)
    if contract is not None and isinstance(response, dict) and isinstance(response.get("result"), dict):
        _contracts.check_params_accepted(contract, params)
        _contracts.check_result(contract, response["result"])
    return response


def dispatch(req: dict, transport: Optional[Transport] = None) -> dict | None:
    """Route inbound RPCs — long handlers to the pool (returns None; the worker writes its own
    response via the bound transport), everything else inline (returns the response dict).
    *transport* pins every write of this request — events included — to that transport;
    omitted → the module stdio transport (``tui_gateway.entry`` behaviour)."""
    t = transport or _stdio_transport
    token = bind_transport(t)
    try:
        from tui_gateway import server_requests
        if server_requests.is_response_frame(req):
            # The renderer answering one of OUR requests (clarify, approval, …): no response frame goes back.
            if not server_requests.resolve_response(req, t) and not _relay_compute_host_response(req):
                logger.debug("dropping response for unknown server request id=%r", req.get("id"))
            return None
        normalized = _normalize_request(req)
        if isinstance(normalized, dict):
            return normalized
        if normalized[1] not in _LONG_HANDLERS:
            return handle_request(req)
        from hermes_cli.backend_retirement import retirement

        # Reserve BEFORE enqueueing: a queued handler has accepted work even though no worker runs yet.
        if not retirement.acquire():
            return _err(req.get("id"), 5035, "backend is retiring; reconnect to continue")
        # Fail fast on saturation (#132546): with every worker stuck, an enqueued handler only
        # ever dies as the client's 30s timeout. The busy error is immediate and retryable.
        if not _acquire_rpc_pool_slot():
            retirement.release()
            return _err(
                req.get("id"), 4032,
                "all long-RPC workers are busy with in-flight handlers — this request was not "
                "queued; retry it in a moment (a stuck worker can only be cleared by restarting "
                "the backend)"
            )
        try:
            ctx = contextvars.copy_context()  # the pool worker must see the bound transport
            if normalized[1] == "session.undo":
                ctx.run(_capture_undo_origin, normalized[2])
            owner = normalized[2].get("owner")
            if normalized[1] in _CONNECTOR_RPC_METHODS and isinstance(owner, dict) and owner.get("type") == "session":
                ctx.run(_capture_connector_rpc_owner, normalized[2])

            def run():
                try:
                    resp = _handle_admitted_request(req)
                except Exception as exc:
                    logger.exception("pool RPC handler failed for method=%r id=%r", normalized[1], req.get("id"))
                    resp = _err(req.get("id"), -32000, f"handler error: {exc}")
                if resp is not None:
                    t.write(resp)
            # `_pool` is server.py's, bound onto this module by bind_module.
            pool = _tree_pool if normalized[1] in _TREE_RPC_METHODS else _pool  # ty: ignore[unresolved-reference]
            future = pool.submit(lambda: ctx.run(run))
        except BaseException:
            _release_rpc_pool_slot()
            retirement.release()
            raise
        # Also releases cancelled queued futures; the worker's own finally would never execute.
        future.add_done_callback(lambda _: (_release_rpc_pool_slot(), retirement.release()))
        return None
    finally:
        reset_transport(token)


def register(server):
    bind_module(globals(), server)
