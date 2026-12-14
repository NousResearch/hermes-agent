"""JSON-RPC admission and worker dispatch. Rebound onto the server namespace."""

from __future__ import annotations

from .method_ctx import bind_module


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
    from hermes_cli.config_backend import ConfigBackendUnavailable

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
            # Inline lane: no queue, so the wall time here IS the starvation signal — a cheap
            # RPC stuck inline stalls the loop the same way #126680 measured on the pool.
            from tui_gateway import rpc_metrics
            _t0 = time.monotonic()
            try:
                return handle_request(req)
            finally:
                rpc_metrics.record(normalized[1], "inline", 0.0, time.monotonic() - _t0)
        from hermes_cli.backend_retirement import retirement

        # Reserve BEFORE enqueueing: a queued handler has accepted work even though no worker runs yet.
        if not retirement.acquire():
            return _err(req.get("id"), 5035, "backend is retiring; reconnect to continue")
        try:
            ctx = contextvars.copy_context()  # the pool worker must see the bound transport
            owner = normalized[2].get("owner")
            if normalized[1] in _CONNECTOR_RPC_METHODS and isinstance(owner, dict) and owner.get("type") == "session":
                ctx.run(_capture_connector_rpc_owner, normalized[2])
            _method = normalized[1]
            _t_submit = time.monotonic()

            def run():
                from tui_gateway import rpc_metrics
                import perf_telemetry  # function-local like rpc_metrics: bind_module drops module imports
                _t_start = time.monotonic()
                try:
                    try:
                        resp = _handle_admitted_request(req)
                    except Exception as exc:
                        logger.exception("pool RPC handler failed for method=%r id=%r", normalized[1], req.get("id"))
                        resp = _err(req.get("id"), -32000, f"handler error: {exc}")
                    if resp is not None:
                        t.write(resp)
                        # ADR-293: the perf record closes at the response WRITE, not at dispatch
                        # return — long handlers reply minutes later from this pool, and stamping
                        # at dispatch would report ~0 ms for exactly the slowest methods. The
                        # normalized params ride so an error reply (no result) still names its
                        # session (card t_e145383a: resume retry-burst attribution).
                        # finish_pool prefers the read loop's receive stamp when the copied
                        # context carries one (card t_9d1433b7: the reported ms must also cover
                        # the socket's serial-lane wait before dispatch); _t_submit stays the
                        # stamp for unbound callers and the anchor for this lane's own
                        # rpc_metrics queue accounting below.
                        perf_telemetry.finish_pool(_t_submit, _method, t, resp, normalized[2])
                finally:
                    # run_ms includes the response write: that is what occupies a pool worker.
                    rpc_metrics.record(_method, "pool", _t_start - _t_submit, time.monotonic() - _t_start)
            future = _pool.submit(lambda: ctx.run(run))
        except BaseException:
            retirement.release()
            raise
        # Also releases cancelled queued futures; the worker's own finally would never execute.
        future.add_done_callback(lambda _: retirement.release())
        return None
    finally:
        reset_transport(token)


def register(server):
    bind_module(globals(), server)
