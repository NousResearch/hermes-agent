"""JSON-RPC admission and worker dispatch. Rebound onto the server namespace."""

from __future__ import annotations

from .method_ctx import bind_module
from .methods_projects import _TREE_RPC_METHODS, _tree_pool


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
    # ``_model_runtime_snapshot`` is dispatch-frozen internal state for the model.options pool
    # worker (``_freeze_model_options_request`` overwrites it before queueing), never client wire
    # surface: the handler reads it off ``params``, but the contract only sees what a client sends.
    wire_params = ({k: v for k, v in params.items() if k != _MODEL_OPTIONS_RUNTIME_SNAPSHOT}
                   if contract is not None else params)
    if contract is not None:
        _, problem = _contracts.validate_params(contract, wire_params)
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
        _contracts.check_params_accepted(contract, wire_params)
        _contracts.check_result(contract, response["result"])
    return response


def _freeze_model_options_request(req: dict, params: dict) -> dict:
    """Copy a model.options request with its coherent request-time runtime.

    ``model.options`` runs on the long-handler pool; a model switch queued ahead
    of it can otherwise mutate the live agent before the worker reads it, so
    the worker would report the POST-switch runtime for a PRE-switch request.
    Freeze (model, provider, base_url) under the sessions lock at dispatch time
    and hand the worker the frozen copy (#65388)."""
    with _sessions_lock:
        session = _sessions.get(params.get("session_id", ""))
        agent = session.get("agent") if session else None
        if agent is None:
            runtime_snapshot = None
        else:
            runtime_snapshot = {
                key: getattr(agent, key, "") or ""
                for key in ("model", "provider", "base_url")
            }

    worker_params = dict(params)
    worker_params[_MODEL_OPTIONS_RUNTIME_SNAPSHOT] = runtime_snapshot
    worker_request = dict(req)
    worker_request["params"] = worker_params
    return worker_request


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
        # model.options: freeze the request-time runtime so a queued switch
        # can't tear the identity the worker reports (#65388).
        worker_request = (
            _freeze_model_options_request(req, normalized[2])
            if normalized[1] == "model.options"
            else req
        )
        from hermes_cli.backend_retirement import retirement

        # Reserve BEFORE enqueueing: a queued handler has accepted work even though no worker runs yet.
        if not retirement.acquire():
            return _err(req.get("id"), 5035, "backend is retiring; reconnect to continue")
        try:
            ctx = contextvars.copy_context()  # the pool worker must see the bound transport
            owner = normalized[2].get("owner")
            if normalized[1] in _CONNECTOR_RPC_METHODS and isinstance(owner, dict) and owner.get("type") == "session":
                ctx.run(_capture_connector_rpc_owner, normalized[2])

            def run():
                try:
                    resp = _handle_admitted_request(worker_request)
                except Exception as exc:
                    logger.exception("pool RPC handler failed for method=%r id=%r", normalized[1], req.get("id"))
                    resp = _err(req.get("id"), -32000, f"handler error: {exc}")
                if resp is not None:
                    t.write(resp)
            # `_pool` is server.py's, bound onto this module by bind_module.
            pool = _tree_pool if normalized[1] in _TREE_RPC_METHODS else _pool  # ty: ignore[unresolved-reference]
            future = pool.submit(lambda: ctx.run(run))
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
