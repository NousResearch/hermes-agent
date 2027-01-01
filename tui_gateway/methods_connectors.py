import contextlib
import contextvars

from .method_ctx import HandlerRegistry, bind_module

_registry = HandlerRegistry()
method = _registry.method
_CONNECTOR_RPC_METHODS = frozenset({"connectors.list", "connectors.connect", "connection.respond", "connection.sign_in"})
_connector_rpc_origin: contextvars.ContextVar[tuple | None] = contextvars.ContextVar("connector_rpc_origin", default=None)


def _capture_connector_rpc_owner(params):
    owner = params.get("owner") if isinstance(params, dict) else None
    sid = owner.get("session_id") if isinstance(owner, dict) and owner.get("type") == "session" else ""
    _, session = _current_session_steer_authority(sid if isinstance(sid, str) else "")
    _connector_rpc_origin.set((session, session.get("profile_home") if session is not None else None))


def _connector_rpc_error(rid, code, reason, message):
    return _err(rid, code, message, data={"reason": reason})


def _refusals():
    from tui_gateway import connector_refusals

    return connector_refusals


def _connector_auth_error(rid, exc):
    from tui_gateway.connector_refusals import auth_refusal

    return _connector_rpc_error(rid, *auth_refusal(exc))


def _connector_guard(fn):
    def handler(rid, params):
        from tools.connectors.gateway.errors import GatewayAuthError
        from tui_gateway.connector_refusals import REQUEST_FAILED

        try:
            return fn(rid, params)
        except ProfileUnavailableError:
            raise
        except GatewayAuthError as exc:
            return _connector_auth_error(rid, exc)
        except Exception:
            return _connector_rpc_error(rid, *REQUEST_FAILED)

    return handler


def _connector_owner_matches(sid, owner, profile_home):
    _, current = _current_session_steer_authority(sid)
    return current is owner and not owner.get("_finalized") and owner.get("profile_home") == profile_home


def _session_owner(rid, owner):
    from tui_gateway.contracts.connectors import ConnectorErrorReason

    sid = owner.session_id
    _, session = _current_session_steer_authority(sid)
    origin = _connector_rpc_origin.get()
    if (session is None or session.get("_finalized")
            or origin is not None and (origin[0] is not session or origin[1] != session.get("profile_home"))):
        return None, _connector_rpc_error(
            rid, 4001, ConnectorErrorReason.not_owner, "session not found or not owned by this transport"
        )
    if _session_uses_compute_host(session):
        return None, _connector_rpc_error(
            rid, 5033, ConnectorErrorReason.unsupported_runtime, "Connectors must be managed on the session's compute host."
        )
    return session, None


def _account_signed_out():
    """Connectors are on, and there is no Nous bearer to ask the portal's rollout about."""
    from tools.connectors.gateway.config import load_config
    from tools.managed_tool_gateway import peek_nous_access_token

    return load_config().enabled and not peek_nous_access_token()


def _account_gate_closed(rid):
    from tools.connectors import connectors_available
    from tui_gateway.contracts.connectors import ConnectorErrorReason

    if connectors_available():
        return None
    if _account_signed_out():
        return _connector_rpc_error(rid, 4032, ConnectorErrorReason.needs_nous_auth, "Sign in to use connectors.")
    return _connector_rpc_error(rid, 4031, ConnectorErrorReason.connectors_unavailable, "Connectors are not available.")


def _account_identity_error(rid):
    """Connecting from the Connectors page is the user asking for apps: create the guest identity
    here when the user has none. Page reads and operation polls never call this."""
    from tools.connectors import ensure_guest_identity
    from tui_gateway.contracts.connectors import ConnectorErrorReason

    if setup_error := ensure_guest_identity():
        return _connector_rpc_error(rid, 5034, ConnectorErrorReason.connector_request_failed, setup_error)
    return None


def _parse_params(rid, params, model):
    from pydantic import ValidationError

    try:
        return model.model_validate(params), None
    except ValidationError:
        return None, _connector_rpc_error(rid, *_refusals().INVALID_PARAMS)


def _connector_params(rid, params, model):
    request, error = _parse_params(rid, params, model)
    if error:
        return None, None, error
    if request.owner.type == "account":
        return request, None, None
    session, error = _session_owner(rid, request.owner)
    return request, session, error


def _session_connector_gate(rid, session, action, *, require_hosted: bool = True):
    from tools import toolsets
    from tools.connectors import connectors_available

    agent = session.get("agent")
    enabled = agent.enabled_toolsets if agent is not None else _load_enabled_toolsets(_resolve_agent_platform(_session_source(session)))
    disabled = agent.disabled_toolsets if agent is not None else None
    if "manage_connections" not in toolsets._select_tool_names(enabled, disabled, quiet_mode=True) or (require_hosted and not connectors_available()):
        if action == "status":
            return enabled, disabled, _ok(rid, {"available": False, "connectors": []})
        return enabled, disabled, _connector_rpc_error(
            rid, *_refusals().CONNECTORS_UNAVAILABLE
        )
    return enabled, disabled, None


def _session_connector_rpc(rid, request, session, action):
    import json
    from tools import calls as call_path
    import uuid

    from tools.connectors import live
    from tui_gateway.connector_payload import connector_ui_payload
    from tui_gateway.contracts.connectors import ConnectorErrorReason

    sid = request.owner.session_id
    # Owner-only control surface (design §3/§7): the tool call below reaches the
    # manage_connections tool directly, outside the agent loop — so the same owner
    # definition gates it here AND the AccessSubject rides into P2 (grant binding).
    from tui_gateway.rbac_owner_gate import OWNER_ONLY_CODE, OWNER_ONLY_MESSAGE, owner_denied, tui_subject
    subject = tui_subject(session)
    if owner_denied(session, subject=subject):
        return _err(rid, OWNER_ONLY_CODE, OWNER_ONLY_MESSAGE)
    open_op = live.current(session["session_key"], profile_home=session.get("profile_home")) if action == "connect" else None
    is_non_hosted = (
        action == "connect" and open_op is not None and bool(request.connectors)
        and all((t := open_op.target(name)) is not None and t.kind != "connector" for name in request.connectors)
    )
    enabled, disabled, error = _session_connector_gate(rid, session, action, require_hosted=not is_non_hosted)
    if error:
        return error
    if not _connector_owner_matches(sid, session, session.get("profile_home")):
        return _connector_rpc_error(rid, 4001, ConnectorErrorReason.not_owner, "session ownership changed")
    args = {"action": "reconnect" if action == "connect" and request.reconnect else action}
    if action == "connect":
        args["connectors"] = request.connectors
    if action == "connect":
        operation = live.current(session["session_key"], profile_home=session.get("profile_home"))
        if operation is None:
            return _connector_rpc_error(
                rid, 4004, ConnectorErrorReason.unknown_operation, "No open connection operation for this session."
            )
        # A retry without an alias or id means the open target; one naming another account must not re-mint this one.
        if (request.alias is not None or request.connection_id is not None) and any(
                (target := operation.target(name)) is not None
                and ((request.alias is not None and target.alias != request.alias)
                     or request.connection_id not in (None, target.repair_id, target.connection_id))
                for name in request.connectors):
            return _connector_rpc_error(rid, *_refusals().UNKNOWN_TARGET_REFUSAL)
        return _reissue(rid, operation, args)
    raw = call_path.handle_function_call(
        "manage_connections",
        args,
        task_id=session["session_key"],
        session_id=getattr(session.get("agent"), "session_id", None) or session["session_key"],
        tool_call_id=f"connector-ui-{uuid.uuid4().hex}",
        enabled_toolsets=enabled,
        disabled_toolsets=disabled,
        rbac_subject=subject,
    )
    data = json.loads(raw) if isinstance(raw, str) else raw
    if not isinstance(data, dict) or "error" in data:
        return _connector_rpc_error(rid, *_refusals().REQUEST_FAILED)
    if action == "status":
        if not isinstance(data.get("connectors"), list) or any(not isinstance(row, dict) for row in data["connectors"]):
            return _connector_rpc_error(rid, 5034, ConnectorErrorReason.invalid_connector_response, "Connector service returned an invalid response.")
        return _ok(rid, {"available": True, "connectors": _connector_rows(data["connectors"])})
    if not isinstance(data.get("targets"), list):
        return _connector_rpc_error(rid, 5034, ConnectorErrorReason.invalid_connector_response, "Connector service returned no authorization results.")
    return _ok(rid, connector_ui_payload(data))


def _connector_rows(rows):
    from tools.connectors.gateway.wire import ConnectorListItem
    from tui_gateway.connector_payload import connector_ui_payload

    return connector_ui_payload([
        ConnectorListItem.model_validate(row).model_dump(mode="json", by_alias=False)
        for row in rows
    ])


# Whether each account-owned action of the Connectors page may create the guest identity.
_ACCOUNT_CREATES_GUEST = {"status": False, "connect": True}


def _account_connector_list(rid):
    from hermes_cli.free_tier_offer import note_connected_apps_seen
    from tools.connectors.managed import managed_client
    from tools.managed_tool_gateway import read_nous_access_token

    rows = managed_client(creates_guest=False).list_connectors() if read_nous_access_token() else []
    note_connected_apps_seen(rows)
    return _ok(rid, {"available": True, "connectors": _connector_rows(rows)})


def _account_connector_connect(rid, request):
    from tools.connectors import account
    from tools.connectors.managed import DESKTOP_PAGE
    from tui_gateway.connector_payload import connector_ui_payload
    action = "reconnect" if request.reconnect else "connect"
    try:
        start = account.find_or_start_operation(
            request.connectors, action=action, profile_home=_account_home(request), alias=request.alias,
            repair_id=request.connection_id, initiator=DESKTOP_PAGE)
        if not start.started:
            from tools.connectors.contract import TargetState

            targets = [start.operation.target(name) for name in request.connectors]
            if any(target.state in (TargetState.failed, TargetState.expired) for target in targets):
                return _reissue(rid, start.operation, {"connectors": request.connectors}, initiator=DESKTOP_PAGE)
            return _ok(rid, connector_ui_payload(_operation_view(start.operation)))
        if not account.wait_for_prepare(start):
            return _ok(rid, connector_ui_payload(_operation_view(start.operation)))
        if start.failed:
            return _connector_rpc_error(rid, *_refusals().REQUEST_FAILED)
        return _ok(rid, connector_ui_payload(_operation_view(start.operation)))
    except ValueError:
        return _connector_rpc_error(rid, *_refusals().INVALID_PARAMS)


def _connector_write_owner_gate(rid, request, session=None, *, scoped=False):
    """Owner gate for connector control-plane writes (design §3/§7, Req 9).

    ``connectors.connect`` (account branch), ``connectors.operation.wake`` and ``connection.respond``
    start a managed connect or settle its auth prompt outside the session toolset channel, so the
    owner definition of :func:`gateway.toolset_access.is_owner` gates them here: deny + one WARN,
    fail-closed (a policy that cannot be read denies), no owner fallback. Without a ``toolset_rbac``
    block the gate answers False and the RPC behaves exactly as today (Req 2).

    *scoped*: the caller already entered ``_account_scope(request)`` (the account branch of
    :func:`_connector_rpc`); the operation verbs are not profile-scoped, so the gate binds the
    operation's own profile before it reads that profile's policy.
    """
    from tui_gateway.rbac_owner_gate import OWNER_ONLY_CODE, OWNER_ONLY_MESSAGE, owner_denied, tui_subject

    subject = tui_subject(session)
    with contextlib.nullcontext() if scoped else (
            _account_scope(request) if request.owner.type == "account"
            else _session_profile_runtime_scope(
                {"profile_home": (session or {}).get("profile_home") or str(_hermes_home)})):
        denied = owner_denied(session, subject=subject)
    if denied:
        return _err(rid, OWNER_ONLY_CODE, OWNER_ONLY_MESSAGE)
    return None


def _connector_rpc(rid, params, action):
    from tui_gateway.contracts.connectors import ConnectorErrorReason, ConnectorsConnectParams, ConnectorsListParams

    model = ConnectorsListParams if action == "status" else ConnectorsConnectParams
    request, session, error = _connector_params(rid, params, model)
    if error:
        return error
    if request.owner.type == "account":
        with _account_scope(request):
            if action != "status" and (denied := _connector_write_owner_gate(rid, request, scoped=True)):
                return denied
            if closed := _account_gate_closed(rid):
                if action != "status":
                    return closed
                # The list stays a successful empty read: Desktops already installed show an error here as
                # a failed count with no way into the page. Newer ones read ``reason`` and ask for sign-in.
                why = {"reason": ConnectorErrorReason.needs_nous_auth} if _account_signed_out() else {}
                return _ok(rid, {"available": False, "connectors": [], **why})
            if _ACCOUNT_CREATES_GUEST[action] and (setup_error := _account_identity_error(rid)):
                return setup_error
            return _account_connector_list(rid) if action == "status" else _account_connector_connect(rid, request)

    runtime_token = _current_runtime_session_record.set(session)
    try:
        profile_home = session.get("profile_home")
        with _session_profile_runtime_scope({"profile_home": profile_home or str(_hermes_home)}):
            tokens = _set_session_context(session["session_key"], cwd=_session_cwd(session), ui_session_id=request.owner.session_id)
            try:
                result = _session_connector_rpc(rid, request, session, action)
            finally:
                _clear_session_context(tokens)
        if not _connector_owner_matches(request.owner.session_id, session, profile_home):
            return _connector_rpc_error(rid, 4001, ConnectorErrorReason.not_owner, "session ownership changed")
        return result
    finally:
        _current_runtime_session_record.reset(runtime_token)


def _reissue(rid, operation, args, *, initiator=None):
    from tools.connectors.run import reissue
    from tui_gateway.connector_payload import connector_ui_payload
    from tui_gateway.connector_refusals import REISSUE_REFUSALS

    reason = reissue(operation, args["connectors"], initiator=initiator)
    if reason in REISSUE_REFUSALS:
        return _connector_rpc_error(rid, *REISSUE_REFUSALS[reason])
    return _ok(rid, connector_ui_payload(_operation_view(operation)))


def _operation_params(rid, params):
    from tui_gateway.contracts.connectors_operation import ConnectionOperationParams

    return _connector_params(rid, params, ConnectionOperationParams)


@method("connectors.list")
@_connector_guard
def _(rid, params):
    return _connector_rpc(rid, params, "status")


@method("connectors.connect")
@_connector_guard
def _(rid, params):
    return _connector_rpc(rid, params, "connect")


def _account_home(request):
    home = _profile_home(request.profile)
    return str(home) if home else None


@contextlib.contextmanager
def _desktop_page_vars():
    """Bind the session vars of a sessionless request from the desktop Connectors page. Only that
    page sends account-owned and account RPCs, so the surface comes from the request: the backend's
    ``HERMES_DESKTOP`` is absent on a URL or cloud backend and would name the caller ``tui``."""
    from gateway.session_context import set_session_vars

    tokens = set_session_vars(source="desktop", profile=_current_profile_name(), cron_session="")
    try:
        yield
    finally:
        _clear_session_context(tokens)


@contextlib.contextmanager
def _account_scope(request):
    with _session_profile_runtime_scope({"profile_home": _account_home(request)}), _desktop_page_vars():
        yield


def _operation_for_request(rid, request, session):
    from tools.connectors import live
    if request.owner.type == "session":
        operation = live.get(session["session_key"], request.op_id, profile_home=session.get("profile_home"))
    else:
        with _account_scope(request):
            if closed := _account_gate_closed(rid):
                return None, closed
            operation = live.get_by_op_id(request.op_id, profile_home=_account_home(request))
    if operation is None:
        return None, _connector_rpc_error(rid, *_refusals().UNKNOWN_OPERATION)
    return operation, None


@method("connectors.operation.status")
@_connector_guard
def _(rid, params):
    from tui_gateway.connector_payload import connector_ui_payload

    request, session, error = _operation_params(rid, params)
    if error:
        return error
    operation, error = _operation_for_request(rid, request, session)
    return error or _ok(rid, connector_ui_payload(_operation_view(operation)))


@method("connectors.operation.wake")
@_connector_guard
def _(rid, params):
    request, session, error = _operation_params(rid, params)
    if error:
        return error
    if denied := _connector_write_owner_gate(rid, request, session):
        return denied
    operation, error = _operation_for_request(rid, request, session)
    if error:
        return error
    operation.wake.set()
    return _ok(rid, {"status": "ok"})


@method("connection.respond")
@_connector_guard
def _(rid, params):
    from pydantic import ValidationError

    from tui_gateway.connector_refusals import INVALID_ANSWER
    from tui_gateway.contracts.connectors_operation import ConnectionAnswer

    envelope = {key: value for key, value in params.items() if key != "result"}
    request, session, error = _operation_params(rid, envelope)
    if error:
        return error
    if denied := _connector_write_owner_gate(rid, request, session):
        return denied
    try:
        answer = ConnectionAnswer.model_validate(params.get("result"))
    except ValidationError:
        return _connector_rpc_error(rid, *INVALID_ANSWER)
    operation, error = _operation_for_request(rid, request, session)
    if error:
        return error
    if request.owner.type == "account":
        with _account_scope(request):
            return _apply_connection_answer(rid, answer, operation)
    with _session_profile_runtime_scope({"profile_home": session.get("profile_home") or str(_hermes_home)}):
        return _apply_connection_answer(rid, answer, operation)


@method("connection.sign_in")
@_connector_guard
def _(rid, params):
    from tui_gateway.contracts.connectors_operation import ConnectionSignInParams
    from tui_gateway.transport import current_transport

    request, session, error = _connector_params(rid, params, ConnectionSignInParams)
    if error:
        return error
    operation, error = _operation_for_request(rid, request, session)
    if error:
        return error
    public_base = "" if request.client_redirect_uri else _refusals().socket_browser_base(getattr(current_transport(), "ws", None))
    home = session.get("profile_home") if session else _account_home(request)
    with _session_profile_runtime_scope({"profile_home": home or str(_hermes_home)}):  # ty: ignore[unresolved-reference]  # rebound onto server.py globals
        result, refusal = _refusals().sign_in(operation, request, public_base)
    return _connector_rpc_error(rid, *refusal) if refusal else _ok(rid, result)  # ty: ignore[unresolved-reference]  # rebound onto server.py globals


def _apply_connection_answer(rid, answer, operation):
    from tools.connectors.operation import IllegalTransition
    from tools.connectors.run import respond
    from tui_gateway.connector_refusals import INVALID_ANSWER

    try:
        settled = respond(operation, answer.model_dump_json(exclude_none=True))
    except IllegalTransition:
        return _connector_rpc_error(rid, *INVALID_ANSWER)
    return _ok(rid, {"status": "ok", "settled": settled})


def _snapshot_view(snapshot):
    return {**snapshot, "settled": snapshot.get("settled_at") is not None}


def _operation_view(operation):
    return _snapshot_view(operation.snapshot())


def _connection_update(operation, change, snapshot):
    from hermes_constants import get_process_hermes_home, hermes_home_key
    from tui_gateway import server
    from tui_gateway.connector_payload import connector_ui_payload

    payload = _snapshot_view(snapshot)
    if change:
        payload.update(change)
    if operation.session_key.startswith("account:"):
        payload["targets"] = [
            {key: value for key, value in target.items() if key not in ("connect_url", "connection_id")}
            for target in payload["targets"]
        ]
        payload["owner"] = {"type": "account"}
        server._broadcast_global_event("connection.update", connector_ui_payload(payload))
        return
    with server._sessions_lock:
        sid = next(
            (
                sid
                for sid, session in server._sessions.items()
                if session.get("session_key") == operation.session_key
                and hermes_home_key(session.get("profile_home") or get_process_hermes_home()) == operation.profile_key
            ),
            None,
        )
    if sid is not None:
        payload["owner"] = {"type": "session", "session_id": sid}
        server._emit("connection.update", sid, connector_ui_payload(payload))


def _install_update_hook():
    from tools.connectors import operation as op_module

    if getattr(op_module.ConnectionOperation, "_update_hook_installed", False):
        return
    op_module.ConnectionOperation._update_hook_installed = True
    op_module.ConnectionOperation.on_change = staticmethod(_connection_update)


def register(server):
    bind_module(globals(), server, skip=("_",))
    server._LONG_HANDLERS = server._LONG_HANDLERS | _CONNECTOR_RPC_METHODS
    _install_update_hook()
