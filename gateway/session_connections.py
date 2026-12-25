"""The Connect card of a chat for viewers that draw no cards (``tools/connectors/event_clients.py``): their calls on
the session authority. ``connection.respond`` answers it, ``connectors.connect`` with ``reconnect`` tries a row again,
``connectors.operation.status`` and ``wake`` read it, and a resume restores it (``pending_connection``).

The operation lives in ``tools/connectors/live.py`` under the turn's session key (the live session's route) and
profile, so a call only reaches its own session's card. Account-owned calls (the Connectors page) stay on
``tui_gateway/methods_connectors.py``. ``ConnectorRefusal`` carries a refusal through the authority's error path.
"""
import asyncio
from functools import partial

from persistence.core.errors import AuthorityRefusal

METHODS = ('connection.respond', 'connectors.operation.status', 'connectors.operation.wake', 'connectors.connect')


class ConnectorRefusal(AuthorityRefusal):
    """A refusal on the legacy connector handlers' wire shape: their code, their human message, their ``ConnectorErrorReason`` as ``data.reason``."""

    def __init__(self, code, reason, message):
        super().__init__(str(reason), detail=message)
        self.wire_code, self.wire_message = code, message


def session_owned(params) -> bool:
    owner = params.get('owner') if isinstance(params, dict) else None
    return isinstance(owner, dict) and owner.get('type') == 'session'


def handlers(connection):
    return {method: partial(_handle, connection, method) for method in METHODS}


def pending_connection(authority, session_id):
    """The open Connect card of a live session as its ``connection.request`` payload, or None."""
    from tools.connectors import event_clients, live
    return event_clients.request_payload(live.current(authority.sessions[session_id].route, profile_home=authority.profile_id))


def _request(method, params):
    """The validated envelope and, for ``connection.respond``, the answer validated on its own as the legacy handler does: a bad answer is ``INVALID_ANSWER``, not a bad envelope."""
    from pydantic import ValidationError
    from tui_gateway.connector_refusals import INVALID_ANSWER, INVALID_PARAMS
    from tui_gateway.contracts.connectors_operation import ConnectionAnswer, ConnectionOperationParams
    from tui_gateway.contracts.registry import METHODS as CONTRACTS
    respond = method == 'connection.respond'
    contract = ConnectionOperationParams if respond else CONTRACTS[method].params
    try:
        request = contract.model_validate({k: v for k, v in params.items() if not (respond and k == 'result')})
    except ValidationError as exc:
        raise ConnectorRefusal(*INVALID_PARAMS) from exc
    if not respond:
        return request, None
    try:
        return request, ConnectionAnswer.model_validate(params.get('result'))
    except ValidationError as exc:
        raise ConnectorRefusal(*INVALID_ANSWER) from exc


def _view(operation):
    from tools.connectors.ui_payload import connector_ui_payload
    snapshot = operation.snapshot()
    return connector_ui_payload({**snapshot, 'settled': snapshot.get('settled_at') is not None})


async def _handle(connection, method, _ref, params):
    from gateway.session_busy_controls import authorize
    from gateway.session_contract import SessionRef
    from tools.connectors import live
    from tui_gateway import connector_refusals as refusals
    request, answer = _request(method, params)
    authority = connection.authority
    ref = SessionRef(authority.profile_id, request.owner.session_id)
    # Capability before existence, as every authority verb: a refused caller learns nothing about the id.
    authorize(connection, ref, params, 'session:read' if method == 'connectors.operation.status' else 'session:control')
    if ref.session_id not in authority.sessions:
        raise AuthorityRefusal('not_found')
    route = authority.sessions[ref.session_id].route
    operation = live.current(route, profile_home=authority.profile_id)
    if operation is None or (method != 'connectors.connect' and operation.op_id != request.op_id):
        raise ConnectorRefusal(*refusals.UNKNOWN_OPERATION)
    if method == 'connectors.operation.status':
        return _view(operation)
    if method == 'connectors.operation.wake':
        operation.wake.set()
        return {'status': 'ok'}
    if method == 'connection.respond':
        return await asyncio.to_thread(_respond, operation, answer)
    return await asyncio.to_thread(_retry, operation, request)


def _respond(operation, answer):
    from tools.cards.model import InvalidAnswer
    from tools.connectors import event_clients
    from tui_gateway.connector_refusals import INVALID_ANSWER, UNKNOWN_OPERATION
    clients = event_clients.of(operation)
    if clients is None:
        raise ConnectorRefusal(*UNKNOWN_OPERATION)
    try:
        return {'status': 'ok', 'settled': clients.respond(answer.rows(), said=answer.said, end=answer.settled_by is not None)}
    except InvalidAnswer as exc:
        raise ConnectorRefusal(*INVALID_ANSWER) from exc


def _retry(operation, request):
    """The card's Try again. The row runs in the turn that shows it, with that turn's identity and tools."""
    from tools.connectors import event_clients
    from tui_gateway.connector_refusals import INVALID_PARAMS, REISSUE_REFUSALS, UNKNOWN_OPERATION, UNKNOWN_TARGET_REFUSAL
    if not request.reconnect:
        raise ConnectorRefusal(*INVALID_PARAMS)
    clients = event_clients.of(operation)
    if clients is None:
        raise ConnectorRefusal(*UNKNOWN_OPERATION)
    for name in request.connectors:
        target = operation.target(name)
        # A retry naming another account must not re-mint this one.
        if target is not None and ((request.alias is not None and target.alias != request.alias)
                                   or request.connection_id not in (None, target.repair_id, target.connection_id)):
            raise ConnectorRefusal(*UNKNOWN_TARGET_REFUSAL)
    reason = clients.run_again(request.connectors)
    if reason is not None:
        raise ConnectorRefusal(*REISSUE_REFUSALS[reason])
    return _view(operation)
