"""MCP Apps host verbs (``mcp.app.*``) on the session authority: the Desktop's local chat is a gateway
turn, so its views are requested here, not from the legacy ``tui_gateway`` session table.

Authority: the connection must hold the capability on the session (``authorize``), and the request
must carry the view's unguessable token, which ``app_host`` only resolves inside the live conversation
that opened it, independently of its current approval route. The bodies are the legacy host's (``tui_gateway/methods_mcp_apps``),
so both hosts read the same ``ui://`` documents and send a view's ``tools/call`` through the model's own
MCP handler: an untrusted server's tool asks for approval exactly like a model call, and with no turn
running to show that prompt it fails closed and nothing runs.
"""
import asyncio
import logging
from functools import partial

from gateway.session_busy_controls import authorize
from gateway.session_context import clear_session_vars, set_session_vars
from gateway.session_llm_oneshot import DeferredReply
from persistence.core.errors import AuthorityRefusal
from tools.mcp import app_host

logger = logging.getLogger(__name__)


def turn_view_session(owner):
    sessions = getattr(owner[0], 'sessions', None) if owner is not None else None
    live = sessions.get(owner[1]) if sessions else None
    return app_host.view_session(getattr(live, 'mcp_view_key', ''))


def handlers(connection):
    return {'mcp.app.view': partial(_rpc, connection, 'view', 'session:read'),
            'mcp.app.read_resource': partial(_rpc, connection, 'read_resource', 'session:read'),
            'mcp.app.call_tool': partial(_rpc, connection, 'call_tool', 'session:submit')}


class McpAppRefusal(AuthorityRefusal):
    """The legacy host's JSON-RPC code and message on the wire (``AuthorityConnection.dispatch``)."""

    def __init__(self, code, message):
        super().__init__('mcp_app_refused', detail=message)
        self.wire_code, self.wire_message = code, message


_refusal = McpAppRefusal


async def _rpc(connection, verb, capability, ref, params):
    from pydantic import ValidationError
    from tui_gateway.contracts import mcp_apps as contracts

    model = {'view': contracts.McpAppViewParams, 'read_resource': contracts.McpAppReadResourceParams,
             'call_tool': contracts.McpAppCallToolParams}[verb]
    try:
        request = model.model_validate(params)
    except ValidationError:
        raise AuthorityRefusal('invalid_params') from None
    authorize(connection, ref, params, capability)
    live = connection.authority.sessions.get(ref.session_id)
    if live is None:
        raise AuthorityRefusal('not_found')
    session_key = str(getattr(live, 'route', '') or '')
    platform = live.source.platform.value if live.source is not None else 'local'
    work = partial(_run, verb, live.mcp_view_key, session_key, platform, request)
    # A tool call can wait for an approval whose answer arrives on this same socket, so it must not hold the queue.
    return DeferredReply(work) if verb == 'call_tool' else await asyncio.to_thread(work)


def _run(verb, view_key, session_key, platform, request):
    from approval.context import reset_current_session_key, set_current_session_key
    from tui_gateway import methods_mcp_apps as legacy

    view = app_host.get_view(view_key, request.view_token)
    if view is None:
        raise _refusal(4064, 'unknown MCP App view')
    # The approval key identifies the callback. The platform keeps consent off the daemon's stdin.
    tokens = set_session_vars(platform=platform, session_key=session_key)
    token = set_current_session_key(session_key)
    try:
        if verb == 'view':
            return legacy._view_payload(view)
        if verb == 'read_resource':
            return legacy._read(view, legacy._server(view), request.uri)
        return legacy._call_app_tool(view, request.name, request.arguments)
    except legacy._Refusal as refusal:
        raise _refusal(*refusal.args) from None
    except (OSError, RuntimeError, ValueError, KeyError, TimeoutError) as exc:
        logger.warning('mcp.app request failed (%s)', type(exc).__name__)
        raise _refusal(5034, 'MCP App request failed') from None
    finally:
        reset_current_session_key(token)
        clear_session_vars(tokens)
