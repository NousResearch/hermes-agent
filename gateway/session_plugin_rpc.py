"""``plugin.<plugin_id>.<name>`` calls and session-scoped plugin events on the session authority.

A plugin method gets the gate of a plugin slash command (``session:control``); a call naming a
``session_id`` also passes that session's authorization (profile, owner of a local session, a
superseded conversation is read-only). Any client this gateway authenticated can reach it, so a plugin
method carries the trust of a plugin tool. The handler runs off the loop, in the owning profile's scope.
"""
import asyncio
import contextlib
import json
import logging

from hermes_cli.plugins_dispatch import resolve_plugin_command_result
from persistence.core.errors import AuthorityRefusal

logger = logging.getLogger(__name__)


async def _off_loop(connection, func):
    """``func()`` on the runner's turn pool (context copied), as plugin slash handlers run: a slow or
    hung plugin must not hold the loop's shared default pool, which core dispatch also uses. A bare
    runner without that pool (a test peer) uses ``asyncio.to_thread``."""
    offload = getattr(getattr(connection.authority, 'runner', None), '_run_in_executor_with_context', None)
    return await (offload(func) if offload is not None else asyncio.to_thread(func))


async def resolve_plugin_rpc(connection, method):
    """The plugin handler serving ``method``, looked up in a worker: discovery waits on the lock a
    concurrent ``reload-plugins`` holds, which must stall this call only, never the gateway loop."""
    from hermes_cli.plugin_events import PLUGIN_EVENT_PREFIX
    if not isinstance(method, str) or not method.startswith(PLUGIN_EVENT_PREFIX):
        return None
    from hermes_cli.plugin_rpc import plugin_rpc_handler
    return await _off_loop(connection, lambda: plugin_rpc_handler(method))


async def call_plugin_rpc(connection, ref, method, handler, params):
    if ref.session_id is not None and not isinstance(ref.session_id, str):
        raise AuthorityRefusal('invalid_params', field='session_id')
    if ref.session_id:
        from gateway.session_busy_controls import authorize
        authorize(connection, ref, params, 'session:control')
    else:
        from gateway.session_authorities import require_serving
        require_serving(connection.authority)
        if 'session:control' not in connection.actor.capabilities:
            raise AuthorityRefusal('permission_denied')
    try:
        # Resolved in the worker: an ``async def`` handler's body must not run on the gateway loop.
        result = await _off_loop(connection, lambda: resolve_plugin_command_result(
            handler(dict(params), session_id=ref.session_id or None)))
        return json.loads(json.dumps(result, allow_nan=False))  # NaN/Infinity: not JSON, an error
    except Exception as exc:  # the call's only answer: a plugin failure is the client's error, not a crash
        logger.warning('plugin RPC %s failed', method, exc_info=True)
        raise AuthorityRefusal('plugin_rpc_failed', field=method, detail=f'{type(exc).__name__}: {exc}') from exc


def publish_session_event(session_id, event_type, payload) -> bool:
    """Publish on the event stream of the live session ``session_id`` names in the caller's profile;
    True when a live viewer took the frame (it is in the session's replay either way). False too when
    that profile's authority does not hold it: session ids are per-profile, so no other is searched."""
    found = _find_live(session_id)
    if found is None:
        return False
    key, live = found
    return live.event_stream.publish(key, payload, event_type=event_type)


# The window took the request, then moved to another agent before its handler was done (the desktop's
# ``JSON_RPC_REQUEST_ABANDONED``). Unanswered; unlike a decline, not for the next window.
ABANDONED_CODE = 4409


def ask_session_client(session_id, params, *, timeout):
    """One ``plugin.request`` to the viewers of the live session ``session_id`` names in the caller's
    profile: their ``PluginRequestResult`` dict, or None when no viewer answered (none attached, every
    one declined, the calling tool's turn was stopped, or the deadline passed).

    Asked of ONE viewer at a time, in attach order, each alone (``ask_transport``): the plugin's
    handler may change something (edit a document), so two windows showing the chat must never both
    run it. Only a viewer that declines (not showing the chat, the plugin's desktop half off, a
    terminal) or was already gone passes it to the next; the deadline is shared. One that disconnects
    after receiving it may still be running it, so that ends the call unanswered. Never replayed to a
    reconnecting viewer, for the same reason."""
    import time

    from gateway.session_server_requests import _DECLINE_CODES, ask_transport
    from tools.context import is_interrupted
    found = _find_live(session_id)
    if found is None:
        return None
    key, live = found
    deadline = time.monotonic() + timeout
    for transport in list(live.event_stream.fanout.transports()):
        remaining = deadline - time.monotonic()
        if remaining <= 0 or is_interrupted():
            return None
        if getattr(transport, "closed", False):
            continue  # gone before it was asked: never received it
        result, error = ask_transport(live.event_stream, key, "plugin.request", params, target=transport,
                                      cancelled=is_interrupted, timeout=remaining)
        if result is not None:
            return result
        if error is not None and error.get("code") == ABANDONED_CODE:
            return None  # it may have acted already: never passed on
        if error is not None and error.get("code") not in _DECLINE_CODES:
            return {"ok": False, "error": str(error.get("message") or "the window refused the request")}
        if error is None:
            return None  # stopped, out of time, or disconnected while it may still be acting
    return None


def _find_live(session_id):
    """``_live`` in the caller's profile's authority; None when this process holds none."""
    from gateway.run_api import _ACTIVE_RUNNER
    from gateway.session_authorities import active_authority
    authority = active_authority(_ACTIVE_RUNNER) if _ACTIVE_RUNNER is not None else None
    return _live(authority, session_id) if authority is not None else None


def _live(authority, session_id):
    """``(conversation id, live session)`` for ``session_id``: the conversation's own id, or the current id
    of its resident agent (compression gives the agent a new one; the viewers stay on the conversation)."""
    sessions = authority.sessions
    if (live := sessions.get(session_id)) is not None:
        return session_id, live
    from gateway.session_contract import SessionRef
    for key, live in list(sessions.items()):
        with contextlib.suppress(KeyError):  # evicted since the listing
            if getattr(authority.agent(SessionRef(authority.profile_id, key)), 'session_id', None) == session_id:
                return key, live
    return None
