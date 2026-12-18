"""``complete.path`` on the shared gateway: the sidecar's path / ``@`` listing, rooted in one session's folder.

The Ink TUI asks its canonical connection for composer completions. The listing is the sidecar's own
(``tui_gateway/methods_complete.py``); its root is the session's frozen policy cwd, never a cwd the
client sends or the daemon's own folder.

``@app:`` account rows are no folder listing: a new-chat draft picks its account before the first turn
creates a session, and the rows do not depend on the terminal backend. They are served only for this
connection's own authenticated profile (``dispatch`` already routed a ``profile`` param to its owner or
refused it); a profile this authority does not serve is refused, never answered with this one's accounts.
"""
import asyncio
import json
import logging
from pathlib import Path

from gateway.session_busy_controls import authorize
from persistence.core.errors import AuthorityRefusal

logger = logging.getLogger(__name__)


async def complete_path(connection, ref, params):
    if (set(params) - {'session_id', 'profile', 'word', 'cwd'}
            or any(not isinstance(value, str) for value in params.values())):
        raise AuthorityRefusal('invalid_params')
    word = params.get('word', '')
    if word.startswith('@app:'):
        return {'items': await _account_items(connection, ref, params, word[len('@app:'):])}
    if not word or not ref.session_id:
        return {'items': []}
    authority = connection.authority
    if ref.session_id not in authority.sessions:
        raise AuthorityRefusal('not_found')
    authorize(connection, ref, params, 'session:read')
    from gateway.session_policy import policy_for_source, terminal_uses_host_cwd
    policy = policy_for_source(authority.runner, authority.sessions[ref.session_id].source)
    if policy is None or not terminal_uses_host_cwd(json.loads(policy.terminal_json)):
        # A remote or sandboxed backend's tree is not this host's; completion is advisory, so nothing.
        return {'items': []}
    # The listing helpers are bound onto the sidecar module's globals (method_ctx.bind_module).
    from tui_gateway import server

    def listing():
        from gateway.run import _profile_runtime_scope
        with _profile_runtime_scope(Path(authority.profile_id)):
            return server._path_completion_items(word, policy.cwd, None, True)

    return {'items': await asyncio.to_thread(listing)}


async def _account_items(connection, ref, params, query):
    """``@app:`` rows for this connection's own profile, with or without a session yet."""
    authority = connection.authority
    if ref.session_id:
        if ref.session_id not in authority.sessions:
            raise AuthorityRefusal('not_found')
        authorize(connection, ref, params, 'session:read')
    else:
        actor = connection.actor
        if 'session:read' not in actor.capabilities or actor.profile_id != authority.profile_id:
            raise AuthorityRefusal('permission_denied')
        from hermes_cli.profiles import profile_matches_home
        if params.get('profile') and not profile_matches_home(params['profile'], Path(authority.profile_id)):
            raise AuthorityRefusal('profile_mismatch')

    def rows():
        from gateway.run import _profile_runtime_scope
        from tools.connectors.account_pin import completion_items
        with _profile_runtime_scope(Path(authority.profile_id)):
            try:
                return completion_items(query)
            except Exception:  # health: allow BLE001 -- advisory rows; the pin is re-checked when the turn is sent
                logger.debug('@app: account completion failed', exc_info=True)
                return []

    return await asyncio.to_thread(rows)
