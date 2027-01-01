"""``complete.path`` on the shared gateway: the sidecar's path / ``@`` listing, rooted in one chat's folder.

The Ink TUI and Desktop ask their canonical connection for composer completions. The listing is the
sidecar's own (``tui_gateway/methods_complete.py``). A session's root is its frozen policy cwd, never a
cwd the client sends: a picked ``@file:`` reference resolves there. An unsent chat has no policy yet, so
a client that marks the request ``draft`` and sends its create's ``cwd`` / ``cwd_explicit`` gets the
folder ``session.create`` would give it. Without the mark a request naming no session lists nothing: an
older client asks on a socket that need not belong to the agent its message goes to.
"""
import asyncio
import json
from pathlib import Path

from gateway.session_busy_controls import authorize
from persistence.core.errors import AuthorityRefusal

_DRAFT_FIELDS = frozenset({'draft', 'cwd_explicit'})


def _draft_root(params):
    """The folder an unsent chat will work in, or None when this host cannot list it. Profile scope required."""
    from gateway.session_policy import create_workspace, terminal_uses_host_cwd
    from hermes_constants import get_hermes_home
    from terminal_backends.terminal_scope import build_profile_terminal_scope
    if not terminal_uses_host_cwd(build_profile_terminal_scope(get_hermes_home())):
        return None
    try:
        return create_workspace({key: params[key] for key in ('cwd', 'cwd_explicit') if key in params})[0]
    except AuthorityRefusal:
        return None  # the create would be refused too; completion is advisory, so nothing


async def complete_path(connection, ref, params):
    if (set(params) - {'session_id', 'profile', 'word', 'cwd', *_DRAFT_FIELDS}
            or any(not isinstance(value, bool if key in _DRAFT_FIELDS else str) for key, value in params.items())):
        raise AuthorityRefusal('invalid_params')
    word = params.get('word', '')
    if not word or not (ref.session_id or params.get('draft')):
        return {'items': []}
    authority = connection.authority
    policy = None
    if ref.session_id:
        if ref.session_id not in authority.sessions:
            raise AuthorityRefusal('not_found')
        authorize(connection, ref, params, 'session:read')
        from gateway.session_policy import policy_for_source, terminal_uses_host_cwd
        policy = policy_for_source(authority.runner, authority.sessions[ref.session_id].source)
        try:
            terminal = json.loads(policy.terminal_json) if policy is not None else None
        except (json.JSONDecodeError, TypeError):
            terminal = None  # a corrupt frozen policy cannot name a host cwd; advisory, so nothing
        if not isinstance(terminal, dict) or not terminal_uses_host_cwd(terminal):
            # A remote or sandboxed backend's tree is not this host's; completion is advisory, so nothing.
            return {'items': []}
    elif 'session:create' not in connection.actor.capabilities:
        # No session to be let into: listing a folder needs the right to start a chat in it.
        raise AuthorityRefusal('permission_denied')
    # The listing helpers are bound onto the sidecar module's globals (method_ctx.bind_module).
    from tui_gateway import server

    def listing():
        from gateway.run import _profile_runtime_scope
        with _profile_runtime_scope(Path(authority.profile_id)):
            root = policy.cwd if policy else _draft_root(params)
            return server._path_completion_items(word, root, None, True) if root else []

    return {'items': await asyncio.to_thread(listing)}
