"""``complete.path`` on the shared gateway: the sidecar's path / ``@`` listing, rooted in one chat's folder.

The Ink TUI and Desktop ask their canonical connection for composer completions. The listing is the
sidecar's own (``tui_gateway/methods_complete.py``). A session's root is its frozen policy cwd, never a
cwd the client sends: a picked ``@file:`` reference resolves there. A chat with no session yet has no
policy, so its root is the folder ``session.create`` would give it: the one the client names, else the
profile's default.
"""
import asyncio
import json
from pathlib import Path

from gateway.session_busy_controls import authorize
from persistence.core.errors import AuthorityRefusal


def _draft_root(cwd):
    """The folder an unsent chat will work in, or None when this host cannot list it. Profile scope required."""
    from gateway.session_policy import default_workspace, terminal_uses_host_cwd
    from hermes_constants import get_hermes_home
    from terminal_backends.terminal_scope import build_profile_terminal_scope
    if not terminal_uses_host_cwd(build_profile_terminal_scope(get_hermes_home())):
        return None
    root = Path(cwd or default_workspace())
    return str(root) if root.is_absolute() and root.is_dir() else None


async def complete_path(connection, ref, params):
    if (set(params) - {'session_id', 'profile', 'word', 'cwd'}
            or any(not isinstance(value, str) for value in params.values())):
        raise AuthorityRefusal('invalid_params')
    word = params.get('word', '')
    if not word:
        return {'items': []}
    authority = connection.authority
    policy = None
    if ref.session_id:
        if ref.session_id not in authority.sessions:
            raise AuthorityRefusal('not_found')
        authorize(connection, ref, params, 'session:read')
        from gateway.session_policy import policy_for_source, terminal_uses_host_cwd
        policy = policy_for_source(authority.runner, authority.sessions[ref.session_id].source)
        if policy is None or not terminal_uses_host_cwd(json.loads(policy.terminal_json)):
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
            root = policy.cwd if policy else _draft_root(params.get('cwd'))
            return server._path_completion_items(word, root, None, True) if root else []

    return {'items': await asyncio.to_thread(listing)}
