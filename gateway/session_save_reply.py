"""``projects.save_reply`` on the shared gateway: save one reply of an owned chat as a project source.

The sidecar handler looks the chat up in its own session table, which never holds an authority
session, so a Desktop chat the gateway owns got "session not found". This reads the reply from the
conversation's current physical session and saves it into the project owning the session's frozen
policy folder (or ``project_id``), under the session's profile home. Only the reply's own text is
kept (``projects_db.pick_reply``); tool calls, tool results and reasoning are never copied.
"""
import asyncio
from pathlib import Path

from gateway.session_busy_controls import authorize
from persistence.core.errors import AuthorityRefusal

_FIELDS = frozenset({'session_id', 'profile', 'message_id', 'project_id', 'label'})


def _save(store, target, cwd, profile_home, params):
    from gateway.run import _profile_runtime_scope
    from hermes_cli import projects_db as pdb
    with _profile_runtime_scope(profile_home):
        rows = [r.as_wire_row() for r in store.messages.read_transcript(target)]
        try:
            mid, text = pdb.pick_reply(rows, params.get('message_id'))
        except ValueError as exc:
            raise AuthorityRefusal('invalid_params', field='message_id', detail=str(exc)) from exc
        with pdb.connect_closing() as conn:
            ref = str(params.get('project_id') or '').strip()
            proj = pdb.get_project(conn, ref) if ref else (pdb.project_for_path(conn, cwd) if cwd else None)
            if proj is None:
                raise AuthorityRefusal('not_found', field='project', detail='this chat is not in a project')
            label = str(params.get('label') or '').strip() or f'reply-{target[:12]}-{mid}'
            src = pdb.add_reply_source(conn, proj.id, body=text, label=label, session_id=target,
                                       message_id=mid or None)
        return {'source': src.to_dict(), 'project': proj.to_dict()}


async def save_reply(connection, ref, params):
    if set(params) - _FIELDS or any(
            params.get(k) is not None and not isinstance(params[k], str) for k in ('project_id', 'label')):
        raise AuthorityRefusal('invalid_params')
    authority = connection.authority
    if not ref.session_id or ref.session_id not in authority.sessions:
        raise AuthorityRefusal('not_found')
    authorize(connection, ref, params, 'session:submit')
    from gateway.session_ancillary import physical_target
    from gateway.session_persistence import authority_persistence
    from gateway.session_policy import policy_for_source
    policy = policy_for_source(authority.runner, authority.sessions[ref.session_id].source)
    return await asyncio.to_thread(
        _save, authority_persistence(authority), physical_target(authority, ref),
        policy.cwd if policy is not None else None, Path(authority.profile_id), params)
