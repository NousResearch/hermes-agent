"""``session.worktrees {session_id}``: the git checkouts a conversation and its subagents worked in.

The record is ``agent/session_worktrees.py``'s ``_worktrees`` key on the conversation's live tip
(compression copies it forward, writes land on the tip). A row whose folder is gone is dropped here:
a removed worktree is finished work. Each row's ``branch`` is read from the checkout's ``HEAD`` at
call time, so a lane that switched branches reports the branch it is on now. Stored reads only: no
agent is built and no ``git`` process runs.
"""
import asyncio
from functools import partial
import os

from persistence.core.errors import AuthorityRefusal

from gateway.session_busy_controls import authorize
from gateway.session_persistence import authority_persistence


def handlers(connection):
    return {'session.worktrees': partial(session_worktrees, connection)}


async def session_worktrees(connection, ref, params):
    if set(params) - {'session_id', 'profile'} or not isinstance(ref.session_id, str) or not ref.session_id:
        raise AuthorityRefusal('invalid_params')
    authority = connection.authority
    if ref.session_id not in authority.sessions:
        raise AuthorityRefusal('not_found')
    authorize(connection, ref, params, 'session:read')
    return await asyncio.to_thread(_read, authority, ref)


def _read(authority, ref):
    from agent.session_worktrees import MODEL_CONFIG_KEY, head_branch, main_checkout, stored_entries
    from gateway.session_ancillary import physical_target
    store = authority_persistence(authority)
    tip = store.lineage.tip(physical_target(authority, ref))
    rows = []
    for entry in stored_entries(store.sessions.get_model_config_value(tip, MODEL_CONFIG_KEY)):
        path = entry['path']
        if not os.path.isdir(path):
            continue
        sub, goal = entry.get('subagent_id'), entry.get('goal')
        rows.append({'path': path, 'branch': head_branch(path), 'repo': main_checkout(path),
                     'subagent_id': sub if isinstance(sub, str) and sub else None,
                     'goal': goal if isinstance(goal, str) and goal else None})
    return {'worktrees': rows}
