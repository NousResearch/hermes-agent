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

from gateway.session_persistence import authority_persistence
from gateway.session_stored_reads import _readable_target


def handlers(connection):
    return {'session.worktrees': partial(session_worktrees, connection)}


async def session_worktrees(connection, ref, params):
    if set(params) - {'session_id', 'profile'} or not isinstance(ref.session_id, str) or not ref.session_id:
        raise AuthorityRefusal('invalid_params')
    # session.transcript's check: a stored conversation not loaded yet is readable too.
    target = _readable_target(connection, ref, params)
    return await asyncio.to_thread(_read, connection.authority, target)


def _read(authority, target):
    from agent.session_worktrees import head_branch, main_checkout, stored_entries
    from persistence.workers.vocabulary import WORKTREES_MODEL_CONFIG_KEY
    store = authority_persistence(authority)
    tip = store.lineage.tip(target)
    rows = []
    for entry in stored_entries(store.sessions.get_model_config_value(tip, WORKTREES_MODEL_CONFIG_KEY)):
        path = entry['path']
        if not os.path.isdir(path):
            continue
        sub, goal = entry.get('subagent_id'), entry.get('goal')
        rows.append({'path': path, 'branch': head_branch(path), 'repo': main_checkout(path),
                     'subagent_id': sub if isinstance(sub, str) and sub else None,
                     'goal': goal if isinstance(goal, str) and goal else None})
    return {'worktrees': rows}
