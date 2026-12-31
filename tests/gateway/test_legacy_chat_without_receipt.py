"""An adopted pre-gateway chat whose creation receipt is gone keeps only its legacy binding (#155582).

Nothing restores it: every open answers ``receipt_missing`` (the receipt row is gone — a corrupt
one would answer ``storage_unavailable``) and ``hermes sessions adopt`` does not offer it
(the row is bound). Its owner can still delete it from the client, so it stops being retried for good.
"""
import json
import sqlite3
from contextlib import closing

import pytest

from persistence.core.errors import AuthorityRefusal
from tests.fixtures.storage_seed import seed_messages, seed_session
from tests.gateway.test_legacy_client_label_adoption import _owner


@pytest.mark.asyncio
async def test_the_owner_deletes_an_adopted_chat_whose_receipt_is_gone(tmp_path, monkeypatch):
    from gateway.session_mutations import retire_live_sessions
    store, desktop = await _owner(tmp_path, monkeypatch, {'gui': []})
    db, sid = store.persistence, '20261203_231731_675bdc'
    seed_session(db, sid, 'tui', model='m', cwd=str(tmp_path))
    seed_messages(db, sid, {'role': 'user', 'content': 'hi'})
    db.sessions.end(sid, 'ws_orphan_reap')
    resumed = await desktop.dispatch({'id': 1, 'method': 'session.resume', 'params': {'session_id': sid}})
    assert resumed.get('result', {}).get('session_id') == sid, resumed
    await desktop.dispatch({'id': 2, 'method': 'session.detach', 'params': {
        'session_id': sid, 'subscription_id': resumed['result']['subscription_id']}})
    retire_live_sessions(desktop.authority, [sid])
    with closing(sqlite3.connect(db.scope.profile_dir / 'state.db')) as conn, conn:
        conn.execute('DELETE FROM state_meta WHERE key=?', ('gateway.local_policy.v1:' + sid,))
        assert conn.execute('SELECT 1 FROM state_meta WHERE key=?', ('gateway.local_legacy.v1:' + sid,)).fetchone()

    reopened = await desktop.dispatch({'id': 3, 'method': 'session.resume', 'params': {'session_id': sid}})
    # The receipt row was deleted above, so the open names the absent-receipt reason: ``receipt_missing``
    # (t_f4800267's rename of the row-is-None branch), terminal for that resume. The delete below is the
    # way out and still answers for it (session_mutations' hatch accepts both absent and corrupt receipts).
    assert reopened['error']['data']['reason'] == 'receipt_missing'
    deleted = await desktop.dispatch({'id': 4, 'method': 'session.mutate', 'params': {
        'session_id': sid, 'request_id': 'delete', 'expected_revision': db.sessions.get(sid).runtime_revision,
        'expected_generation': 0, 'operation': 'delete', 'payload': {}}})
    assert deleted.get('result', {}).get('deleted_ids') == [sid], deleted
    assert db.sessions.get(sid) is None
    gone = await desktop.dispatch({'id': 5, 'method': 'session.resume', 'params': {'session_id': sid}})
    assert gone['error']['data']['reason'] == 'not_found'


_POLICY, _LEGACY = 'gateway.local_policy.v1:', 'gateway.local_legacy.v1:'


def _sql(db, *statements):
    with closing(sqlite3.connect(db.scope.profile_dir / 'state.db')) as conn, conn:
        return [conn.execute(sql, params).fetchall() for sql, params in statements]


def _delete(authority, actor, sid):
    from gateway.session_contract import SessionRef
    from gateway.session_mutations import mutate_session
    row = authority.persistence.sessions.get(sid)
    return mutate_session(authority, actor, SessionRef(authority.profile_id, sid), {
        'session_id': sid, 'request_id': 'delete-' + sid, 'operation': 'delete', 'payload': {},
        'expected_revision': row.runtime_revision, 'expected_generation': row.runtime_generation})


async def _chat(tmp_path, monkeypatch):
    """A closed local chat: ``(authority, its owner with control, store, creation id, route, user)``."""
    from dataclasses import replace
    from gateway.session_mutations import retire_live_sessions
    from tests.gateway.test_session_end_delegations import _local
    _runner, authority, ref, actor = await _local(tmp_path, monkeypatch)
    db, root = authority.persistence, ref.session_id
    row = db.sessions.get(root)
    retire_live_sessions(authority, [root])
    return authority, replace(actor, capabilities=actor.capabilities | {'session:control'}), db, root, row.session_key, row.user_id


async def _reset_chat(tmp_path, monkeypatch):
    """A local chat reset once by ``/new`` (``seg-2``), whose second segment was then compressed into ``seg-3``, with a
    fork of its first segment that carries the chat's identity but is no step of it."""
    from persistence.conversation.sessions import SessionLineageKind
    authority, owner, db, root, route, user = await _chat(tmp_path, monkeypatch)
    seed_messages(db, root, {'role': 'user', 'content': 'before /new'})
    db.bindings.reset_target(epoch=authority.epoch, parent_session_id=root,
                             entry=dict(db.bindings.receipt(root).entry, session_id='seg-2'))
    seed_messages(db, 'seg-2', {'role': 'user', 'content': 'after /new'})
    seed_session(db, 'seg-3', 'cli', parent_session_id='seg-2', session_key=route, chat_id=root, user_id=user)
    db.sessions.end('seg-2', 'compression')
    seed_messages(db, 'seg-3', {'role': 'user', 'content': 'after compression'})
    seed_session(db, 'fork', 'cli', parent_session_id=root, lineage_kind=SessionLineageKind.BRANCH,
                 session_key=route, chat_id=root, user_id=user)
    return authority, owner, db, root, route


@pytest.mark.asyncio
@pytest.mark.parametrize('legacy', [False, True], ids=['receipt_gone', 'legacy_binding_only'])
@pytest.mark.parametrize('named', ['root', 'tip'])
async def test_deleting_a_reset_chat_without_its_receipt_takes_every_segment(tmp_path, monkeypatch, named, legacy):
    """#155582: with its receipt gone, a ``/new``-reset chat's delete took only the named row: by the root it left the
    later segments (and the route on the tip), by the tip it left the root. The delete recovers the chat's verified
    segments from the rows (each ``_reset_from`` child and compression step with the chat's id, route and user, no
    fork), fences every one idle, and takes them all with the route and any legacy binding."""
    authority, owner, db, root, route = await _reset_chat(tmp_path, monkeypatch)
    _sql(db, ('DELETE FROM state_meta WHERE key=?', (_POLICY + root,)),
         *([('INSERT INTO state_meta(key,value) VALUES(?,?)', (_LEGACY + root, '{}'))] if legacy else []))
    segments = [root, 'seg-2', 'seg-3']
    target = root if named == 'root' else 'seg-3'
    _sql(db, ("INSERT INTO worker_executions(execution_id, session_id, kind, owner_epoch, generation, status, "
              "adoption_digest) VALUES('busy', 'seg-2', 'child', 1, 0, 'running', 'x')", ()))
    with pytest.raises(AuthorityRefusal, match='session_busy'):
        await _delete(authority, owner, target)
    assert all(db.sessions.get(sid) is not None for sid in segments)
    _sql(db, ("UPDATE worker_executions SET status='terminal' WHERE execution_id='busy'", ()))

    deleted = await _delete(authority, owner, target)
    assert sorted(deleted['deleted_ids']) == sorted(segments) and deleted['deleted_ids'][0] == target
    assert all(db.sessions.get(sid) is None for sid in segments)
    assert db.sessions.get('fork').parent_session_id is None
    left = _sql(db, ('SELECT key FROM state_meta WHERE key IN (?,?)', (_POLICY + root, _LEGACY + root)),
                ('SELECT session_key FROM gateway_routing WHERE session_key=?', (route,)))
    assert left == [[], []]


@pytest.mark.asyncio
@pytest.mark.parametrize('bad_receipt', ['{', '{}', '[]', 'missing_lineage'])
async def test_a_segment_of_a_chat_whose_receipt_does_not_decode_refuses_whole(tmp_path, monkeypatch, bad_receipt):
    """#155582: the delete of a later segment of a chat whose owner receipt is invalid or missing its verified
    lineage resolved to the segment itself, so it deleted that segment alone. It resolves to the owner, whose
    unreadable or invalid lineage refuses the delete."""
    authority, owner, db, root, _route = await _reset_chat(tmp_path, monkeypatch)
    if bad_receipt == 'missing_lineage':
        saved = json.loads(_sql(db, ('SELECT value FROM state_meta WHERE key=?', (_POLICY + root,)))[0][0][0])
        saved.pop('lineage', None)
        value = json.dumps(saved)
    else:
        value = bad_receipt
    _sql(db, ('UPDATE state_meta SET value=? WHERE key=?', (value, _POLICY + root)))
    with pytest.raises(AuthorityRefusal, match='storage_unavailable'):
        await _delete(authority, owner, 'seg-2')
    assert all(db.sessions.get(sid) is not None for sid in (root, 'seg-2', 'seg-3'))


@pytest.mark.asyncio
@pytest.mark.parametrize('ancestor_user', ['test-owner', 'another-login'])
async def test_a_chat_never_leaves_an_earlier_segment_behind(tmp_path, monkeypatch, ancestor_user):
    """#155582: an adopted chat whose pre-receipt compression ancestor the owner walk cannot prove the actor's (another
    login stamped it) deleted the tip and left that ancestor. An ancestor the walk takes goes with the chat; one it
    cannot take refuses the whole delete."""
    authority, owner, db, root, _route, _user = await _chat(tmp_path, monkeypatch)
    seed_session(db, 'pre-receipt', 'cli', user_id=ancestor_user)
    seed_messages(db, 'pre-receipt', {'role': 'user', 'content': 'before the receipt'})
    db.sessions.end('pre-receipt', 'compression')
    _sql(db, ('UPDATE sessions SET parent_session_id=? WHERE id=?', ('pre-receipt', root)))
    if ancestor_user == 'test-owner':
        assert sorted((await _delete(authority, owner, root))['deleted_ids']) == sorted([root, 'pre-receipt'])
        assert db.sessions.get('pre-receipt') is None and db.sessions.get(root) is None
        return
    with pytest.raises(AuthorityRefusal, match='permission_denied'):
        await _delete(authority, owner, root)
    assert db.sessions.get(root) is not None and db.sessions.get('pre-receipt') is not None
