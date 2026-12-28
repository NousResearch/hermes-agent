"""An adopted pre-gateway chat whose creation receipt is gone keeps only its legacy binding (#155582).

Nothing restores it: every open answers ``storage_unavailable`` and ``hermes sessions adopt`` does not offer it
(the row is bound). Its owner can still delete it from the client, so it stops being retried for good.
"""
import sqlite3
from contextlib import closing

import pytest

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
    assert reopened['error']['data']['reason'] == 'storage_unavailable'
    deleted = await desktop.dispatch({'id': 4, 'method': 'session.mutate', 'params': {
        'session_id': sid, 'request_id': 'delete', 'expected_revision': db.sessions.get(sid).runtime_revision,
        'expected_generation': 0, 'operation': 'delete', 'payload': {}}})
    assert deleted.get('result', {}).get('deleted_ids') == [sid], deleted
    assert db.sessions.get(sid) is None
    gone = await desktop.dispatch({'id': 5, 'method': 'session.resume', 'params': {'session_id': sid}})
    assert gone['error']['data']['reason'] == 'not_found'
