"""A queued /compress at the turn boundary: a storage error there neither ends the drain nor drops it, and
one accepted while the next claim already waits for the gate still runs before that queued message."""
import asyncio
import sqlite3

import pytest

from gateway import session_authority, session_finite, session_mutations
from persistence.core.errors import AuthorityRefusal
from persistence.sqlite._backend import translated
from tests.gateway.test_session_authority_cancel_settlement import ACTOR, REF, _authority, _submit
from tests.waiting import async_wait_until


@pytest.mark.asyncio
@pytest.mark.parametrize('fault', ['storage_error', 'late_accept'])
async def test_queued_compress_runs_before_the_next_message(tmp_path, monkeypatch, fault):
    db, authority = _authority(tmp_path, monkeypatch)
    monkeypatch.setattr(session_authority, '_CLAIM_RETRY_MIN_S', 0.05)
    live = authority.sessions['s']
    started, release, ran = asyncio.Event(), asyncio.Event(), []

    async def execute(authority, ref, row):
        ran.append(row['request_id'])
        if row['request_id'] == 'A':
            started.set()
            await release.wait()
        return 'done ' + row['request_id']
    monkeypatch.setattr(session_finite, 'execute_finite_admission', execute)

    async def mutate(authority, actor, ref, params, **_):
        if params['request_id'] != 'C':
            ran.append(params['request_id'])
            return {'status': 'compressed', 'summary': {'headline': 'Compressed: 4 → 2 messages'}}
        if fault == 'late_accept':  # the turn ends, and the next claim waits, while this answer is under way
            release.set()
            await async_wait_until(lambda: live.claim_gate._waiters, timeout=10, what='the next claim at the gate')
        raise AuthorityRefusal('session_busy')
    monkeypatch.setattr(session_mutations, '_mutate_session', mutate)
    with db:
        await _submit(authority, 'A')
        await asyncio.wait_for(started.wait(), 10)
        follower = await _submit(authority, 'B')
        waiter = authority.waiters.setdefault(follower.admission_id, asyncio.get_running_loop().create_future())
        reply = await session_mutations._owned_mutation(authority, ACTOR, REF, {
            'session_id': 's', 'request_id': 'C', 'operation': 'compress', 'payload': {'focus': 'dates'},
            'expected_revision': 0, 'expected_generation': 0})
        assert reply['status'] == 'deferred'
        if fault == 'storage_error':
            read, failed = authority.persistence.sessions.get, []

            def locked_once(*args, **kwargs):
                if not failed and live.claim_gate.locked():  # the boundary's own read
                    failed.append(True)
                    with translated():
                        raise sqlite3.OperationalError('database is locked')
                return read(*args, **kwargs)
            monkeypatch.setattr(authority.persistence.sessions, 'get', locked_once)
            release.set()
        assert await asyncio.wait_for(waiter, 10) == 'done B'
        await asyncio.wait_for(live.task, 5)
    assert ran == ['A', 'deferred-compress:C', 'B']
