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


@pytest.mark.asyncio
@pytest.mark.parametrize('refusals, outcome, tries', [
    (['revision_conflict'], 'compacted', 2),  # a rename or automatic title landed during the summary
    (['session_busy'] * 99, 'failed', 3),     # a worker never lets go: reported, not left pending
])
async def test_queued_compress_always_ends_in_an_outcome(tmp_path, monkeypatch, refusals, outcome, tries):
    from gateway import session_deferred_compress as deferred
    db, authority = _authority(tmp_path, monkeypatch)
    monkeypatch.setattr(deferred, '_BUSY_RETRY_S', 0)
    monkeypatch.setattr(deferred, '_BUSY_RETRIES', 2)
    live, calls, frames, left = authority.sessions['s'], [], [], list(refusals)

    async def mutate(*_args, **_kwargs):
        calls.append(1)
        if left:
            raise AuthorityRefusal(left.pop(0))
        return {'status': 'compressed', 'summary': {'headline': 'Compressed: 4 → 2 messages'}}
    monkeypatch.setattr(session_mutations, '_mutate_session', mutate)
    monkeypatch.setattr(live.event_stream, 'publish', lambda sid, payload, event_type: frames.append((event_type, payload)))
    live.deferred_compress = {'actor': ACTOR, 'ref': REF, 'owner': REF, 'request_id': 'C',
                              'payload': {'focus': 'dates'}, 'compactions': 0}
    with db:
        await deferred.apply_deferred_compress(authority, REF, live)
    assert live.deferred_compress is None and len(calls) == tries
    assert frames[-1][1]['outcome'] == outcome
    usage = [payload['usage']['context_used'] for kind, payload in frames if kind == 'session.usage']
    assert usage == ([0] if outcome == 'compacted' else [])  # the meter clears without waiting for a turn


@pytest.mark.asyncio
@pytest.mark.parametrize('running, outcome', [(False, 'compacted'), (True, 'failed')])
async def test_queued_compress_on_a_messaging_chat_runs_ahead_of_a_waiting_message(tmp_path, monkeypatch, running, outcome):
    from gateway import session_deferred_compress as deferred
    from gateway.config import GatewayConfig, Platform
    from gateway.run import GatewayRunner
    from gateway.session import SessionSource
    from gateway.session_authority import initialize_session_authority
    from gateway.slash_commands_session import ManualCompressionOutcome
    from tests.fixtures.storage_seed import seed_messages
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setattr(deferred, '_BUSY_RETRIES', 0)
    runner = GatewayRunner(GatewayConfig())
    authority = await initialize_session_authority(runner, profile_id='owned', instance_id='owner')
    ref = authority.register(SessionSource(platform=Platform.TELEGRAM, chat_id='5150', user_id='u', chat_type='dm'))
    store, live, frames = authority.persistence, authority.sessions[ref.session_id], []
    seed_messages(store, ref.session_id, *({'role': ('user', 'assistant')[i % 2], 'content': f'turn {i}'} for i in range(6)))

    async def compress(*_args, **_kwargs):
        return ManualCompressionOutcome('Compressed: 6 → 2 messages', 'compressed', message_count=2)
    monkeypatch.setattr(runner, '_run_manual_compression_outcome', compress)
    monkeypatch.setattr(live.event_stream, 'publish', lambda sid, payload, event_type: frames.append(payload))
    store.admissions.admit(epoch=authority.epoch, principal_id='messaging:u', session_id=ref.session_id,
                           request_id='waiting', payload={'text': 'next'})
    if running:
        store.admissions.claim(epoch=authority.epoch, session_id=ref.session_id)
    live.deferred_compress = {'actor': ACTOR, 'ref': ref, 'owner': ref, 'request_id': 'C',
                              'payload': {'focus': 'dates'}, 'compactions': 0}
    await deferred.apply_deferred_compress(authority, ref, live)
    assert frames[-1]['outcome'] == outcome, frames[-1]
