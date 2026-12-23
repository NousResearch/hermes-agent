"""A Discard that lands while the lost turn's drain is still ending must run the queued prompt, once."""
import asyncio
from types import SimpleNamespace

import pytest

from gateway.config import GatewayConfig, Platform
from gateway.session import SessionSource, SessionStore
from gateway.session_authority import LiveSession, initialize_session_authority
from gateway.session_contract import SessionRef, Submission
from gateway.session_controls import AuthorityConnection
from tests.fixtures.storage_seed import seed_session


@pytest.mark.asyncio
@pytest.mark.parametrize('window', ['worker_closing', 'refusal_reread', 'never'])
async def test_discard_while_the_lost_turns_drain_ends_runs_the_follower_once(tmp_path, monkeypatch, window):
    from gateway import session_finite, session_unattended_unknown as unattended
    from gateway.session_managed_worker import ManagedExecutionUnknown
    from gateway.session_settlement_recovery import recover_failed_settlement
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    store = SessionStore(tmp_path / 'sessions', GatewayConfig())
    db, executed = store.persistence, []
    runner = SimpleNamespace(_session_db=db, session_store=store, _draining=False,
                             _adapter_for_source=lambda source: None)
    seed_session(db, 's', 'telegram')
    owner = await initialize_session_authority(runner, profile_id='p', instance_id='owner')
    live = owner.sessions['s'] = LiveSession(SessionSource(platform=Platform.TELEGRAM, chat_id='c'), 's')
    ref = SessionRef('p', 's')
    actor = AuthorityConnection(owner, SimpleNamespace(write=lambda frame: True), {'user_id': 'human'}).actor

    async def discard(row):
        await owner.resolve_unknown(actor, ref, row['admission_id'], row['generation'])
        assert not live.task.done()  # the discard really landed on a drain that had not ended

    async def execute(authority, ref, row):
        executed.append(row['payload']['text'])
        if len(executed) > 1:
            return 'ACK'
        # The follower waits before the loss; the row turns ``unknown`` before the worker is closed.
        await authority.submit(actor, Submission('next', ref, {'text': 'NEXT'}, 'queue'))
        assert await recover_failed_settlement(authority, row) == 'unknown'
        if window == 'worker_closing':
            await discard(row)
        elif window == 'refusal_reread':
            reread = unattended.unknown_admission_current

            async def discarded_after_reread(authority, ref):
                current = await reread(authority, ref)
                if current:
                    await discard(row)
                return current
            monkeypatch.setattr(unattended, 'unknown_admission_current', discarded_after_reread)
        raise ManagedExecutionUnknown('lost')
    monkeypatch.setattr(session_finite, 'execute_finite_admission', execute)
    try:
        await owner.submit(actor, Submission('lost', ref, {'text': 'LOST'}, 'queue'))
        async with asyncio.timeout(20):
            await live.task
        rows = {r.request_id: (r.status, r.outcome) for r in db.admissions.list(session_id='s', pending_only=False)}
        if window == 'never':  # nobody cleared it: the follower stays paused and the drain ends
            assert executed == ['LOST'] and [s for s, _ in rows.values()] == ['unknown', 'queued'], rows
        else:
            assert executed == ['LOST', 'NEXT'], rows
            assert sorted(rows.values()) == [('terminal', 'completed'), ('terminal', 'interrupted')]
    finally:
        store.close_all_db_handles()
