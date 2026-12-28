"""A session's durable FIFO holds at most main's busy-queue cap of queued inputs (N62), paused or not (B2-07)."""
import asyncio
import logging

import pytest

from gateway.config import Platform
from gateway.session_contract import Submission
from persistence.authority.vocabulary import ADMISSION_QUEUE_MAX
from persistence.core.errors import AuthorityRefusal
from tests.fixtures.storage_holder import raw_holder
from tests.gateway.test_session_authority_cancel_settlement import ACTOR, REF, _authority, _submit


def _seed_full_fifo(authority, principal_id=ACTOR.subject):
    for n in range(ADMISSION_QUEUE_MAX):
        authority.persistence.admissions.admit(
            epoch=authority.epoch, principal_id=principal_id, session_id='s',
            request_id=f'r{n}', payload={'text': f'r{n}'},
        )


@pytest.mark.asyncio
async def test_queued_inputs_past_the_cap_are_refused_queue_full_and_retries_replay(tmp_path, monkeypatch, caplog):
    db, authority = _authority(tmp_path, monkeypatch)
    store = authority.persistence
    monkeypatch.setattr(authority, '_schedule', lambda ref: None)  # one turn runs forever: nothing drains
    with db:
        for n in range(ADMISSION_QUEUE_MAX):
            await _submit(authority, f'r{n}')
        with caplog.at_level(logging.WARNING, logger='hermes_state'):
            with pytest.raises(AuthorityRefusal) as refused:
                await _submit(authority, 'overflow')
        assert refused.value.reason == 'queue_full'
        assert any('queue_full' in rec.message and f'{ADMISSION_QUEUE_MAX}/{ADMISSION_QUEUE_MAX}' in rec.message
                   for rec in caplog.records)
        assert len(store.admissions.list(session_id='s')) == ADMISSION_QUEUE_MAX
        # An exact retry of accepted input is a replay, never a refusal.
        assert (await _submit(authority, 'r0')).status == 'queued'

        # Paused behind an unknown turn (B2-07): main's cap still holds, so the backlog that runs after
        # Discard stays bounded. The paused head is the in-flight turn (main never counted it either).
        raw_holder(store)._execute_write(lambda conn: conn.execute(
            "UPDATE session_admissions SET status='unknown' WHERE request_id='r0'"))
        assert (await _submit(authority, 'refill')).status == 'queued'
        for request_id in ('paused-overflow', 'paused-overflow-2'):
            with pytest.raises(AuthorityRefusal) as paused:
                await _submit(authority, request_id)
            assert paused.value.reason == 'queue_full'
        assert len(store.admissions.list(session_id='s')) == ADMISSION_QUEUE_MAX + 1


@pytest.mark.asyncio
async def test_prompt_submit_overflow_wakes_idle_full_local_fifo_and_drains(tmp_path, monkeypatch):
    from gateway import session_finite
    from persistence_assembly import close_stores_under
    from tests.gateway.test_session_end_delegations import _open, _owner

    db, authority = await _owner(tmp_path, monkeypatch)
    executed = []

    async def execute(auth, ref, row):
        executed.append(row['payload']['text'])
        return f"reply:{row['payload']['text']}"
    monkeypatch.setattr(session_finite, 'execute_finite_admission', execute)

    try:
        conn, _sub = await _open(db, authority, tmp_path, 'chat')
        for n in range(ADMISSION_QUEUE_MAX):
            db.admissions.admit(
                epoch=authority.epoch, principal_id=conn.actor.subject, session_id='chat',
                request_id=f'r{n}', payload={'text': f'r{n}'},
            )
        assert authority.sessions['chat'].source.platform == Platform.LOCAL
        assert authority.sessions['chat'].task is None

        reply = await conn.dispatch({
            'id': 1, 'method': 'prompt.submit',
            'params': {'session_id': 'chat', 'submission_id': 'overflow', 'text': 'overflow'},
        })
        assert reply['error']['data']['reason'] == 'queue_full'
        assert authority.sessions['chat'].task is not None
        await asyncio.wait_for(authority.sessions['chat'].task, 5)
        assert executed == ['\n\n'.join(f'r{n}' for n in range(ADMISSION_QUEUE_MAX))]
        assert db.admissions.list(session_id='chat') == []

        after = await conn.dispatch({
            'id': 2, 'method': 'prompt.submit',
            'params': {'session_id': 'chat', 'submission_id': 'after', 'text': 'after'},
        })
        assert 'error' not in after, after
        await asyncio.wait_for(authority.sessions['chat'].task, 5)
        assert executed[-1] == 'after'
    finally:
        close_stores_under(tmp_path)


@pytest.mark.asyncio
@pytest.mark.parametrize('guard', ['restart_wait', 'retiring'])
async def test_submit_overflow_respects_stopping_guards(tmp_path, monkeypatch, guard):
    db, authority = _authority(tmp_path, monkeypatch, platform=Platform.LOCAL)
    scheduled = []
    monkeypatch.setattr(authority, '_schedule', scheduled.append)

    with db:
        if guard == 'restart_wait':
            _seed_full_fifo(authority)
            authority.runner._running = True
            authority.runner._draining = True
            authority.runner.session_runtime_descriptor = {'state': 'draining', 'drain_reason': 'restart_wait'}
            with pytest.raises(AuthorityRefusal) as refused:
                await authority.submit(ACTOR, Submission('overflow', REF, {'text': 'overflow'}, 'queue'),
                                       queue_while_restarting=True)
            assert refused.value.reason == 'queue_full'
        else:
            _seed_full_fifo(authority)
            admit = authority.persistence.admissions.admit

            def admit_while_retiring(*args, **kwargs):
                authority.retiring = True
                return admit(*args, **kwargs)
            monkeypatch.setattr(authority.persistence.admissions, 'admit', admit_while_retiring)
            with pytest.raises(AuthorityRefusal) as refused:
                await _submit(authority, 'overflow')
            assert refused.value.reason == 'queue_full'
        assert scheduled == []


@pytest.mark.asyncio
@pytest.mark.parametrize('held', ['r0', 'cancelled-earlier'])
async def test_submit_overflow_leaves_a_held_head_queued_but_wakes_past_a_stale_hold(tmp_path, monkeypatch, held):
    """``held_requests`` keeps cancelled/edited ids, so only a hold naming the queued head keeps it
    queued; the drain's ``holds_head`` decides that, not a non-empty set."""
    from gateway import session_finite
    from persistence_assembly import close_stores_under
    from tests.gateway.test_session_end_delegations import _open, _owner

    db, authority = await _owner(tmp_path, monkeypatch)
    executed = []

    async def execute(auth, ref, row):
        executed.append(row['payload']['text'])
        return f"reply:{row['payload']['text']}"
    monkeypatch.setattr(session_finite, 'execute_finite_admission', execute)
    try:
        conn, _sub = await _open(db, authority, tmp_path, 'chat')
        for n in range(ADMISSION_QUEUE_MAX):
            db.admissions.admit(epoch=authority.epoch, principal_id=conn.actor.subject, session_id='chat',
                                request_id=f'r{n}', payload={'text': f'r{n}'})
        authority.sessions['chat'].held_requests.add(held)
        reply = await conn.dispatch({'id': 1, 'method': 'prompt.submit',
                                     'params': {'session_id': 'chat', 'submission_id': 'overflow', 'text': 'overflow'}})
        assert reply['error']['data']['reason'] == 'queue_full'
        task = authority.sessions['chat'].task
        if held == 'r0':
            if task is not None:
                await asyncio.wait_for(task, 5)
            assert executed == []
            assert held in authority.sessions['chat'].held_requests
            assert len(db.admissions.list(session_id='chat')) == ADMISSION_QUEUE_MAX
        else:
            assert task is not None
            await asyncio.wait_for(task, 5)
            assert executed == ['\n\n'.join(f'r{n}' for n in range(ADMISSION_QUEUE_MAX))]
    finally:
        close_stores_under(tmp_path)


@pytest.mark.asyncio
async def test_submit_overflow_wakes_full_fifo_when_caller_is_cancelled_mid_write(tmp_path, monkeypatch):
    import threading

    db, authority = _authority(tmp_path, monkeypatch)
    scheduled = []
    monkeypatch.setattr(authority, '_schedule', lambda ref: scheduled.append(ref.session_id))
    with db:
        _seed_full_fifo(authority)
        admit, entered, release = authority.persistence.admissions.admit, threading.Event(), threading.Event()

        def held_admit(*args, **kwargs):
            entered.set()
            release.wait(10)
            return admit(*args, **kwargs)
        monkeypatch.setattr(authority.persistence.admissions, 'admit', held_admit)
        caller = asyncio.create_task(_submit(authority, 'overflow'))
        assert await asyncio.to_thread(entered.wait, 5)
        caller.cancel()
        with pytest.raises(asyncio.CancelledError):
            await caller
        assert scheduled == []
        release.set()
        await asyncio.wait_for(asyncio.gather(*authority._mutation_tasks, return_exceptions=True), 5)
        assert scheduled == ['s']
