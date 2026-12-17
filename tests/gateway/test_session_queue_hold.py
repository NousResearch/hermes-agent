"""A person's Stop (``session.interrupt hold_queue``) holds the queue behind the turn it stopped.

Desktop's Stop shows the queue paused: the owner must not run the next queued message after the
stopped turn unwinds, until the person resumes the queue (``prompt.resume_queue``) or sends new
input. An interrupt without ``hold_queue`` (send-now) keeps the FIFO flowing.
"""
import asyncio

import pytest

from tests.gateway.test_prompt_queued_controls import Turn, _call, _connection, _ledger, interactive
from tests.gateway.test_session_authority_cancel_settlement import REF, _authority, _submit


class StoppableTurn(Turn):
    """``Turn`` whose agent's hard interrupt ends the running execution, as a real Stop does."""

    def __init__(self, monkeypatch):
        super().__init__(monkeypatch)
        self.agent.interrupt = lambda *args, **kwargs: self.release.set()


def _held(frames):
    infos = [f['params']['payload'] for f in frames
             if f['params']['type'] == 'session.info' and 'pending' in f['params']['payload']]
    return infos[-1].get('queue_held') if infos else None


async def _stop_with_queued_follow_up(tmp_path, monkeypatch, **interrupt):
    db, authority = _authority(tmp_path, monkeypatch)
    interactive(authority.persistence)
    turn, frames = StoppableTurn(monkeypatch), []
    authority.sessions['s'].event_stream.observers.add(frames.append)
    await _submit(authority, 'running')
    await asyncio.wait_for(turn.claimed.wait(), 30)
    await _submit(authority, 'follow-up')
    conn = _connection(authority)
    generation = authority._handle(REF).execution_generation
    reply = await _call(conn, 'session.interrupt', execution_generation=generation, **interrupt)
    assert 'error' not in reply, reply
    await asyncio.wait_for(authority.sessions['s'].task, 30)
    return db, authority, turn, frames, conn


@pytest.mark.asyncio
async def test_stop_holds_the_queued_message_until_the_person_resumes(tmp_path, monkeypatch):
    db, authority, turn, frames, conn = await _stop_with_queued_follow_up(tmp_path, monkeypatch, hold_queue=True)
    with db:
        assert turn.ran == ['running'], 'the owner ran the next queued message after a Stop'
        assert ('follow-up', 'queued', None) in _ledger(authority.persistence)
        assert _held(frames) is True, 'viewers are not told the queue is held'

        resumed = await _call(conn, 'prompt.resume_queue')
        assert 'error' not in resumed, resumed
        await asyncio.wait_for(authority.sessions['s'].task, 30)
    assert turn.ran == ['running', 'follow-up']
    assert _held(frames) is False


@pytest.mark.asyncio
async def test_a_new_message_resumes_a_held_queue_in_order(tmp_path, monkeypatch):
    db, authority, turn, _frames, conn = await _stop_with_queued_follow_up(tmp_path, monkeypatch, hold_queue=True)
    with db:
        sent = await _call(conn, 'prompt.submit', submission_id='fresh', text='fresh')
        assert 'error' not in sent, sent
        await asyncio.wait_for(authority.sessions['s'].task, 30)
    assert turn.ran == ['running', 'follow-up', 'fresh']


@pytest.mark.asyncio
async def test_an_interrupt_without_hold_keeps_the_queue_flowing(tmp_path, monkeypatch):
    db, _auth, turn, frames, _conn = await _stop_with_queued_follow_up(tmp_path, monkeypatch)
    with db:
        assert turn.ran == ['running', 'follow-up']
        assert _held(frames) is False


@pytest.mark.asyncio
async def test_a_stop_while_the_next_claim_is_in_flight_still_holds_it(tmp_path, monkeypatch):
    db, authority = _authority(tmp_path, monkeypatch)
    interactive(authority.persistence)
    turn = StoppableTurn(monkeypatch)
    await _submit(authority, 'running')
    await asyncio.wait_for(turn.claimed.wait(), 30)
    await _submit(authority, 'follow-up')
    generation = authority._handle(REF).execution_generation
    entered, gate = asyncio.Event(), asyncio.Event()

    async def classic_turn_holds(route):  # a wait between the drain's hold check and its claim
        entered.set()
        await gate.wait()
        return False
    monkeypatch.setattr(authority, '_classic_turn_holds', classic_turn_holds)
    turn.release.set()  # the turn finishes on its own; the drain moves on to claim 'follow-up'
    await asyncio.wait_for(entered.wait(), 30)
    reply = await _call(_connection(authority), 'session.interrupt', execution_generation=generation, hold_queue=True)
    assert 'error' not in reply, reply
    gate.set()
    await asyncio.wait_for(authority.sessions['s'].task, 30)
    with db:
        assert turn.ran == ['running'], 'a claim already past its hold check started the held message'
        assert ('follow-up', 'queued', None) in _ledger(authority.persistence)


@pytest.mark.asyncio
async def test_an_edit_of_a_held_message_stays_held_across_a_drain_mid_edit(tmp_path, monkeypatch):
    db, authority, turn, _frames, conn = await _stop_with_queued_follow_up(tmp_path, monkeypatch, hold_queue=True)
    live, submit = authority.sessions['s'], authority.submit

    async def submit_after_a_drain(*args, **kwargs):  # a drain reads the FIFO before the edit commits
        authority._schedule(REF)
        await asyncio.wait_for(live.task, 30)
        return await submit(*args, **kwargs)
    monkeypatch.setattr(authority, 'submit', submit_after_a_drain)
    with db:
        held = next(r for r in authority.persistence.admissions.list(session_id='s') if r.status == 'queued')
        reply = await _call(conn, 'prompt.replace_queued', admission_id=held.admission_id,
                            submission_id='follow-up-edited', text='follow-up, edited')
        assert 'error' not in reply, reply
        await asyncio.wait_for(live.task, 30)
        assert turn.ran == ['running'], 'the edit of a held message ran without Resume'
        assert ('follow-up-edited', 'queued', None) in _ledger(authority.persistence)


@pytest.mark.asyncio
async def test_a_retried_send_of_the_held_message_does_not_resume_the_queue(tmp_path, monkeypatch):
    db, authority = _authority(tmp_path, monkeypatch)
    interactive(authority.persistence)
    turn, conn = StoppableTurn(monkeypatch), _connection(authority)
    await _submit(authority, 'running')
    await asyncio.wait_for(turn.claimed.wait(), 30)
    sent = await _call(conn, 'prompt.submit', submission_id='follow-up', text='follow-up')
    assert 'error' not in sent, sent
    generation = authority._handle(REF).execution_generation
    stopped = await _call(conn, 'session.interrupt', execution_generation=generation, hold_queue=True)
    assert 'error' not in stopped, stopped
    await asyncio.wait_for(authority.sessions['s'].task, 30)
    with db:
        retried = await _call(conn, 'prompt.submit', submission_id='follow-up', text='follow-up')  # a lost receipt
        assert retried.get('result', {}).get('admission_id') == sent['result']['admission_id'], retried
        task = authority.sessions['s'].task
        if task is not None:
            await asyncio.wait_for(task, 30)
        assert turn.ran == ['running'], 'retrying the held message resumed the queue'


@pytest.mark.asyncio
async def test_a_claim_returned_to_a_hold_is_shown_queued_and_held(tmp_path, monkeypatch):
    """The claim commits while the Stop runs: its hold can read (and publish) the row as started. The
    returned claim must be published queued again, or viewers lose the row and its Resume."""
    import threading
    from gateway.session_queue_hold import hold
    db, authority = _authority(tmp_path, monkeypatch)
    interactive(authority.persistence)
    turn, frames = StoppableTurn(monkeypatch), []
    authority.sessions['s'].event_stream.observers.add(frames.append)
    await _submit(authority, 'running')
    await asyncio.wait_for(turn.claimed.wait(), 30)
    await _submit(authority, 'follow-up')
    generation = authority._handle(REF).execution_generation
    admissions, committed, proceed = authority.persistence.admissions, threading.Event(), threading.Event()
    claim = admissions.claim

    def claim_then_wait(**kwargs):  # the claim's write commits, then its loop-side stamp waits
        row = claim(**kwargs)
        if row is not None:
            committed.set()
            proceed.wait(30)
        return row
    monkeypatch.setattr(admissions, 'claim', claim_then_wait)
    turn.release.set()
    await asyncio.wait_for(asyncio.to_thread(committed.wait, 30), 35)
    assert hold(authority, REF, generation)  # the Stop's hold, read while that claim is committed
    proceed.set()
    await asyncio.wait_for(authority.sessions['s'].task, 30)
    with db:
        assert turn.ran == ['running']
        assert ('follow-up', 'queued', None) in _ledger(authority.persistence)
    infos = [f['params']['payload'] for f in frames
             if f['params']['type'] == 'session.info' and 'pending' in f['params']['payload']]
    last = infos[-1]
    assert [row['status'] for row in last['pending']] == ['queued'], last['pending']
    assert last['queue_held'] is True


async def _settled(authority):
    task = authority.sessions['s'].task
    if task is not None:
        await asyncio.wait_for(task, 30)


# Where a person's duplicate send of the message their Stop holds (two submits racing under one
# submission id, or a retry after a lost receipt) stands when the Stop lands.
_DUPLICATE_AT = ('before_the_stop', 'overlapping_the_first_send_and_the_stop', 'after_the_stop')


@pytest.mark.asyncio
@pytest.mark.parametrize('duplicate_at', _DUPLICATE_AT)
async def test_a_duplicate_send_of_the_held_message_never_releases_the_hold(tmp_path, monkeypatch, duplicate_at):
    """Only input the owner admitted as new (the admission's own ``created``) resumes the queue: a
    duplicate's idempotent receipt names the very row the Stop held, at every interleaving."""
    db, authority = _authority(tmp_path, monkeypatch)
    interactive(authority.persistence)
    turn, first, duplicate = StoppableTurn(monkeypatch), _connection(authority), _connection(authority)
    await _submit(authority, 'running')
    await asyncio.wait_for(turn.claimed.wait(), 30)
    waiting, gate, submit = asyncio.Event(), asyncio.Event(), authority.submit

    async def duplicate_waits_at_the_authority(actor, request, **kwargs):
        if request.request_id == 'dup' and not waiting.is_set() and duplicate_at.startswith('overlapping'):
            waiting.set()  # past every connection-side check, before its admission
            await gate.wait()
        return await submit(actor, request, **kwargs)
    monkeypatch.setattr(authority, 'submit', duplicate_waits_at_the_authority)

    async def send(conn):
        return await _call(conn, 'prompt.submit', submission_id='dup', text='dup')
    racing = None
    if duplicate_at.startswith('overlapping'):
        racing = asyncio.create_task(send(duplicate))
        await asyncio.wait_for(waiting.wait(), 30)
    sent = await send(first)
    if duplicate_at == 'before_the_stop':
        await send(duplicate)
    stopped = await _call(first, 'session.interrupt', execution_generation=authority._handle(REF).execution_generation,
                          hold_queue=True)
    assert 'error' not in stopped, stopped
    await _settled(authority)
    gate.set()
    again = await racing if racing is not None else await send(duplicate)
    await _settled(authority)
    with db:
        assert again['result']['admission_id'] == sent['result']['admission_id'], again
        assert turn.ran == ['running'], f'a duplicate send ({duplicate_at}) released the hold'
        assert ('dup', 'queued', None) in _ledger(authority.persistence)
        resumed = await _call(first, 'prompt.resume_queue')
        assert 'error' not in resumed, resumed
        await _settled(authority)
    assert turn.ran == ['running', 'dup']


# Every wait of the drain between its head check and its exit, where a Resume can land after a
# Stop held the claim in flight.
_RESUME_AT = ('preflight', 'claim_write', 'claim_return', 'after_the_drain')


@pytest.mark.asyncio
@pytest.mark.parametrize('resume_at', _RESUME_AT)
async def test_resume_runs_the_held_message_wherever_the_drain_is(tmp_path, monkeypatch, resume_at):
    """Resume's success means the queue runs: the hold lifted and a drain that will claim the head,
    whether the drain is mid-preflight, mid-claim, returning a held claim, or already gone."""
    import threading
    db, authority = _authority(tmp_path, monkeypatch)
    interactive(authority.persistence)
    turn, conn = StoppableTurn(monkeypatch), _connection(authority)
    await _submit(authority, 'running')
    await asyncio.wait_for(turn.claimed.wait(), 30)
    await _submit(authority, 'next')
    generation = authority._handle(REF).execution_generation
    paused, go = asyncio.Event(), asyncio.Event()
    armed = {'preflight': True, 'claim_write': resume_at == 'claim_write', 'claim_return': resume_at == 'claim_return'}

    async def classic_turn_holds(route):  # the Stop lands here, after the drain's hold check
        if armed['preflight']:
            armed['preflight'] = False
            paused.set()
            await go.wait()
        return False
    monkeypatch.setattr(authority, '_classic_turn_holds', classic_turn_holds)
    admissions, loop = authority.persistence.admissions, asyncio.get_running_loop()
    claim, in_write, write_go = admissions.claim, asyncio.Event(), threading.Event()

    def claim_waits(**kwargs):
        if armed['claim_write']:
            armed['claim_write'] = False
            loop.call_soon_threadsafe(in_write.set)
            write_go.wait(30)
        return claim(**kwargs)
    monkeypatch.setattr(admissions, 'claim', claim_waits)
    returning, return_go, return_claim = asyncio.Event(), asyncio.Event(), authority._return_claim

    async def return_waits(*args):
        if armed['claim_return']:
            armed['claim_return'] = False
            returning.set()
            await return_go.wait()
        return await return_claim(*args)
    monkeypatch.setattr(authority, '_return_claim', return_waits)

    turn.release.set()
    await asyncio.wait_for(paused.wait(), 30)
    stopped = await _call(conn, 'session.interrupt', execution_generation=generation, hold_queue=True)
    assert 'error' not in stopped, stopped
    if resume_at == 'preflight':
        resumed = await _call(conn, 'prompt.resume_queue')
        go.set()
    else:
        go.set()
        if resume_at == 'claim_write':
            await asyncio.wait_for(in_write.wait(), 30)
        elif resume_at == 'claim_return':
            await asyncio.wait_for(returning.wait(), 30)
        else:
            await _settled(authority)
        resumed = await _call(conn, 'prompt.resume_queue')
        write_go.set()
        return_go.set()
    assert 'error' not in resumed, resumed
    await _settled(authority)
    with db:
        assert turn.ran == ['running', 'next'], f'Resume ({resume_at}) succeeded but the held message never ran'
        assert not authority.sessions['s'].held_requests


@pytest.mark.asyncio
async def test_attachment_interrupt_runs_before_existing_queue_without_replacing_it(tmp_path, monkeypatch):
    db, authority = _authority(tmp_path, monkeypatch)
    interactive(authority.persistence)
    turn, conn = StoppableTurn(monkeypatch), _connection(authority)
    with db:
        current = await _submit(authority, 'A')
        await asyncio.wait_for(turn.claimed.wait(), 30)
        waiting = [await _submit(authority, name) for name in ('B', 'C')]
        params = dict(submission_id='D', text='@file:layout.txt', interrupt_admission_id=current.admission_id)
        try:
            refused = await _call(conn, 'prompt.submit', **params, attachments=[{'path': 'missing', 'mime': 'image/png'}])
            assert 'error' in refused and not turn.release.is_set()
            reply = await _call(conn, 'prompt.submit', **params)
            assert 'error' not in reply, reply
            assert turn.release.is_set()
        finally:
            turn.release.set()
            await asyncio.wait_for(authority.sessions['s'].task, 30)
        assert turn.ran == ['A', '@file:layout.txt', 'B', 'C']
        assert [db.admissions.get(admission_id=r.admission_id).request_id for r in waiting] == ['B', 'C']


@pytest.mark.asyncio
async def test_a_managed_turn_replaced_by_an_interrupting_message_is_never_resumed_at_boot(tmp_path, monkeypatch):
    from gateway import session_managed_worker
    from gateway.session_crash_resume import declined_by_a_person
    db, authority = _authority(tmp_path, monkeypatch)
    interactive(authority.persistence)
    turn, conn = StoppableTurn(monkeypatch), _connection(authority)
    declined = []

    def stop_worker(*_args):
        declined.extend(declined_by_a_person(authority.persistence))
        turn.release.set()
        return True
    monkeypatch.setattr(session_managed_worker, 'interrupt_managed', stop_worker)
    with db:
        current = await _submit(authority, 'A')
        await asyncio.wait_for(turn.claimed.wait(), 30)
        try:
            reply = await _call(conn, 'prompt.submit', submission_id='B', text='B',
                                interrupt_admission_id=current.admission_id)
            assert 'error' not in reply, reply
        finally:
            turn.release.set()
            await asyncio.wait_for(authority.sessions['s'].task, 30)
    assert declined == [current.admission_id]
