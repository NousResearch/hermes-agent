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
