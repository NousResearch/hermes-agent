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
