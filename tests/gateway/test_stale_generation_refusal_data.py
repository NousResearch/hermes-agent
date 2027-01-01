"""A refused Stop or steer names the execution generation it lost to (#181576).

``session.mutate`` has always attached the fence it refused on: ``execution_generation`` on the
``AuthorityRefusal``, which ``gateway/session_controls.py::_refusal_data`` serializes into
``error.data``. A client whose Stop/steer lost the race with a turn claimed meanwhile therefore
retried once against the fresh generation without a ``session.resume`` round trip.
``session.interrupt`` and ``session.steer`` (through ``check_approval_generation``) raised a bare
refusal, so the generation had to be re-read before the retry could be built.
"""
import asyncio

import pytest

from tests.gateway.test_local_desktop_identity import _connect, _request


async def _claimed_turn(conn, monkeypatch, request_id='held'):
    """A session with a turn claimed and held before its model call: a live execution whose
    generation a client's stale fence can lose to."""
    from gateway import session_finite
    claimed, release = asyncio.Event(), asyncio.Event()

    async def execute(authority, ref, row):
        claimed.set()
        await asyncio.wait_for(release.wait(), 20)
        return 'done'

    monkeypatch.setattr(session_finite, 'execute_finite_admission', execute)
    created = await _request(conn, 1, 'session.create', {'source': 'tui', 'request_id': request_id})
    session_id = created['result']['session_id']
    submitted = await _request(conn, 2, 'prompt.submit',
                               {'session_id': session_id, 'input_id': request_id, 'text': 'HELD'})
    assert 'result' in submitted, submitted
    await asyncio.wait_for(claimed.wait(), 10)
    snapshot = await _request(conn, 3, 'session.resume', {'session_id': session_id})
    current = snapshot['result']['execution_generation']
    assert snapshot['result']['running'] is True, snapshot
    return session_id, current, release


async def _settle(conn, session_id, release):
    release.set()
    await asyncio.wait_for(conn.authority.sessions[session_id].task, 10)


def _refused_generation(reply):
    """The generation a ``stale_generation`` error frame names, asserting the frame's shape."""
    assert reply.get('error', {}).get('message') == 'stale_generation', reply
    data = reply['error']['data']
    assert (data['reason'], data['field']) == ('stale_generation', 'execution_generation'), reply
    return data['execution_generation']


@pytest.mark.asyncio
async def test_interrupt_refusal_carries_the_generation_the_session_resumed_at(tmp_path, monkeypatch):
    conn = await _connect(tmp_path, monkeypatch)
    try:
        session_id, current, release = await _claimed_turn(conn, monkeypatch)
        try:
            reply = await _request(conn, 4, 'session.interrupt',
                                   {'session_id': session_id, 'execution_generation': current - 1})
            assert _refused_generation(reply) == current, reply
        finally:
            await _settle(conn, session_id, release)
    finally:
        await conn.connection.close()


@pytest.mark.asyncio
async def test_steer_refusal_carries_the_generation_the_session_resumed_at(tmp_path, monkeypatch):
    conn = await _connect(tmp_path, monkeypatch)
    try:
        session_id, current, release = await _claimed_turn(conn, monkeypatch)
        try:
            reply = await _request(conn, 4, 'session.steer', {
                'session_id': session_id, 'text': 'LATE', 'execution_generation': current - 1})
            assert _refused_generation(reply) == current, reply
        finally:
            await _settle(conn, session_id, release)
    finally:
        await conn.connection.close()
