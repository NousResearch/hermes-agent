"""A refused Stop or steer names the execution generation it lost to (#181576).

``session.mutate`` has always attached the fence it refused on: ``execution_generation`` on the
``AuthorityRefusal``, which ``gateway/session_controls.py::_refusal_data`` serializes into
``error.data``. A client whose Stop/steer lost the race with a turn claimed meanwhile therefore
retried once against the fresh generation without a ``session.resume`` round trip.
``session.interrupt`` and ``session.steer`` (through ``check_approval_generation``) raised a bare
refusal, so the generation had to be re-read before the retry could be built.

A control whose generation still matches but whose turn is already over is not a generation race:
that refusal names ``execution_state`` and carries no generation, so a client never adopts a fence
no turn announcement backs.
"""
import asyncio

import pytest

from persistence.core.errors import AuthorityRefusal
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


@pytest.mark.asyncio
async def test_a_late_steer_on_a_settled_turn_names_the_state_not_a_generation(tmp_path, monkeypatch):
    conn = await _connect(tmp_path, monkeypatch)
    try:
        session_id, current, release = await _claimed_turn(conn, monkeypatch)
        await _settle(conn, session_id, release)
        reply = await _request(conn, 4, 'session.steer',
                               {'session_id': session_id, 'text': 'LATE', 'execution_generation': current})
        assert reply['error']['message'] == 'stale_generation', reply
        data = reply['error']['data']
        assert data['field'] == 'execution_state', reply
        assert 'execution_generation' not in data, reply
    finally:
        await conn.connection.close()


async def _desktop_connection(tmp_path, monkeypatch, *, capable):
    """A canonical connection that announced itself as the Desktop app — the local-Desktop ticket an
    older build declares too — optionally declaring the fence capability only the patched build has."""
    conn = await _connect(tmp_path, monkeypatch)
    conn.transport.client_identity = {'name': 'hermes-desktop', 'kind': 'desktop'}
    conn.transport.desktop_local = True
    if capable:
        declared = await _request(conn, 90, 'client.capabilities', {'control_refusal_generation': True})
        assert declared.get('result', {}).get('control_refusal_generation') is True, declared
    return conn


@pytest.mark.asyncio
async def test_a_peer_that_opened_the_handshake_before_its_client_label_is_withheld(tmp_path, monkeypatch):
    """An older remote Desktop opens with ``client.hello {server_requests: true}`` and announces its
    ``client`` label in a later call. A Stop inside that window is still that build, so it gets no
    fence; once the build declares the fence it keeps it."""
    conn = await _connect(tmp_path, monkeypatch)
    conn.transport.client_identity = None
    try:
        hello = await _request(conn, 90, 'client.hello', {'capabilities': {'server_requests': True}})
        assert 'result' in hello, hello
        session_id, current, release = await _claimed_turn(conn, monkeypatch)
        try:
            refused = await _request(conn, 4, 'session.interrupt',
                                     {'session_id': session_id, 'execution_generation': current - 1})
            assert refused['error']['message'] == 'stale_generation', refused
            assert 'execution_generation' not in refused['error']['data'], refused

            declared = await _request(conn, 5, 'client.capabilities', {'control_refusal_generation': True})
            assert declared['result']['control_refusal_generation'] is True, declared
            kept = await _request(conn, 6, 'session.interrupt',
                                  {'session_id': session_id, 'execution_generation': current - 1})
            assert _refused_generation(kept) == current, kept
        finally:
            await _settle(conn, session_id, release)
    finally:
        await conn.connection.close()


@pytest.mark.asyncio
async def test_an_identified_non_desktop_peer_keeps_the_control_generation(tmp_path, monkeypatch):
    """The startup-window rule reads a peer that announced no kind yet; a client that already named
    itself CLI (and answers server requests) is not the Desktop and keeps the fence."""
    conn = await _connect(tmp_path, monkeypatch)
    conn.transport.client_identity = None
    try:
        declared = await _request(conn, 90, 'client.capabilities', {
            'client': {'name': 'hermes-cli', 'kind': 'cli'}, 'server_requests': True})
        assert 'result' in declared, declared
        session_id, current, release = await _claimed_turn(conn, monkeypatch)
        try:
            kept = await _request(conn, 4, 'session.interrupt',
                                  {'session_id': session_id, 'execution_generation': current - 1})
            assert _refused_generation(kept) == current, kept
        finally:
            await _settle(conn, session_id, release)
    finally:
        await conn.connection.close()


@pytest.mark.asyncio
async def test_an_older_desktop_peer_is_refused_without_the_control_generation(tmp_path, monkeypatch):
    """A Desktop build that predates the ``session.mutate``-only adoption moves its cached generation
    on ANY refused RPC, so its refused Stop/steer names the check but not the fence. A mutate refusal
    is unchanged: that one it is meant to retry at."""
    conn = await _desktop_connection(tmp_path, monkeypatch, capable=False)
    try:
        session_id, current, release = await _claimed_turn(conn, monkeypatch)
        try:
            reply = await _request(conn, 4, 'session.steer', {
                'session_id': session_id, 'text': 'LATE', 'execution_generation': current - 1})
            assert reply['error']['message'] == 'stale_generation', reply
            data = reply['error']['data']
            assert (data['reason'], data['field']) == ('stale_generation', 'execution_generation'), reply
            assert data.get('detail') and 'execution_generation' not in data, reply

            revision = (await _request(conn, 5, 'session.resume',
                                       {'session_id': session_id}))['result']['revision']
            refused = await _request(conn, 6, 'session.mutate', {
                'session_id': session_id, 'request_id': 'rename-refused', 'expected_revision': revision,
                'expected_generation': current - 1, 'operation': 'rename',
                'payload': {'title': 'refused'}})
            assert refused['error']['message'] == 'stale_generation', refused
            assert refused['error']['data']['execution_generation'] == current, refused
        finally:
            await _settle(conn, session_id, release)
    finally:
        await conn.connection.close()


@pytest.mark.asyncio
async def test_a_desktop_peer_that_declares_the_fence_gets_the_control_generation(tmp_path, monkeypatch):
    conn = await _desktop_connection(tmp_path, monkeypatch, capable=True)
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


def test_a_turn_race_stale_generation_logs_debug_while_other_checks_warn(caplog):
    """A Stop or steer that lost the turn-claim race is the client's own state, not a gateway fault:
    it stays out of errors.log. A route or deadline stale_generation is the launch diagnostic a
    report can quote, so that one still warns."""
    from gateway.session_controls import _log_refusal
    with caplog.at_level('DEBUG', logger='gateway.session_controls'):
        levels = []
        for field in ('execution_generation', 'execution_state', 'route', 'deadline_at'):
            _log_refusal('owned', 'session.steer', AuthorityRefusal('stale_generation', field=field, detail='why'))
            levels.append(caplog.records[-1].levelname)
    assert levels == ['DEBUG', 'DEBUG', 'WARNING', 'WARNING']
