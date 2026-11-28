"""Regression for #161157 (gap 1): a refresh a busy session refused at open applies before the next submitted turn.

``session.resume`` re-derives a local session's config-derived settings, but a session that is busy (a turn
running or queued) or whose commit meets an ``unknown_execution`` keeps its stored policy, and nothing retried
that. A client that opened such a session ran stale toolsets until someone reopened it while it was idle. The
retry runs in ``AuthorityConnection.submit``, before the next admission row exists: ``require_idle`` refuses a
queued turn too, and a turn already admitted keeps the policy it was admitted under. Real SessionStore and
SessionAuthority, a real config.yaml.
"""
import asyncio
import logging
from types import SimpleNamespace

import pytest

from tests.fixtures.storage_read import session_row
from tests.gateway.test_session_resume_config_refresh import (
    AFTER, _connect, _Frames, _call, _home, _policy, _runner)
from tests.waiting import async_wait_until


async def _rig(monkeypatch, sockets=()):
    """An authority whose first turn blocks until ``release`` is set. ``seen`` records, per turn, whether the
    policy the turn ran under still has the ``web`` toolset (the BEFORE config has it, AFTER drops it)."""
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    from gateway.session_authority import initialize_session_authority
    home = _home(monkeypatch)
    started, release, seen = asyncio.Event(), asyncio.Event(), []

    async def handle(event):
        from gateway.session_policy import policy_for_source
        seen.append('web' in policy_for_source(authority.runner, event.source).toolsets)
        if len(seen) == 1:
            started.set()
            await release.wait()
        return 'ok'
    store = SessionStore(home / 'sessions', GatewayConfig())
    authority = await initialize_session_authority(_runner(store, handle), profile_id=str(home), instance_id='only')
    connections = [_connect(authority, socket) for socket in (*sockets, object(), object())]
    return SimpleNamespace(home=home, store=store, authority=authority, connections=connections, started=started,
                           release=release, seen=seen)


async def _close(rig):
    rig.release.set()
    for connection in rig.connections:
        await connection.close()
    rig.store.close_all_db_handles()


def _settled(rig, admission_id):
    return rig.store.persistence.admissions.get(admission_id=admission_id).status == 'terminal'


async def _hold_first_turn(rig, owner, sid):
    """Admit turn-1 and wait until its handler runs, so the session is busy."""
    from gateway.session_contract import SessionRef, Submission
    turn = await rig.authority.submit(owner.actor, Submission('turn-1', SessionRef(rig.authority.profile_id, sid),
                                                              {'text': 'one'}, 'queue'))
    await asyncio.wait_for(rig.started.wait(), 10)
    return turn


async def _submit(rig, viewer, sid, name):
    """A prompt from an attached client, the way every interactive client sends one."""
    return await _call(viewer, 'prompt.submit', session_id=sid, text=name, submission_id=name)


def _efforts(socket):
    """The reasoning effort each ``session.info`` frame on a viewer's socket carries (BEFORE: high, AFTER: low)."""
    return [frame['params']['payload'].get('reasoning_effort') for frame in socket.frames
            if frame.get('method') == 'event' and frame['params'].get('type') == 'session.info']


async def _wait_settled(rig, *replies):
    for reply in replies:
        await async_wait_until(lambda reply=reply: _settled(rig, reply['admission_id']), what='a turn to settle')


@pytest.mark.asyncio
async def test_a_refresh_refused_while_a_turn_runs_applies_before_the_next_submitted_turn(tmp_path, monkeypatch):
    rig = await _rig(monkeypatch)
    owner, viewer = rig.connections[0], rig.connections[1]
    try:
        sid = (await _call(owner, 'session.create', request_id='busy', source='cli', cwd=str(tmp_path)))['session_id']
        turn = await _hold_first_turn(rig, owner, sid)
        (rig.home / 'config.yaml').write_text(AFTER)
        generation = session_row(rig.store.persistence, sid)['runtime_generation']
        await _call(viewer, 'session.resume', session_id=sid)  # refused: session_busy
        assert 'web' in _policy(rig.authority, sid).toolsets
        assert session_row(rig.store.persistence, sid)['runtime_generation'] == generation
        rig.release.set()
        await async_wait_until(lambda: _settled(rig, turn.admission_id), what='turn-1 to settle')
        assert 'web' in _policy(rig.authority, sid).toolsets  # no turn yet: nothing retried
        await _wait_settled(rig, await _submit(rig, viewer, sid, 'turn-2'))
        assert rig.seen == [True, False]
        assert _policy(rig.authority, sid).max_turns == 7
    finally:
        await _close(rig)


@pytest.mark.asyncio
async def test_an_unknown_execution_at_the_commit_never_blocks_a_turn_and_the_next_submit_retries(
        tmp_path, monkeypatch, caplog):
    from gateway import session_policy_refresh as refresh
    from persistence.core.errors import AuthorityRefusal
    rig = await _rig(monkeypatch)
    owner, viewer = rig.connections[0], rig.connections[1]
    runtime = rig.authority.persistence.runtime
    commit, calls = runtime.commit_refreshed_policy, []

    def refused_twice(*args, **kwargs):
        calls.append(1)
        if len(calls) <= 2:
            raise AuthorityRefusal('unknown_execution')
        return commit(*args, **kwargs)
    monkeypatch.setattr(runtime, 'commit_refreshed_policy', refused_twice)
    rig.release.set()  # every turn here runs to its end
    try:
        sid = (await _call(owner, 'session.create', request_id='idle', source='cli', cwd=str(tmp_path)))['session_id']
        (rig.home / 'config.yaml').write_text(AFTER)
        with caplog.at_level(logging.DEBUG, logger=refresh.__name__):
            await _call(viewer, 'session.resume', session_id=sid)  # refused: unknown_execution
            first = await _submit(rig, viewer, sid, 'turn-A')  # refused again, the turn is admitted anyway
            await _wait_settled(rig, first)
            second = await _submit(rig, viewer, sid, 'turn-B')  # the commit goes through
            await _wait_settled(rig, second)
        assert rig.seen == [True, False]
        assert len(calls) == 3
        lines = [(record.levelno, record.getMessage()) for record in caplog.records
                 if 'keeps its stored policy' in record.getMessage()]
        assert lines == [
            (logging.INFO, f'Session {sid} keeps its stored policy on resume: unknown_execution'),
            (logging.DEBUG, f'Session {sid} keeps its stored policy for this turn: unknown_execution')]
    finally:
        await _close(rig)


@pytest.mark.asyncio
async def test_a_prompt_queued_behind_a_running_turn_keeps_its_admitted_policy(tmp_path, monkeypatch):
    rig = await _rig(monkeypatch)
    owner, viewer = rig.connections[0], rig.connections[1]
    try:
        sid = (await _call(owner, 'session.create', request_id='queue', source='cli', cwd=str(tmp_path)))['session_id']
        turn = await _hold_first_turn(rig, owner, sid)
        (rig.home / 'config.yaml').write_text(AFTER)
        await _call(viewer, 'session.resume', session_id=sid)  # refused: session_busy
        queued = await _submit(rig, viewer, sid, 'turn-2')  # the retry is refused too: turn-1 still runs
        assert rig.store.persistence.admissions.get(admission_id=queued['admission_id']).status == 'queued'
        assert 'web' in _policy(rig.authority, sid).toolsets
        rig.release.set()
        await async_wait_until(lambda: _settled(rig, turn.admission_id), what='turn-1 to settle')
        await _wait_settled(rig, queued)
        await _wait_settled(rig, await _submit(rig, viewer, sid, 'turn-3'))
        assert rig.seen == [True, True, False]
    finally:
        await _close(rig)


@pytest.mark.asyncio
async def test_an_explicit_toolset_pick_survives_a_retried_refresh(tmp_path, monkeypatch):
    rig = await _rig(monkeypatch)
    owner, viewer = rig.connections[0], rig.connections[1]
    try:
        sid = (await _call(owner, 'session.create', request_id='pick', source='cli', cwd=str(tmp_path),
                           toolsets=['web']))['session_id']
        turn = await _hold_first_turn(rig, owner, sid)
        (rig.home / 'config.yaml').write_text(AFTER)
        await _call(viewer, 'session.resume', session_id=sid)  # refused: session_busy
        rig.release.set()
        await async_wait_until(lambda: _settled(rig, turn.admission_id), what='turn-1 to settle')
        await _wait_settled(rig, await _submit(rig, viewer, sid, 'turn-2'))
        policy = _policy(rig.authority, sid)
        # The launch pick stays; a config-derived field still follows.
        assert 'web' in policy.toolsets and policy.max_turns == 7
    finally:
        await _close(rig)


@pytest.mark.asyncio
async def test_a_retried_refresh_reaches_every_attached_viewer(tmp_path, monkeypatch):
    first_socket, second_socket = _Frames(), _Frames()
    rig = await _rig(monkeypatch, sockets=(first_socket, second_socket))
    first, second = rig.connections[0], rig.connections[1]
    try:
        sid = (await _call(first, 'session.create', request_id='views', source='cli', cwd=str(tmp_path)))['session_id']
        await _call(first, 'session.resume', session_id=sid)
        turn = await _hold_first_turn(rig, first, sid)
        (rig.home / 'config.yaml').write_text(AFTER)
        await _call(second, 'session.resume', session_id=sid)  # refused: session_busy
        rig.release.set()
        await async_wait_until(lambda: _settled(rig, turn.admission_id), what='turn-1 to settle')
        await _wait_settled(rig, await _submit(rig, first, sid, 'turn-2'))
        for socket in (first_socket, second_socket):
            await async_wait_until(lambda socket=socket: 'low' in _efforts(socket),
                                   what='a viewer to receive the retried policy (reasoning effort high -> low)')
    finally:
        await _close(rig)


def test_a_retry_that_fails_for_another_reason_warns_once_and_stops_retrying(monkeypatch, caplog):
    from gateway import session_policy_refresh as refresh
    from persistence.core.errors import AuthorityRefusal
    authority, ref, calls = SimpleNamespace(), SimpleNamespace(session_id='s1'), []

    async def revoked(authority, ref, **kwargs):
        calls.append(ref.session_id)
        raise AuthorityRefusal('launch_credentials_unavailable')
    monkeypatch.setattr(refresh, 'commit_refresh', revoked)
    refresh.mark_refresh_pending(authority, 's1')
    with caplog.at_level(logging.DEBUG, logger=refresh.__name__):
        assert asyncio.run(refresh.retry_pending_refresh(authority, ref)) is False
        assert asyncio.run(refresh.retry_pending_refresh(authority, ref)) is False
    assert calls == ['s1']
    assert [(record.levelno, record.getMessage()) for record in caplog.records
            if 'keeps its stored policy' in record.getMessage()] == [
        (logging.WARNING, 'Session s1 keeps its stored policy for this turn: launch_credentials_unavailable')]
