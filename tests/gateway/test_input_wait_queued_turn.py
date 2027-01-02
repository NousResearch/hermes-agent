"""An input-wait notice already waiting in the session's FIFO starts a turn only while it is still true.

The drain checks a notice before it admits it, but a busy session then holds it behind the running turn,
which is often the very turn that answers the prompt. The agent was then woken to answer it again.
"""
import queue

import pytest

import terminal_backends.process_registry as pr
from persistence_assembly import close_stores_under
from tests.gateway.test_session_end_delegations import _local
from tests.gateway.test_unviewed_completion_notes import _human, _process_event, _target, _turns

ASKED = 'may be waiting for input'


class _Pty:
    """A PTY handle stand-in; the stdin command check keys its per-sink line by weak reference."""


def _registry(monkeypatch):
    registry = pr.ProcessRegistry()
    monkeypatch.setattr(pr, 'process_registry', registry)
    monkeypatch.setattr(pr, 'write_pty', lambda pty, raw: None)
    return registry


async def _queue_notice(runner, registry, now):
    """Scan, then drain into the session's FIFO as the gateway's watcher tick does."""
    registry._scan_input_waits(now)
    await runner._drain_watch_notifications(registry.completion_queue)
    assert registry.completion_queue.empty()


async def _asking(runner, authority, ref, registry, process='proc_ask'):
    session = pr.ProcessSession(id=process, command='deploy', notify_on_complete=True, started_at=1.0,
                                session_key=authority.sessions[ref.session_id].route,
                                parent_session_id=_target(runner, authority, ref))
    session._pty = _Pty()
    registry._running[session.id] = session
    session.append_output(f'{process}: Apply? [y/N] ')
    session._last_output_at = 1.0
    await _queue_notice(runner, registry, 100.0)
    return session


def _answer(_monkeypatch, registry, session):
    assert registry.submit_stdin(session.id, 'y')['status'] == 'ok'


def _print(_monkeypatch, _registry_, session):
    session.append_output('y\nDrop table? [y/N] ')
    session._last_output_at = 101.0


def _exit(_monkeypatch, registry, session):
    session.exited = True
    registry._running.pop(session.id)


def _restart(monkeypatch, _registry_, _session):
    _registry(monkeypatch)  # the session's queue is durable, the registry and its PTYs are not


_CHANGES = {'answered': _answer, 'printed': _print, 'exited': _exit, 'restarted': _restart, 'none': lambda *_: None}


@pytest.mark.asyncio
@pytest.mark.parametrize('change', _CHANGES)
async def test_a_queued_notice_runs_only_while_the_prompt_still_waits(tmp_path, monkeypatch, change):
    runner, authority, ref, actor = await _local(tmp_path, monkeypatch)
    try:
        authority.sessions[ref.session_id].subscribers['watching'] = actor
        registry = _registry(monkeypatch)
        session = await _asking(runner, authority, ref, registry)
        target = _target(runner, authority, ref)
        # Queued beside it: a person's prompt, another process's plain watch match and an exit.
        _human(authority, ref, 'typed', 'RESULT_typed')
        others = queue.Queue()
        others.put(dict(_process_event(authority, ref, target, 'proc_watch'), type='watch_match', event_id='evt-plain',
                        pattern='ERROR', output='RESULT_watch', suppressed=0))
        await runner._drain_watch_notifications(others)
        done = _process_event(authority, ref, target, 'proc_done')
        assert await runner._deliver_completion_notification('RESULT_done', done) is True
        rows = lambda: authority.persistence.admissions.list(session_id=ref.session_id, pending_only=False)
        assert [r.status for r in rows()] == ['queued'] * 4

        _CHANGES[change](monkeypatch, registry, session)
        seen = _turns(runner, authority, target)
        await authority._drain(ref)

        ran = '\n'.join(text for text, _notes in seen)
        assert ran.count(ASKED) == (1 if change == 'none' else 0)
        assert [ran.count(f'RESULT_{name}') for name in ('typed', 'watch', 'done')] == [1, 1, 1]
        assert sorted(r.outcome for r in rows()) == (
            ['completed'] * 4 if change == 'none' else ['cancelled'] + ['completed'] * 3)
        if change == 'printed':  # the new question is still asked, once its cooldown ends
            await _queue_notice(runner, registry, 1000.0)
            await authority._drain(ref)
            assert seen[-1][0].count('at the prompt "Drop table? [y/N]"') == 1
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
@pytest.mark.parametrize('answered', [0, 1])
async def test_an_answer_landing_during_the_claim_starts_no_turn(tmp_path, monkeypatch, answered):
    """The claim's checks can wait on a store or a connector; the notice is judged again as its turn starts."""
    runner, authority, ref, _actor = await _local(tmp_path, monkeypatch)
    try:
        registry = _registry(monkeypatch)
        jobs = [await _asking(runner, authority, ref, registry, name) for name in ('proc_a', 'proc_b')]  # one batch
        _human(authority, ref, 'typed', 'RESULT_typed')
        admissions = type(authority.persistence.admissions)
        claim, claims = admissions.claim, []

        def answered_meanwhile(self, **kwargs):
            row = claim(self, **kwargs)
            if row:
                claims.append(row.admission_id)
                if len(claims) == 1:
                    _answer(monkeypatch, registry, jobs[answered])
            return row
        monkeypatch.setattr(admissions, 'claim', answered_meanwhile)
        seen = _turns(runner, authority, _target(runner, authority, ref))
        await authority._drain(ref)
        assert claims, 'the answer landed during a real claim'
        ran = '\n'.join(text for text, _notes in seen)
        assert [ran.count(f'at the prompt "{job.id}: Apply? [y/N]"') for job in jobs] == [answered, 1 - answered]
        assert ran.count('RESULT_typed') == 1
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
@pytest.mark.parametrize('answered', [True, False])
async def test_a_messaging_chat_withdraws_an_answered_notice(tmp_path, monkeypatch, answered):
    from gateway.session_automation import withdraw_moot_notices
    from tests.gateway.test_completion_fold import _discord_session
    authority, human, _complete, queued = await _discord_session(tmp_path, monkeypatch)
    try:
        registry = _registry(monkeypatch)
        runner, [running] = authority.runner, queued()
        source = next(iter(authority.sessions.values())).source
        route = runner.session_store._generate_session_key(source)
        session = pr.ProcessSession(
            id='proc_ask', command='deploy', notify_on_complete=True, started_at=1.0, session_key=route,
            parent_session_id=runner.session_store.peek_session_id(route), watcher_platform='discord',
            watcher_chat_id='42', watcher_user_id='42')
        session._pty = _Pty()
        registry._running[session.id] = session
        session.append_output('Apply? [y/N] ')
        session._last_output_at = 1.0
        await _queue_notice(runner, registry, 100.0)
        await human('queued follow-up')
        [_running, notice, follow_up] = queued()
        assert ASKED in notice.payload['text']
        if answered:
            _answer(monkeypatch, registry, session)
        assert await withdraw_moot_notices(authority, queued()) is answered
        left = [running, follow_up] if answered else [running, notice, follow_up]
        assert [row.admission_id for row in queued()] == [row.admission_id for row in left]
    finally:
        authority.persistence.close()
