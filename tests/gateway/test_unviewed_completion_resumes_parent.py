"""A finished delegation or background process resumes its unviewed local parent as a turn.

Reported case: a Desktop/webapp session dispatched four subagents and ended its turn; the laptop went
to sleep, the socket dropped, and every result was written as a note with no model call. When the
client reconnected nothing ran, and the session sat idle until the user typed "status update" over half
an hour later. A viewer going away is not the user ending the work: the result runs as the parent's
turn. Only a chat the user closed (exit, /new and the other viewer closes) keeps its results as notes,
and so do a manual cron run's finished text and the early per-task failure notice.
"""
import pytest

from persistence_assembly import close_stores_under
from tests.fixtures.storage_read import session_row
from tests.gateway.test_completion_admission import pending
from tests.gateway.test_session_end_delegations import _admissions, _local
from tests.gateway.test_unviewed_completion_notes import _process_event, _restart, _target, _turns
from tests.gateway.test_unviewed_delegation_failure_turn import _batch, _fail, _notes
from agent.subagents import background as delegation


@pytest.fixture(autouse=True)
def _no_delegations():
    delegation._reset_for_tests()
    yield
    delegation._reset_for_tests()


@pytest.mark.asyncio
async def test_finished_delegation_resumes_the_parent_with_no_viewer(tmp_path, monkeypatch):
    runner, authority, ref, _actor = await _local(tmp_path, monkeypatch)
    try:
        route, target = authority.sessions[ref.session_id].route, _target(runner, authority, ref)
        assert not authority.sessions[ref.session_id].subscribers, 'no viewer is watching'
        evt = dict(pending(route, 'deleg_done'), parent_session_id=target)
        assert await runner._deliver_async_delegation_group([evt]) is True
        seen = _turns(runner, authority, target, 'deleg_done')
        await authority._drain(ref)
        assert len(seen) == 1 and '[ASYNC DELEGATION COMPLETE — deleg_done]' in seen[0][0]
        assert _notes(authority, target, 'deleg_done') == []
        assert [r['outcome'] for r in _admissions(authority, ref)] == ['completed']
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_finished_process_resumes_the_parent_with_no_viewer(tmp_path, monkeypatch):
    runner, authority, ref, _actor = await _local(tmp_path, monkeypatch)
    try:
        target = _target(runner, authority, ref)
        evt = _process_event(authority, ref, target, 'proc_done')
        assert await runner._deliver_completion_notification('[finished] RESULT_proc_done', evt) is True
        seen = _turns(runner, authority, target, 'proc_done')
        await authority._drain(ref)
        assert len(seen) == 1 and seen[0][0].startswith('[finished] RESULT_proc_done')
        assert _notes(authority, target, 'proc_done') == []
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_process_waiting_for_input_resumes_the_parent_with_no_viewer(tmp_path, monkeypatch):
    """A PTY job stopped at ``[y/N]`` never exits, so a note would leave it blocked until a human
    returned; its one input-wait notice runs as the parent's turn like an exit does."""
    runner, authority, ref, _actor = await _local(tmp_path, monkeypatch)
    try:
        target = _target(runner, authority, ref)
        evt = dict(_process_event(authority, ref, target, 'proc_asks'), type='watch_match', input_wait=True,
                   event_id='evt-asks', pattern='waiting for input', prompt='Apply? [y/N]', quiet_seconds=61,
                   output='RESULT_proc_asks Apply? [y/N]', suppressed=0)
        from gateway.run import _format_gateway_process_notification
        text = _format_gateway_process_notification(evt)
        assert await runner._inject_watch_notification(text, evt) is not False
        seen = _turns(runner, authority, target, 'proc_asks')
        await authority._drain(ref)
        assert len(seen) == 1 and 'may be waiting for input' in seen[0][0]
        assert _notes(authority, target, 'proc_asks') == []
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
@pytest.mark.parametrize('reason', ['ws_orphan_reap', 'startup_orphan_reap', 'agent_close'])
async def test_row_ended_without_the_user_reopens_for_the_result(tmp_path, monkeypatch, reason):
    """The orphan reaper ends the row of a viewer that vanished (a sleeping laptop): that is not the
    user's close, so the result reopens the row and runs as the turn."""
    runner, authority, ref, _actor = await _local(tmp_path, monkeypatch)
    try:
        route, target = authority.sessions[ref.session_id].route, _target(runner, authority, ref)
        assert authority.persistence.bindings.end_idle(epoch=authority.epoch, session_id=ref.session_id,
                                                       target_id=target, reason=reason)
        evt = dict(pending(route, 'deleg_reaped'), parent_session_id=target)
        assert await runner._deliver_async_delegation_group([evt]) is True
        seen = _turns(runner, authority, target, 'deleg_reaped')
        await authority._drain(ref)
        assert len(seen) == 1
        assert session_row(authority.persistence, target)['ended_at'] is None, 'the turn reopened the row'
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_result_in_a_chat_the_user_closed_stays_a_note(tmp_path, monkeypatch):
    """Exit or /new refuses the session's dispatches; a viewer attaching lifts it and results resume."""
    runner, authority, ref, _actor = await _local(tmp_path, monkeypatch)
    try:
        route, target = authority.sessions[ref.session_id].route, _target(runner, authority, ref)
        token = (authority.profile_id, ref.session_id)
        delegation.refuse_for_session(token, session_key=route, parent_session_ids=(ref.session_id, target))
        seen = _turns(runner, authority, target, 'deleg_closed')
        evt = dict(pending(route, 'deleg_closed0'), parent_session_id=target)
        assert await runner._deliver_async_delegation_group([evt]) is True
        await authority._drain(ref)
        assert seen == [] and len(_notes(authority, target, 'deleg_closed0')) == 1
        delegation.allow_for_session(token)
        evt = dict(pending(route, 'deleg_closed1'), parent_session_id=target)
        assert await runner._deliver_async_delegation_group([evt]) is True
        await authority._drain(ref)
        assert len(seen) == 1 and 'deleg_closed1' in seen[0][0]
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)


async def _wake(runner, ref, live, target, kind, name):
    """One automatic wake of each kind the local chat *live* receives with nobody watching (*live* may
    be the one a close has since unloaded)."""
    if kind == 'process':
        evt = {'type': 'completion', 'session_id': name, 'started_at': 1700000000.0, 'command': 'make',
               'exit_code': 0, 'output': f'RESULT_{name}', 'session_key': live.route, 'parent_session_id': target}
        assert await runner._deliver_completion_notification(f'[finished] RESULT_{name}', evt) is True
    elif kind == 'failed_delegation':
        assert await runner._deliver_async_delegation_group([dict(_batch(live.route, name, 'error'), parent_session_id=target)])
    else:  # the default local ``notify+wake`` Kanban subscription's wake (gateway/wake.py)
        from gateway.wake import deliver_wake
        await deliver_wake(runner._delivery_adapter_for(live.source), text=f'[kanban] Task {name} completed.',
                           session_id=ref.session_id, source=live.source)


@pytest.mark.asyncio
@pytest.mark.parametrize('kind', ['process', 'failed_delegation', 'kanban'])
@pytest.mark.parametrize('archive, turn', [('user', False), ('auto', True), ('unarchived', True)])
async def test_result_in_a_chat_the_user_archived_stays_a_note(tmp_path, monkeypatch, kind, archive, turn):
    """#173667: an archived chat is the user ending its work too. Every automatic wake (a process exit, a
    failed delegation, a finished Kanban card) is kept as a note there; a turn would replay the whole
    stored history for a chat nobody looks at any more. The idle sweep's archive and an unarchived chat
    are not the user's close: their results still resume the parent."""
    runner, authority, ref, _actor = await _local(tmp_path, monkeypatch)
    try:
        live, target = authority.sessions[ref.session_id], _target(runner, authority, ref)
        if archive == 'auto':
            assert authority.persistence.maintenance.auto_archive_lineage(target)
        else:
            authority.persistence.sessions.set_archived(target, True)
        if archive == 'unarchived':
            authority.persistence.sessions.set_archived(target, False)
        name = f'w_{kind}_{archive}'
        seen = _turns(runner, authority, target, name)
        await _wake(runner, ref, live, target, kind, name)
        await authority._drain(ref)
        assert (len(seen), len(_notes(authority, target, name))) == (int(turn), 1 - int(turn))
        assert live.unattended_wakes == int(turn and kind == 'failed_delegation'), 'a note spends no wake'
        if not turn:
            assert session_row(authority.persistence, target)['archived'], 'the note leaves the chat archived'
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
@pytest.mark.parametrize('kind', ['process', 'failed_delegation', 'kanban'])
@pytest.mark.parametrize('reason', ['cli_close', 'new_session', 'tui_close'])
@pytest.mark.parametrize('archived', [False, True])
async def test_finished_card_after_exit_still_runs_unless_archived(tmp_path, monkeypatch, kind, reason, archived):
    """Exit, /new and a TUI close keep a process exit or a failed delegation as a note, but a board's
    finished card still runs its turn in the chat that subscribed to it and reopens the row, so a
    Kanban pipeline keeps moving. Only a deliberate archive keeps the card a note."""
    from gateway.session_viewer_close import close_viewer_session
    runner, authority, ref, _actor = await _local(tmp_path, monkeypatch)
    try:
        live, target = authority.sessions[ref.session_id], _target(runner, authority, ref)
        await close_viewer_session(authority, ref.session_id, reason)
        if archived:
            authority.persistence.sessions.set_archived(target, True)
        name = f'c_{kind}_{reason}_{archived}'
        seen = _turns(runner, authority, target, name)
        await _wake(runner, ref, live, target, kind, name)
        await authority._drain(ref)
        turn = kind == 'kanban' and not archived
        assert (len(seen), len(_notes(authority, target, name))) == (int(turn), 1 - int(turn))
        assert authority.sessions[ref.session_id].unattended_wakes == 0, 'a note spends no wake'
        row = session_row(authority.persistence, target)
        assert bool(row['ended_at']) is not turn, 'only the turn reopens the closed row'
        assert bool(row['archived']) is archived
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_successful_manual_cron_run_stays_a_note(tmp_path, monkeypatch):
    """``cronjob(action='run')``'s outcome is finished text, as a scheduled run's is."""
    runner, authority, ref, _actor = await _local(tmp_path, monkeypatch)
    try:
        route, target = authority.sessions[ref.session_id].route, _target(runner, authority, ref)
        evt = dict(pending(route, 'deleg_cron_ok'), role='cron_run')
        assert await runner._deliver_async_delegation_group([dict(evt, parent_session_id=target)]) is True
        seen = _turns(runner, authority, target, 'deleg_cron_ok')
        await authority._drain(ref)
        assert seen == [] and len(_notes(authority, target, 'deleg_cron_ok')) == 1
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)


def test_resume_predicate_covers_results_not_diagnostics():
    from agent.completion_notices.rendering import completion_resumes_parent
    assert completion_resumes_parent({'type': 'async_delegation', 'status': 'completed'})
    assert completion_resumes_parent({'type': 'completion', 'exit_code': 0})
    assert not completion_resumes_parent({'type': 'async_delegation', 'task_failure_notice': True})
    assert not completion_resumes_parent({'type': 'async_delegation', 'role': 'cron_run'})
    assert completion_resumes_parent({'type': 'async_delegation', 'role': 'cron_run', '_sibling_resumes': True})
    for kind in ('watch_match', 'watch_disabled', 'heartbeat', 'cron'):
        assert not completion_resumes_parent({'type': kind})
    assert completion_resumes_parent({'type': 'watch_match', 'input_wait': True})


@pytest.mark.asyncio
async def test_successes_do_not_spend_the_failure_wake_budget(tmp_path, monkeypatch):
    """A long unattended pipeline (dispatch, finish, dispatch again) keeps going; only failed results in
    a row are bounded by ``UNATTENDED_WAKE_LIMIT``."""
    from gateway.session_completion_notes import UNATTENDED_WAKE_LIMIT
    runner, authority, ref, _actor = await _local(tmp_path, monkeypatch)
    try:
        route, target = authority.sessions[ref.session_id].route, _target(runner, authority, ref)
        seen = _turns(runner, authority, target, 'deleg_step')
        for i in range(UNATTENDED_WAKE_LIMIT + 2):
            evt = dict(pending(route, f'deleg_step{i}'), parent_session_id=target)
            assert await runner._deliver_async_delegation_group([evt]) is True
            await authority._drain(ref)
        assert len(seen) == UNATTENDED_WAKE_LIMIT + 2, 'every finished step resumed the parent'
        for i in range(UNATTENDED_WAKE_LIMIT + 1):
            await _fail(runner, authority, ref, route, target, f'deleg_stepfail{i}')
        assert len(seen) == 2 * UNATTENDED_WAKE_LIMIT + 2, 'failures are still bounded'
        assert len(_notes(authority, target, 'deleg_stepfail')) == 1
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
@pytest.mark.parametrize('reason, resumes', [('cli_close', False), ('new_session', False), ('tui_close', False),
                                             ('ws_orphan_reap', True), ('startup_orphan_reap', True)])
async def test_close_pending_across_a_restart_still_decides(tmp_path, monkeypatch, reason, resumes):
    """The user exits while the result is queued (the close waits for the idle FIFO), then the gateway
    restarts: recovery re-arms the stored close, but the in-memory dispatch refusal is gone."""
    from gateway.session_local_recovery import recover_local_sessions
    from gateway.session_viewer_close import _PendingClose, _store_and_settle
    runner, authority, ref, _actor = await _local(tmp_path, monkeypatch)
    target = _target(runner, authority, ref)
    evt = _process_event(authority, ref, target, 'proc_pending_close')
    assert await runner._deliver_completion_notification('[finished] RESULT_proc_pending_close', evt) is True
    authority.pending_closes[ref.session_id] = close = _PendingClose(reason)
    await _store_and_settle(authority, ref.session_id, authority.sessions[ref.session_id], close)
    assert session_row(authority.persistence, target)['ended_at'] is None, 'the queued result holds the close'
    delegation._reset_for_tests()  # the next process starts with no refusals
    runner, restarted = await _restart(tmp_path, monkeypatch, authority)
    try:
        recover_local_sessions(restarted, schedule=True)
        seen = _turns(runner, restarted, target, 'proc_pending_close')
        await restarted._drain(ref)
        assert len(seen) == int(resumes) and len(_notes(restarted, target, 'proc_pending_close')) == 1 - int(resumes)
        assert session_row(restarted.persistence, target)['end_reason'] == reason, 'the close settled after it'
    finally:
        close_stores_under(restarted.persistence.scope.profile_dir)


@pytest.mark.asyncio
@pytest.mark.parametrize('kind', ['process', 'failed_delegation', 'kanban'])
@pytest.mark.parametrize('path', ['patch', 'archive', 'sidebar'])
@pytest.mark.usefixtures('authority_cwd_in_tmp')
async def test_archived_chat_is_not_watched_by_the_window_left_on_it(tmp_path, monkeypatch, kind, path):
    """Archiving in Desktop sends no detach, so the window's subscriber outlived the archive and every
    background result still ran a billed turn. Whichever way the archive commits, a result that finishes
    after it, or was queued before it with a prompt behind it, is a note. Resuming the chat
    makes that client a viewer again, and results are turns again."""
    from dataclasses import replace
    from types import SimpleNamespace
    from gateway.session_controls import AuthorityConnection
    from gateway.session_viewer_close import watched
    from tests.gateway.test_unviewed_completion_notes import _human
    runner, authority, ref, _actor = await _local(tmp_path, monkeypatch)
    window = AuthorityConnection(authority, SimpleNamespace(write=lambda frame: True), {
        'provider': 'local', 'user_id': 'test-owner', 'profile_id': authority.profile_id, 'instance_id': 'lc7'})

    # The chat's own owner, with what a Desktop window holds.
    window.actor = replace(window.actor, subject=_actor.subject, capabilities=_actor.capabilities | {
        'session:control', 'session:respond'})

    async def call(method, **params):
        reply = await window.dispatch({'id': 1, 'method': method, 'params': {'session_id': ref.session_id, **params}})
        assert 'result' in reply, reply
        return reply['result']

    async def archive(archived=True):
        if path == 'patch':
            return await _patch_archived(runner, authority, ref.session_id, archived)
        row = session_row(authority.persistence, ref.session_id)
        await call('session.mutate', request_id=f"archive-{row['runtime_revision']}", operation=path,
                   expected_revision=row['runtime_revision'], payload={'archived': archived})
    try:
        live, target = authority.sessions[ref.session_id], _target(runner, authority, ref)
        await call('session.resume')
        seen = _turns(runner, authority, target, 'r_')
        await _wake(runner, ref, live, target, kind, 'r_queued')
        _human(authority, ref, 'typed', 'TYPED')
        await archive()
        await authority._drain(ref)
        assert [text for text, _ in seen] == ['TYPED'] and len(_notes(authority, target, 'r_queued')) == 1
        await _wake(runner, ref, live, target, kind, 'r_after')
        await authority._drain(ref)
        assert len(seen) == 1 and len(_notes(authority, target, 'r_after')) == 1

        await call('session.resume')
        await _wake(runner, ref, live, target, kind, 'r_reopened')
        await authority._drain(ref)
        assert len(seen) == 2 and 'r_reopened' in seen[1][0]
        await archive()
        assert live.subscribers and not watched(live), 'the window keeps its events'
        await archive(False)
        assert watched(live), 'unarchived: the window still attached is watching again'
        await archive()

        async def result_lands_while_closing(*_args):
            await _wake(runner, ref, live, target, kind, 'r_closing')
            await authority._drain(ref)
        monkeypatch.setattr(window, '_stop_orphaned_oneshot', result_lands_while_closing)
        await window.close()
        assert len(seen) == 2 and len(_notes(authority, target, 'r_closing')) == 1
        assert not live.subscribers
    finally:
        await window.close()
        close_stores_under(authority.persistence.scope.profile_dir)


async def _patch_archived(runner, authority, session_id, archived):
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer
    from gateway.config import PlatformConfig
    from gateway.platforms.api_server import APIServerAdapter
    from hermes_constants import get_hermes_home
    adapter = APIServerAdapter(PlatformConfig(enabled=True))
    adapter.gateway_runner = runner
    adapter._home_stores[str(get_hermes_home())] = authority.persistence
    app = web.Application()
    app.router.add_patch('/api/sessions/{session_id}', adapter._handle_patch_session)
    async with TestClient(TestServer(app)) as client:
        reply = await client.patch(f'/api/sessions/{session_id}', json={'archived': archived})
        assert reply.status == 200, await reply.text()


@pytest.mark.asyncio
async def test_one_locked_write_does_not_lose_a_finished_card(tmp_path, monkeypatch):
    """The wake reopens the exited chat under the claim's storage retry: a transient lock delays its one turn."""
    import sqlite3
    from gateway import session_local_recovery
    from gateway.session_viewer_close import close_viewer_session
    runner, authority, ref, _actor = await _local(tmp_path, monkeypatch)
    try:
        live, target = authority.sessions[ref.session_id], _target(runner, authority, ref)
        await close_viewer_session(authority, ref.session_id, 'cli_close')
        reopen, calls = session_local_recovery.reopen_local_session, []

        def locked_once(*args):
            calls.append(args)
            if len(calls) == 1:
                raise sqlite3.OperationalError('database is locked')
            return reopen(*args)
        monkeypatch.setattr(session_local_recovery, 'reopen_local_session', locked_once)
        seen = _turns(runner, authority, target, 'locked')
        await _wake(runner, ref, live, target, 'kanban', 'locked')
        await authority._drain(ref)
        assert len(seen) == 1 and len(calls) == 2
        assert [r['outcome'] for r in _admissions(authority, ref)] == ['completed']
        assert session_row(authority.persistence, target)['ended_at'] is None
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
@pytest.mark.parametrize('viewed', [False, True])
async def test_card_for_a_finished_cron_run_leaves_it_finished(tmp_path, monkeypatch, viewed):
    """A scheduled job's session refuses the wake as read-only. Reopening the row first made the finished
    run look like it was still running, and its Inbox item no longer continuable."""
    import json
    from dataclasses import replace
    from gateway.session_local import create_local_session
    runner, authority, ref, actor = await _local(tmp_path, monkeypatch)
    try:
        fire = {'cron_job': {'id': 'job-1'}, 'extra_prompt': None, 'request_id': 'cron:job-1:fire-1'}
        chat = runner._adapter_for_source(authority.sessions[ref.session_id].source).policies[ref.session_id]
        ref = create_local_session(authority, actor, dict(request_id=fire['request_id'], source='cli', toolsets=[]),
                                   trusted_policy=replace(chat, source='cron', platform='cron', request_json=json.dumps(fire)))
        live, target = authority.sessions[ref.session_id], _target(runner, authority, ref)
        authority.persistence.sessions.end(target, 'cron_complete')
        if viewed:
            live.subscribers['watching'] = actor
        await _wake(runner, ref, live, target, 'kanban', 'cron_card')
        await authority._drain(ref)
        row = session_row(authority.persistence, target)
        assert (bool(row['ended_at']), row['end_reason']) == (True, 'cron_complete')
        assert [r['outcome'] for r in _admissions(authority, ref)] == ['failed'], 'still refused as read-only'
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)
