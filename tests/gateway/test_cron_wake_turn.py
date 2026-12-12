"""A ``wake: turn`` cron job's result starts one agent turn in the local chat it names (#168681).

Without it a local cron result is a note, written into the chat's history with no model call
(#143547 CRON-11). With it the result is admitted through the same chat FIFO as an async result
that resumes its parent and runs as one turn, framed as a scheduled report, even with no viewer and
in a chat the user closed or the authority retired. Unwatched wakes are bounded per chat; past the
limit the result is a note again. Real GatewayRunner, SessionAuthority and state.db (``_local``); the
agent turn is the recorded ``_handle_message`` stand-in.
"""
import asyncio

import pytest

from persistence_assembly import close_stores_under
from tests.fixtures.storage_read import session_row
from tests.gateway.test_session_end_delegations import _admissions, _local
from tests.gateway.test_unviewed_completion_notes import _human, _restart, _target, _turns
from tests.gateway.test_unviewed_delegation_failure_turn import _notes


async def _deliver(authority, ref, text, wake_id=None, *, diagnostic=False):
    from gateway.session_cron import deliver_to_local_chat
    home = authority.persistence.scope.profile_dir
    assert await asyncio.to_thread(deliver_to_local_chat, home, ref.session_id, text,
                                   diagnostic=diagnostic, wake_id=wake_id) is None


@pytest.mark.asyncio
async def test_wake_off_stays_a_note(tmp_path, monkeypatch):
    runner, authority, ref, _actor = await _local(tmp_path, monkeypatch)
    try:
        target = _target(runner, authority, ref)
        seen = _turns(runner, authority, target, 'REPORT_off')
        await _deliver(authority, ref, 'REPORT_off')
        await authority._drain(ref)
        assert seen == [] and len(_notes(authority, target, 'REPORT_off')) == 1
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_wake_turn_runs_one_framed_turn_with_no_viewer(tmp_path, monkeypatch):
    from gateway.session_cron import WAKE_FRAME
    runner, authority, ref, _actor = await _local(tmp_path, monkeypatch)
    try:
        target = _target(runner, authority, ref)
        assert not authority.sessions[ref.session_id].subscribers, 'no viewer is watching'
        seen = _turns(runner, authority, target, 'REPORT_turn')
        await _deliver(authority, ref, 'REPORT_turn', 'job1:run1')
        await authority._drain(ref)
        assert len(seen) == 1 and seen[0][0] == f'{WAKE_FRAME}\n\nREPORT_turn'
        assert _notes(authority, target, 'REPORT_turn') == []
        assert [r['outcome'] for r in _admissions(authority, ref)] == ['completed']
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_wake_turn_reopens_a_chat_the_user_closed_and_the_authority_retired(tmp_path, monkeypatch):
    """The job names this chat on purpose: the user's exit does not turn its wake back into a note.
    The delivery restores the retired chat from its receipt and the turn reopens the ended row."""
    from gateway.session_mutations import retire_live_sessions
    runner, authority, ref, _actor = await _local(tmp_path, monkeypatch)
    try:
        target = _target(runner, authority, ref)
        assert authority.persistence.bindings.end_idle(epoch=authority.epoch, session_id=ref.session_id,
                                                       target_id=target, reason='cli_close')
        retire_live_sessions(authority, [ref.session_id])
        assert ref.session_id not in authority.sessions
        seen = _turns(runner, authority, target, 'REPORT_closed')
        await _deliver(authority, ref, 'REPORT_closed', 'job1:run-closed')
        await authority._drain(ref)
        assert len(seen) == 1 and 'REPORT_closed' in seen[0][0]
        assert session_row(authority.persistence, target)['ended_at'] is None, 'the turn reopened the row'
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_wake_while_the_users_close_is_in_progress_is_a_note(tmp_path, monkeypatch):
    """Right after exit or /new the chat's background dispatches are refused until it retires or a viewer
    returns: a turn then would run without them, so the result is a note; once lifted it wakes again."""
    from agent.subagents import background as delegation
    runner, authority, ref, _actor = await _local(tmp_path, monkeypatch)
    token = (authority.profile_id, ref.session_id)
    try:
        target = _target(runner, authority, ref)
        route = authority.sessions[ref.session_id].route
        delegation.refuse_for_session(token, session_key=route, parent_session_ids=(ref.session_id, target))
        seen = _turns(runner, authority, target, 'REPORT_closing')
        await _deliver(authority, ref, 'REPORT_closing0', 'job1:run-closing0')
        await authority._drain(ref)
        assert seen == [] and len(_notes(authority, target, 'REPORT_closing0')) == 1
        delegation.allow_for_session(token)
        await _deliver(authority, ref, 'REPORT_closing1', 'job1:run-closing1')
        await authority._drain(ref)
        assert len(seen) == 1 and 'REPORT_closing1' in seen[0][0]
    finally:
        delegation.allow_for_session(token)
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_failure_notice_of_a_wake_job_stays_a_note(tmp_path, monkeypatch):
    runner, authority, ref, _actor = await _local(tmp_path, monkeypatch)
    try:
        target = _target(runner, authority, ref)
        seen = _turns(runner, authority, target, 'FAILED_run')
        await _deliver(authority, ref, 'FAILED_run', 'job1:run-failed', diagnostic=True)
        await authority._drain(ref)
        assert seen == [] and len(_notes(authority, target, 'FAILED_run')) == 1
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_same_run_delivered_again_and_after_a_restart_is_one_turn(tmp_path, monkeypatch):
    """A re-sent delivery of the same run (a restart-safe worker's queue replays it) carries the same
    wake id: one admission, one turn, before and after an owner restart."""
    runner, authority, ref, _actor = await _local(tmp_path, monkeypatch)
    target = _target(runner, authority, ref)
    seen = _turns(runner, authority, target, 'REPORT_once')
    await _deliver(authority, ref, 'REPORT_once', 'job1:run-once')
    await _deliver(authority, ref, 'REPORT_once', 'job1:run-once')
    await authority._drain(ref)
    assert len(seen) == 1
    runner, authority = await _restart(tmp_path, monkeypatch, authority)
    try:
        seen = _turns(runner, authority, target, 'REPORT_once')
        await _deliver(authority, ref, 'REPORT_once', 'job1:run-once')
        await authority._drain(ref)
        assert seen == [] and len(_admissions(authority, ref)) == 1
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_queued_wake_survives_an_owner_restart_as_one_turn(tmp_path, monkeypatch):
    runner, authority, ref, _actor = await _local(tmp_path, monkeypatch)
    target = _target(runner, authority, ref)
    await _deliver(authority, ref, 'REPORT_queued', 'job1:run-queued')
    runner, authority = await _restart(tmp_path, monkeypatch, authority)
    try:
        seen = _turns(runner, authority, target, 'REPORT_queued')
        await authority._drain(ref)
        assert len(seen) == 1 and _notes(authority, target, 'REPORT_queued') == []
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_unwatched_wakes_past_the_limit_fall_back_to_notes_until_the_user_writes(tmp_path, monkeypatch):
    """The count survives the chat retiring between fires; the user's own input starts it afresh."""
    from gateway.session_completion_notes import UNATTENDED_WAKE_LIMIT
    from gateway.session_mutations import retire_live_sessions
    runner, authority, ref, _actor = await _local(tmp_path, monkeypatch)
    try:
        target = _target(runner, authority, ref)
        seen = _turns(runner, authority, target, 'REPORT_')
        for i in range(UNATTENDED_WAKE_LIMIT + 1):
            await _deliver(authority, ref, f'REPORT_{i}', f'job1:run{i}')
            await authority._drain(ref)
            retire_live_sessions(authority, [ref.session_id])
        assert len(seen) == UNATTENDED_WAKE_LIMIT, 'the unwatched wakes are bounded'
        assert len(_notes(authority, target, f'REPORT_{UNATTENDED_WAKE_LIMIT}')) == 1
        await _deliver(authority, ref, 'REPORT_more', 'job1:run-more')  # restores the chat
        _human(authority, ref, 'human', 'what happened?')
        await authority._drain(ref)
        await _deliver(authority, ref, 'REPORT_after', 'job1:run-after')
        await authority._drain(ref)
        assert 'REPORT_after' in seen[-1][0], 'the user wrote: wakes count afresh'
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
@pytest.mark.parametrize('wake, for_failure, execution_id, turns', [
    ('turn', False, 'exec1', 1), (None, False, 'exec1', 0), ('turn', True, 'exec1', 0), ('turn', False, None, 0)])
async def test_scheduler_delivery_to_a_local_target_wakes_only_a_wake_job_result(
        tmp_path, monkeypatch, wake, for_failure, execution_id, turns):
    """``deliver: local:<chat id>`` through the scheduler's own delivery path. A run with no durable
    execution id has nothing to make its turn exactly-once, so it stays a note."""
    from cron.scheduler import _deliver_result
    runner, authority, ref, _actor = await _local(tmp_path, monkeypatch)
    try:
        target = _target(runner, authority, ref)
        seen = _turns(runner, authority, target, 'REPORT_sched')
        job = {'id': 'wakejob', 'name': 'watchdog', 'deliver': f'local:{ref.session_id}',
               **({'execution_id': execution_id} if execution_id else {}), **({'wake': wake} if wake else {})}
        assert await asyncio.to_thread(_deliver_result, job, 'REPORT_sched', for_failure=for_failure) is None
        await authority._drain(ref)
        assert len(seen) == turns
        assert len(_notes(authority, target, 'REPORT_sched')) == 1 - turns
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)
