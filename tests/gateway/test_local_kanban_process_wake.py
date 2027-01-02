"""A viewerless Kanban turn reopens a local chat for the work it starts (#161203)."""

import pytest

from gateway.session_automation import admit_route_wake
from persistence_assembly import close_stores_under
from tests.fixtures.storage_read import session_row
from tests.gateway.test_session_end_delegations import _local, _notes, _record_turns
from tests.gateway.test_unviewed_completion_notes import _process_event, _target
from tools import async_delegation


@pytest.mark.asyncio
async def test_kanban_resume_rearms_exit_wakes_after_cli_close(tmp_path, monkeypatch):
    async_delegation._reset_for_tests()
    runner, authority, ref, actor = await _local(tmp_path, monkeypatch)
    try:
        live = authority.sessions[ref.session_id]
        source = live.source
        target = _target(runner, authority, ref)
        adapter = runner._adapter_for_source(source)
        seen = _record_turns(runner)
        old = _process_event(authority, ref, target, 'proc_before_resume')
        subscription = await authority.attach(actor, ref, history=False)
        await authority.detach(actor, subscription.subscription_id, end_reason='cli_close')
        assert session_row(authority.persistence, target)['end_reason'] == 'cli_close'

        # A genuine close is still respected until something actually reopens the chat.
        assert await runner._deliver_completion_notification('RESULT_old', old) is True
        await authority._drain(ref)
        assert seen == []
        assert [note['role'] for note in _notes(authority, target)] == ['user']

        assert await admit_route_wake(runner, adapter, source, 'KANBAN WAKE', 'kanban-wake')
        await authority._drain(ref)
        assert seen == ['KANBAN WAKE']
        assert not authority.sessions[ref.session_id].subscribers
        assert session_row(authority.persistence, target)['ended_at'] is None

        new = _process_event(authority, ref, target, 'proc_after_resume')
        assert await runner._deliver_completion_notification('RESULT_new', new) is True
        await authority._drain(ref)
        assert len(seen) == 2 and seen[1].startswith('RESULT_new'), (
            'completion must enter the turn handler, not merely be admitted; '
            f'gateway turns={len(seen)}, stored completion notes={len(_notes(authority, target))}'
        )
        assert len(_notes(authority, target)) == 1
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)
        async_delegation._reset_for_tests()
