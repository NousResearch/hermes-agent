"""A partly admitted local wake batch must not replay an already delivered card."""
import pytest

from gateway.session_contract import Submission
from gateway.session_local import create_local_session
from hermes_cli import kanban_db as kb
from persistence.authority.vocabulary import ADMISSION_QUEUE_MAX
from tests.gateway.test_kanban_local_notify_batch import _age_events, _cursors, _local_card, _tick, _wakes
from tests.gateway.test_session_end_delegations import _local


@pytest.mark.asyncio
@pytest.mark.parametrize('window', [0, 20], ids=['unbatched', 'batched'])
async def test_split_batch_retries_only_the_card_still_owed(tmp_path, monkeypatch, window):
    # Use a real GUI-origin FIFO; _local leaves scheduling off, so no model runs.
    runner, authority, _, actor = await _local(tmp_path, monkeypatch)
    ref = create_local_session(authority, actor, dict(request_id='origin', source='gui', model='fixture', toolsets=[]))
    live = authority.sessions[ref.session_id]
    runner._kanban_dispatcher_lock_handle = object()
    runner._kanban_sub_fail_counts = {}
    monkeypatch.setenv('HERMES_KANBAN_DB', str(tmp_path / 'batch.db'))
    kb.init_db()
    (tmp_path / 'config.yaml').write_text(
        f'kanban: {{local_notify_batch_seconds: {window}}}\ndisplay: {{suppress_warning_notifications: true}}\n')
    diagnostic = _local_card(live, 'Awaiting a dependency', block='Dependency pending', notifier_profile='default')
    result = _local_card(live, 'Finished work', summary='Result ready', notifier_profile='default')
    _age_events(60)
    before = _cursors()

    filler = [await authority.submit(actor, Submission(f'fill-{i}', ref, {'text': 'queued input'}, 'queue'))
              for i in range(ADMISSION_QUEUE_MAX - 1)]
    await _tick(runner)
    [first] = _wakes(authority, ref)
    assert diagnostic in first['text'] and result not in first['text']
    assert len(authority.persistence.admissions.list(session_id=ref.session_id)) == ADMISSION_QUEUE_MAX

    for receipt in filler[:2]:
        await authority.cancel_queued(actor, ref, receipt.admission_id)
    await _tick(runner)
    await _tick(runner)
    wakes = _wakes(authority, ref)
    assert [sum(card in wake['text'] for wake in wakes) for card in (diagnostic, result)] == [1, 1]
    assert _cursors()[diagnostic] > before[diagnostic]
    assert _cursors()[result] > before[result]
    assert runner._kanban_sub_fail_counts == {}
