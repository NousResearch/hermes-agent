"""A completion's committed-admission lookup reads the owner's admission history off the gateway loop.

``completion_admission`` decodes every admission the route's owner ever committed to find a lost
acknowledgement. The process-completion flush, the async-delegation group and the per-completion
delivery called it on the loop thread: a long history stalled the loop past the liveness watchdog,
the gateway exited 75 mid-turn, and the session's in-flight turn came back fenced ``unknown`` with
its queue waiting behind it. The tick's own lookup (``_process_completed``) already ran off-loop.
A first delivery on a messaging route reads the same history again, for the committed envelope the
wake borrows (``wake_route_envelope``).

Pinned here: first delivery and a redelivered completion (which settles on the committed row without a
second admission) read no admission history on the loop thread.
"""
import threading
import traceback

import pytest

from gateway.session_persistence import authority_persistence
from tests.gateway.test_completion_fold import _discord_session


def _history_reads_by_thread(monkeypatch, authority):
    """Every full-history ``admissions.list`` call: ``loop`` holds the caller stack of each one made on
    the loop thread, ``worker`` counts the rest."""
    loop_thread = threading.get_ident()
    reads = {'loop': [], 'worker': 0}
    admissions = type(authority_persistence(authority).admissions)

    def counting(self, *args, _original=admissions.list, **kwargs):
        if kwargs.get('pending_only') is False:
            if threading.get_ident() == loop_thread:
                reads['loop'].append(''.join(traceback.format_stack(limit=8)))
            else:
                reads['worker'] += 1
        return _original(self, *args, **kwargs)
    monkeypatch.setattr(admissions, 'list', counting)
    return reads


@pytest.mark.asyncio
async def test_a_process_completion_reads_admission_history_off_the_loop(tmp_path, monkeypatch):
    authority, _human, complete, _queued = await _discord_session(tmp_path, monkeypatch)
    try:
        reads = _history_reads_by_thread(monkeypatch, authority)
        await complete('proc_a')  # first delivery on a messaging route: the envelope it borrows is read too
        first_on_loop = list(reads['loop'])
        assert not first_on_loop, first_on_loop[0]
        committed = complete.history()
        runner = authority.runner
        evt = {'type': 'completion', 'session_id': 'proc_a', 'started_at': 1.0, 'platform': 'discord',
               'chat_type': 'dm', 'chat_id': '42', 'user_id': '42', 'exit_code': 0, 'output': 'proc_a output',
               'session_key': committed[0].payload['native_text_v1']['route'],
               'parent_session_id': runner.session_store.peek_session_id(committed[0].payload['native_text_v1']['route'])}
        reads['loop'].clear()
        reads['worker'] = 0

        # The ACK was lost: the batch flush finds the committed row and admits nothing again.
        assert await runner._enqueue_process_completion_notification('[IMPORTANT: proc_a finished]', evt) is True
        on_loop, off_loop = list(reads['loop']), reads['worker']

        assert [row.admission_id for row in complete.history()] == [row.admission_id for row in committed]
        assert not on_loop, on_loop[0]
        assert off_loop >= 1
    finally:
        authority.persistence.close()


@pytest.mark.asyncio
async def test_a_delegation_completion_reads_admission_history_off_the_loop(tmp_path, monkeypatch):
    from tests.gateway.test_completion_admission import pending
    from tools import async_delegation as delegation
    authority, _human, complete, _queued = await _discord_session(tmp_path, monkeypatch)
    try:
        runner = authority.runner
        route = complete.history()[0].payload['native_text_v1']['route']
        event = dict(pending(route, 'delegated'), parent_session_id=runner.session_store.peek_session_id(route))
        reads = _history_reads_by_thread(monkeypatch, authority)
        assert await runner._deliver_async_delegation_group([event]) is True
        first_on_loop = list(reads['loop'])
        assert not first_on_loop, first_on_loop[0]
        committed = complete.history()
        assert len(committed) == 2 and 'delegated' in committed[-1].payload['text']

        # A lost acknowledgement: the in-memory claim is gone, the committed row is not.
        runner._completion_deliveries_delivered.clear()
        reads['loop'].clear()
        reads['worker'] = 0
        assert await runner._deliver_async_delegation_group([event]) is None
        on_loop, off_loop = list(reads['loop']), reads['worker']

        assert [row.admission_id for row in complete.history()] == [row.admission_id for row in committed]
        assert delegation.get_durable_delegation(event['delegation_id'])['delivery_state'] == 'delivered'
        assert not on_loop, on_loop[0]
        assert off_loop >= 1
    finally:
        authority.persistence.close()
