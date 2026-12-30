"""A completion's committed-admission lookup asks the store for the one admission it needs, off the gateway loop.

It used to decode every admission the route's owner ever committed, on the loop thread, to find a lost
acknowledgement: a long history stalled the loop past the liveness watchdog, the gateway exited 75
mid-turn, and the session's in-flight turn came back fenced ``unknown`` with its queue waiting behind it.
A first delivery on a messaging route read the same history again, for the envelope the wake borrows.

Pinned here: a redelivered completion still settles on the committed row without a second admission; no
delivery reads the whole admission history on any thread, and the lookup never runs on the loop thread.
"""
import threading
import traceback

import pytest

from gateway.session_persistence import authority_persistence
from tests.gateway.test_completion_fold import _discord_session


def _history_reads_by_thread(monkeypatch, authority):
    """``whole``: the caller stack of each read of the whole admission history; ``loop``: of each identity
    lookup made on the loop thread; ``worker`` counts the other lookups."""
    loop_thread = threading.get_ident()
    reads = {'whole': [], 'loop': [], 'worker': 0}
    admissions = type(authority_persistence(authority).admissions)

    def listed(self, *args, _original=admissions.list, **kwargs):
        if kwargs.get('pending_only') is False:
            reads['whole'].append(''.join(traceback.format_stack(limit=8)))
        return _original(self, *args, **kwargs)

    def asked(self, *args, _original=admissions.admitting, **kwargs):
        if threading.get_ident() == loop_thread:
            reads['loop'].append(''.join(traceback.format_stack(limit=8)))
        else:
            reads['worker'] += 1
        return _original(self, *args, **kwargs)
    monkeypatch.setattr(admissions, 'list', listed)
    monkeypatch.setattr(admissions, 'admitting', asked)
    return reads


@pytest.mark.asyncio
async def test_a_redelivered_process_completion_finds_its_admission_off_the_loop(tmp_path, monkeypatch):
    authority, human, complete, _queued = await _discord_session(tmp_path, monkeypatch)
    try:
        reads = _history_reads_by_thread(monkeypatch, authority)
        await human('a message')
        await complete('proc_a')
        assert not reads['whole'], reads['whole'][0]
        committed = complete.history()
        runner = authority.runner
        evt = {'type': 'completion', 'session_id': 'proc_a', 'started_at': 1.0, 'platform': 'discord',
               'chat_type': 'dm', 'chat_id': '42', 'user_id': '42', 'exit_code': 0, 'output': 'proc_a output',
               'session_key': committed[0].payload['native_text_v1']['route'],
               'parent_session_id': runner.session_store.peek_session_id(committed[0].payload['native_text_v1']['route'])}
        reads['whole'].clear()

        # The ACK was lost: the batch flush finds the committed row and admits nothing again.
        assert await runner._enqueue_process_completion_notification('[IMPORTANT: proc_a finished]', evt) is True
        whole, on_loop, off_loop = list(reads['whole']), list(reads['loop']), reads['worker']

        assert [row.admission_id for row in complete.history()] == [row.admission_id for row in committed]
        assert not whole, whole[0]
        assert not on_loop, on_loop[0]
        assert off_loop >= 1
    finally:
        authority.persistence.close()


@pytest.mark.asyncio
async def test_a_redelivered_delegation_completion_finds_its_admission_off_the_loop(tmp_path, monkeypatch):
    from tests.gateway.test_completion_admission import pending
    from agent.subagents import background as delegation
    authority, _human, complete, _queued = await _discord_session(tmp_path, monkeypatch)
    try:
        runner = authority.runner
        route = complete.history()[0].payload['native_text_v1']['route']
        event = dict(pending(route, 'delegated'), parent_session_id=runner.session_store.peek_session_id(route))
        reads = _history_reads_by_thread(monkeypatch, authority)
        assert await runner._deliver_async_delegation_group([event]) is True
        assert not reads['whole'], reads['whole'][0]
        committed = complete.history()
        assert len(committed) == 2 and 'delegated' in committed[-1].payload['text']

        # A lost acknowledgement: the in-memory claim is gone, the committed row is not.
        runner._completion_deliveries_delivered.clear()
        reads['whole'].clear()
        assert await runner._deliver_async_delegation_group([event]) is None
        whole, on_loop, off_loop = list(reads['whole']), list(reads['loop']), reads['worker']

        assert [row.admission_id for row in complete.history()] == [row.admission_id for row in committed]
        assert delegation.get_durable_delegation(event['delegation_id'])['delivery_state'] == 'delivered'
        assert not whole, whole[0]
        assert not on_loop, on_loop[0]
        assert off_loop >= 1
    finally:
        authority.persistence.close()
