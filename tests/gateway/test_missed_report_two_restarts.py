"""A finished delegation's report reaches its parent once across two owner restarts, whichever side of
the parent's acceptance the first owner died on.

The durable delegation row is the outstanding obligation; the parent's admission (found by the
report's identity, ``session_automation.completion_admission``) is the recipient's acceptance. Each
boot replays the row through the startup replay function (``restore_undelivered_completions``) and the real
delivery (``_deliver_async_delegation_group``), then drains the parent's FIFO: the report runs as one
parent turn, never a second, and the delegation itself is never run again.
"""
from __future__ import annotations

import queue

import pytest

from agent.subagents import background as delegation
from persistence_assembly import close_stores_under
from tests.gateway.test_session_end_delegations import _local
from tests.gateway.test_unviewed_completion_notes import _restart

NAME = 'deleg_two_restarts'


@pytest.fixture(autouse=True)
def _no_delegations():
    delegation._reset_for_tests()
    yield
    delegation._reset_for_tests()


def _recorded_turns(runner, seen):
    """Record the parent turns *runner* executes into *seen* (no model call)."""
    async def handle(event):
        seen.append(event.text)
        return 'ok'
    runner._handle_message = handle
    return seen


async def _replay(runner, authority, ref):
    """One boot's startup replay: every restored completion offered through the real delivery path."""
    offered = queue.Queue()
    delegation.restore_undelivered_completions(offered)
    events = []
    while not offered.empty():
        events.append(offered.get_nowait())
    if events:
        await runner._deliver_async_delegation_group(events)
    if ref.session_id in authority.sessions:
        await authority._drain(ref)


@pytest.mark.asyncio
@pytest.mark.parametrize('crash', ['before_acceptance', 'after_acceptance'])
async def test_report_is_one_parent_turn_across_two_restarts(tmp_path, monkeypatch, crash):
    runner, authority, ref, _actor = await _local(tmp_path, monkeypatch)
    route = authority.sessions[ref.session_id].route
    target = runner.session_store.lookup_by_session_key(route).session_id
    evt = {'type': 'async_delegation', 'session_key': route, 'delegation_id': NAME, 'summary': NAME,
           'status': 'completed', 'dispatched_at': 1.0, 'parent_session_id': target}
    delegation._persist_dispatch(evt)
    delegation._persist_completion(evt, {'status': 'completed', 'summary': NAME})
    turns = _recorded_turns(runner, [])
    if crash == 'before_acceptance':
        assert delegation.claim_completion_delivery(NAME, 'dead-owner-claim')  # claimed, then the owner died
    else:
        with monkeypatch.context() as lost_ack:
            lost_ack.setattr(type(runner), '_settle_durable_claim', staticmethod(lambda *args: None))
            assert await runner._deliver_async_delegation_group([dict(evt)]) is True
        await authority._drain(ref)
    monkeypatch.setattr('persistence.sqlite.authority.coordination.DELEGATION_CLAIM_STALE_SECONDS', -1.0)
    try:
        for _boot in range(2):
            runner, authority = await _restart(tmp_path, monkeypatch, authority)
            _recorded_turns(runner, turns)
            await _replay(runner, authority, ref)
        assert len([text for text in turns if NAME in text]) == 1, 'one parent turn, no duplicate'
        assert delegation.get_durable_delegation(NAME)['delivery_state'] == 'delivered'
        admissions = [r for r in authority.persistence.admissions.list(session_id=ref.session_id, pending_only=False)
                      if r.principal_id.startswith('automation:')]
        assert [r.status for r in admissions] == ['terminal']
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_report_for_a_chat_the_user_closed_never_wakes_it(tmp_path, monkeypatch):
    """Unaccepted when the user closed the chat: across two restarts it never runs as a turn there."""
    runner, authority, ref, _actor = await _local(tmp_path, monkeypatch)
    route = authority.sessions[ref.session_id].route
    target = runner.session_store.lookup_by_session_key(route).session_id
    evt = {'type': 'async_delegation', 'session_key': route, 'delegation_id': NAME, 'summary': NAME,
           'status': 'completed', 'dispatched_at': 1.0, 'parent_session_id': target}
    delegation._persist_dispatch(evt)
    delegation._persist_completion(evt, {'status': 'completed', 'summary': NAME})
    authority.persistence.sessions.end(target, 'cli_close')
    turns = _recorded_turns(runner, [])
    try:
        for _boot in range(2):
            runner, authority = await _restart(tmp_path, monkeypatch, authority)
            _recorded_turns(runner, turns)
            await _replay(runner, authority, ref)
        assert [text for text in turns if NAME in text] == [], 'a closed chat keeps its result as a note'
        assert delegation.get_durable_delegation(NAME)['delivery_state'] in {'delivered', 'dropped'}
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)
