"""The provider-outage budget a chat's pending model step spends survives gateway restarts.

Real SQLite store under ``tmp_path``; a "restart" closes every handle and opens a fresh one on the same
home. The store-level cases pass their clock explicitly (``now=``); the agent-seam cases run on the wall clock.
"""

from __future__ import annotations

import json
import logging
from types import SimpleNamespace
import pytest

from agent import provider_outage_budget as budget
from agent.provider_outage_budget import OUTAGE_DEADLINE_S, OutageCharge, OutageRoute

T0 = 1_800_000_000.0
ROUTE = OutageRoute(session_id="tg-chat-1", provider="custom", base_url="http://p/v1", model="m")


@pytest.fixture
def store(tmp_path):
    from persistence_assembly import open_persistence, profile_scope

    handles = []

    def boot():
        for handle in handles:
            handle.close()
        handles.clear()
        handles.append(open_persistence(profile_scope(home=tmp_path), eager=True))
        return handles[0]

    yield boot
    for handle in handles:
        handle.close()


def _charge(meta, route=ROUTE, *, total, now) -> OutageCharge:
    charged = budget.charge(meta, route, total=total, now=now)
    assert charged is not None
    return charged


def _stored(persistence, route=ROUTE):
    return json.loads(persistence.state_meta.get(route.key))


def test_deadline_and_attempts_survive_two_restarts_without_reset(store):
    first = _charge(store().state_meta, ROUTE, total=5, now=T0)
    assert first.allowed and first.record.attempt == 1 and first.record.deadline_at == T0 + OUTAGE_DEADLINE_S
    # Boot 2, ten minutes later (offline time included), with a bigger configured budget: nothing refills.
    second = _charge(store().state_meta, ROUTE, total=9, now=T0 + 600)
    assert second.allowed and second.record.attempt == 2 and second.record.remaining_attempts == 3
    third = _charge(store().state_meta, ROUTE, total=5, now=T0 + 1200)
    assert (third.record.first_outage_at, third.record.deadline_at) == (T0, T0 + OUTAGE_DEADLINE_S)
    assert third.record.remaining_attempts == 2
    assert _stored(store())["remaining_attempts"] == 2


def test_a_retry_just_before_the_deadline_is_allowed_and_at_it_refused(store):
    _charge(store().state_meta, ROUTE, total=5, now=T0)
    assert _charge(store().state_meta, ROUTE, total=5, now=T0 + OUTAGE_DEADLINE_S - 0.5).allowed
    at = _charge(store().state_meta, ROUTE, total=5, now=T0 + OUTAGE_DEADLINE_S)
    assert at.verdict == "expired" and "outage budget ran out" in at.refusal_notice()
    assert _stored(store())["closed_reason"] == "expired"
    # The next boot inside the following window still refuses: expiry is not a fresh outage.
    again = _charge(store().state_meta, ROUTE, total=5, now=T0 + OUTAGE_DEADLINE_S + 60)
    assert again.verdict == "expired" and again.record.first_outage_at == T0


def test_spent_attempts_are_not_refilled_until_the_route_answers(store):
    for attempt in (1, 2):
        assert _charge(store().state_meta, ROUTE, total=2, now=T0 + attempt).allowed
    assert _charge(store().state_meta, ROUTE, total=2, now=T0 + 3).verdict == "exhausted"
    assert _charge(store().state_meta, ROUTE, total=5, now=T0 + 4).verdict == "exhausted"
    assert budget.close(store().state_meta, ROUTE, "recovered", now=T0 + 5)
    fresh = _charge(store().state_meta, ROUTE, total=5, now=T0 + 6)
    assert fresh.allowed and fresh.record.first_outage_at == T0 + 6 and fresh.record.remaining_attempts == 4


def test_a_given_up_outage_reopens_after_one_more_budget_window(store):
    _charge(store().state_meta, ROUTE, total=1, now=T0)
    assert _charge(store().state_meta, ROUTE, total=1, now=T0 + 1).verdict == "exhausted"
    later = T0 + 1 + OUTAGE_DEADLINE_S
    assert _charge(store().state_meta, ROUTE, total=1, now=later).allowed


def test_an_open_record_with_no_charge_for_a_whole_window_is_a_past_outage(store):
    """A restart left the outage open and its step never resumed: a failure a day later is a new outage, not one that
    expired long ago and refuses for another hour."""
    _charge(store().state_meta, ROUTE, total=5, now=T0)
    later = T0 + 86400
    fresh = _charge(store().state_meta, ROUTE, total=5, now=later)
    assert fresh.allowed and fresh.record.first_outage_at == later and fresh.record.remaining_attempts == 4
    # Charged within the last window, the same outage still expires at its deadline.
    assert _charge(store().state_meta, ROUTE, total=5, now=later + OUTAGE_DEADLINE_S - 60).allowed
    expired = _charge(store().state_meta, ROUTE, total=5, now=later + OUTAGE_DEADLINE_S + 60)
    assert expired.verdict == "expired" and expired.record.first_outage_at == later


def test_other_routes_and_chats_keep_their_own_budget(store):
    meta = store().state_meta
    _charge(meta, ROUTE, total=1, now=T0)
    assert _charge(meta, ROUTE, total=1, now=T0 + 1).verdict == "exhausted"
    other_route = OutageRoute(session_id=ROUTE.session_id, provider="custom", base_url="http://p/v1", model="m2")
    other_chat = OutageRoute(session_id="tg-chat-2", provider="custom", base_url="http://p/v1", model="m")
    for route in (other_route, other_chat):
        charged = _charge(meta, route, total=5, now=T0 + 2)
        assert charged.allowed and charged.record.remaining_attempts == 4
    assert len({ROUTE.key, other_route.key, other_chat.key}) == 3


def test_a_close_another_writer_commits_during_the_wait_wins_over_the_pending_retry(store):
    charged = _charge(store().state_meta, ROUTE, total=5, now=T0)
    assert budget.recheck(store().state_meta, charged, now=T0 + 10) is None
    assert budget.close(store().state_meta, ROUTE, "stopped", now=T0 + 5)
    refused = budget.recheck(store().state_meta, charged, now=T0 + 10)
    assert refused is not None and refused.verdict == "stopped"
    # A Stop ends this outage: the chat's next request opens its own budget.
    assert _charge(store().state_meta, ROUTE, total=5, now=T0 + 20).record.first_outage_at == T0 + 20


def test_a_wait_never_carries_the_retry_past_the_deadline(store):
    _charge(store().state_meta, ROUTE, total=5, now=T0)
    charged = _charge(store().state_meta, ROUTE, total=5, now=T0 + OUTAGE_DEADLINE_S - 10)
    assert charged.allowed and charged.record.first_outage_at == T0
    assert charged.capped_wait(60.0, now=T0 + OUTAGE_DEADLINE_S - 10) == pytest.approx(9.0)
    assert charged.capped_wait(5.0, now=T0 + OUTAGE_DEADLINE_S - 10) == 5.0
    expired = budget.recheck(store().state_meta, charged, now=T0 + OUTAGE_DEADLINE_S)
    assert expired is not None and expired.verdict == "expired"
    assert _stored(store())["closed_reason"] == "expired"


def test_a_failed_after_wait_read_still_refuses_at_the_charged_deadline(store):
    """A late wakeup (scheduler delay, a suspended process) with an unreadable store does not release the retry past
    the deadline the charge already read."""
    charged = _charge(store().state_meta, ROUTE, total=5, now=T0)

    class _Unreadable:
        def get(self, key):
            raise OSError("store unavailable")

    assert budget.recheck(_Unreadable(), charged, now=T0 + 10) is None
    refused = budget.recheck(_Unreadable(), charged, now=T0 + OUTAGE_DEADLINE_S + 5)
    assert refused is not None and refused.verdict == "expired"


def test_an_unreadable_or_foreign_record_is_replaced_not_trusted(store):
    meta = store().state_meta
    meta.set(ROUTE.key, "{not json")
    assert _charge(meta, ROUTE, total=5, now=T0).record.first_outage_at == T0
    foreign = json.loads(meta.get(ROUTE.key)) | {"session_id": "someone-else"}
    meta.set(ROUTE.key, json.dumps(foreign))
    assert _charge(meta, ROUTE, total=5, now=T0 + 1).record.first_outage_at == T0 + 1
    # A count too large for an integer (JSON's 1e400 reads as infinity) is unreadable too, not a crash.
    meta.set(ROUTE.key, json.dumps(json.loads(meta.get(ROUTE.key)) | {"total_attempts": 1e400}))
    assert _charge(meta, ROUTE, total=5, now=T0 + 2).record.first_outage_at == T0 + 2
    # So is a time the clock cannot represent (infinity, or finite past any platform's range): the refusal notice
    # formats it.
    for now, stamp in ((T0 + 3, 1e400), (T0 + 4, 1e300)):
        meta.set(ROUTE.key, json.dumps(json.loads(meta.get(ROUTE.key)) | {"first_outage_at": stamp}))
        assert _charge(meta, ROUTE, total=5, now=now).record.first_outage_at == now


# ── the agent seam ───────────────────────────────────────────────────────────────


class _CountingMeta:
    """The real repository, counting reads."""

    def __init__(self, inner):
        self.inner, self.reads = inner, 0

    def get(self, key):
        self.reads += 1
        return self.inner.get(key)

    def get_many(self, keys):
        self.reads += 1
        return self.inner.get_many(keys)

    def set(self, key, value):
        self.inner.set(key, value)

    def replace(self, key, expected, value):
        return self.inner.replace(key, expected, value)

    def set_at_admission_boundary(self, key, encode, *, expected=None):
        return self.inner.set_at_admission_boundary(key, encode, expected=expected)

    def list_prefix(self, prefix):
        return self.inner.list_prefix(prefix)


def _agent(meta, *, session_id=ROUTE.session_id, model="m"):
    return SimpleNamespace(session_id=session_id, provider="custom", base_url="http://p/v1", model=model,
                           persistence=SimpleNamespace(state_meta=meta))


def test_the_next_process_closes_an_outage_its_predecessor_left_open(store):
    _charge(store().state_meta, ROUTE, total=5, now=T0)
    rebooted = store()
    meta = _CountingMeta(rebooted.state_meta)
    agent = _agent(meta)
    budget.note_model_response(agent)
    assert _stored(rebooted)["closed_reason"] == "recovered"
    reads = meta.reads
    budget.note_model_response(agent)
    assert meta.reads == reads  # one read per route per turn
    # A route the agent switched to (a fallback, /model) is read once on its own.
    agent.model = "m2"
    budget.note_model_response(agent)
    assert meta.reads == reads + 1


def test_a_stop_closes_the_open_outage_and_leaves_a_given_up_one_to_the_routes_answer(store):
    persistence = store()
    agent = _agent(persistence.state_meta)
    charged = budget.charge_for_agent(agent, 5)
    assert charged is not None and charged.allowed
    budget.close_on_user_stop(agent)
    assert _stored(persistence)["closed_reason"] == "stopped"
    # A Stop does not lift a given-up outage early, and the route's next answer still ends it.
    other = _agent(persistence.state_meta, session_id="tg-chat-2")
    route = budget.route_for(other)
    assert route is not None
    for verdict in ("allowed", "exhausted"):
        charged = budget.charge_for_agent(other, 1)
        assert charged is not None and charged.verdict == verdict
    budget.close_on_user_stop(other)
    assert _stored(persistence, route)["closed_reason"] == "exhausted"
    budget.note_model_response(other)
    assert _stored(persistence, route)["closed_reason"] == "recovered"


def _turn(agent, n):
    agent._current_turn_id = f"{agent.session_id}:turn-{n}"  # what agent/turn_context.py assigns per turn


def test_an_answer_closes_the_outage_another_agent_exhausted_since_this_agents_last_turn(store):
    # Two agents own one chat in turn (the turn lease forbids overlap, not a change of owner between turns).
    persistence = store()
    a, b = _agent(persistence.state_meta), _agent(persistence.state_meta)
    _turn(a, 1)
    budget.note_model_response(a)
    _turn(b, 1)
    assert [budget.charge_for_agent(b, 1).verdict for _ in range(2)] == ["allowed", "exhausted"]
    _turn(a, 2)
    budget.note_model_response(a)
    assert _stored(persistence)["closed_reason"] == "recovered"
    assert budget.charge_for_agent(a, 1).verdict == "allowed"


def test_a_stop_closes_the_outage_another_agent_left_open_since_this_agents_last_turn(store):
    persistence = store()
    a, b = _agent(persistence.state_meta), _agent(persistence.state_meta)
    _turn(a, 1)
    budget.note_model_response(a)
    _turn(b, 1)
    assert budget.charge_for_agent(b, 2).record.attempt == 1  # B is shut down in cycle 1/2: the record stays open
    _turn(a, 2)
    budget.close_on_user_stop(a)  # the person stops A's next turn during the provider call
    assert _stored(persistence)["closed_reason"] == "stopped"
    assert budget.charge_for_agent(a, 2).record.attempt == 1  # the next outage starts at 1/2, not 2/2


def test_without_a_store_the_agent_seam_answers_none():
    agent = SimpleNamespace(session_id="s", provider="p", base_url="u", model="m", persistence=None)
    assert budget.charge_for_agent(agent, 5) is None


def test_a_repository_that_does_not_answer_stored_text_is_no_store(caplog):
    writes = []

    class _Odd:
        def get(self, key):
            return object()

        def set(self, key, value):
            writes.append(key)

        def replace(self, key, expected, value):
            writes.append(key)
            return True

        def set_at_admission_boundary(self, key, encode, *, expected=None):
            raise AssertionError("unexpected boundary write")

        def list_prefix(self, prefix):
            return ()

    agent = _agent(_Odd())
    with caplog.at_level(logging.WARNING, logger="agent.conversation_loop"):
        assert budget.charge_for_agent(agent, 5) is None
        budget.note_model_response(agent)
        budget.close_on_user_stop(agent)
    assert writes == [] and caplog.records == []
