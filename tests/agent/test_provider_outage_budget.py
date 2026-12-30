"""The provider-outage budget a chat's pending model step spends survives gateway restarts.

Real SQLite store under ``tmp_path``; a "restart" closes every handle and opens a fresh one on the same
home. The store-level cases pass their clock explicitly (``now=``); the agent-seam cases run on the wall clock.
"""

from __future__ import annotations

import json
import logging
import sqlite3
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


@pytest.fixture(autouse=True)
def deadline_clock(monkeypatch):
    """The process-local deadline clock, frozen unless a case advances it: store cases pass the wall clock as ``now``."""
    import hermes_time

    clock = SimpleNamespace(now=1000.0)
    monkeypatch.setattr(hermes_time, "deadline_clock", lambda: clock.now)
    return clock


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


# ── a host clock that ran fast, then was corrected ───────────────────────────────

FAST = 86400.0


def test_a_give_up_stamped_by_a_fast_clock_refuses_for_one_window_after_the_correction(store):
    for _ in range(2):
        given_up = _charge(store().state_meta, total=1, now=T0 + FAST)
    assert given_up.verdict == "exhausted"
    # Corrected: the give-up still refuses (a clock step is no refill), and the bound it now has is saved, so the
    # refusals of later boots do not push it further out.
    for later in (0, 1, OUTAGE_DEADLINE_S / 2, OUTAGE_DEADLINE_S - 1):
        refused = _charge(store().state_meta, total=1, now=T0 + later)
        assert refused.verdict == "exhausted"
        assert _stored(store())["closed_at"] == T0
    reopened = _charge(store().state_meta, total=1, now=T0 + OUTAGE_DEADLINE_S)
    assert reopened.allowed and reopened.record.first_outage_at == T0 + OUTAGE_DEADLINE_S


def test_an_open_outage_stamped_by_a_fast_clock_keeps_its_spent_time_and_attempts(store):
    _charge(store().state_meta, total=5, now=T0 + FAST)
    waiting = _charge(store().state_meta, total=5, now=T0 + FAST + 600)
    # The correction lands during the wait: the wait stays inside the window and the retry goes ahead.
    assert waiting.capped_wait(10 * FAST, now=T0) <= OUTAGE_DEADLINE_S
    assert budget.recheck(store().state_meta, waiting, now=T0) is None
    # The next boot continues the same outage: ten minutes and two attempts were already spent.
    third = _charge(store().state_meta, total=5, now=T0)
    assert third.allowed and third.record.remaining_attempts == 2
    assert third.record.deadline_at == T0 + OUTAGE_DEADLINE_S - 600
    assert _charge(store().state_meta, total=5, now=T0 + OUTAGE_DEADLINE_S - 601).allowed
    expired = _charge(store().state_meta, total=5, now=T0 + OUTAGE_DEADLINE_S - 600)
    assert expired.verdict == "expired"


def test_a_spent_outage_stamped_by_a_fast_clock_is_given_up_on_the_corrected_clock(store):
    _charge(store().state_meta, total=1, now=T0 + FAST)
    spent = budget.close_spent(store().state_meta, ROUTE, now=T0)
    assert spent is not None and spent.verdict == "exhausted"
    stored = _stored(store())
    assert max(stored["first_outage_at"], stored["last_attempt_at"], stored["closed_at"]) == T0
    assert _charge(store().state_meta, total=1, now=T0 + OUTAGE_DEADLINE_S - 1).verdict == "exhausted"
    assert _charge(store().state_meta, total=1, now=T0 + OUTAGE_DEADLINE_S).allowed


def test_an_outage_charged_on_both_sides_of_a_correction_keeps_its_attempts(store):
    """Records written before stamps were rebased can hold a fast opening stamp and a corrected charge stamp."""
    persistence = store()
    _charge(persistence.state_meta, total=5, now=T0 + FAST)
    mixed = _stored(persistence) | {"last_attempt_at": T0, "remaining_attempts": 3}
    persistence.state_meta.set(ROUTE.key, json.dumps(mixed))
    charged = _charge(store().state_meta, total=5, now=T0 + 60)
    assert charged.allowed and charged.record.remaining_attempts == 2
    assert charged.record.deadline_at == T0 + 60 + OUTAGE_DEADLINE_S


def test_a_refusal_whose_corrected_stamp_loses_the_write_race_reads_the_winner(store):
    meta = store().state_meta
    for _ in range(2):
        _charge(meta, total=1, now=T0 + FAST)

    class _AnsweredFirst(_CountingMeta):
        def replace(self, key, expected, value):
            if self.reads == 1:
                budget.close(self.inner, ROUTE, "recovered", now=T0)
            return self.inner.replace(key, expected, value)

    assert _charge(_AnsweredFirst(meta), total=1, now=T0).allowed


def test_a_fast_charge_between_correct_ones_keeps_the_opening_and_deadline(store):
    """Only a later stamp ran fast: the outage opened on the correct clock keeps its hour."""
    _charge(store().state_meta, total=5, now=T0)
    _charge(store().state_meta, total=5, now=T0 + 3560)  # the clock ran fast for this charge
    third = _charge(store().state_meta, total=5, now=T0 + 120)
    assert third.allowed and third.record.remaining_attempts == 2
    assert (third.record.first_outage_at, third.record.deadline_at) == (T0, T0 + OUTAGE_DEADLINE_S)
    assert third.capped_wait(60.0, now=T0 + 120) == 60.0
    assert budget.recheck(store().state_meta, third, now=T0 + 180) is None


def test_a_wait_capped_right_after_a_correction_keeps_its_retry_after(store):
    charged = _charge(store().state_meta, total=5, now=T0 + 3500)
    assert charged.capped_wait(90.0, now=T0) == 90.0  # corrected by 3500 s right after the charge


def test_a_give_up_whose_only_future_stamp_is_a_charge_keeps_its_opening(store):
    _charge(store().state_meta, total=2, now=T0)
    _charge(store().state_meta, total=2, now=T0 + 600)  # fast
    spent = budget.close_spent(store().state_meta, ROUTE, now=T0 + 60)
    assert spent is not None and spent.verdict == "exhausted"
    assert spent.record.first_outage_at == T0 and _stored(store())["first_outage_at"] == T0
    assert _stored(store())["last_attempt_at"] == T0 + 60


def test_a_replayed_refusal_whose_only_future_stamp_is_the_give_up_keeps_its_opening(store):
    _charge(store().state_meta, total=1, now=T0)
    assert budget.close_spent(store().state_meta, ROUTE, now=T0 + 600).verdict == "exhausted"  # fast give-up
    refused = _charge(store().state_meta, total=1, now=T0 + 60)
    assert refused.verdict == "exhausted" and refused.record.first_outage_at == T0
    assert (_stored(store())["first_outage_at"], _stored(store())["closed_at"]) == (T0, T0 + 60)


def test_recheck_honors_a_give_up_whose_opening_another_process_moved_back(store):
    charged = _charge(store().state_meta, total=1, now=T0)
    spent = budget.close_spent(store().state_meta, ROUTE, now=T0 - 5)  # the clock stepped back during the wait
    assert spent is not None and spent.record.first_outage_at == T0 - 5
    refused = budget.recheck(store().state_meta, charged, now=T0 - 4)
    assert refused is not None and refused.verdict == "exhausted"


def test_recheck_honors_a_stop_after_another_process_moved_the_opening_back(store):
    charged = _charge(store().state_meta, total=5, now=T0)
    assert _charge(store().state_meta, total=5, now=T0 - 5).record.first_outage_at == T0 - 5
    assert budget.close(store().state_meta, ROUTE, "stopped", now=T0 - 5)
    refused = budget.recheck(store().state_meta, charged, now=T0 - 4)
    assert refused is not None and refused.verdict == "stopped"


def test_recheck_ignores_a_new_outage_opened_after_a_backward_step(store):
    """An earlier opening is not proof of the same outage: a newer one opened after the clock stepped back."""
    charged = _charge(store().state_meta, total=5, now=T0)
    assert budget.close(store().state_meta, ROUTE, "recovered", now=T0 - 10)
    newer = _charge(store().state_meta, total=5, now=T0 - 10)
    assert newer.record.first_outage_at == T0 - 10 and newer.record.outage_id != charged.record.outage_id
    assert budget.close(store().state_meta, ROUTE, "stopped", now=T0 - 9)
    assert budget.recheck(store().state_meta, charged, now=T0 - 8) is None


def test_an_outage_opened_before_outages_were_named_is_named_by_its_next_charge(store):
    persistence = store()
    _charge(persistence.state_meta, total=5, now=T0)
    legacy = _stored(persistence)
    del legacy["outage_id"]
    persistence.state_meta.set(ROUTE.key, json.dumps(legacy))
    charged = _charge(store().state_meta, total=5, now=T0 + 10)
    assert charged.record.first_outage_at == T0 and charged.record.outage_id
    assert _stored(store())["outage_id"] == charged.record.outage_id
    assert budget.close(store().state_meta, ROUTE, "stopped", now=T0 + 11)
    assert budget.recheck(store().state_meta, charged, now=T0 + 12).verdict == "stopped"


@pytest.mark.parametrize("readable", [True, False], ids=["store", "unreadable-store"])
def test_a_backward_step_and_a_late_wakeup_do_not_carry_the_retry_past_the_charge(store, deadline_clock, readable):
    """Ten seconds were left at the charge; the clock steps back 1000 s and the host sleeps 20 s: the retry is late."""
    _charge(store().state_meta, total=5, now=T0)
    charged = _charge(store().state_meta, total=5, now=T0 + OUTAGE_DEADLINE_S - 10)
    assert charged.capped_wait(60.0, now=T0 + OUTAGE_DEADLINE_S - 1010) == pytest.approx(9.0)
    deadline_clock.now += 20

    class _Unreadable:
        def get(self, key):
            raise OSError("store unavailable")

    meta = store().state_meta if readable else _Unreadable()
    refused = budget.recheck(meta, charged, now=T0 + OUTAGE_DEADLINE_S - 990)
    assert refused is not None and refused.verdict == "expired"


def test_an_answer_after_the_correction_clears_a_fast_stamped_give_up_at_once(store):
    for _ in range(2):
        _charge(store().state_meta, total=1, now=T0 + FAST)
    assert budget.close(store().state_meta, ROUTE, "recovered", now=T0)
    assert _charge(store().state_meta, total=1, now=T0 + 1).allowed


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


def _corrected_give_up(meta, monkeypatch):
    """A one-attempt route charged at T0 and given up at T0 + 1; the clock then steps back to T0 - 2."""
    _charge(meta, total=1, now=T0)
    assert _charge(meta, total=1, now=T0 + 1).verdict == "exhausted"
    monkeypatch.setattr(budget, "_now", lambda: T0 - 2)


class _LockedReplace(_CountingMeta):
    def replace(self, key, expected, value):
        raise sqlite3.OperationalError("database is locked")


class _LosingReplace(_CountingMeta):
    def replace(self, key, expected, value):
        return False


@pytest.mark.parametrize("failing", [_LockedReplace, _LosingReplace], ids=["locked", "lost-every-race"])
def test_a_refusal_whose_corrected_stamp_cannot_be_saved_still_refuses(store, monkeypatch, failing):
    """A failed save of the corrected give-up is no refill: the in-memory ladder must not retry the route."""
    meta = store().state_meta
    _corrected_give_up(meta, monkeypatch)
    before = meta.get(ROUTE.key)
    refused = budget.charge_for_agent(_agent(failing(meta)), 1)
    assert refused is not None and refused.verdict == "exhausted"
    assert meta.get(ROUTE.key) == before


def test_a_refusal_whose_corrected_stamp_cannot_be_saved_reads_a_newer_outage(store, monkeypatch):
    """Another writer opened a fresh outage meanwhile: the charge spends that one, not the stale refusal."""
    meta = store().state_meta
    _corrected_give_up(meta, monkeypatch)

    class _ReplacedFirst(_CountingMeta):
        def replace(self, key, expected, value):
            if self.reads == 1:
                assert budget.close(self.inner, ROUTE, "recovered", now=T0 - 2)
                _charge(self.inner, total=3, now=T0 - 2)
                raise sqlite3.OperationalError("database is locked")
            return self.inner.replace(key, expected, value)

    charged = budget.charge_for_agent(_agent(_ReplacedFirst(meta)), 1)
    stored = json.loads(meta.get(ROUTE.key))
    assert charged is not None and charged.allowed
    assert charged.record.outage_id == stored["outage_id"] and stored["remaining_attempts"] == 1


def test_an_unreadable_store_after_a_failed_corrected_save_keeps_the_in_memory_fallback(store, monkeypatch):
    meta = store().state_meta
    _corrected_give_up(meta, monkeypatch)

    class _LockedThenUnreadable(_LockedReplace):
        def get(self, key):
            if self.reads:
                raise OSError("store unavailable")
            return super().get(key)

    assert budget.charge_for_agent(_agent(_LockedThenUnreadable(meta)), 1) is None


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
