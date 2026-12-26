"""``AIAgent.run_conversation`` times its turn on the session row for as long as the turn runs."""

import time

import pytest

from agent.session_activity import ActivityProvenance
from agent.turn_facade_lease import DurableTurnLease
from persistence_assembly import open_persistence, profile_scope
from tests.agent.test_cross_process_turn_lease import _agent_with_db
from tests.fixtures.storage_seed import seed_admission, seed_session


@pytest.fixture
def store(monkeypatch, tmp_path):
    monkeypatch.setattr("agent.relay_cwd.resolve_relay_scope_cwds", lambda *_a: ("", ""))
    with open_persistence(profile_scope(home=tmp_path)) as store:
        seed_session(store, "s", "desktop")
        yield store


def _agent(store):
    agent = _agent_with_db(None, session_id="s")
    del agent._reset_activity_labels_after_turn
    agent._session_db, agent.persistence = object(), store
    return agent


def _run_turns_with(monkeypatch, step):
    def turn(agent, *_args, **_kwargs):
        step(agent)
        return {"final_response": "ok", "messages": [], "failed": False}

    monkeypatch.setattr("agent.conversation_loop.run_conversation", turn)


def _clock_and_label(store):
    row = store.sessions.get("s")
    return row.turn_started_at, row.last_activity_description


def _hold_as(store, holder, label):
    """Another agent holds the session's turn lease and has stamped its own turn; returns that stamp."""
    assert store.coordination.try_acquire_turn_lease(session_id="s", holder=holder)
    now = time.time()
    store.sessions.touch_activity("s", now, description=label, turn_started_at=now)
    return now, label


def test_the_row_carries_one_start_per_turn(monkeypatch, store):
    agent, seen = _agent(store), []

    def step(agent):
        for label in ("starting API call #1", "executing tool"):
            agent._touch_activity(label, force_persist=label == "executing tool")
            seen.append(store.sessions.get("s").turn_started_at)

    _run_turns_with(monkeypatch, step)
    before = time.time()
    for _ in range(2):  # the second starts inside the first's 60 s heartbeat window
        agent.run_conversation("hi")
        assert store.sessions.get("s").turn_started_at is None
    first, first_again, second, second_again = seen
    assert before <= first == first_again < second == second_again


@pytest.mark.parametrize("refusal", ["timed out", "interrupted"])
def test_a_refused_waiter_leaves_the_holders_clock_and_label(monkeypatch, store, refusal):
    holders = _hold_as(store, "holder", "holder working")
    waiter = _agent(store)
    waiter._last_activity_desc, waiter._turn_started_at = "stale label", 1.0
    waiter._last_activity_provenance = ActivityProvenance.AGENT_COMPRESSION
    if refusal == "timed out":
        monkeypatch.setattr("agent.turn_facade_lease.LEASE_WAIT_SECONDS", 0.0)
    else:
        waiter.status_callback = lambda *_a: setattr(waiter, "_interrupt_requested", True)
    _run_turns_with(monkeypatch, lambda _agent: pytest.fail("a refused turn ran"))

    result = waiter.run_conversation("hi")

    assert result.get("interrupted", False) is (refusal == "interrupted")
    assert (result.get("failure_reason") == "session_busy") is (refusal == "timed out")
    assert _clock_and_label(store) == holders
    assert (waiter._last_activity_desc, waiter._turn_started_at) == ("", None)
    assert waiter._last_activity_provenance is ActivityProvenance.UNKNOWN


def test_a_successor_admitted_at_the_release_keeps_its_clock_and_label(monkeypatch, store):
    release_row, successors = DurableTurnLease._release_row, []

    def release_to_a_waiting_successor(lease):
        release_row(lease)
        successors.append(_hold_as(store, "successor", "successor working"))

    monkeypatch.setattr(DurableTurnLease, "_release_row", release_to_a_waiting_successor)
    _run_turns_with(monkeypatch, lambda agent: agent._touch_activity("executing tool", force_persist=True))
    agent = _agent(store)

    agent.run_conversation("hi")

    assert [_clock_and_label(store)] == successors
    assert (agent._last_activity_desc, agent._turn_started_at) == ("", None)


@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
def test_the_lease_is_released_after_a_cleanup_that_raises(monkeypatch, store, error):
    agent, held_during_cleanup = _agent(store), []

    def lease_is_free():
        return store.coordination.try_acquire_turn_lease(session_id="s", holder="next")

    def failing_cleanup():
        held_during_cleanup.append(not lease_is_free())
        raise error("cleanup failed")

    agent._reset_activity_labels_after_turn = failing_cleanup
    _run_turns_with(monkeypatch, lambda _agent: None)

    if error is KeyboardInterrupt:
        with pytest.raises(KeyboardInterrupt):
            agent.run_conversation("hi")
    else:
        assert agent.run_conversation("hi")["final_response"] == "ok"

    assert held_during_cleanup == [True]
    assert lease_is_free()


def test_an_admitted_turn_without_a_lease_still_clears_its_label(monkeypatch, store):
    agent, seen = _agent(store), []
    agent._persist_disabled = True  # admitted with no turn lease

    def step(agent):
        assert agent.__dict__.get("_active_session_turn_lease_holder") is None
        agent._touch_activity("executing tool", force_persist=True)
        seen.append(_clock_and_label(store))

    _run_turns_with(monkeypatch, step)
    agent.run_conversation("hi")
    assert seen == [(None, "executing tool")]
    assert _clock_and_label(store) == (None, "")


def test_a_claimed_turn_keeps_the_claims_clock_until_it_settles(monkeypatch, store):
    seed_admission(store, "s", "r", "started")
    claimed = store.sessions.get("s").turn_started_at
    agent, seen = _agent(store), []

    def step(agent):
        agent._touch_activity("executing tool", force_persist=True)
        seen.append(_clock_and_label(store))

    _run_turns_with(monkeypatch, step)
    agent.run_conversation("hi")
    assert claimed is not None and seen == [(claimed, "executing tool")]
    assert _clock_and_label(store) == (claimed, "")
