"""Behaviour contracts for the awareness budget: no change starts a turn unless triage said it needs
the user now, and past the daily cap a due batch goes to the digest instead of waking."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from awareness import queue
from awareness.queue import Change, ChangeState, Held, QueuedChange, ChangeSource, commit_tick
from awareness.rationing import plan_wake
from awareness.settings import AwarenessSettings


def _reply(verdicts: list[str]):
    body = json.dumps({"items": [{"id": i, "verdict": v, "reason": "r"} for i, v in enumerate(verdicts)]})
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=body))], usage=None)


@pytest.fixture
def wakes(monkeypatch):
    calls: list = []

    def fake_wake(store, session_id, items):
        calls.append(list(items))
        return SimpleNamespace(reply="told", silent=False, cost_usd=0.0, proposals=(), session_id=session_id)

    monkeypatch.setattr("awareness.wake.run_wake", fake_wake)
    return calls


_UNPARSEABLE = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="not json"))], usage=None)


@pytest.mark.parametrize("reply, held", [
    (_reply(["digest", "ignore", "digest"]), None),  # triage says nothing is urgent
    (_UNPARSEABLE, Held.triage_unavailable),
    (None, Held.triage_unavailable),  # the aux call raises (no auxiliary model reachable)
])
def test_no_wake_without_a_needs_now_verdict(monkeypatch, wakes, reply, held):
    from awareness.pipeline import run_awareness_tick

    def fake_call(task, **kwargs):
        if reply is None:
            raise RuntimeError("no auxiliary provider")
        return reply

    monkeypatch.setattr("agent.auxiliary_client.call_llm", fake_call)
    commit_tick("gmail", [Change(app="gmail", item_id=f"m{i}", kind="email", summary={"subject": "urgent!!"})
                          for i in range(3)], "1")
    later = datetime.now(UTC) + timedelta(hours=1)
    run_awareness_tick(now=later)
    run_awareness_tick(now=later + timedelta(hours=1))
    assert wakes == []
    assert queue.list_in_states(ChangeState.wake) == []
    assert {row.held for row in queue.list_in_states(ChangeState.digest)} == {held}


def _pending(n: int, triaged: datetime) -> list[QueuedChange]:
    return [QueuedChange(account="gmail", app="gmail", item_id=f"m{i}", kind="email", summary={"from": "a@x"},
                         received_at=triaged.isoformat(), source=ChangeSource.pull, state=ChangeState.wake,
                         triaged_at=(triaged + timedelta(seconds=i)).isoformat()) for i in range(n)]


def test_a_burst_is_one_wake_and_the_cap_holds():
    noon = datetime(2026, 12, 7, 12, 0, tzinfo=UTC)
    settings = AwarenessSettings.parse({"max_wakes_per_day": 1, "quiet_hours": {"start": "00:00", "end": "00:00"}})
    burst = _pending(15, noon)
    # Inside the window everything waits; once the oldest item waited it out, all 15 ride ONE wake.
    assert plan_wake(burst, now=noon + timedelta(minutes=5), settings=settings, wakes_today=0).wake == ()
    plan = plan_wake(burst, now=noon + timedelta(minutes=11), settings=settings, wakes_today=0)
    assert len(plan.wake) == 15 and plan.held_by_cap == ()
    # The day's one wake is spent: the next due batch is held for the digest, never woken.
    plan = plan_wake(_pending(4, noon), now=noon + timedelta(minutes=11), settings=settings, wakes_today=1)
    assert plan.wake == () and len(plan.held_by_cap) == 4
