"""delegate_task(action='deadline'): one wakeup raced against one named background result.

Scripted subagents (runner callables) on the real async registry, real completion queue and real ledger.
"""

import json
import threading
import time
from types import SimpleNamespace

import pytest

from agent.subagents import background as ad
from agent.subagents.spawn import delegate_task
from terminal_backends.process_registry import process_registry
from tests.waiting import wait_until

PARENT = SimpleNamespace(session_id="parent-session", persistence=None)
_seen: list[dict] = []


@pytest.fixture(autouse=True)
def _clean_state():
    ad._reset_for_tests()
    _drain()
    _seen.clear()
    yield
    wait_until(lambda: not ad.active_count(), timeout=5)
    ad._reset_for_tests()
    _drain()


def _drain() -> list[dict]:
    while not process_registry.completion_queue.empty():
        _seen.append(process_registry.completion_queue.get_nowait())
    return _seen


def _events_for(did: str) -> list[dict]:
    return [e for e in _drain() if e.get("delegation_id") == did]


def _quiet_window() -> None:
    """A second wake would arrive on its own thread right after the first: absence needs a quiet window."""
    time.sleep(0.3)  # health: allow HX013 -- asserting that NO further event arrives needs a bounded wait


def _dispatch(goal: str, gate: threading.Event) -> str:
    def runner():
        gate.wait(10)
        return {"status": "completed", "summary": f"{goal} done"}

    handle = ad.dispatch_async_delegation(
        goal=goal, context=None, toolsets=None, role="leaf", model="m", session_key="",
        parent_session_id=PARENT.session_id, runner=runner, max_async_children=8)
    assert handle["status"] == "dispatched"
    return handle["delegation_id"]


def _arm(did: str, seconds: int, parent=PARENT) -> dict:
    return json.loads(delegate_task(action="deadline", subagent_id=did, seconds=seconds, parent_agent=parent))


def test_sibling_result_is_a_noop_and_a_fired_deadline_keeps_the_late_result_inspectable():
    sibling_gate, named_gate = threading.Event(), threading.Event()
    sibling, named = _dispatch("sibling", sibling_gate), _dispatch("named", named_gate)
    assert _arm(named, 1)["status"] == "armed"
    assert "error" in _arm(sibling, 1, parent=SimpleNamespace(session_id="someone-else", persistence=None))

    sibling_gate.set()  # a sibling's result arrives first: the token stays armed
    wait_until(lambda: _events_for(sibling), timeout=5)
    assert [e.get("deadline_notice") for e in _events_for(sibling)] == [None]
    assert _events_for(named) == []

    # The deadline wins: exactly one wake, naming the still-running unit, never claiming its durable row.
    (notice,) = wait_until(lambda: _events_for(named), timeout=5)
    assert notice["deadline_notice"] and ad.claim_event_delivery(notice, "test") == ""

    named_gate.set()  # the late result starts no second turn but stays readable
    wait_until(lambda: (ad.get_durable_delegation(named) or {}).get("result"), timeout=5)
    _quiet_window()
    assert len(_events_for(named)) == 1
    assert (ad.get_durable_delegation(named) or {})["result"]["summary"] == "named done"
    late = json.loads(delegate_task(action="list", parent_agent=PARENT))["finished_after_deadline"]
    assert [(e["delegation_id"], e["result"]["summary"]) for e in late] == [(named, "named done")]


def test_result_landing_on_the_timeout_boundary_runs_exactly_one_continuation():
    units = []
    for i in range(6):  # each child finishes on its own 1 s deadline: the result and the timer race for the token
        gate = threading.Event()
        did = _dispatch(f"boundary {i}", gate)
        assert _arm(did, 1)["status"] == "armed"
        threading.Timer(1.0, gate.set).start()
        units.append(did)
    wait_until(lambda: all(_events_for(did) for did in units), timeout=10)
    wait_until(lambda: not ad.active_count(), timeout=10)
    _quiet_window()
    for i, did in enumerate(units):
        assert len(_events_for(did)) == 1, _events_for(did)  # one continuation, whichever side won
        stored = ad.get_durable_delegation(did) or {}
        assert (stored.get("result") or {}).get("summary") == f"boundary {i} done"  # the result is never lost
