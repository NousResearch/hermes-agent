"""Stop (or the tool deadline) while the smart-approval guardian is still answering ends the call.

The guardian runs inside the tool worker. A verdict that comes back after that worker was interrupted
used to be applied: the flagged command started, and a short or background one ran to completion after
the user had pressed Stop.
"""
import json
import threading

import pytest

from agent.interrupt_control import _clear_interrupt_signals
from approval import context as approval_context, gate, smart
from tests.agent import test_run_agent as _base
from tests.agent.test_run_agent import _mock_assistant_msg, _mock_tool_call
from tests.waiting import wait_until
from tools import terminal_tool
from tools.context import bound_call_abandoned, set_interrupt

agent = _base.agent
_mock_plugin_discovery = _base._mock_plugin_discovery

SESSION_KEY = "stopped-review"


@pytest.fixture
def smart_session(monkeypatch):
    """A gateway session in smart mode; yields ``(hooks, cards)`` as they are fired and sent."""
    for name in ("HERMES_CRON_SESSION", "HERMES_YOLO_MODE", "HERMES_INTERACTIVE", "HERMES_EXEC_ASK"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HERMES_GATEWAY_SESSION", "1")
    monkeypatch.setattr(gate, "_YOLO_MODE_FROZEN", False)
    monkeypatch.setattr(approval_context, "_get_approval_config", lambda: {"mode": "smart", "timeout": 1})
    hooks, cards = [], []
    monkeypatch.setattr(approval_context, "_fire_approval_hook", lambda name, **kw: hooks.append((name, kw.get("choice"))))
    gate.register_gateway_notify(SESSION_KEY, cards.append)
    token = approval_context.set_current_session_key(SESSION_KEY)
    yield hooks, cards
    approval_context.reset_current_session_key(token)
    gate.clear_session(SESSION_KEY)
    gate.unregister_gateway_notify(SESSION_KEY)
    set_interrupt(False)


@pytest.fixture
def abandoned():
    """What the tool executor sets once it reports a stopped or timed-out call without waiting longer."""
    event = threading.Event()
    with bound_call_abandoned(event):
        yield event


def _stop(when, abandoned):
    """``during``: the worker is still interrupted when the review answers. ``turn over``: the review took
    longer than the turn waited, and the end of the turn cleared the interrupt."""
    if when == "during":
        set_interrupt(True, threading.get_ident())
    elif when == "turn over":
        abandoned.set()


def _guardian(monkeypatch, verdict, *, stop, abandoned):
    """The guardian answers *verdict*; the turn is stopped (:func:`_stop`) while it is thinking."""
    def answer(_command, _description):
        _stop(stop, abandoned)
        return verdict, ""  # _smart_approve returns (verdict, reason) since the guardian-reason PR
    monkeypatch.setattr(smart, "_smart_approve", answer)


@pytest.mark.parametrize("stop", ["during", "turn over"])
@pytest.mark.parametrize("background", [False, True])
def test_command_does_not_start_when_stopped_during_the_review(smart_session, monkeypatch, tmp_path, abandoned, background, stop):
    hooks, cards = smart_session
    spawned = []
    monkeypatch.setattr(terminal_tool, "spawn_background_process", lambda **kw: spawned.append(kw["command"]) or "{}")
    marker = tmp_path / "marker"
    _guardian(monkeypatch, "approve", stop=stop, abandoned=abandoned)

    result = json.loads(terminal_tool.terminal_tool(
        command=f"python3 -c 'print(1)'; touch {marker}", background=background, task_id="stopped-review"))

    assert result["status"] == "blocked"
    assert "stopped before its safety review finished" in result["error"]
    assert not marker.exists() and spawned == []
    assert hooks == [("pre_approval_request", None), ("post_approval_response", "cancelled")]
    assert cards == []


@pytest.mark.parametrize("stop", ["during", "turn over"])
@pytest.mark.parametrize("verdict", ["deny", "escalate"])
def test_a_stopped_review_neither_asks_nor_counts_as_a_denial(smart_session, monkeypatch, abandoned, verdict, stop):
    _hooks, cards = smart_session
    denials = []
    monkeypatch.setattr(gate, "_record_denial", lambda key: denials.append(key) or 1)
    _guardian(monkeypatch, verdict, stop=stop, abandoned=abandoned)
    result = gate.check_all_command_guards("python3 -c 'print(1)'", "local")
    assert (result["approved"], result["outcome"]) == (False, "cancelled")
    assert cards == [] and denials == []


def test_an_uninterrupted_approval_still_runs(smart_session, monkeypatch, tmp_path, abandoned):
    marker = tmp_path / "marker"
    _guardian(monkeypatch, "approve", stop=None, abandoned=abandoned)
    result = json.loads(terminal_tool.terminal_tool(
        command=f"python3 -c 'print(1)'; touch {marker}", task_id="stopped-review"))
    assert result["exit_code"] == 0 and marker.exists()


def test_a_review_that_outlives_the_turn_starts_nothing(smart_session, monkeypatch, agent):
    """Through the real executor: Stop, the executor stops waiting for the worker, the end of the turn clears
    the interrupt, and only then the guardian says APPROVE."""
    hooks, cards = smart_session
    asked, answer, results = threading.Event(), threading.Event(), []

    def guardian(_command, _description):
        asked.set()
        answer.wait(30)
        return "approve", ""  # (verdict, reason) tuple contract

    def stop_once_asked():
        wait_until(asked.is_set, timeout=10)
        agent.interrupt()

    monkeypatch.setattr(smart, "_smart_approve", guardian)
    monkeypatch.setattr("tools.calls.handle_function_call",
                        lambda *_a, **_kw: results.append(gate.check_all_command_guards("python3 -c 'print(1)'", "local")) or "{}")
    stopper = threading.Thread(target=stop_once_asked, daemon=True)
    stopper.start()
    call = _mock_tool_call(name="web_search", arguments='{"q":"x"}', call_id="s1")
    try:
        agent._execute_tool_calls_sequential(_mock_assistant_msg(content="", tool_calls=[call]), [], "task-1")
        _clear_interrupt_signals(agent)
        assert results == []
    finally:
        answer.set()
        stopper.join(10)
    wait_until(lambda: results, timeout=10)
    assert (results[0]["approved"], results[0]["outcome"]) == (False, "cancelled")
    assert cards == [] and hooks[-1] == ("post_approval_response", "cancelled")
