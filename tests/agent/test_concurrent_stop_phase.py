"""A stop that lands mid concurrent batch reports each call by what really happened to it.

A call still waiting at admission (a ``pre_tool_call`` hook) never started: it was skipped and had no
effect. A call already running may have acted: its result says the effects are unknown, never "skipped",
and stays that way when its worker returns after the batch was reported. The hook names the real
issuer of the stop; only the plain user interrupt keeps the ``keyboard_interrupt`` code.
"""

import threading
from unittest.mock import patch

import pytest

from agent.interrupt_compat import request_hard_interrupt
from tests.agent import test_run_agent as _base
from tests.agent.test_run_agent import _mock_assistant_msg, _mock_tool_call
from tests.waiting import wait_until
from tools.context import set_interrupt

agent = _base.agent
_mock_plugin_discovery = _base._mock_plugin_discovery

# issuer -> (how the stop is requested, hook error_type, hook issuer, model text must not claim a user stop).
# The other human and system producers are covered by tests/agent/test_tool_round_fault_matrix.py.
_ISSUERS = {
    "keyboard": (lambda a: a.interrupt(), "keyboard_interrupt", "user", False),
    "gateway_shutdown": (lambda a: request_hard_interrupt(a, tool_reason="gateway shutdown"),
                         "tool_interrupted", "gateway_shutdown", True),
}


@pytest.mark.parametrize("issuer", list(_ISSUERS))
def test_stop_mid_batch_separates_never_started_from_in_flight(agent, monkeypatch, issuer):
    stop, error_type, hook_issuer, system = _ISSUERS[issuer]
    writing, release_write, release_admission = threading.Event(), threading.Event(), threading.Event()
    hooks = []

    def tool(name, args, *a, **kw):  # the in-flight write: still running when the stop lands
        writing.set()
        release_write.wait(30)
        return '{"ok": true}'

    def pre_tool_block(_agent, ref):  # the second call is still at admission when the stop lands
        if ref.call_id == "c2":
            wait_until(writing.is_set, timeout=10)
            stop(agent)
            release_admission.wait(30)
        return None, ref.args

    # Whichever worker takes the admission lock first, the other is not parked behind the held admission.
    monkeypatch.setattr("agent.tool_executor._authorization_gate_lock_timeout", lambda: 0.2)
    monkeypatch.setattr("hermes_cli.lifecycle.invoke_hook", lambda name, **kw: hooks.append((name, kw)) or [])
    monkeypatch.setattr("hermes_cli.lifecycle.has_hook", lambda name: True)
    calls = [_mock_tool_call(name="web_search", arguments='{"q":"x"}', call_id=c) for c in ("c1", "c2")]
    messages = []
    try:
        with patch("tools.calls.handle_function_call", side_effect=tool), \
                patch("agent.tool_executor._pre_tool_block", side_effect=pre_tool_block):
            agent._execute_tool_calls_concurrent(_mock_assistant_msg(content="", tool_calls=calls), messages, "task-1")
            reported = [dict(m) for m in messages]
            release_admission.set()
            release_write.set()  # the write's future returns AFTER the batch was reported
            wait_until(lambda: not agent._tool_worker_threads, timeout=10)
    finally:
        release_admission.set()
        release_write.set()
        set_interrupt(False)

    assert messages == reported, "a late worker result must not add or rewrite a reported row"
    by_id = {m["tool_call_id"]: m for m in messages}
    assert len(by_id) == 2
    in_flight, skipped = by_id["c1"], by_id["c2"]
    assert "was skipped" not in in_flight["content"] and "effects are unknown" in in_flight["content"], in_flight
    assert in_flight.get("effect_disposition") == "unknown"
    assert "was skipped" in skipped["content"] and skipped.get("effect_disposition") == "none"
    if system:
        assert not any("User" in m["content"] for m in messages), messages

    post = {kw["tool_call_id"]: kw for name, kw in hooks if name == "post_tool_call"}
    assert post["c1"]["cancellation"] == {"issuer": hook_issuer, "phase": "in_flight"}
    assert post["c2"]["cancellation"] == {"issuer": hook_issuer, "phase": "not_started"}
    assert {post["c1"]["error_type"], post["c2"]["error_type"]} == {error_type}


def _capture_hooks(monkeypatch) -> list:
    hooks: list = []
    monkeypatch.setattr("hermes_cli.lifecycle.invoke_hook", lambda name, **kw: hooks.append((name, kw)) or [])
    monkeypatch.setattr("hermes_cli.lifecycle.has_hook", lambda name: True)
    return hooks


@pytest.mark.parametrize("started", [True, False], ids=["in-flight", "not-started"])
def test_a_batch_deadline_is_named_as_the_issuer_and_keeps_tool_timeout(agent, monkeypatch, started):
    from agent.tool_batch_publication import _unfinished_tool_result
    from agent.tool_executor import _ToolCallRef
    hooks = _capture_hooks(monkeypatch)
    _text, _duration, disposition = _unfinished_tool_result(
        agent, _ToolCallRef("web_search", {}, "task-1", "c1", []), timed_out=True, timeout_s=2.0, started=started)
    (post,) = [kw for name, kw in hooks if name == "post_tool_call"]
    assert (post["status"], post["error_type"]) == ("timeout", "tool_timeout")
    assert post["cancellation"] == {"issuer": "timeout", "phase": "in_flight" if started else "not_started"}
    assert disposition == ("unknown" if started else "none")


def test_refused_batch_never_attributes_effects_to_a_parked_worker(agent, monkeypatch):
    from agent.tool_batch_publication import _unfinished_tool_result
    from agent.tool_executor import _ToolCallRef
    hooks = _capture_hooks(monkeypatch)
    text, _, disposition = _unfinished_tool_result(
        agent, _ToolCallRef("web_search", {}, "task-1", "c1", []), timed_out=False, timeout_s=None, started=False,
        refused=True)
    (post,) = [kw for name, kw in hooks if name == "post_tool_call"]
    assert disposition == "none" and "skipped" in text
    assert post["cancellation"] == {"issuer": "session_persistence_failed", "phase": "not_started"}


def test_a_sequential_call_abandoned_mid_run_names_the_system_issuer(agent, monkeypatch):
    hooks = _capture_hooks(monkeypatch)
    running, release = threading.Event(), threading.Event()

    def tool(name, args, *a, **kw):  # ignores the interrupt, so the runner abandons it after its grace
        running.set()
        release.wait(30)
        return '{"ok": true}'

    def stop_once_running():
        wait_until(running.is_set, timeout=10)
        request_hard_interrupt(agent, tool_reason="gateway shutdown")

    messages = []
    stopper = threading.Thread(target=stop_once_running, daemon=True)
    try:
        with patch("tools.calls.handle_function_call", side_effect=tool):
            stopper.start()
            calls = [_mock_tool_call(name="web_search", arguments='{"q":"x"}', call_id="s1")]
            agent._execute_tool_calls_sequential(_mock_assistant_msg(content="", tool_calls=calls), messages, "task-1")
    finally:
        release.set()
        stopper.join(10)
        set_interrupt(False)
    post = {kw["tool_call_id"]: kw for name, kw in hooks if name == "post_tool_call"}
    assert post["s1"]["error_type"] == "tool_interrupted"
    assert post["s1"]["cancellation"] == {"issuer": "gateway_shutdown", "phase": "in_flight"}
    (row,) = [m for m in messages if m.get("role") == "tool"]
    assert row.get("effect_disposition") == "unknown" and "User" not in row["content"]
