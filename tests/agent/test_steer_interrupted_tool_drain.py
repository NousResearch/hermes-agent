"""A queued correction counts as sent only once a model request carrying it is dispatched.

A gateway transfer steered into a running turn (a ticketed steer) is drained into the transcript by the
post-tool-batch drain. When the turn is interrupted while that tool runs (the liveness watchdog, which
has just told the user the correction is "not yet read; kept queued and will run once"), the loop exits
before the next model call. The drained correction used to read ``needs_confirmation`` and its owner's
withdrawal failed, so it never ran. Undispatched, it must stay unread for its owner (and out of the
transcript, so the re-run is not a duplicate); once dispatched it is never handed back.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent import turn_liveness
from hermes_state import SessionDB
from tests.agent.test_run_agent import _mock_response
from tools.registry import registry

_PROBE = "steer_drain_probe"
_DURING_TOOL: list = []
SESSION = "steer-interrupted-tool-drain"
TRANSFER = "TRANSFERRED_CORRECTION_TEXT"


def _probe(args, **_kw):
    for fn in _DURING_TOOL:
        fn()
    return "probe ok"


registry.register(
    name=_PROBE, toolset="utility",
    schema={"name": _PROBE, "description": "probe", "parameters": {"type": "object", "properties": {}}},
    handler=_probe, override=True)


@pytest.fixture(autouse=True)
def _clear_tool_hooks():
    _DURING_TOOL.clear()
    yield
    _DURING_TOOL.clear()


def _agent(db: SessionDB):
    from run_agent import AIAgent
    schema = {"type": "function", "function": {
        "name": _PROBE, "description": "probe", "parameters": {"type": "object", "properties": {}}}}
    with (patch("tools.schemas.get_tool_definitions", return_value=[schema]),
          patch("tools.schemas.check_toolset_requirements", return_value={}),
          patch("agent.process_bootstrap.OpenAI")):
        agent = AIAgent(api_key="test-key-1234567890", base_url="https://openrouter.ai/api/v1",
                        quiet_mode=True, skip_context_files=True, skip_memory=True,
                        session_db=db, session_id=SESSION)
    agent.client = MagicMock()
    agent._disable_streaming = True
    agent._cached_system_prompt = "You are helpful."
    agent._use_prompt_caching = False
    agent.tool_delay = 0
    agent.compression_enabled = False
    agent.save_trajectories = False
    return agent


def _watchdog_abort(agent, promises: list):
    """What the liveness watchdog does: reconcile (and tell the user), then interrupt the turn."""
    promises.append(turn_liveness.reconcile_steer_tickets(agent))
    agent.interrupt("turn stalled", hard_cancel=True, tool_reason="turn liveness watchdog")


def _run(tmp_path, *, interrupt_during_second_call: bool):
    db = SessionDB(tmp_path / "state.db")
    agent, calls, promises = _agent(db), [], []

    def model_call(api_kwargs):
        calls.append([m.get("content") for m in api_kwargs.get("messages", [])])
        if len(calls) == 1:
            call = SimpleNamespace(id="c1", type="function", function=SimpleNamespace(name=_PROBE, arguments="{}"))
            return _mock_response(content=None, finish_reason="tool_calls", tool_calls=[call])
        if interrupt_during_second_call:
            _watchdog_abort(agent, promises)
            raise InterruptedError("watchdog cancelled the in-flight request")
        return _mock_response(content="done", finish_reason="stop")

    _DURING_TOOL.append(lambda: agent.steer(TRANSFER, ticket="adm-1"))
    if not interrupt_during_second_call:
        _DURING_TOOL.append(lambda: _watchdog_abort(agent, promises))
    agent._interruptible_api_call = model_call
    # Dispatched case: no row is stamped persisted (a failed incremental write), so only the dispatch
    # boundary, not the persisted-row guard, keeps the correction from being handed back.
    unpersisted = (patch.object(agent, "_flush_messages_to_session_db"), patch.object(agent, "_persist_session"))
    try:
        if interrupt_during_second_call:
            with unpersisted[0], unpersisted[1]:
                result = agent.run_conversation("do the task")
        else:
            result = agent.run_conversation("do the task")
        transcript = [m.get("content") or "" for m in db.get_messages(SESSION)]
    finally:
        db.close()
    return agent, result, calls, promises, transcript


def test_correction_drained_after_the_interrupt_but_never_dispatched_stays_unread(tmp_path):
    agent, result, calls, promises, transcript = _run(tmp_path, interrupt_during_second_call=False)
    assert result["interrupted"] is True and len(calls) == 1, "no model call after the interrupt"
    assert promises == [{"adm-1": "pending"}], "the watchdog promised it runs once"
    # The promise holds: still unread, so the owner's settlement returns it to its queue place...
    assert turn_liveness.reconcile_steer_tickets(agent) == {"adm-1": "pending"}
    assert agent.steer_evidence("adm-1") is None
    assert agent.withdraw_steer("adm-1") is True
    # ...and the transcript never took it, so that one run is not a duplicate.
    assert not any(TRANSFER in text for text in transcript), transcript


def test_correction_dispatched_before_the_interrupt_is_never_handed_back(tmp_path):
    agent, result, calls, promises, _transcript = _run(tmp_path, interrupt_during_second_call=True)
    assert result["interrupted"] is True and len(calls) == 2
    assert any(TRANSFER in (text or "") for text in calls[1] if isinstance(text, str)), "the request carried it"
    assert promises == [{"adm-1": "needs_confirmation"}]
    assert agent.steer_evidence("adm-1") == "needs_confirmation"
    assert agent.withdraw_steer("adm-1") is False, "dispatched: re-running it would duplicate it"


@pytest.mark.parametrize("truncated, steer_during, expected", [
    ("The correction says to use the other file, so I", "tool", "consumed"),  # a real partial reply read it
    (None, "tool", "needs_confirmation"),  # an empty truncation is no evidence the model read it
    ("Unrelated partial answer, so I", "truncated_call", "pending"),  # that request never carried it
])
def test_truncated_reply_counts_only_when_it_answered_the_dispatched_correction(
        tmp_path, truncated, steer_during, expected):
    """finish_reason=length takes the truncation path, which skips the response intake; a continuation that
    then stalls must still report a correction the truncated reply answered as consumed, never unanswered."""
    db = SessionDB(tmp_path / "state.db")
    agent, calls, promises = _agent(db), [], []

    def model_call(api_kwargs):
        calls.append(api_kwargs)
        if len(calls) == 1:
            call = SimpleNamespace(id="c1", type="function", function=SimpleNamespace(name=_PROBE, arguments="{}"))
            return _mock_response(content=None, finish_reason="tool_calls", tool_calls=[call])
        if len(calls) == 2:
            if steer_during == "truncated_call":
                agent.steer(TRANSFER, ticket="adm-1")
            return _mock_response(content=truncated, finish_reason="length")
        _watchdog_abort(agent, promises)  # the continuation stalls
        raise InterruptedError("watchdog cancelled the in-flight continuation")

    if steer_during == "tool":
        _DURING_TOOL.append(lambda: agent.steer(TRANSFER, ticket="adm-1"))
    agent._interruptible_api_call = model_call
    try:
        result = agent.run_conversation("do the task")
    finally:
        db.close()
    assert result["interrupted"] is True and len(calls) == 3, len(calls)
    assert promises == [{"adm-1": expected}]
    assert agent.steer_evidence("adm-1") == (None if expected == "pending" else expected)
