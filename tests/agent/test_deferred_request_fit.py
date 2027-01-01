"""Final send checks for a gateway turn that left hygiene in the background."""
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agent.compaction.persistence.locks import DeferredSession, deferred_session
from agent.compaction.turn import deferral
from agent.turn_api_request import deferred_request_fits
from run_agent import AIAgent
from tests.agent.test_413_compression import _mock_response, _new_test_agent


@pytest.fixture(autouse=True)
def _no_wait_left(monkeypatch):
    """What a turn returns once it may not wait for the holder any more."""
    monkeypatch.setattr("agent.compaction.turn.deferral._MAX_WAITS", 0)


_USER = [{"role": "user", "content": "small question"}]


def _fit_agent(window, stale_reserve=None):
    return SimpleNamespace(
        context_compressor=SimpleNamespace(context_length=window, max_tokens=stale_reserve),
        _requested_output_cap_from_api_kwargs=AIAgent._requested_output_cap_from_api_kwargs,
        _request_pressure_anchored=False,  # agent_init default
    )


def test_fresh_fit_after_tools_and_route_change():
    agent = _fit_agent(1000)
    payload = {"messages": _USER, "max_tokens": 100}
    assert deferred_request_fits(agent, payload, 900)
    assert not deferred_request_fits(agent, payload, 901)
    assert not deferred_request_fits(agent, dict(payload, tools=[{"description": "x" * 5000}]), 20)
    agent.context_compressor.context_length = 500
    assert not deferred_request_fits(agent, payload, 420)
    agent.context_compressor.context_length = None
    assert not deferred_request_fits(agent, payload, 20)


def test_fit_reads_the_effective_body_with_overrides():
    agent = _fit_agent(100_000)
    payload = {"messages": _USER, "max_tokens": 4096}
    assert deferred_request_fits(agent, payload, 80_000)
    assert not deferred_request_fits(agent, dict(payload, extra_body={"max_tokens": 30_000}), 80_000)
    # A different cap key in extra_body still reserves its larger output.
    assert not deferred_request_fits(agent, dict(payload, extra_body={"max_completion_tokens": 30_000}), 80_000)
    big = [{"role": "user", "content": "x" * 400_000}]
    assert not deferred_request_fits(agent, dict(payload, extra_body={"messages": big}), 20)
    assert not deferred_request_fits(agent, dict(payload, extra_body={"tools": big}), 20)


def test_fit_uses_bedrock_cap_and_input_keys():
    agent = _fit_agent(200_000)
    bedrock = {"messages": _USER, "inferenceConfig": {"maxTokens": 64_000}}
    assert deferred_request_fits(agent, bedrock, 77)
    assert not deferred_request_fits(agent, bedrock, 140_000)
    assert not deferred_request_fits(agent, dict(bedrock, system=[{"text": "x" * 600_000}]), 77)
    assert not deferred_request_fits(agent, dict(bedrock, toolConfig={"tools": ["x" * 600_000]}), 77)


def test_uncapped_route_never_reuses_an_earlier_route_reservation():
    agent = _fit_agent(32_768, stale_reserve=65_535)
    assert deferred_request_fits(agent, {"messages": _USER}, 77)
    assert not deferred_request_fits(agent, {"messages": _USER}, 40_000)


def _run_marked(agent, marker):
    """One real turn under ``marker``, recording every send effect."""
    agent.session_id = "test-deferred"
    agent.context_compressor.context_length = 100_000
    agent.context_compressor.threshold_tokens = 85_000
    create = agent.client.chat.completions.create
    create.return_value = _mock_response(content="ok", finish_reason="stop")
    hooks = []
    token = deferred_session.set(marker)
    try:
        with (
            patch.object(agent, "_persist_session") as persist,
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
            patch("hermes_cli.lifecycle.has_hook", return_value=True),
            patch("hermes_cli.lifecycle.invoke_hook", side_effect=lambda name, **kw: hooks.append(name) or []),
            patch("agent.prompt_cache_clock.record_attempt_sent") as recorded,
            patch("agent.turn_api_request.start_in_flight_prompt_cache_warming") as warming,
        ):
            result = agent.run_conversation("hello")
    finally:
        deferred_session.reset(token)
    return SimpleNamespace(
        result=result, create=create, hooks=hooks, recorded=recorded, warming=warming, persist=persist,
    )


def _marker(active=True, session_id="test-deferred"):
    return DeferredSession(session_id, "holder-1", lambda: active)


def _assert_deferred_before_send(run):
    run.create.assert_not_called()
    assert run.result["compression_deferred"] and not run.result["failed"]
    assert run.result["api_calls"] == 0
    assert "pre_api_request" not in run.hooks
    run.recorded.assert_not_called()
    run.warming.assert_not_called()
    run.persist.assert_called()


def _assert_sent(run):
    run.create.assert_called_once()
    assert run.result["completed"] and not run.result.get("compression_deferred")
    assert "pre_api_request" in run.hooks
    run.recorded.assert_called_once()
    run.warming.assert_called_once()


@pytest.mark.parametrize("fits", [False, True])
def test_guarded_turn_defers_before_any_send_effect(fits):
    agent = _new_test_agent()
    agent.max_tokens = 200 if fits else 100_000
    run = _run_marked(agent, _marker())
    if fits:
        _assert_sent(run)
    else:
        _assert_deferred_before_send(run)


@pytest.mark.parametrize("marker", [_marker(active=False), _marker(session_id="other"), None])
def test_expired_or_foreign_marker_never_refuses(marker):
    agent = _new_test_agent()
    agent.max_tokens = 100_000
    _assert_sent(_run_marked(agent, marker))


def test_route_override_cap_is_checked_on_the_sent_body():
    agent = _new_test_agent()
    agent.max_tokens = 200
    agent.request_overrides = {"extra_body": {"max_tokens": 100_000}}
    _assert_deferred_before_send(_run_marked(agent, _marker()))


@pytest.mark.parametrize("pressure_from", ["anchor", "last_prompt_count", "rough_count", "displayed_rough_count"])
def test_the_check_before_sending_adds_persistent_updates_the_pressure_leaves_out(pressure_from):
    """One update is in the provider's last reading, one was added since. A rough count holds neither, also when it is
    shown as the prompt count at turn start."""
    from agent import codex_persistent_turn as cpt
    from agent.chat_completion_helpers import estimate_request_context_tokens

    old, new = cpt._developer("o" * 4000), cpt._developer("n" * 4000)
    each = estimate_request_context_tokens([new])
    state = cpt.PersistentTurnState(ledger=[cpt._Ledger(0, "h", [old], 1), cpt._Ledger(1, "h", [new], 2)], measured=1)
    pressure = 50_000
    agent = _fit_agent(100_000)
    agent.context_compressor.last_real_prompt_tokens = pressure if pressure_from == "last_prompt_count" else 1
    agent.context_compressor.last_prompt_tokens = pressure if pressure_from == "displayed_rough_count" else 0
    agent._request_pressure_anchored = pressure_from == "anchor"
    setattr(agent, cpt.STATE_ATTR, state)
    payload = {"input": [old, {"role": "user", "content": "hi"}, new]}
    held_back = each * (2 if "rough" in pressure_from else 1)
    agent.context_compressor.context_length = pressure + held_back
    assert deferred_request_fits(agent, payload, pressure)
    agent.context_compressor.context_length -= 1
    assert not deferred_request_fits(agent, payload, pressure)
    assert deferred_request_fits(agent, {"input": payload["input"][1:2]}, pressure), "a side request carries none"


def test_stop_ends_the_wait_for_the_holder(monkeypatch):
    """The turn waits for a running compaction; Stop must not have to wait with it."""
    monkeypatch.setattr("agent.compaction.turn.deferral._MAX_WAITS", 3)
    agent = _new_test_agent()
    agent.max_tokens = 100_000
    polls = []

    def running():
        polls.append(1)
        if len(polls) == 4:
            agent.interrupt()
        assert len(polls) < 40, "still waiting after Stop"
        return True

    run = _run_marked(agent, DeferredSession("test-deferred", "holder-1", running))
    run.create.assert_not_called()
    assert run.result["interrupted"] and not run.result.get("compression_deferred")


@pytest.mark.parametrize("deferred_at,grace", [
    ("overflow", False), ("preflight", False), ("before-send", False), ("overflow", True), ("before-send", True)])
def test_a_wait_on_the_last_allowed_call_still_gets_the_answer(monkeypatch, deferred_at, grace):
    """The turn waits without an answer, so the call it was allowed is still there when the holder is done."""
    monkeypatch.setattr("agent.compaction.turn.deferral._MAX_WAITS", 3)
    monkeypatch.setattr("agent.turn_interrupt_exit.COMPRESSION_RETRY_PAUSE_S", 0)
    agent = _new_test_agent()
    agent.max_iterations, agent._budget_grace_call = (0, True) if grace else (1, False)
    agent.max_tokens = 100_000 if deferred_at == "before-send" else 200
    agent.context_compressor.context_length, agent.context_compressor.threshold_tokens = 100_000, 85_000
    polls_left = []  # filled once the turn met the running compaction

    def running():
        if not polls_left and deferred_at != "before-send":
            return True
        polls_left.append(1)
        return len(polls_left) < 4

    def compress(messages, _system, **_):
        passes.append(1)
        if deferred_at == "preflight" and len(passes) == 1:  # fewer rows, and still over the window
            return [messages[0], {"role": "assistant", "content": "word " * 90_000}, messages[-1]], "You are helpful."
        if len(passes) == (2 if deferred_at == "preflight" else 1):
            agent._compression_skipped_due_to_lock = "holder-1"
            polls_left.append(1)
            return messages, "You are helpful."
        return [messages[-1]], "You are helpful."

    passes, history = [], [{"role": role, "content": "earlier"} for role in ("user", "assistant") * 2]
    overflow = Exception("prompt is too long: 120000 tokens > 100000 maximum")
    overflow.status_code = 400
    answer = _mock_response(content="the answer", finish_reason="stop")
    agent.client.chat.completions.create.side_effect = [answer] if deferred_at == "before-send" else [overflow, answer]
    agent.session_id = "test-deferred"
    token = deferred_session.set(DeferredSession("test-deferred", "holder-1", running))
    try:
        with (patch.object(agent, "_compress_context", side_effect=compress), patch.object(agent, "_persist_session"),
              patch.object(agent, "_save_trajectory"), patch.object(agent, "_cleanup_task_resources")):
            result = agent.run_conversation("hello", conversation_history=history)
    finally:
        deferred_session.reset(token)
    assert result["final_response"] == "the answer" and result["completed"], result
    assert result["api_calls"] == 1 and agent._budget_grace_call is False
    assert agent.iteration_budget.used == (0 if grace else 1)


def test_a_rival_that_outlasts_the_overflow_wait_is_waited_out_once(monkeypatch):
    """The overflow pass's wait ran out on the holder: the turn ends deferred instead of waiting it out again."""
    monkeypatch.setattr(deferral, "_MAX_WAITS", 3)
    waits = []
    monkeypatch.setattr(deferral, "wait_out_running_compaction", lambda agent: waits.append(1) and False)
    agent = _new_test_agent()
    agent.max_tokens = 200
    agent.context_compressor.context_length, agent.context_compressor.threshold_tokens = 100_000, 85_000

    def compress(messages, _system, **_):
        agent._compression_skipped_due_to_lock = "holder-1"
        return messages, "You are helpful."

    overflow = Exception("prompt is too long: 120000 tokens > 100000 maximum")
    overflow.status_code = 400
    agent.client.chat.completions.create.side_effect = [overflow]
    agent.session_id = "test-deferred"
    token = deferred_session.set(DeferredSession("test-deferred", "holder-1", lambda: True))
    history = [{"role": role, "content": "earlier"} for role in ("user", "assistant") * 2]
    try:
        with (patch.object(agent, "_compress_context", side_effect=compress), patch.object(agent, "_persist_session"),
              patch.object(agent, "_save_trajectory"), patch.object(agent, "_cleanup_task_resources")):
            result = agent.run_conversation("hello", conversation_history=history)
    finally:
        deferred_session.reset(token)
    assert result["compression_deferred"] and not result["failed"], result
    assert waits == [1], "the turn waited for the same holder again after its wait ran out"
