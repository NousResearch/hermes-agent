"""Final send checks for a gateway turn that left hygiene in the background."""
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agent.compaction.compression_lock_attestation import DeferredSession, deferred_session
from agent.turn_api_request import deferred_request_fits
from run_agent import AIAgent
from tests.agent.test_413_compression import _mock_response, _new_test_agent

_USER = [{"role": "user", "content": "small question"}]


def _fit_agent(window, stale_reserve=None):
    return SimpleNamespace(
        context_compressor=SimpleNamespace(context_length=window, max_tokens=stale_reserve),
        _requested_output_cap_from_api_kwargs=AIAgent._requested_output_cap_from_api_kwargs,
    )


def test_fit_counts_local_replay_aliases_once_without_changing_the_request():
    from agent.message_sanitization import apply_reasoning_content_policy, route_reasoning_carriers

    agent = _fit_agent(1000)
    text = "thinking" * 300
    reply = {"role": "assistant", "content": "answer"}
    carriers = route_reasoning_carriers("custom", "http://127.0.0.1:8080/v1")
    apply_reasoning_content_policy(dict(reply, reasoning_content=text), reply, False, carriers)
    payload = {"messages": [*_USER, reply], "max_tokens": 100}

    assert deferred_request_fits(agent, payload, 100)
    assert reply["reasoning"] == reply["reasoning_content"] == text
    assert not deferred_request_fits(agent, payload, 901)
    assert not deferred_request_fits(agent, dict(payload, max_tokens=500), 100)
    different = dict(reply, reasoning="distinct" * 300)
    assert not deferred_request_fits(agent, dict(payload, extra_body={"messages": [different]}), 100)


def test_streamed_fit_matches_materialized_request_at_exact_limit():
    from agent.chat_completion_helpers import estimate_request_context_tokens

    rows = [{"role": "assistant", "reasoning_content": "thought", "content": "ok"}] * 37
    replay = [dict(row, reasoning="thought") for row in rows]
    tools = [{"name": "lookup", "description": "abc"}]
    payload = {"messages": replay, "tools": tools, "max_tokens": 100}
    limit = estimate_request_context_tokens([rows, tools]) + 100
    assert deferred_request_fits(_fit_agent(limit), payload, 0)
    assert not deferred_request_fits(_fit_agent(limit - 1), payload, 0)
    assert payload["messages"] is replay and all("reasoning" in row for row in replay)
    assert estimate_request_context_tokens([replay, tools]) > limit - 100


def test_fit_refusal_logs_only_counts(caplog):
    agent = _fit_agent(1000, stale_reserve=800)
    payload = {"messages": [{"role": "user", "content": "private-canary"}],
               "max_tokens": 500, "extra_body": {"max_tokens": 100}}
    with caplog.at_level("INFO", logger="agent.conversation_loop"), patch(
        "agent.chat_completion_helpers.estimate_request_context_tokens", return_value=700
    ):
        assert deferred_request_fits(agent, payload, 900)
        assert "pressure=" not in caplog.text
        assert not deferred_request_fits(agent, payload, 901)
    assert "pressure=901 wire=700 reserve=100" in caplog.text
    assert "private-canary" not in caplog.text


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
        assert "already running" in run.result["final_response"]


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
