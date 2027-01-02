"""A fallback that failed is tried after the others on later turns, for a bounded time (#176659)."""

import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import pytest
from openai import APIStatusError

import hermes_time
from agent.error_classifier import FailoverReason
from agent.fallback_cooldown import release_answering_fallback
from agent.fallback_notice import record_fallback_trigger
from hermes_cli.fallback_config import apply_fallback_chain_to_agent
from run_agent import AIAgent

# One provider and model on two endpoints: only the full route tells them apart.
A, B = ({"provider": "custom", "model": "m", "base_url": f"http://127.0.0.1:{port}/v1", "api_key": "k"} for port in (9102, 9103))


@pytest.fixture
def clock(monkeypatch):
    now = [hermes_time.deadline_clock()]
    monkeypatch.setattr(hermes_time, "deadline_clock", lambda: now[0])
    return now


@pytest.fixture
def agent():
    def client(provider, model=None, explicit_base_url=None, **_kw):
        return MagicMock(api_key="k", base_url=explicit_base_url), model

    with (
        patch("tools.schemas.get_tool_definitions", return_value=[]),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
        patch("agent.auxiliary_client.resolve_provider_client", side_effect=client),
    ):
        built = AIAgent(
            api_key="k", provider="custom", base_url="http://127.0.0.1:9101/v1", model="primary",
            quiet_mode=True, skip_context_files=True, skip_memory=True, fallback_model=[A, B])
        built.client = MagicMock()
        yield built


def _turn(agent, down=(), reason=FailoverReason.server_error, reset_at=None):
    """One turn with the primary down: the endpoints tried, in order, until one outside ``down`` answers."""
    assert agent._restore_primary_runtime() or not agent._fallback_activated
    tried, why, reset = [], FailoverReason.server_error, None
    while agent._try_activate_fallback(why, reset_at=reset):
        tried.append(agent.base_url)
        if agent.base_url not in down:
            release_answering_fallback(agent)
            break
        why, reset = reason, reset_at
    agent._rate_limited_until = 0  # the primary is due again next turn
    return tried


def test_a_failed_fallback_waits_behind_the_others_for_a_bounded_time(agent, clock):
    a, b = A["base_url"], B["base_url"]
    assert _turn(agent, down={a}) == [a, b]
    assert _turn(agent) == [b]
    assert _turn(agent, down={b}) == [b], "a transient failure waits on the last fallback, as before"
    assert _turn(agent, down={a, b}) == [a, b], "every fallback is on hold: still try them"
    clock[0] += 3601
    assert _turn(agent, down={a}) == [a, b]
    assert _turn(agent, down={b}, reason=FailoverReason.billing) == [b, a], "no wait helps b: a gets its try"
    clock[0] += 3601
    assert _turn(agent) == [a], "a recovered fallback takes its place again"


@pytest.mark.parametrize("words, reset_in, wait, back", [
    ("daily usage window used up", 120, 121, True),
    ("insufficient credits", None, 3601, True),
    ("your plan does not include this model", None, 10**6, False),
])
def test_a_temporary_402_expires_and_a_plan_refusal_waits_for_the_config(agent, clock, words, reset_in, wait, back):
    a, b = A["base_url"], B["base_url"]
    assert agent._try_activate_fallback(FailoverReason.server_error)
    record_fallback_trigger(agent, FailoverReason.billing, words)
    assert agent._try_activate_fallback(FailoverReason.billing, reset_at=time.time() + reset_in if reset_in else None)
    assert _turn(agent) == [b]
    clock[0] += wait
    assert _turn(agent) == [a if back else b]
    apply_fallback_chain_to_agent(agent, [{**A, "reasoning_echo": False}, B])
    assert _turn(agent) == [a]


def test_a_turn_that_starts_on_a_fallback_still_has_the_others(agent):
    """The primary is benched, so the turn starts on b, past a in the chain."""
    assert agent._try_activate_fallback(FailoverReason.rate_limit)
    assert agent._try_activate_fallback(FailoverReason.billing)
    release_answering_fallback(agent)
    assert not agent._restore_primary_runtime() and agent.base_url == B["base_url"]
    assert agent._try_activate_fallback(FailoverReason.billing) and agent.base_url == A["base_url"]
    assert not agent._try_activate_fallback(FailoverReason.billing), "each entry once per turn"


def test_a_rebuilt_agent_of_the_chat_still_knows_the_failed_fallback(agent, clock):
    """Messaging chats rebuild the agent after a fallback answered; a new chat starts clean."""
    a, b = A["base_url"], B["base_url"]
    assert _turn(agent, down={a}) == [a, b]
    chat = agent.session_id
    for session_id, chain, expected in ((chat, [A, B], [b]), ("another-chat", [A, B], [a]), (chat, [{**A, "reasoning_echo": False}, B], [a])):
        rebuilt = AIAgent(
            api_key="k", provider="custom", base_url="http://127.0.0.1:9101/v1", model="primary", session_id=session_id,
            quiet_mode=True, skip_context_files=True, skip_memory=True, fallback_model=chain)
        rebuilt.client = MagicMock()
        assert _turn(rebuilt) == expected


@pytest.mark.parametrize("cycles, failure", [(0, "503"), (1, "503"), (0, "503, do not retry"), (0, "content filter")])
def test_a_held_fallback_answers_before_the_turn_fails(agent, clock, cycles, failure):
    """b is down for the whole turn; a recovered while on hold. b's retries and recovery waits run first."""
    a, b = A["base_url"], B["base_url"]
    down, tried = {a}, []

    def call(*_a, **_kw):
        tried.append(agent.base_url)
        filtered = failure == "content filter" and b in down and agent.base_url == b
        if not filtered and (agent.base_url in down or agent.model == "primary"):
            code = 401 if agent.model == "primary" else 429 if agent.base_url == a else 503
            headers = {"x-should-retry": "false"} if "do not retry" in failure else {}
            raise APIStatusError(f"HTTP {code}", body=None, response=httpx.Response(
                code, headers=headers, request=httpx.Request("POST", agent.base_url)))
        message = SimpleNamespace(content="ok", tool_calls=None, reasoning=None, reasoning_content=None)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason="length" if filtered else "stop")], model=agent.model,
            usage=None, id="x", _content_filter_terminated=filtered)

    agent._auto_recovery_cycles = cycles
    with (
        patch.object(agent, "_interruptible_api_call", side_effect=call),
        patch.object(agent, "_interruptible_streaming_api_call", side_effect=call),
        patch("agent.retry_utils.jittered_backoff", return_value=0.0),
    ):
        assert not agent.run_conversation("one").get("failed")
        assert tried[-1] == b
        down.clear()
        down.add(b)
        tried.clear()
        clock[0] += 6
        assert not agent.run_conversation("two").get("failed")
    assert tried[-1] == a and set(tried[1:-1]) == {b}
