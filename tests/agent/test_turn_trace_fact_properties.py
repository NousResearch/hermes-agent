"""Hypothesis properties for ``agent.turn_trace_fact.TurnTraceFact``, the typed turn-trace boundary record.

The fact's outcome is ``classify_turn_outcome``'s verdict (never re-derived), its counters clamp to
non-negative ints and it round-trips losslessly through JSON. At the real ``run_conversation`` boundary
every returned turn (early provider-error returns and the turn-start preflight timeout included) emits
exactly one fact whose usage is the turn's own delta (not the session total), whose ``compacted`` flag
says whether a compaction committed during the turn, whose ``partial`` flag matches the final result,
and whose tool-call count survives mid-turn user notes and compaction. A raising observer never
reaches the turn.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import math

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from agent.codex_runtime import _record_codex_app_server_compaction
from agent.turn_failure_copy import classify_turn_outcome
from agent.turn_trace_fact import TURN_OUTCOMES, TurnTraceFact
from run_agent import AIAgent

_SETTINGS = settings(max_examples=300, deadline=None, suppress_health_check=[HealthCheck.too_slow])
_TURN_SETTINGS = settings(max_examples=12, deadline=None, suppress_health_check=[HealthCheck.too_slow])

_COUNTS = ("api_calls", "input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens")
_TOKENS = ("input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens")

# Arbitrary JSON-ish junk a malformed result could carry in any slot.
_JUNK = st.one_of(
    st.none(), st.booleans(), st.integers(min_value=-10**12, max_value=10**12),
    st.floats(allow_nan=True, allow_infinity=True), st.text(max_size=12),
    st.lists(st.integers(), max_size=2), st.dictionaries(st.text(max_size=3), st.integers(), max_size=2),
)
_EXIT_REASON = st.one_of(
    st.none(), st.text(max_size=20),
    st.sampled_from([
        "text_response(finish_reason=stop)", "interrupted_by_user", "max_iterations_reached(60/60)",
        "max_iterations_reached(", "empty_response_exhausted", "budget_exhausted", "pending_tool_result",
    ]),
    st.integers(),
)
_FLAG = st.one_of(st.none(), st.booleans(), st.sampled_from([0, 1, "", "x", "error text"]))


@st.composite
def turn_results(draw):
    """Turn result dicts shaped like ``finalize_turn`` / ``partial_result`` output, with junk mixed in."""
    result: dict = {}
    for key, strategy in (
        ("interrupted", _FLAG), ("failed", _FLAG), ("partial", _FLAG), ("error", _FLAG),
        ("completed", _FLAG), ("turn_exit_reason", _EXIT_REASON),
        ("final_response", st.one_of(st.none(), st.text(max_size=10), st.just("   "), st.just("summary"))),
        ("provider", st.one_of(st.text(max_size=10), _JUNK)), ("model", st.one_of(st.text(max_size=10), _JUNK)),
        *((name, st.one_of(st.integers(min_value=-5, max_value=10**9), _JUNK)) for name in _COUNTS),
    ):
        if draw(st.booleans()):
            result[key] = draw(strategy)
    return result


_FACTS = st.builds(
    TurnTraceFact,
    turn_outcome=st.sampled_from(sorted(TURN_OUTCOMES)),
    provider=st.text(max_size=20), model=st.text(max_size=20),
    api_calls=st.integers(min_value=0, max_value=10**12),
    input_tokens=st.integers(min_value=0, max_value=10**12),
    output_tokens=st.integers(min_value=0, max_value=10**12),
    cache_read_tokens=st.integers(min_value=0, max_value=10**12),
    cache_write_tokens=st.integers(min_value=0, max_value=10**12),
    tool_calls=st.integers(min_value=0, max_value=10**6),
    compacted=st.booleans(), partial=st.booleans(), interrupted=st.booleans(),
    turn_exit_reason=st.one_of(st.none(), st.text(max_size=30)),
    duration_s=st.floats(min_value=0, max_value=1e9, allow_nan=False, allow_infinity=False),
)


@_SETTINGS
@given(turn_results(), _JUNK, st.booleans(), _JUNK)
def test_outcome_is_exactly_the_single_owner_verdict(result, duration, compacted, tool_calls):
    snapshot = copy.deepcopy(result)
    fact = TurnTraceFact.from_turn_result(result, duration_s=duration, compacted=compacted, tool_calls=tool_calls)
    assert fact.turn_outcome == classify_turn_outcome(result)
    assert result == snapshot or _nan_equal(result, snapshot), "building a fact must not mutate the result"


@_SETTINGS
@given(turn_results(), _JUNK, _JUNK, st.fixed_dictionaries({k: _JUNK for k in _TOKENS}), st.text(max_size=8))
def test_counters_clamp_and_usage_comes_from_the_caller_never_the_result(result, duration, tool_calls, usage, route):
    fact = TurnTraceFact.from_turn_result(
        result, duration_s=duration, tool_calls=tool_calls, provider=route, model=route, **usage)
    for name in (*_COUNTS, "tool_calls"):
        value = getattr(fact, name)
        assert type(value) is int and value >= 0
    raw = result.get("api_calls")
    if type(raw) is int and raw >= 0:
        assert fact.api_calls == raw
    for name in _TOKENS:  # the result carries cumulative session totals: never read them
        raw = usage[name]
        numeric = type(raw) in (int, float) and math.isfinite(raw)
        assert getattr(fact, name) == (max(0, int(raw)) if numeric else 0)
    assert type(fact.duration_s) is float and math.isfinite(fact.duration_s) and fact.duration_s >= 0
    assert fact.partial is bool(result.get("partial"))
    assert fact.interrupted is bool(result.get("interrupted"))
    assert fact.compacted is False
    reason = result.get("turn_exit_reason")
    assert fact.turn_exit_reason == (None if reason is None else str(reason))
    assert fact.provider == str(result.get("provider") or route)  # an early result omits the route
    assert fact.model == str(result.get("model") or route)


@_SETTINGS
@given(_FACTS)
def test_to_dict_from_dict_round_trips_losslessly_through_json(fact):
    wire = json.loads(json.dumps(fact.to_dict()))
    assert TurnTraceFact.from_dict(wire) == fact
    assert TurnTraceFact.from_dict(fact.to_dict()).to_dict() == fact.to_dict()


@_SETTINGS
@given(turn_results(), st.floats(min_value=0, max_value=1e6), st.integers(min_value=0, max_value=500))
def test_facts_built_from_results_also_round_trip(result, duration, tool_calls):
    fact = TurnTraceFact.from_turn_result(result, duration_s=duration, tool_calls=tool_calls)
    assert TurnTraceFact.from_dict(json.loads(json.dumps(fact.to_dict()))) == fact


@_SETTINGS
@given(_FACTS, st.data())
def test_from_dict_rejects_wrong_keys_and_types(fact, data):
    good = fact.to_dict()
    with pytest.raises(ValueError):
        TurnTraceFact.from_dict({**good, "extra": 1})
    missing = data.draw(st.sampled_from(sorted(good)))
    with pytest.raises(ValueError):
        TurnTraceFact.from_dict({k: v for k, v in good.items() if k != missing})
    count = data.draw(st.sampled_from([*_COUNTS, "tool_calls"]))
    bad = data.draw(st.one_of(st.integers(max_value=-1), st.booleans(), st.text(max_size=3), st.floats()))
    with pytest.raises((ValueError, TypeError)):
        TurnTraceFact.from_dict({**good, count: bad})
    with pytest.raises(ValueError):
        TurnTraceFact.from_dict({**good, "turn_outcome": "done"})
    with pytest.raises((ValueError, TypeError)):
        TurnTraceFact.from_dict({**good, "duration_s": data.draw(st.sampled_from([-1.0, math.nan, math.inf, "1"]))})


def test_fact_is_frozen_and_slotted():
    fact = TurnTraceFact.from_turn_result({})
    with pytest.raises(dataclasses.FrozenInstanceError):
        fact.api_calls = 3  # ty: ignore[invalid-assignment]
    assert not hasattr(fact, "__dict__")


# ---- the run_conversation boundary ---------------------------------------------------------------


def _tool_defs(*names):
    return [{"type": "function", "function": {"name": n, "description": n, "parameters": {"type": "object", "properties": {}}}}
            for n in names]


def _usage(prompt, completion, cached=0):
    return SimpleNamespace(prompt_tokens=prompt, completion_tokens=completion, total_tokens=prompt + completion,
                           prompt_tokens_details=SimpleNamespace(cached_tokens=cached))


def _reply(content="done", *, calls=(), usage=None):
    tool_calls = [SimpleNamespace(id=f"call_{name}_{i}", type="function",
                                  function=SimpleNamespace(name=name, arguments=json.dumps({"n": i})))
                  for i, name in enumerate(calls)] or None
    msg = SimpleNamespace(content=content, tool_calls=tool_calls, reasoning_content=None, reasoning=None)
    return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="tool_calls" if tool_calls else "stop")],
                           model="test/model", usage=usage)


def _http_error(status, message):
    err = Exception(message)
    err.status_code = status
    return err


def _traced_agent(facts):
    with (
        patch("tools.schemas.get_tool_definitions", return_value=_tool_defs("web_search")),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
    ):
        agent = AIAgent(api_key="test-key-1234567890", base_url="https://openrouter.ai/api/v1",
                        model="test/model", provider="openrouter", quiet_mode=True, skip_context_files=True, skip_memory=True)
    agent.client = MagicMock()
    agent._cached_system_prompt = "You are helpful."
    agent._use_prompt_caching = False
    agent.save_trajectories = False
    agent.tool_delay = 0
    agent.turn_trace_callback = facts.append
    return agent


def _run(agent, message="go", history=None, **patches):
    with (
        patch.object(agent, "_persist_session"),
        patch.object(agent, "_save_trajectory"),
        patch.object(agent, "_cleanup_task_resources"),
        patch("tools.calls.handle_function_call", return_value='{"ok": true}'),
    ):
        return agent.run_conversation(message, conversation_history=history)


def _session_usage(agent):
    return {k: getattr(agent, f"session_{k}") for k in _TOKENS}


def _assert_fact_mirrors(fact, result):
    assert fact.turn_outcome == classify_turn_outcome(result)
    assert fact.partial is bool(result.get("partial"))
    assert fact.interrupted is bool(result.get("interrupted"))


def test_http_400_early_return_emits_one_fact_with_the_turns_usage_route_and_tools():
    facts: list = []
    agent = _traced_agent(facts)
    agent.client.chat.completions.create.side_effect = [
        _reply("", calls=["web_search"], usage=_usage(100, 10)),
        _http_error(400, "HTTP 400: invalid model identifier"),
    ]
    before = _session_usage(agent)
    result = _run(agent)
    assert result.get("completed") is not True and result.get("failed")
    assert len(facts) == 1, "the early provider-error return must emit its fact"
    fact = facts[0]
    _assert_fact_mirrors(fact, result)
    assert fact.turn_outcome != "complete"
    assert fact.input_tokens == 100 and fact.output_tokens == 10
    assert {k: getattr(fact, k) for k in _TOKENS} == {k: v - before[k] for k, v in _session_usage(agent).items()}
    assert fact.tool_calls == 1
    assert fact.provider == agent.provider and fact.model == agent.model and fact.model


def test_turn_start_preflight_timeout_emits_partial_fact_without_the_previous_turns_tools():
    facts: list = []
    agent = _traced_agent(facts)
    agent.compression_enabled = True
    cc = agent.context_compressor
    cc.protect_first_n = cc.protect_last_n = 0
    cc.threshold_tokens = cc._resolved_context_length = 1
    cc.should_compress = MagicMock(return_value=True)
    cc.should_defer_preflight_to_real_usage = MagicMock(return_value=False)
    cc.get_active_compression_failure_cooldown = MagicMock(return_value=None)

    def _timed_out(messages, _system_message, **_kwargs):
        from agent.compaction.conversation_compression import (
            mark_context_compression_timed_out, reset_context_compression_timeout_outcome)
        reset_context_compression_timeout_outcome(agent)
        mark_context_compression_timed_out(agent)
        return messages, agent._cached_system_prompt

    agent._compress_context = _timed_out
    history = [  # the previous turn's tool call, still the tail of the returned history
        {"role": "user", "content": "old request"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "t0", "type": "function", "function": {"name": "web_search", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "t0", "content": "old result"},
        {"role": "assistant", "content": "old response"},
    ]
    result = _run(agent, "new request", history)
    assert result.get("compression_exhausted") is True
    assert len(facts) == 1
    _assert_fact_mirrors(facts[0], result)
    assert facts[0].partial is True and facts[0].tool_calls == 0 and facts[0].compacted is False
    assert facts[0].provider == agent.provider


@_TURN_SETTINGS
@given(st.lists(st.tuples(st.integers(1, 5000), st.integers(0, 500), st.integers(0, 50)), min_size=2, max_size=4))
def test_each_turns_fact_carries_that_turns_usage_while_the_result_stays_cumulative(turns):
    facts: list = []
    agent = _traced_agent(facts)
    for prompt, completion, cached in turns:
        before = _session_usage(agent)
        agent.client.chat.completions.create.side_effect = [_reply("hi", usage=_usage(prompt + cached, completion, cached))]
        result = _run(agent, "hello")
        after = _session_usage(agent)
        fact = facts[-1]
        _assert_fact_mirrors(fact, result)
        assert {k: getattr(fact, k) for k in _TOKENS} == {k: after[k] - before[k] for k in _TOKENS}
        assert fact.output_tokens == completion
        assert {k: result[k] for k in _TOKENS} == after, "the public result keeps the session totals"
    assert len(facts) == len(turns)
    assert sum(f.output_tokens for f in facts) == agent.session_output_tokens


def _preflight_compressing(agent, compress):
    agent.compression_enabled = True
    agent.context_compressor.should_compress = MagicMock(return_value=True)
    agent.context_compressor.should_defer_preflight_to_real_usage = MagicMock(return_value=False)
    agent._compress_context = compress


_BIG_HISTORY = [row for i in range(6) for row in (
    {"role": "user", "content": f"q{i} " * 50}, {"role": "assistant", "content": f"a{i} " * 50})]


@pytest.mark.parametrize("commits", [True, False], ids=["committed", "rolled_back"])
def test_compacted_is_true_only_when_a_compaction_committed_this_turn(commits):
    facts: list = []
    agent = _traced_agent(facts)
    calls = []

    def _compress(messages, system_message, **_kwargs):
        calls.append(1)
        if commits:  # the commit owner bumps compression_count; a rollback restores it
            agent.context_compressor.compression_count += 1
            return [{"role": "user", "content": "summary"}, *messages[-1:]], system_message
        return messages, system_message

    _preflight_compressing(agent, _compress)
    agent.client.chat.completions.create.side_effect = [_reply("ok", usage=_usage(10, 1))]
    result = _run(agent, "hello", list(_BIG_HISTORY))
    assert calls, "the preflight compaction must have run"
    assert len(facts) == 1
    _assert_fact_mirrors(facts[0], result)
    assert facts[0].compacted is commits
    # A later turn with no compaction does not inherit the flag from the cumulative counter.
    agent.context_compressor.should_compress = MagicMock(return_value=False)
    agent.client.chat.completions.create.side_effect = [_reply("ok", usage=_usage(10, 1))]
    _run(agent, "again")
    assert facts[1].compacted is False


def test_codex_app_server_compaction_counts_as_compacted():
    facts: list = []
    agent = _traced_agent(facts)

    def _reply_after_codex_compaction(**_kwargs):
        assert _record_codex_app_server_compaction(
            agent, SimpleNamespace(compacted=True, thread_id="th", turn_id="tu"), approx_tokens=10)
        return _reply("ok", usage=_usage(10, 1))

    agent.client.chat.completions.create.side_effect = _reply_after_codex_compaction
    _run(agent)
    assert [f.compacted for f in facts] == [True]


@pytest.mark.parametrize("note_source", ["late_lsp", "background_completion"])
def test_tool_calls_survive_a_durable_mid_turn_user_note(monkeypatch, note_source):
    facts: list = []
    agent = _traced_agent(facts)
    notes = iter(["[late diagnostics] x.py:1 error"])
    target = ("agent.turn_stop_gates._late_lsp_verdicts" if note_source == "late_lsp"
              else "agent.turn_finite_completions.finite_completion_note")
    monkeypatch.setattr(target, lambda *_a, **_k: next(notes, None))
    agent.client.chat.completions.create.side_effect = [
        _reply("", calls=["web_search", "web_search"], usage=_usage(10, 1)),
        _reply("first answer", usage=_usage(10, 1)),
        _reply("final answer", usage=_usage(10, 1)),
    ]
    result = _run(agent)
    users = [m for m in result["messages"] if m.get("role") == "user"]
    assert len(users) == 2, "the stop gate must have appended its durable user row"
    assert len(facts) == 1
    _assert_fact_mirrors(facts[0], result)
    assert facts[0].tool_calls == 2


def test_tool_calls_survive_a_mid_turn_compaction_that_summarizes_the_tool_rounds():
    facts: list = []
    agent = _traced_agent(facts)
    agent.compression_enabled = True
    compactions = []

    def _compress(messages, system_message, **_kwargs):
        compactions.append(1)
        agent.context_compressor.compression_count += 1
        return [{"role": "user", "content": "summary of earlier tool rounds"}], system_message

    agent._compress_context = _compress
    agent.client.chat.completions.create.side_effect = [
        _reply("", calls=["web_search"], usage=_usage(10, 1)),
        _reply("", calls=["web_search", "web_search"], usage=_usage(10, 1)),
        _http_error(400, "request (70000 tokens) exceeds the available context size (65536 tokens)"),
        _reply("final answer", usage=_usage(10, 1)),
    ]
    result = _run(agent)
    assert compactions, "the provider overflow must have compacted mid-turn"
    assert not any(m.get("tool_calls") for m in result["messages"]), "the tool rounds are gone from history"
    assert len(facts) == 1
    _assert_fact_mirrors(facts[0], result)
    assert facts[0].tool_calls == 3 and facts[0].compacted is True


def test_raising_observer_never_reaches_the_turn():
    def boom(_fact):
        raise RuntimeError("observer boom")

    agent = _traced_agent([])
    agent.turn_trace_callback = boom
    agent.client.chat.completions.create.side_effect = [_reply("hi", usage=_usage(5, 1))]
    result = _run(agent)
    assert result["final_response"] == "hi" and result["completed"] is True


def test_no_observer_builds_no_fact(monkeypatch):
    built: list = []
    monkeypatch.setattr(TurnTraceFact, "from_turn_result", classmethod(lambda cls, *a, **k: built.append(1)))
    agent = _traced_agent([])
    agent.turn_trace_callback = None
    agent.client.chat.completions.create.side_effect = [_reply("hi", usage=_usage(5, 1))]
    assert _run(agent)["completed"] is True
    assert built == []


def _nan_equal(a, b) -> bool:
    return json.dumps(a, sort_keys=True, default=repr) == json.dumps(b, sort_keys=True, default=repr)
