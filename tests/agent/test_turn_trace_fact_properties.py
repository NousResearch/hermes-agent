"""Hypothesis properties for ``agent.turn_trace_fact.TurnTraceFact``, the typed turn-trace boundary record.

The fact's outcome is ``classify_turn_outcome``'s verdict (never re-derived), its counters clamp to
non-negative ints, it round-trips losslessly through JSON, and a ``turn_trace_callback`` observer —
raising or not — never changes the dict ``finalize_turn`` returns.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import math

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from agent.turn_failure_copy import classify_turn_outcome
from agent.turn_finalizer import finalize_turn
from agent.turn_trace_fact import TURN_OUTCOMES, TurnTraceFact, emit_turn_trace, turn_tool_call_count
from tests.agent.test_turn_finalizer_iteration_limit_exit import _LimitAgent

_SETTINGS = settings(max_examples=300, deadline=None, suppress_health_check=[HealthCheck.too_slow])
_FINALIZE_SETTINGS = settings(
    max_examples=40, deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
)

_COUNTS = ("api_calls", "input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens")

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
@given(turn_results(), _JUNK, _JUNK)
def test_counters_clamp_to_non_negative_ints_and_flags_mirror_the_result(result, duration, tool_calls):
    fact = TurnTraceFact.from_turn_result(result, duration_s=duration, tool_calls=tool_calls)
    for name in (*_COUNTS, "tool_calls"):
        value = getattr(fact, name)
        assert type(value) is int and value >= 0
    for name in _COUNTS:
        raw = result.get(name)
        if type(raw) is int and raw >= 0:
            assert getattr(fact, name) == raw
    assert type(fact.duration_s) is float and math.isfinite(fact.duration_s) and fact.duration_s >= 0
    assert fact.partial is bool(result.get("partial"))
    assert fact.interrupted is bool(result.get("interrupted"))
    assert fact.compacted is False
    reason = result.get("turn_exit_reason")
    assert fact.turn_exit_reason == (None if reason is None else str(reason))
    assert isinstance(fact.provider, str) and isinstance(fact.model, str)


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


@_SETTINGS
@given(turn_results(), st.sampled_from([RuntimeError, ValueError, TypeError, Exception]))
def test_raising_observer_is_isolated_and_never_sees_the_result(result, exc):
    snapshot = copy.deepcopy(result)
    seen: list = []

    def observer(fact):
        seen.append(fact)
        raise exc("observer boom")

    emit_turn_trace(observer, result)  # must not raise
    assert len(seen) == 1 and isinstance(seen[0], TurnTraceFact)
    assert result == snapshot or _nan_equal(result, snapshot)


def test_tool_call_count_is_scoped_to_the_turn():
    messages = [
        {"role": "user", "content": "old"},
        {"role": "assistant", "tool_calls": [{"id": "a"}, {"id": "b"}]},
        {"role": "tool", "content": "x"},
        {"role": "user", "content": "now"},
        {"role": "assistant", "tool_calls": [{"id": "c"}]},
        {"role": "tool", "content": "y"},
        {"role": "assistant", "tool_calls": [{"id": "d"}, {"id": "e"}]},
        {"role": "assistant", "content": "done"},
    ]
    assert turn_tool_call_count(messages) == 3
    assert turn_tool_call_count(None) == 0


# ---- finalize_turn hook ----------------------------------------------------------------------

def _finalize(agent, *, exit_reason, failed, interrupted, final_response):
    return finalize_turn(
        agent, final_response=final_response, api_call_count=3, interrupted=interrupted, failed=failed,
        messages=[{"role": "user", "content": "task"},
                  {"role": "assistant", "tool_calls": [{"id": "t1", "function": {"name": "x"}}]},
                  {"role": "tool", "tool_call_id": "t1", "content": "ok"}],
        conversation_history=[], effective_task_id="task", turn_id="turn", user_message="task",
        original_user_message="task", _should_review_memory=False, _turn_exit_reason=exit_reason,
    )


class _TracedAgent(_LimitAgent):
    def __init__(self, callback, started_at=None):
        super().__init__(budget_remaining=5)
        self.turn_trace_callback = callback
        self._turn_started_at = started_at


def _comparable(result):
    return {k: v for k, v in result.items() if k != "messages"}


_FINALIZE_CASES = st.tuples(
    st.sampled_from(["text_response(finish_reason=stop)", "interrupted_by_user", "pending_tool_result",
                     "all_retries_exhausted_no_response", "provider_failure"]),
    st.booleans(), st.booleans(), st.sampled_from([None, "", "the answer"]),
)


@_FINALIZE_SETTINGS
@given(_FINALIZE_CASES, st.booleans())
def test_observer_never_alters_the_finalized_result(monkeypatch, case, raises):
    monkeypatch.setattr("hermes_cli.plugins.invoke_hook", lambda *_a, **_kw: [])
    exit_reason, failed, interrupted, final_response = case

    baseline_agent = _LimitAgent(budget_remaining=5)
    baseline = _finalize(baseline_agent, exit_reason=exit_reason, failed=failed,
                         interrupted=interrupted, final_response=final_response)

    facts: list = []

    def observer(fact):
        facts.append(fact)
        if raises:
            raise RuntimeError("observer boom")

    observed_agent = _TracedAgent(observer)
    observed = _finalize(observed_agent, exit_reason=exit_reason, failed=failed,
                         interrupted=interrupted, final_response=final_response)

    assert _comparable(observed) == _comparable(baseline)
    assert len(facts) == 1
    fact = facts[0]
    assert fact.turn_outcome == classify_turn_outcome(observed)
    assert fact.api_calls == observed["api_calls"] == 3
    assert fact.tool_calls == 1
    assert fact.provider == "test-provider" and fact.model == "test-model"
    assert fact.duration_s == 0.0


def test_no_observer_builds_no_fact(monkeypatch):
    monkeypatch.setattr("hermes_cli.plugins.invoke_hook", lambda *_a, **_kw: [])
    built: list = []
    monkeypatch.setattr(TurnTraceFact, "from_turn_result", classmethod(lambda cls, *a, **k: built.append(1)))
    _finalize(_LimitAgent(budget_remaining=5), exit_reason="text_response(finish_reason=stop)",
              failed=False, interrupted=False, final_response="the answer")
    assert built == []


def test_observer_duration_comes_from_the_turn_clock(monkeypatch):
    monkeypatch.setattr("hermes_cli.plugins.invoke_hook", lambda *_a, **_kw: [])
    monkeypatch.setattr("agent.turn_finalizer.time.time", lambda: 1_000.0)
    facts: list = []
    agent = _TracedAgent(facts.append, started_at=997.5)
    _finalize(agent, exit_reason="text_response(finish_reason=stop)", failed=False, interrupted=False,
              final_response="the answer")
    assert [f.duration_s for f in facts] == [2.5]
    assert facts[0].turn_outcome == "complete"


def _nan_equal(a, b) -> bool:
    return json.dumps(a, sort_keys=True, default=repr) == json.dumps(b, sort_keys=True, default=repr)
