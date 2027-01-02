"""Generator-based property tests for ``agent.compaction.attempt`` (no mocks, no patching).

Hypothesis builds random multi-turn transcripts (system prompt or not, user turns, assistant tool rounds of one to
three parallel calls with their results, plain assistant replies, small and bulky outputs) and random token budgets,
then runs them through the real window planner, tail helpers, budget estimator, rapid-refill watch, durable store
round trip and attempt-ownership guards. The invariants below must hold for every input:

- window and tail cuts stay inside the transcript (``0 <= start <= end <= len``), never separate a tool result from
  the assistant row that called it, and the tail budgets respect their trigger-share clamps;
- token accounting is non-negative and monotonic (more content never costs less, a prefix never costs more);
- durable values round-trip through a real store, and the refill watch never trips without three marginal, rapid,
  non-large refills in a row (no false thrash loop); attempt snapshots restore exactly and a stale generation
  never restores.
"""

from __future__ import annotations

import contextlib
import copy
import itertools
import json
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from hypothesis import HealthCheck, assume, example, given, settings
from hypothesis import strategies as st

from agent.compaction.attempt import (
    LARGE_INPUT_FRACTION,
    MARGINAL_HEADROOM_FRACTION,
    RAPID_REFILL_CALLS,
    RAPID_REFILL_STRIKES,
    _CHARS_PER_TOKEN,
    _COMPRESSOR_ATTEMPT_STATE_FIELDS,
    RefillWatch,
    _claim_compressor_attempt,
    _compressor_attempt_is_current,
    _content_length_for_budget,
    _estimate_msg_budget_tokens,
    _pending_tool_round,
    _restore_compressor_attempt_state,
    _snapshot_compressor_attempt_state,
    lean_tail_budget,
    resolve_model_threshold,
)
from agent.compaction._cut_planner import progress_floor
from agent.compaction.context_compressor import _MIN_SUMMARY_TOKENS, ContextCompressor
from agent.compaction._tail_limits import TAIL_MAX_THRESHOLD_FRACTION, lean_trigger_limit
from agent.compaction.skills import LEAN_TAIL_CAP_TOKENS, LEAN_TAIL_FLOOR_TOKENS
from agent.model_metadata import CHARS_PER_TOKEN, MINIMUM_CONTEXT_LENGTH
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_session

_SETTINGS = settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
# Each example opens its own store, so fewer examples keep the run short.
_STORE_SETTINGS = settings(max_examples=30, deadline=None, suppress_health_check=[HealthCheck.too_slow])

_WORDS = st.text(alphabet="abcdefghij klmnop qrstuvwxyz0123456789.,-", min_size=0, max_size=40)
_TOOLS = st.sampled_from(["terminal", "read_file", "search_files", "web_extract", "clarify"])


def _body(size: int, seed: str) -> str:
    unit = (seed or "x") + " "
    return (unit * (size // len(unit) + 1))[:size]


@st.composite
def transcripts(draw) -> list[dict[str, Any]]:
    """A well-formed transcript: every tool result follows the assistant row that called it."""
    counter = itertools.count()
    messages: list[dict[str, Any]] = []
    if draw(st.booleans()):
        messages.append({"role": "system", "content": "You are a test agent. " + draw(_WORDS)})
    for _ in range(draw(st.integers(1, 7))):
        messages.append({"role": "user", "content": "please " + draw(_WORDS) + _body(draw(st.integers(0, 600)), "u")})
        for _ in range(draw(st.integers(0, 4))):
            calls = []
            for _ in range(draw(st.integers(1, 3))):
                cid = f"call_{next(counter)}"
                calls.append({"id": cid, "type": "function",
                              "function": {"name": draw(_TOOLS), "arguments": json.dumps({"q": draw(_WORDS)})}})
            messages.append({"role": "assistant", "content": draw(st.sampled_from(["", "working"])),
                             "tool_calls": calls})
            for call in calls:
                size = draw(st.sampled_from([0, 40, 400, 2_500, 9_000]))
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": _body(size, str(call["id"]))})
        if draw(st.booleans()):
            messages.append({"role": "assistant", "content": "done " + draw(_WORDS)})
    return messages


def _compressor(context_length: int, protect_first_n: int, protect_last_n: int) -> ContextCompressor:
    return ContextCompressor(
        model="test-model", config_context_length=context_length, quiet_mode=True,
        protect_first_n=protect_first_n, protect_last_n=protect_last_n,
    )


def _caller_index(messages: list[dict[str, Any]]) -> dict[str, int]:
    return {tc["id"]: i for i, m in enumerate(messages) if m.get("role") == "assistant"
            for tc in m.get("tool_calls") or []}


def _segment(idx: int, start: int, end: int) -> int:
    return 0 if idx < start else 1 if idx < end else 2


def _assert_no_split_pair(messages: list[dict[str, Any]], start: int, end: int) -> None:
    callers = _caller_index(messages)
    for i, msg in enumerate(messages):
        if msg.get("role") == "tool":
            caller = callers[msg["tool_call_id"]]
            assert _segment(caller, start, end) == _segment(i, start, end), (
                f"tool result {i} and its call {caller} straddle the cut ({start}, {end})")


# --------------------------------------------------------------------------- window / tail cuts


@_SETTINGS
@given(
    messages=transcripts(),
    context_length=st.sampled_from([16_000, 64_000, 200_000]),
    protect_first_n=st.integers(0, 4),
    protect_last_n=st.integers(1, 12),
    tail_budget=st.integers(50, 30_000),
)
def test_compress_window_bounds_and_tool_pairs(messages, context_length, protect_first_n, protect_last_n, tail_budget):
    cc = _compressor(context_length, protect_first_n, protect_last_n)
    cc.tail_token_budget = tail_budget
    assume(len(messages) > cc._protect_head_size(messages) + 4)  # compress()'s insufficient_messages gate
    original = copy.deepcopy(messages)

    start, end = cc._compress_window(messages)

    assert messages == original  # planning is write-free
    assert 0 <= start <= end <= len(messages)
    assert start >= cc._protect_head_size(messages) or start == len(messages)
    _assert_no_split_pair(messages, start, end)
    if end < len(messages):
        assert messages[end].get("role") != "tool"


@_SETTINGS
@given(
    messages=transcripts(),
    protect_last_n=st.integers(1, 12),
    tail_budget=st.integers(50, 30_000),
)
def test_plan_compaction_window_keeps_bounds_on_the_pruned_plan(messages, protect_last_n, tail_budget):
    cc = _compressor(64_000, 0, protect_last_n)
    cc.tail_token_budget = tail_budget
    assume(len(messages) > cc._protect_head_size(messages) + 4)

    plan, pruned_count, start, end = cc._plan_compaction_window(messages)

    assert pruned_count >= 0
    assert 0 <= start <= end <= len(plan)
    _assert_no_split_pair(plan, start, end)


@_SETTINGS
@given(messages=transcripts(), head=st.integers(0, 3), cut=st.integers(0, 60))
def test_progress_floor_stays_past_the_head(messages, head, cut):
    cc = _compressor(64_000, 0, 4)
    head_end = min(head, len(messages))
    floor = progress_floor(messages, head_end, min(cut, len(messages)), cc._is_context_summary_message)
    assert floor >= head_end + 1
    assert floor <= max(head_end + 1, len(messages))


# The policy range: a real model window (the smallest Hermes accepts up to the largest shipped) and a trigger
# threshold above the summary floor and inside that window. compute_tail_budget's other branches (no window, no
# threshold, a threshold at or below the summary floor) are judged by the fallback test below.
_POLICY_WINDOWS = st.integers(MINIMUM_CONTEXT_LENGTH, 2_000_000)


@st.composite
def policy_windows(draw) -> tuple[int, int]:
    """A context window and a trigger threshold in the normal policy range."""
    context_length = draw(_POLICY_WINDOWS)
    return context_length, draw(st.integers(_MIN_SUMMARY_TOKENS + 1, context_length))


@_SETTINGS
@given(window=policy_windows(), growth=st.integers(0, 2_000_000))
def test_tail_budget_clamps_in_the_policy_range(window, growth):
    context_length, threshold = window
    budget = lean_tail_budget(context_length, threshold)
    half = int(threshold * TAIL_MAX_THRESHOLD_FRACTION)
    assert 0 < budget <= half  # held to the trigger share
    assert budget <= LEAN_TAIL_CAP_TOKENS
    assert budget >= min(LEAN_TAIL_FLOOR_TOKENS, half)  # the floor holds wherever the share allows it
    assert lean_tail_budget(context_length + growth, threshold) >= budget  # a bigger window never shrinks the tail


@_SETTINGS
@example(context_length=1, threshold=1)  # a one-token window and threshold: the budget is 0, not an error
@example(context_length=0, threshold=2_001)  # no window: the floor, whatever the threshold
@example(context_length=200_000, threshold=0)  # no threshold: the window term, floored
@given(
    context_length=st.one_of(st.integers(-1, 0), st.integers(1, MINIMUM_CONTEXT_LENGTH), _POLICY_WINDOWS),
    threshold=st.one_of(st.integers(-1, 0), st.integers(1, _MIN_SUMMARY_TOKENS), st.integers(1, 2_000_000)),
)
def test_tail_budget_fallback_and_tiny_windows(context_length, threshold):
    """Outside the policy range the budget follows the fallback branches and is never negative or above the cap."""
    budget = lean_tail_budget(context_length, threshold)
    assert 0 <= budget <= LEAN_TAIL_CAP_TOKENS
    window_term = min(LEAN_TAIL_CAP_TOKENS, int(max(context_length, 0) * 0.025))
    half = int(threshold * TAIL_MAX_THRESHOLD_FRACTION)
    if context_length <= 0:
        assert budget == LEAN_TAIL_FLOOR_TOKENS
    elif threshold <= 0:
        assert budget == max(LEAN_TAIL_FLOOR_TOKENS, window_term)
    elif threshold <= _MIN_SUMMARY_TOKENS:  # a tiny threshold does not hold the window term to its share
        assert budget == max(min(LEAN_TAIL_FLOOR_TOKENS, half), window_term)
    else:
        assert budget <= half


@_SETTINGS
@given(
    threshold=st.integers(-1, 2_000_000),
    tokens=st.integers(0, 200_000),
    extra=st.integers(0, 50_000),
)
def test_trigger_limit_clamps(threshold, tokens, extra):
    limited = lean_trigger_limit(tokens, threshold)
    assert 0 <= limited <= tokens
    if threshold > _MIN_SUMMARY_TOKENS:
        assert limited <= int(threshold * TAIL_MAX_THRESHOLD_FRACTION)
    assert lean_trigger_limit(tokens + extra, threshold) >= limited  # monotonic in the nominal budget
    assert lean_trigger_limit(tokens, threshold, floor=True) <= limited


# --------------------------------------------------------------------------- budget accounting


@_SETTINGS
@given(messages=transcripts(), extra=st.text(min_size=1, max_size=500))
def test_message_budget_is_non_negative_and_monotonic(messages, extra):
    assert _CHARS_PER_TOKEN == CHARS_PER_TOKEN
    for msg in messages:
        cost = _estimate_msg_budget_tokens(msg)
        assert cost >= 10  # every row pays its wire overhead
        assert _estimate_msg_budget_tokens(msg, charge_stale_thinking=False) <= cost
        grown = {**msg, "content": (msg.get("content") or "") + extra}
        assert _estimate_msg_budget_tokens(grown) >= cost
        thinking = {**msg, "reasoning_content": extra}
        assert _estimate_msg_budget_tokens(thinking) >= cost
        assert _content_length_for_budget(msg.get("content")) >= 0
    running = [sum(_estimate_msg_budget_tokens(m) for m in messages[:k]) for k in range(len(messages) + 1)]
    assert running == sorted(running)


@_SETTINGS
@given(messages=transcripts())
def test_pending_tool_round_is_a_trailing_run_of_tool_rows(messages):
    pending = _pending_tool_round(messages)
    assert 0 <= pending.start <= pending.stop <= len(messages)
    assert all(messages[i]["role"] == "tool" for i in pending)


@_SETTINGS
@given(
    model=st.text(alphabet="abcdefgh-/.:", min_size=0, max_size=20),
    thresholds=st.dictionaries(st.text(alphabet="abcdefgh-/.:", min_size=1, max_size=8),
                               st.floats(0.05, 0.99), max_size=5),
    default=st.floats(0.05, 0.99),
)
def test_resolve_model_threshold_returns_a_configured_value(model, thresholds, default):
    value = resolve_model_threshold(model, thresholds, default)
    assert value == default or value in thresholds.values()


# --------------------------------------------------------------------------- rapid refill (no false thrash)

_EVENT = st.one_of(
    st.tuples(st.just("cleared"), st.integers(0, 12_000)),
    st.tuples(st.just("not_cleared"), st.just(0)),
    st.tuples(st.just("reading"), st.integers(0, 15_000)),
    st.tuples(st.just("over"), st.integers(0, 20_000)),
)


def _reference_strikes(events: list[tuple[str, int]], threshold: int) -> list[int]:
    """Independent model of the streak: count of consecutive scored refills that were marginal, rapid and small."""
    strikes, armed, marginal, calls, last, large, tripped = 0, False, False, 0, 0, False, False
    history = []
    for kind, tokens in events:
        if kind == "cleared":
            armed, calls, last, large = True, 0, tokens, False
            marginal = (threshold - tokens) < threshold * MARGINAL_HEADROOM_FRACTION
            if not marginal:
                strikes, tripped = 0, False
        elif kind == "not_cleared":
            armed = False
            if not tripped:
                strikes = 0
        elif kind == "reading" and armed:
            large = large or tokens - last >= threshold * LARGE_INPUT_FRACTION
            calls, last = calls + 1, tokens
        elif kind == "over" and armed:
            armed = False
            if not (large or tokens - last >= threshold * LARGE_INPUT_FRACTION):
                if marginal and calls <= RAPID_REFILL_CALLS:
                    strikes += 1
                    tripped = tripped or strikes >= RAPID_REFILL_STRIKES
                else:
                    strikes = 0
        history.append(strikes)
    return history


@_SETTINGS
@given(events=st.lists(_EVENT, max_size=40), threshold=st.integers(1_000, 12_000))
def test_refill_watch_matches_the_streak_model_and_warns_once(events, threshold):
    watch = RefillWatch()
    expected = _reference_strikes(events, threshold)
    warnings = trips = 0
    for (kind, tokens), strikes in zip(events, expected):
        tripped_before = watch.tripped
        if kind == "cleared":
            watch.note_cleared(tokens, threshold)
        elif kind == "not_cleared":
            watch.note_not_cleared()
        elif kind == "reading":
            watch.note_reading(tokens, threshold)
        else:
            watch.note_over_threshold(tokens, threshold)
        assert watch.strikes == strikes >= 0
        if watch.tripped and not tripped_before:
            trips += 1
            assert watch.strikes >= RAPID_REFILL_STRIKES
            assert watch.take_warning(threshold) is not None  # the first read after a trip warns
            warnings += 1
        elif watch.tripped:
            assert watch.take_warning(threshold) is None  # once per trip
    assert warnings == trips


@_SETTINGS
@given(
    cycles=st.lists(
        st.tuples(st.floats(-0.05, 0.4), st.integers(0, 6), st.floats(0.0, 0.4), st.booleans()), max_size=25,
    ),
    threshold=st.integers(5_000, 50_000),
)
def test_refill_watch_compaction_cycles_match_the_streak_model(cycles, threshold):
    """Realistic cycles (a compaction, its first real reading, a few calls, the next crossing) track the model; a
    compaction with real headroom always clears an earlier streak."""
    watch, events = RefillWatch(), []
    for headroom, calls, final_step, cleared in cycles:
        tokens = int(threshold * (1 - headroom))
        if cleared:
            events.append(("cleared", tokens))
            events.extend(("reading", tokens + 10 * (i + 1)) for i in range(calls))
            events.append(("over", tokens + 10 * calls + int(threshold * final_step)))
        else:
            events.append(("not_cleared", 0))
    expected = _reference_strikes(events, threshold)
    for (kind, tokens), strikes in zip(events, expected):
        if kind == "cleared":
            watch.note_cleared(tokens, threshold)
            if (threshold - tokens) >= threshold * MARGINAL_HEADROOM_FRACTION:
                assert watch.strikes == 0 and not watch.tripped
        elif kind == "not_cleared":
            watch.note_not_cleared()
        elif kind == "reading":
            watch.note_reading(tokens, threshold)
        else:
            watch.note_over_threshold(tokens, threshold)
        assert watch.strikes == strikes


@_SETTINGS
@given(
    cycles=st.lists(st.tuples(st.integers(0, 3_000), st.integers(0, 10), st.integers(0, 4_000)), max_size=30),
    threshold=st.integers(5_000, 50_000),
)
def test_real_headroom_never_trips_the_refill_watch(cycles, threshold):
    """Compactions that leave real headroom (>= the marginal share) never count as thrash, however fast they refill."""
    watch = RefillWatch()
    floor_headroom = int(threshold * MARGINAL_HEADROOM_FRACTION) + 1
    for slack, calls, overshoot in cycles:
        cleared = max(0, threshold - floor_headroom - slack)
        watch.note_cleared(cleared, threshold)
        for i in range(calls):
            watch.note_reading(cleared + i, threshold)
        watch.note_over_threshold(threshold + overshoot, threshold)
        assert watch.strikes == 0
        assert not watch.tripped


# --------------------------------------------------------------------------- durable state round trip


_DURABLE_PAIRS = [
    ("set_compression_fallback_streak", "get_compression_fallback_streak", int, 0, st.integers(0, 10_000)),
    ("set_compression_ineffective_count", "get_compression_ineffective_count", int, 0, st.integers(0, 10_000)),
    ("set_compression_overload_streak", "get_compression_overload_streak", int, 0, st.integers(0, 10_000)),
    ("set_compression_recovery_deadline", "get_compression_recovery_deadline", float, 0.0,
     st.floats(0, 4e9, allow_nan=False)),
]


@contextlib.contextmanager
def _bound_compressor() -> Iterator[ContextCompressor]:
    """A compressor bound to a fresh store in its own temporary profile home, closed on exit."""
    with tempfile.TemporaryDirectory() as home:
        store = open_persistence(profile_scope(home=Path(home)))
        try:
            seed_session(store, "prop-session", "cli")
            cc = _compressor(64_000, 0, 4)
            cc._session_db, cc._session_id, cc._persistence = store, "prop-session", store
            yield cc
        finally:
            store.close()


@_STORE_SETTINGS
@given(data=st.data())
def test_durable_values_round_trip_through_a_real_store(data):
    with _bound_compressor() as cc:
        for setter, getter, coerce, default, values in _DURABLE_PAIRS:
            value = data.draw(values, label=setter)
            assert cc._durable_write(setter, setter, value) is True
            found, read = cc._durable_read(getter, getter, coerce, default)
            assert found is True
            assert read == max(default, coerce(value))
        streak = data.draw(st.integers(0, 50), label="streak")
        assert cc._durable_write("set_compression_fallback_streak", "streak", streak)
        cc._fallback_compression_streak = -1
        cc._load_fallback_compression_streak()
        assert cc._fallback_compression_streak == streak
        assert cc._persisted_timeout_streak() == 0  # no backoff stamp was ever written


@_SETTINGS
@given(value=st.integers(0, 100))
def test_unbound_compressor_reads_defaults_and_refuses_writes(value):
    cc = _compressor(64_000, 0, 4)
    assert cc._durable_write("set_compression_fallback_streak", "x", value) is False
    assert cc._durable_read("get_compression_fallback_streak", "x", int, 7) == (False, 7)


# --------------------------------------------------------------------------- attempt snapshot / ownership

_STATE_VALUES = st.one_of(st.none(), st.integers(-5, 5), st.text(max_size=8), st.booleans(),
                          st.dictionaries(st.text(max_size=4), st.integers(), max_size=3))


@_SETTINGS
@given(
    before=st.fixed_dictionaries({}, optional={f: _STATE_VALUES for f in _COMPRESSOR_ATTEMPT_STATE_FIELDS[:12]}),
    after=st.dictionaries(st.sampled_from(_COMPRESSOR_ATTEMPT_STATE_FIELDS[:12]), _STATE_VALUES, max_size=12),
)
def test_attempt_snapshot_restores_exactly_and_stale_generations_never_restore(before, after):
    cc = _compressor(64_000, 0, 4)
    cc._summary_failure_cooldown_until = 0.0  # keep the durable rollback out (no store bound)
    for name, value in before.items():
        setattr(cc, name, copy.deepcopy(value))
    expected = {name: copy.deepcopy(getattr(cc, name)) for name in _COMPRESSOR_ATTEMPT_STATE_FIELDS if hasattr(cc, name)}

    generation = _claim_compressor_attempt(cc)
    assert generation > 0 and _compressor_attempt_is_current(cc, generation)
    snapshot = _snapshot_compressor_attempt_state(cc)
    for name, value in after.items():
        setattr(cc, name, copy.deepcopy(value))
    mutated = {name: copy.deepcopy(getattr(cc, name)) for name in expected}

    newer = _claim_compressor_attempt(cc)
    assert newer == generation + 1 and not _compressor_attempt_is_current(cc, generation)
    _restore_compressor_attempt_state(cc, snapshot, durable_cooldown_authoritative=False, attempt_generation=generation)
    assert {name: getattr(cc, name) for name in expected} == mutated  # stale: untouched

    _restore_compressor_attempt_state(cc, snapshot, durable_cooldown_authoritative=False, attempt_generation=newer)
    assert {name: getattr(cc, name) for name in expected} == expected
