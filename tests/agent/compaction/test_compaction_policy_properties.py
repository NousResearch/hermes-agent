"""Hypothesis properties of the typed ``CompactionPolicy`` and the pure ``plan_compaction_cut`` seam (no mocks).

The planner is a function of the transcript snapshot, the policy and a per-row price. These properties pin
its index bounds, the protected head and tail, tool-group integrity and determinism, and prove it is the one cut
the production ``ContextCompressor`` makes: ``_find_tail_cut_by_tokens`` returns the planner's ``tail_start`` for
the same snapshot and its own policy, lean or legacy, with a budget override, a split-turn veto, N protected user
turns, unread delegation results and post-compaction handoff rows.
"""

from __future__ import annotations

import copy
import dataclasses
from typing import Any

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from agent.compaction import assembly
from agent.compaction._cut_planner import _unread_results_cut, is_delegation_result
from agent.compaction.context_compressor import SUMMARY_PREFIX, ContextCompressor
from agent.compaction.cut_plan import find_last_user_idx, real_user_indices_desc
from agent.compaction.policy import (
    MAX_TAIL_MESSAGE_FLOOR,
    CompactionPolicy,
    CutPlanFact,
    min_tail_rows,
    plan_compaction_cut,
    plan_head_end,
    tail_soft_ceiling,
)

_SETTINGS = settings(max_examples=200, deadline=None, suppress_health_check=[HealthCheck.too_slow])
_PARITY_SETTINGS = settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])

_INT_FIELDS = ("context_length", "threshold", "tail_budget", "protect_first_n", "protect_last_n", "max_attempts",
               "input_window", "image_cost")


# --------------------------------------------------------------------------- strategies

def _text(draw: st.DrawFn, i: int) -> str:
    """Row text from a few characters to several thousand tokens, so budgets bind and anchors go oversized."""
    return f"t{i} " + "x" * draw(st.sampled_from([0, 40, 400, 4_000, 20_000, 60_000]))


def _tool_group(draw: st.DrawFn, i: int) -> list[dict[str, Any]]:
    k = draw(st.integers(min_value=1, max_value=3))
    calls = [{"id": f"c{i}_{j}", "type": "function", "function": {"name": "read", "arguments": "{}"}} for j in range(k)]
    caller = {"role": "assistant", "content": _text(draw, i) if draw(st.booleans()) else "", "tool_calls": calls}
    return [caller, *({"role": "tool", "tool_call_id": f"c{i}_{j}", "content": _text(draw, i)} for j in range(k))]


_BLOCKS = {
    "user": lambda draw, i: [{"role": "user", "content": _text(draw, i)}],
    "assistant_text": lambda draw, i: [{"role": "assistant", "content": _text(draw, i)}],
    "assistant_empty": lambda draw, i: [{"role": "assistant", "content": ""}],
    "orphan_tool": lambda draw, i: [{"role": "tool", "tool_call_id": f"orphan_{i}", "content": _text(draw, i)}],
    "tool_group": _tool_group,
}


# Rows a compacted or delegating session carries: an in-transcript handoff and async subagent results.
_RICH_BLOCKS = {
    **_BLOCKS,
    "handoff": lambda draw, i: [{"role": "user", "content": f"{SUMMARY_PREFIX}\nEarlier turns {i} summarized."}],
    "delegation_result": lambda draw, i: [
        {"role": "user", "content": _text(draw, i), "display_kind": "async_delegation_complete"}],
}


def _blocks(blocks: dict[str, Any]):
    @st.composite
    def transcripts(draw: st.DrawFn) -> list[dict[str, Any]]:
        msgs: list[dict[str, Any]] = [{"role": "system", "content": "sys"}] if draw(st.booleans()) else []
        for i in range(draw(st.integers(min_value=0, max_value=18))):
            msgs.extend(blocks[draw(st.sampled_from(sorted(blocks)))](draw, i))
        return msgs
    return transcripts


_transcripts = _blocks(_BLOCKS)
_rich_transcripts = _blocks(_RICH_BLOCKS)


@st.composite
def _policies(draw: st.DrawFn) -> CompactionPolicy:
    window = draw(st.sampled_from([8_000, 32_000, 128_000, 256_000, 1_000_000]))
    cfg = {
        "model": {"context_length": window},
        "compression": {
            "protect_first_n": draw(st.integers(0, 6)),
            "protect_last_n": draw(st.integers(1, 30)),
            "threshold": draw(st.sampled_from([0.3, 0.5, 0.75, 0.9])),
        },
    }
    cap = draw(st.sampled_from([None, 60, 1_500, 3_000, 5_000, 30_000]))  # a tiny trigger makes the lean share bind
    if cap is not None:
        cfg["compression"]["threshold_tokens"] = cap
    return CompactionPolicy.from_config(cfg)


def _price(messages: list[dict[str, Any]]):
    """A deterministic per-row price independent of the planner (chars / 4 + row overhead)."""
    costs = [len(str(m.get("content") or "")) // 4 + 10 + 20 * len(m.get("tool_calls") or []) for m in messages]
    return lambda i: costs[i]


def _plan(messages: list[dict[str, Any]], policy: CompactionPolicy) -> CutPlanFact:
    return plan_compaction_cut(messages, policy, price=_price(messages))


def _tool_groups(messages: list[dict[str, Any]]) -> list[range]:
    """``assistant(tool_calls)`` row plus the tool results that directly follow it."""
    groups = []
    for i, m in enumerate(messages):
        if m.get("role") == "assistant" and m.get("tool_calls"):
            end = i + 1
            while end < len(messages) and messages[end].get("role") == "tool":
                end += 1
            groups.append(range(i, end))
    return groups


# --------------------------------------------------------------------------- CompactionPolicy typing

@given(policy=_policies(), field=st.sampled_from(_INT_FIELDS))
def test_policy_rejects_bool_float_and_negative_integers(policy: CompactionPolicy, field: str) -> None:
    for bad in (True, 1.0, "3"):
        with pytest.raises(TypeError):
            dataclasses.replace(policy, **{field: bad})
    with pytest.raises(ValueError):
        dataclasses.replace(policy, **{field: -1})


@given(policy=_policies(), field=st.sampled_from(("enabled", "abort_on_failure")))
def test_policy_flags_must_be_real_bools(policy: CompactionPolicy, field: str) -> None:
    for bad in (1, 0, "yes", None):
        with pytest.raises(TypeError):
            dataclasses.replace(policy, **{field: bad})


@given(policy=_policies())
def test_policy_is_frozen_and_slotted(policy: CompactionPolicy) -> None:
    with pytest.raises(dataclasses.FrozenInstanceError):
        policy.tail_budget = 1  # ty: ignore[invalid-assignment]
    assert not hasattr(policy, "__dict__")


@given(n=st.integers(-3, 30), head=st.integers(-3, 30), tail=st.integers(-3, 30))
def test_cut_plan_fact_only_holds_ordered_in_range_indices(n: int, head: int, tail: int) -> None:
    if 0 <= head <= tail <= n:
        fact = CutPlanFact(n_messages=n, head_end=head, tail_start=tail)
        assert list(fact.middle_range) == list(range(head, tail))
    else:
        with pytest.raises((ValueError, TypeError)):
            CutPlanFact(n_messages=n, head_end=head, tail_start=tail)


# --------------------------------------------------------------------------- planner invariants

@given(messages=_transcripts(), policy=_policies())
@_SETTINGS
def test_cut_indices_are_ordered_and_in_range(messages: list[dict[str, Any]], policy: CompactionPolicy) -> None:
    fact = _plan(messages, policy)
    assert 0 <= fact.head_end <= fact.tail_start <= len(messages) == fact.n_messages
    assert fact.middle_count == len(fact.middle_range) == fact.tail_start - fact.head_end


@given(messages=_transcripts(), policy=_policies())
@_SETTINGS
def test_protected_head_is_never_summarized(messages: list[dict[str, Any]], policy: CompactionPolicy) -> None:
    fact = _plan(messages, policy)
    system = 1 if messages and messages[0].get("role") == "system" else 0
    assert fact.head_end >= min(len(messages), system + policy.protect_first_n)
    assert fact.head_end == plan_head_end(messages, policy.protect_first_n)
    # The head only grows past protect_first_n over orphan tool results.
    assert all(m.get("role") == "tool" for m in messages[system + policy.protect_first_n:fact.head_end])


@given(messages=_transcripts(), policy=_policies())
@_SETTINGS
def test_protected_tail_keeps_newest_row_floor_and_active_request(
    messages: list[dict[str, Any]], policy: CompactionPolicy,
) -> None:
    fact = _plan(messages, policy)
    if fact.head_end >= len(messages):
        assert fact.is_empty
        return
    assert fact.tail_start >= fact.head_end  # a cut may claim no rows when the only window row is a user message
    # whose reply stays in the tail (#180149: keep the pair together, even at an empty window)
    assert fact.min_tail == min_tail_rows(len(messages), fact.head_end, policy.protect_last_n)
    assert fact.min_tail <= MAX_TAIL_MESSAGE_FLOOR
    assert fact.soft_ceiling == tail_soft_ceiling(policy.tail_budget, policy.context_length) == policy.soft_ceiling
    last_user = find_last_user_idx(messages, fact.head_end)
    if last_user > fact.head_end and not fact.split_active_turn:
        assert fact.tail_start <= last_user  # the active request is in the verbatim tail


@given(messages=_transcripts(), policy=_policies())
@_SETTINGS
def test_cut_never_splits_a_tool_call_from_its_results(
    messages: list[dict[str, Any]], policy: CompactionPolicy,
) -> None:
    fact = _plan(messages, policy)
    for boundary in (fact.head_end, fact.tail_start):
        for group in _tool_groups(messages):
            assert not (group.start < boundary < group.stop), (boundary, group)
        if boundary < len(messages):
            assert messages[boundary].get("role") != "tool"


@given(messages=_transcripts(), policy=_policies())
@_SETTINGS
def test_cut_never_splits_a_user_message_from_its_reply(
    messages: list[dict[str, Any]], policy: CompactionPolicy,
) -> None:
    """A user row and its assistant reply stay on the same side of the cut (#180149): the summarizer sees only
    the window, so a split pair gets an invented outcome written for the user message."""
    fact = _plan(messages, policy)
    if fact.head_end < fact.tail_start < len(messages):
        assert not (
            messages[fact.tail_start - 1].get("role") == "user"
            and messages[fact.tail_start].get("role") == "assistant"
        )


@given(messages=_transcripts(), policy=_policies())
@_SETTINGS
def test_plan_is_deterministic_and_reads_the_snapshot_only(
    messages: list[dict[str, Any]], policy: CompactionPolicy,
) -> None:
    snapshot = copy.deepcopy(messages)
    first = _plan(messages, policy)
    assert messages == snapshot  # the planner never writes a row
    assert _plan(copy.deepcopy(messages), dataclasses.replace(policy)) == first
    assert hash(first) == hash(_plan(messages, policy))


# --------------------------------------------------------------------------- production parity

def _compressor(policy: CompactionPolicy, **kwargs: Any) -> ContextCompressor:
    return ContextCompressor(
        model="test-model", config_context_length=policy.context_length, quiet_mode=True,
        protect_first_n=policy.protect_first_n, protect_last_n=policy.protect_last_n,
        threshold_tokens_cap=policy.threshold, **kwargs,
    )


@given(policy=_policies())
@_SETTINGS
def test_compressor_policy_matches_its_own_budgets(policy: CompactionPolicy) -> None:
    compressor = _compressor(policy)
    snapshot = compressor.policy
    assert isinstance(snapshot, CompactionPolicy)
    assert (snapshot.context_length, snapshot.threshold, snapshot.tail_budget) == (
        compressor.context_length, compressor.threshold_tokens, compressor.tail_token_budget)
    assert (snapshot.protect_first_n, snapshot.protect_last_n) == (policy.protect_first_n, policy.protect_last_n)
    assert snapshot.soft_ceiling == compressor._tail_soft_ceiling(compressor.tail_token_budget)


def test_negative_protected_counts_clamp_to_zero_before_the_validated_policy() -> None:
    """A negative ``compression.protect_last_n`` (parsed with a bare ``int``) always meant 0; it must not raise."""
    compressor = ContextCompressor(
        model="test-model", config_context_length=256_000, quiet_mode=True, protect_first_n=-2, protect_last_n=-1,
    )
    assert (compressor.policy.protect_first_n, compressor.policy.protect_last_n) == (0, 0)
    compressor.apply_config(protect_last_n=-5)
    assert compressor.policy.protect_last_n == 0
    with pytest.raises(ValueError, match="protect_last_n must be >= 0"):
        dataclasses.replace(compressor.policy, protect_last_n=-1)
    odd = ContextCompressor(model="test-model", config_context_length=256_000, quiet_mode=True, protect_last_n=2.5)
    with pytest.raises(TypeError, match="protect_last_n must be int"):
        _ = odd.policy


def test_default_policy_matches_default_compressor() -> None:
    compressor = ContextCompressor(model="test-model", config_context_length=256_000, quiet_mode=True)
    default = CompactionPolicy.from_config({"model": {"context_length": 256_000}})
    live = compressor.policy
    assert (live.protect_first_n, live.protect_last_n, live.max_attempts) == (
        default.protect_first_n, default.protect_last_n, default.max_attempts) == (3, 20, 3)
    assert live.soft_ceiling == compressor._tail_soft_ceiling(compressor.tail_token_budget)


@given(messages=_transcripts(), policy=_policies(), compacted_before=st.booleans())
@_PARITY_SETTINGS
def test_plan_cuts_where_the_production_compressor_cuts(
    messages: list[dict[str, Any]], policy: CompactionPolicy, compacted_before: bool,
) -> None:
    compressor = _compressor(policy)
    compressor.compression_count = int(compacted_before)  # protect_first_n decays after the first compaction
    head_end = compressor._align_boundary_forward(messages, compressor._protect_head_size(messages))
    fact = plan_compaction_cut(
        messages, compressor.policy, price=compressor._tail_row_pricer(messages),
        protect_first_n=compressor._effective_protect_first_n(messages), lean=compressor.tail_mode == "lean",
    )
    assert fact.head_end == min(head_end, len(messages))
    if head_end < len(messages):
        assert fact.tail_start == compressor._find_tail_cut_by_tokens(messages, head_end)

@pytest.mark.parametrize("lean", [True, False])
def test_lean_share_of_a_small_trigger_bounds_the_optional_tail(lean: bool) -> None:
    # 3K trigger on a 256K window: lean budget 1.5K, soft ceiling 2.25K, lean share 1.5K; each reply prices ~410.
    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "go"}] + [
        {"role": "assistant", "content": f"r{i} " + "x" * 1_600} for i in range(16)]
    compressor = ContextCompressor(
        model="test-model", config_context_length=256_000, quiet_mode=True, threshold_tokens_cap=3_000,
        tail_mode="lean" if lean else "legacy",
    )
    live = compressor.policy
    head_end = plan_head_end(messages, live.protect_first_n)
    price = compressor._tail_row_pricer(messages)
    fact = plan_compaction_cut(messages, live, price=price, lean=lean)
    assert fact.tail_start == compressor._find_tail_cut_by_tokens(messages, head_end)
    kept = sum(map(price, range(fact.tail_start, len(messages))))
    assert kept <= (live.threshold // 2 if lean else live.soft_ceiling)
    if lean:  # the soft ceiling alone would keep more rows than the lean share allows
        assert plan_compaction_cut(messages, live, price=price, lean=False).tail_start < fact.tail_start


@given(
    messages=_rich_transcripts(), policy=_policies(), tail_mode=st.sampled_from(["lean", "legacy"]),
    n_users=st.integers(1, 4), compacted_before=st.booleans(), allow_split=st.booleans(),
    budget=st.sampled_from([None, 0, 60, 2_000, 20_000]),
)
@_PARITY_SETTINGS
def test_production_tail_cut_is_the_planner_cut(
    messages: list[dict[str, Any]], policy: CompactionPolicy, tail_mode: str, n_users: int,
    compacted_before: bool, allow_split: bool, budget: int | None,
) -> None:
    """Every knob ``_find_tail_cut_by_tokens`` has maps onto one ``plan_compaction_cut`` call: the planner is the
    only cut, including N protected user turns, unread delegation results and post-compaction handoffs."""
    compressor = _compressor(policy, tail_mode=tail_mode, min_tail_user_messages=n_users)
    compressor.compression_count = int(compacted_before)
    head_end = compressor._align_boundary_forward(messages, compressor._protect_head_size(messages))
    live = compressor.policy if budget is None else dataclasses.replace(compressor.policy, tail_budget=budget)
    fact = plan_compaction_cut(
        messages, live, price=compressor._tail_row_pricer(messages), head_end=head_end,
        lean=budget is None and tail_mode == "lean", allow_split_turn=allow_split, min_tail_user_messages=n_users,
    )
    assert compressor._find_tail_cut_by_tokens(messages, head_end, budget, allow_split_turn=allow_split) == fact.tail_start
    assert fact.head_end == min(head_end, len(messages))
    for group in _tool_groups(messages):  # no anchor or floor may split an assistant(tool_calls) from its results
        assert not (group.start < fact.tail_start < group.stop), (fact.tail_start, group)


@given(messages=_rich_transcripts(), policy=_policies(), head_end=st.integers(0, 40))
@_PARITY_SETTINGS
def test_any_head_end_cuts_where_production_cuts(
    messages: list[dict[str, Any]], policy: CompactionPolicy, head_end: int,
) -> None:
    """Callers hand ``_find_tail_cut_by_tokens`` arbitrary heads (0 under a system prompt, past the end)."""
    compressor = _compressor(policy)
    fact = plan_compaction_cut(messages, compressor.policy, price=compressor._tail_row_pricer(messages), head_end=head_end)
    assert compressor._find_tail_cut_by_tokens(messages, head_end) == fact.tail_start
    assert fact.tail_start == len(messages) if head_end >= len(messages) else fact.tail_start >= head_end


@given(messages=_transcripts(), policy=_policies(), n_users=st.integers(2, 5))
@_SETTINGS
def test_n_protected_user_turns_stay_verbatim(
    messages: list[dict[str, Any]], policy: CompactionPolicy, n_users: int,
) -> None:
    """The N-user promise outranks the budget and the split: the Nth newest real user turn past the head is kept."""
    fact = plan_compaction_cut(messages, policy, price=_price(messages), min_tail_user_messages=n_users)
    users = real_user_indices_desc(messages, fact.head_end)
    if users and (nth := users[min(n_users, len(users)) - 1]) > fact.head_end:
        assert fact.tail_start <= nth
    single = plan_compaction_cut(messages, policy, price=_price(messages))
    assert fact.tail_start <= single.tail_start  # more protected turns only ever grow the tail


@given(messages=_rich_transcripts(), cut=st.integers(0, 60), budget=st.integers(0, 40_000))
@_SETTINGS
def test_unread_delegation_results_only_grow_the_tail_within_budget(
    messages: list[dict[str, Any]], cut: int, budget: int,
) -> None:
    """Async results after the model's last turn pull the cut back onto the oldest one whose tail fits *budget*;
    the cut never moves forward and never lands anywhere but an unread result row."""
    cut = min(cut, len(messages))
    price = _price(messages)
    kept = _unread_results_cut(messages, 0, cut, price, budget)
    assert kept <= cut
    if kept < cut:
        last_asst = max((i for i, m in enumerate(messages) if m.get("role") == "assistant"), default=-1)
        assert kept > last_asst and is_delegation_result(messages[kept])
        assert sum(map(price, range(kept, len(messages)))) <= budget


def test_find_tail_cut_by_tokens_only_forwards_to_the_planner(monkeypatch: pytest.MonkeyPatch) -> None:
    """Production owns no cut math: whatever the planner returns is the cut."""
    calls: list[dict[str, Any]] = []

    def planner(messages: Any, policy: CompactionPolicy, **kwargs: Any) -> CutPlanFact:
        calls.append({"policy": policy, **kwargs})
        return CutPlanFact(n_messages=len(messages), head_end=kwargs["head_end"], tail_start=len(messages) - 1)

    monkeypatch.setattr(assembly, "plan_compaction_cut", planner)
    compressor = ContextCompressor(
        model="test-model", config_context_length=256_000, quiet_mode=True, min_tail_user_messages=3, tail_mode="legacy",
    )
    messages = [{"role": "user", "content": f"u{i}"} for i in range(6)]
    assert compressor._find_tail_cut_by_tokens(messages, 1, 500, allow_split_turn=False) == 5
    (call,) = calls
    assert call["policy"] == dataclasses.replace(compressor.policy, tail_budget=500)
    assert (call["head_end"], call["lean"], call["allow_split_turn"], call["min_tail_user_messages"]) == (1, False, False, 3)

