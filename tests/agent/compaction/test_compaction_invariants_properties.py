"""Hypothesis property tests for core compaction invariants:
- I1: _plan_compaction_window never splits an (assistant tool_calls, tool) pair across compress_end,
- I2: PreparedCompaction._mismatch detects mutated assistant tool_call arguments under the same (id, name),
- I3a/I3b: compute_threshold & compute_tail_budget monotonicity and strict window bounds,
- I4: confirmed_window_budget never raises threshold and keeps new_threshold <= effective,
- I5: salvage_grown_transcript strictly shrinks tokens and never creates orphan tool results,
- PruneBeforeSummary (#170560): tool-result pruning never orphans tool_call/tool pairs or shrinks user turns.
"""
from __future__ import annotations

import json
from unittest.mock import patch

from hypothesis import given, settings, strategies as st

from agent.compaction.context_compressor import ContextCompressor
from agent.compaction.modes.prepared import _Window, _mismatch, prefix_identities
from agent.compaction.policy import compute_tail_budget, compute_threshold
from agent.compaction.route_plan import confirmed_window_budget
from agent.compaction.summary import salvage_grown_transcript
from agent.model_metadata import estimate_messages_tokens_rough


@settings(max_examples=200, deadline=None)
@given(
    w1=st.integers(min_value=2, max_value=2_000_000),
    w2=st.integers(min_value=2, max_value=2_000_000),
    ratio=st.floats(min_value=0.05, max_value=0.95, allow_nan=False, allow_infinity=False),
)
def test_compute_threshold_monotonic_and_strictly_bounded(w1: int, w2: int, ratio: float) -> None:
    t1 = compute_threshold(w1, ratio)
    t2 = compute_threshold(w2, ratio)
    assert 1 <= t1 < w1
    if w1 <= w2:
        assert t1 <= t2


@settings(max_examples=200, deadline=None)
@given(
    w=st.integers(min_value=2, max_value=2_000_000),
    ratio=st.floats(min_value=0.05, max_value=0.95, allow_nan=False, allow_infinity=False),
)
def test_compute_tail_budget_never_exceeds_threshold(w: int, ratio: float) -> None:
    threshold = compute_threshold(w, ratio)
    assert 0 <= compute_tail_budget(w, threshold) <= threshold


@settings(max_examples=200, deadline=None)
@given(
    cw=st.integers(min_value=100, max_value=2_000_000),
    reserve=st.integers(min_value=0, max_value=100_000),
    ratio=st.floats(min_value=0.1, max_value=0.85, allow_nan=False, allow_infinity=False),
    confirmed_frac=st.floats(min_value=0.05, max_value=1.0, allow_nan=False, allow_infinity=False),
)
def test_confirmed_window_budget_monotonic_and_bounded(
    cw: int, reserve: int, ratio: float, confirmed_frac: float,
) -> None:
    iw = max(1, cw - min(reserve, cw - 1))
    th = compute_threshold(iw, ratio)
    confirmed = max(1, int(cw * confirmed_frac))
    eff, new_th = confirmed_window_budget(context_window=cw, input_window=iw, threshold=th, confirmed=confirmed)
    assert new_th <= th
    assert new_th <= eff


@settings(max_examples=100, deadline=None)
@given(
    n_pairs=st.integers(min_value=5, max_value=18),
    sizes=st.lists(st.integers(min_value=200, max_value=6000), min_size=5, max_size=18),
)
def test_cut_planner_never_splits_tool_pairs_and_prune_preserves_pairing(
    n_pairs: int, sizes: list[int],
) -> None:
    msgs: list[dict] = [{"role": "user", "content": "start"}]
    for i in range(n_pairs):
        cid = f"id_{i}"
        sz = sizes[i % len(sizes)]
        msgs.append({
            "role": "assistant",
            "content": f"call {i}",
            "tool_calls": [{"id": cid, "type": "function", "function": {"name": "read_file", "arguments": "{}"}}],
        })
        msgs.append({"role": "tool", "tool_call_id": cid, "content": "x" * sz})
    msgs.append({"role": "assistant", "content": "done"})
    msgs.append({"role": "user", "content": "next"})

    with patch("agent.compaction.context_compressor.get_model_context_length", return_value=32_000):
        cc = ContextCompressor(model="test/model", threshold_percent=0.50, quiet_mode=True)
        cc.context_length = 32_000

    # I1: cut planner never leaves an orphan tool row at the start of the protected tail
    working, _p, start, end = cc._plan_compaction_window(msgs)
    if start < end < len(working):
        assert working[end].get("role") != "tool"

    # PruneBeforeSummary (#170560): pruning never drops user turns or breaks tool_call pairing
    pruned, _count = cc._prune_old_tool_results(msgs, protect_tail_count=4, protect_tail_tokens=4000, min_prune_chars=500)
    assert len(pruned) == len(msgs)
    assert [m["content"] for m in pruned if m["role"] == "user"] == [m["content"] for m in msgs if m["role"] == "user"]
    declared = {tc["id"] for m in pruned if m.get("role") == "assistant" for tc in (m.get("tool_calls") or [])}
    answered = {m.get("tool_call_id") for m in pruned if m.get("role") == "tool"}
    assert answered <= declared


@settings(max_examples=100, deadline=None)
@given(
    arg_a=st.text(min_size=1, max_size=40),
    arg_b=st.text(min_size=1, max_size=40),
)
def test_prepared_mismatch_detects_mutated_tool_call_arguments(arg_a: str, arg_b: str) -> None:
    if arg_a == arg_b:
        return
    m_orig = [{
        "role": "assistant", "content": "ok",
        "tool_calls": [{"id": "c1", "function": {"name": "terminal", "arguments": json.dumps({"cmd": arg_a})}}],
    }]
    m_mut = [{
        "role": "assistant", "content": "ok",
        "tool_calls": [{"id": "c1", "function": {"name": "terminal", "arguments": json.dumps({"cmd": arg_b})}}],
    }]
    window = _Window("s1", 0, 1, prefix_identities(m_orig, 1))
    assert _mismatch(window, m_mut, "s1", 0) is not None


def test_salvage_grown_transcript_strictly_shrinks_and_keeps_tool_pairing() -> None:
    orig = [
        {"role": "user", "content": "Start " + "x" * 2000},
        {"role": "assistant", "content": "Run", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "output " + "y" * 2000},
        {"role": "user", "content": "Next"},
    ]
    cand = [
        {"role": "user", "content": "Summary " + "z" * 6000},
        {"role": "assistant", "content": "Run", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "output " + "y" * 2000},
        {"role": "user", "content": "Next"},
    ]
    out = salvage_grown_transcript(orig, cand)
    if out is not None:
        assert estimate_messages_tokens_rough(out) < estimate_messages_tokens_rough(orig)
        declared = {tc["id"] for m in out if m.get("role") == "assistant" for tc in (m.get("tool_calls") or [])}
        answered = {m.get("tool_call_id") for m in out if m.get("role") == "tool"}
        assert answered <= declared
