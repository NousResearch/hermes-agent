"""Hypothesis property tests for ``agent.compaction.cut_plan`` (no mocks)."""

from __future__ import annotations

from typing import Any

from hypothesis import given, settings
from hypothesis import strategies as st

import pytest

from agent.compaction.cut_plan import (
    align_boundary_backward,
    align_boundary_forward,
    find_last_assistant_idx,
    find_last_user_idx,
    is_real_user_turn,
    real_user_indices_desc,
    walk_tail_budget,
)
from agent.compaction.policy import CutPlanFact
from session_rules.turns import COMPRESSED_SUMMARY_METADATA_KEY, _is_context_summary_message


def _block_builders(i: int, draw: st.DrawFn) -> list[dict[str, Any]]:
    def _assistant_text() -> list[dict[str, Any]]:
        content: Any = f"reply {i}" if draw(st.booleans()) else [{"type": "text", "text": f"part {i}"}]
        return [{"role": "assistant", "content": content}]

    def _tool_group() -> list[dict[str, Any]]:
        k = draw(st.integers(min_value=1, max_value=3))
        calls = [{"id": f"c_{i}_{j}", "function": {"name": "read", "arguments": "{}"}} for j in range(k)]
        return [{"role": "assistant", "content": "", "tool_calls": calls}] + [
            {"role": "tool", "tool_call_id": f"c_{i}_{j}", "content": "ok"} for j in range(k)
        ]

    builders = {
        "user": lambda: [{"role": "user", "content": f"user turn {i}"}],
        "blank_user": lambda: [{"role": "user", "content": "   "}],
        "assistant_text": _assistant_text,
        "assistant_empty": lambda: [{"role": "assistant", "content": ""}],
        "assistant_summary": lambda: [
            {"role": "assistant", "content": "[CONTEXT SUMMARY]", COMPRESSED_SUMMARY_METADATA_KEY: True}
        ],
        "tool_group": _tool_group,
        "orphan_tool": lambda: [{"role": "tool", "tool_call_id": f"orphan_{i}", "content": "orphan"}],
    }
    return builders[draw(st.sampled_from(tuple(builders)))]()


@st.composite
def _transcript_strategy(draw: st.DrawFn) -> list[dict[str, Any]]:
    msgs: list[dict[str, Any]] = [{"role": "system", "content": "sys"}] if draw(st.booleans()) else []
    for i in range(draw(st.integers(min_value=0, max_value=14))):
        msgs.extend(_block_builders(i, draw))
    return msgs


@given(
    head_end=st.integers(min_value=-5, max_value=30),
    tail_start=st.integers(min_value=-5, max_value=30),
    n_messages=st.integers(min_value=0, max_value=25),
)
def test_cut_plan_fact_bounds_and_count_properties(head_end: int, tail_start: int, n_messages: int):
    if not 0 <= head_end <= tail_start <= n_messages:
        with pytest.raises(ValueError):
            CutPlanFact(n_messages=n_messages, head_end=head_end, tail_start=tail_start)
        return
    w = CutPlanFact(n_messages=n_messages, head_end=head_end, tail_start=tail_start)
    r = w.middle_range
    assert 0 <= r.start <= r.stop <= n_messages
    assert w.middle_count == len(r)
    assert w.is_empty == (w.middle_count == 0)


@given(msgs=_transcript_strategy(), data=st.data())
@settings(max_examples=200)
def test_boundary_alignment_monotonic_idempotent_and_group_safe(msgs: list[dict[str, Any]], data: st.DataObject):
    n = len(msgs)
    idx = data.draw(st.integers(min_value=0, max_value=n))

    fwd = align_boundary_forward(msgs, idx)
    assert idx <= fwd <= n
    assert align_boundary_forward(msgs, fwd) == fwd  # idempotent
    if fwd < n:
        assert msgs[fwd].get("role") != "tool"

    bwd = align_boundary_backward(msgs, idx)
    assert 0 <= bwd <= idx
    if idx in (0, n):
        assert bwd == idx
    # Never split an assistant(tool_calls) + tool* group.
    if 0 < bwd < n and msgs[bwd].get("role") == "tool":
        parent = next((i for i in range(bwd - 1, -1, -1) if msgs[i].get("role") != "tool"), -1)
        assert not (parent >= 0 and msgs[parent].get("role") == "assistant" and msgs[parent].get("tool_calls"))


@given(
    prices=st.lists(st.integers(min_value=0, max_value=500), min_size=1, max_size=25),
    ceiling=st.integers(min_value=0, max_value=3000),
    min_tail=st.integers(min_value=0, max_value=10),
    data=st.data(),
)
@settings(max_examples=200)
def test_walk_tail_budget_bounds_and_cut_at_break_properties(
    prices: list[int], ceiling: int, min_tail: int, data: st.DataObject,
):
    n = len(prices)
    head_end = data.draw(st.integers(min_value=0, max_value=n))
    msgs = [{"role": "user", "content": f"m{i}"} for i in range(n)]

    cut_keep, acc_keep = walk_tail_budget(
        msgs, head_end, ceiling, min_tail, cut_at_break=False, price=lambda i: prices[i],
    )
    cut_break, acc_break = walk_tail_budget(
        msgs, head_end, ceiling, min_tail, cut_at_break=True, price=lambda i: prices[i],
    )

    assert head_end <= cut_keep <= n
    assert head_end <= cut_break <= n
    assert acc_keep == acc_break
    assert acc_keep == sum(prices[cut_keep:n])
    # cut_at_break either matches cut_keep (no break) or steps onto the breaking row (cut_keep - 1).
    assert cut_break in (cut_keep, cut_keep - 1)


@given(msgs=_transcript_strategy(), data=st.data())
@settings(max_examples=200)
def test_anchor_finders_agree_with_full_scans(msgs: list[dict[str, Any]], data: st.DataObject):
    head_end = data.draw(st.integers(min_value=0, max_value=len(msgs)))

    desc = real_user_indices_desc(msgs, head_end)
    assert desc == sorted(desc, reverse=True)
    assert all(head_end <= i < len(msgs) and is_real_user_turn(msgs[i]) for i in desc)
    assert find_last_user_idx(msgs, head_end) == (desc[0] if desc else -1)

    last_asst = find_last_assistant_idx(msgs, head_end, is_summary=_is_context_summary_message)
    if last_asst == -1:
        assert not any(
            msgs[i].get("role") == "assistant" and not _is_context_summary_message(msgs[i])
            for i in range(head_end, len(msgs))
        )
    else:
        assert head_end <= last_asst < len(msgs)
        assert msgs[last_asst].get("role") == "assistant"
        assert not _is_context_summary_message(msgs[last_asst])
