"""Hypothesis property tests for single-owner row_kinds + cut_plan.sanitize_tool_pairs (zero mocks)."""

from __future__ import annotations

import copy

from hypothesis import given
from hypothesis import strategies as st

from agent.compaction import (
    RowKind,
    classify_row,
    find_last_assistant_idx,
    is_summary_carrier,
    sanitize_tool_pairs,
)


@given(
    role=st.sampled_from(["user", "assistant", "system", "tool"]),
    text=st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789 \n[]#:", max_size=80),
    is_summary=st.booleans(),
)
def test_is_summary_carrier_matches_classify_row(role: str, text: str, is_summary: bool):
    msg: dict = {"role": role, "content": text}
    if is_summary:
        msg["_compressed_summary"] = True
    assert is_summary_carrier(msg) == (classify_row(msg) is RowKind.CONTEXT_SUMMARY)


@given(
    call_ids=st.lists(
        st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789", min_size=1, max_size=8),
        min_size=1,
        max_size=5,
        unique=True,
    ),
    answered_mask=st.lists(st.booleans(), min_size=5, max_size=5),
    orphan_results=st.lists(
        st.text(alphabet="xyz0123456789", min_size=2, max_size=8),
        min_size=0,
        max_size=3,
        unique=True,
    ),
)
def test_sanitize_tool_pairs_removes_orphans_and_is_idempotent(
    call_ids: list[str], answered_mask: list[bool], orphan_results: list[str],
):
    msgs: list[dict] = [{"role": "user", "content": "go"}]
    msgs.append({
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"id": cid, "type": "function", "function": {"name": "read_file", "arguments": "{}"}}
            for cid in call_ids
        ],
    })
    for cid, answered in zip(call_ids, answered_mask):
        if answered:
            msgs.append({"role": "tool", "tool_call_id": cid, "content": "ok"})
    for oid in orphan_results:
        if oid not in call_ids:
            msgs.append({"role": "tool", "tool_call_id": oid, "content": "orphan"})
    # Follow with a user turn so the assistant above is NOT trailing in-flight
    msgs.append({"role": "user", "content": "next"})

    once = sanitize_tool_pairs(copy.deepcopy(msgs), quiet_mode=True)
    declared = {
        tc["id"]
        for m in once
        if m.get("role") == "assistant"
        for tc in (m.get("tool_calls") or [])
    }
    returned = {m["tool_call_id"] for m in once if m.get("role") == "tool"}
    assert declared == returned
    twice = sanitize_tool_pairs(copy.deepcopy(once), quiet_mode=True)
    assert twice == once


def test_sanitize_tool_pairs_preserves_trailing_inflight_tool_call():
    msgs = [
        {"role": "user", "content": "run"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "pending_1", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}],
        },
    ]
    out = sanitize_tool_pairs(copy.deepcopy(msgs), quiet_mode=True)
    assert out[1]["tool_calls"][0]["id"] == "pending_1"


def test_find_last_assistant_idx_defaults_to_is_summary_carrier():
    msgs = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "real reply"},
        {"role": "assistant", "content": "summary", "_compressed_summary": True},
    ]
    assert find_last_assistant_idx(msgs, 0) == 1
