"""Hypothesis property tests for ``HandoffAndInflightMixin`` (zero mocks)."""

from __future__ import annotations

from hypothesis import given
from hypothesis import strategies as st

from agent.compaction.context_compressor_handoff import HandoffAndInflightMixin
from agent.context_compressor import ContextCompressor


@given(
    body=st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789 \n.,-:", min_size=1, max_size=200),
)
def test_with_and_strip_summary_prefix_roundtrip(body: str):
    wrapped = HandoffAndInflightMixin._with_summary_prefix(body)
    assert HandoffAndInflightMixin._starts_with_summary_prefix(wrapped)
    stripped = HandoffAndInflightMixin._strip_summary_prefix(wrapped)
    assert stripped.strip() == body.strip()


@given(
    n_pairs=st.integers(min_value=0, max_value=6),
    orphan_tools=st.integers(min_value=0, max_value=4),
)
def test_sanitize_tool_pairs_leaves_no_orphan_tool_results(n_pairs: int, orphan_tools: int):
    msgs: list[dict] = [{"role": "user", "content": "start"}]
    for j in range(orphan_tools):
        msgs.append({"role": "tool", "tool_call_id": f"orphan_{j}", "content": "stale"})
    for i in range(n_pairs):
        msgs.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": f"tc_{i}", "type": "function", "function": {"name": "read", "arguments": "{}"}}],
            }
        )
        msgs.append({"role": "tool", "tool_call_id": f"tc_{i}", "content": f"res_{i}"})
    msgs.append({"role": "assistant", "content": "done"})

    c = ContextCompressor(model="test/model", config_context_length=32_000, protect_first_n=1, protect_last_n=2)
    cleaned = c._sanitize_tool_pairs(msgs)
    declared = {
        tc["id"]
        for m in cleaned
        if m.get("role") == "assistant"
        for tc in (m.get("tool_calls") or [])
    }
    for m in cleaned:
        if m.get("role") == "tool":
            assert m.get("tool_call_id") in declared


@given(
    n_turns=st.integers(min_value=2, max_value=14),
    tail_budget=st.integers(min_value=200, max_value=4000),
)
def test_find_tail_cut_by_tokens_always_in_bounds(n_turns: int, tail_budget: int):
    c = ContextCompressor(model="test/model", config_context_length=32_000, protect_first_n=1, protect_last_n=2)
    c._tail_token_budget = tail_budget
    msgs: list[dict] = []
    for i in range(n_turns):
        msgs.append({"role": "user", "content": f"question {i} " + ("word " * 20)})
        msgs.append({"role": "assistant", "content": f"answer {i} " + ("reply " * 20)})
    cut = c._find_tail_cut_by_tokens(msgs, 1)
    assert 1 <= cut <= len(msgs)


@given(
    tool_id=st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789_-", min_size=1, max_size=24),
)
def test_tool_call_id_variants_returns_set_of_strings(tool_id: str):
    variants = HandoffAndInflightMixin._tool_call_id_variants({"id": tool_id})
    assert isinstance(variants, set)
    assert tool_id in variants
