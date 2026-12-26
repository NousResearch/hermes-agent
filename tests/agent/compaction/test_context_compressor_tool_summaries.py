"""Hypothesis property tests for ``agent.compaction.context_compressor_tool_summaries`` (no mocks)."""

from __future__ import annotations

import json
from typing import Any

from hypothesis import given, settings
from hypothesis import strategies as st

from agent.compaction.context_compressor_tool_summaries import (
    _PRUNE_MIN_CHARS,
    _TOOL_RESULT_SUMMARIZERS,
    _extract_pruned_skill_names,
    _skill_pruned_marker,
    _summarize_tool_result,
)

_TOOL_NAMES = st.one_of(
    st.sampled_from(sorted(_TOOL_RESULT_SUMMARIZERS)),
    st.text(min_size=1, max_size=24),
)
_JSON_LIKE = st.recursive(
    st.none() | st.booleans() | st.integers(-1000, 1000) | st.text(max_size=40),
    lambda children: st.lists(children, max_size=4) | st.dictionaries(st.text(max_size=12), children, max_size=4),
    max_leaves=8,
)


@given(
    tool_name=_TOOL_NAMES,
    tool_args=st.one_of(st.none(), st.text(max_size=80), _JSON_LIKE.map(json.dumps)),
    tool_content=st.one_of(st.none(), st.text(max_size=300), _JSON_LIKE.map(json.dumps)),
    disposition=st.one_of(st.none(), st.sampled_from(["ok", "failed", "refused", "timeout", "cancelled"])),
)
@settings(max_examples=300)
def test_summarize_tool_result_never_raises_and_returns_str(
    tool_name: str, tool_args: Any, tool_content: Any, disposition: str | None,
):
    out = _summarize_tool_result(tool_name, tool_args, tool_content, disposition)
    assert isinstance(out, str) and len(out) > 0
    assert out.startswith("[")


@given(
    answers=st.lists(st.text(min_size=1, max_size=120), min_size=1, max_size=4),
)
@settings(max_examples=150)
def test_clarify_summary_stays_below_prune_floor_and_utf8_safe(answers: list[str]):
    payload = json.dumps({
        "responses": [{"status": "answered", "user_response": answers}],
    })
    out = _summarize_tool_result("clarify", "{}", payload)
    assert len(out) < _PRUNE_MIN_CHARS
    out.encode("utf-8")


@given(
    names=st.lists(
        st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789-_", min_size=1, max_size=24),
        min_size=1,
        max_size=6,
        unique=True,
    )
)
def test_skill_pruned_marker_roundtrips_through_extractor(names: list[str]):
    body = "\n".join(_skill_pruned_marker(name) for name in names)
    assert _extract_pruned_skill_names(body) == names
