"""Hypothesis property tests for ``agent.compaction.row_kinds`` (no mocks)."""

from __future__ import annotations

from typing import Any

from hypothesis import given, settings
from hypothesis import strategies as st

from agent.compaction.row_kinds import RowKind, classify_row, is_real_user_message
from agent.compaction.conversation_compression import _is_real_user_message
from session_rules.turns import COMPRESSED_SUMMARY_METADATA_KEY

_NON_BLANK_TEXT = st.text(min_size=1, max_size=40).filter(lambda s: bool(s.strip()) and "<think" not in s.lower())
_WHITESPACE = st.text(alphabet=" \t\n\r", max_size=8)

_ANY_ROW = st.one_of(
    st.none(),
    st.integers(),
    st.text(max_size=30),
    st.fixed_dictionaries({"role": st.just("system"), "content": st.text(max_size=30)}),
    st.fixed_dictionaries({"role": st.just("tool"), "tool_call_id": st.text(max_size=12), "content": st.text(max_size=30)}),
    st.fixed_dictionaries({"role": st.just("user"), "content": st.one_of(
        st.none(), _WHITESPACE, _NON_BLANK_TEXT,
        st.lists(_NON_BLANK_TEXT, min_size=1, max_size=3),
        st.just([{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]),
    )}),
    st.fixed_dictionaries({
        "role": st.just("user"),
        "content": _NON_BLANK_TEXT,
        "_todo_snapshot_synthetic": st.just(True),
    }),
    st.fixed_dictionaries({
        "role": st.sampled_from(["user", "assistant"]),
        "content": _NON_BLANK_TEXT,
        COMPRESSED_SUMMARY_METADATA_KEY: st.just(True),
    }),
    st.fixed_dictionaries({
        "role": st.just("assistant"),
        "content": st.one_of(
            st.none(), _WHITESPACE, _NON_BLANK_TEXT,
            st.lists(_NON_BLANK_TEXT, min_size=1, max_size=3),
            st.just([{"type": "thinking", "text": "internal thought"}]),
            _NON_BLANK_TEXT.map(lambda s: f"<think>{s}</think>"),
        ),
        "tool_calls": st.one_of(st.just([]), st.just([{"id": "c1", "function": {"name": "read", "arguments": "{}"}}])),
    }),
    st.fixed_dictionaries({"role": st.just("developer"), "content": st.text(max_size=20)}),
)


@given(row=_ANY_ROW)
@settings(max_examples=250)
def test_classify_row_total_and_matches_conversation_compression(row: Any):
    kind = classify_row(row)
    assert isinstance(kind, RowKind)
    # Exact parity between row_kinds.is_real_user_message and conversation_compression._is_real_user_message.
    assert is_real_user_message(row) == _is_real_user_message(row)
    if kind in (RowKind.CONTEXT_SUMMARY, RowKind.SYNTHETIC_USER, RowKind.BLANK_USER, RowKind.SYSTEM, RowKind.TOOL_RESULT, RowKind.OTHER):
        assert not is_real_user_message(row)


@given(
    content=st.one_of(
        st.just([{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]),
        st.lists(_NON_BLANK_TEXT, min_size=1, max_size=3),
    )
)
def test_non_blank_multimodal_and_string_list_user_rows_are_user_real(content: Any):
    row = {"role": "user", "content": content}
    assert classify_row(row) is RowKind.USER_REAL


@given(
    thought=_NON_BLANK_TEXT,
    has_tools=st.booleans(),
)
def test_thinking_only_assistant_rows_never_classify_as_visible(thought: str, has_tools: bool):
    tool_calls = [{"id": "c1", "function": {"name": "read", "arguments": "{}"}}] if has_tools else []
    expected = RowKind.ASSISTANT_TOOL_CALL if has_tools else RowKind.ASSISTANT_EMPTY

    xml_row = {"role": "assistant", "content": f"<think>{thought}</think>", "tool_calls": tool_calls}
    part_row = {"role": "assistant", "content": [{"type": "thinking", "text": thought}], "tool_calls": tool_calls}
    assert classify_row(xml_row) is expected
    assert classify_row(part_row) is expected


@given(parts=st.lists(_NON_BLANK_TEXT, min_size=1, max_size=3))
def test_assistant_string_list_content_is_visible(parts: list[str]):
    assert classify_row({"role": "assistant", "content": parts}) is RowKind.ASSISTANT_VISIBLE


@given(quote=_NON_BLANK_TEXT)
def test_user_pasting_summary_marker_without_metadata_stays_user_real(quote: str):
    row = {"role": "user", "content": f"[CONTEXT COMPACTION — REFERENCE ONLY] {quote}"}
    assert classify_row(row) is RowKind.USER_REAL
    assert is_real_user_message(row) is True
