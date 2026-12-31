"""Hypothesis property tests for ``agent.compaction.stubs`` (no mocks)."""

from __future__ import annotations

import json
from typing import Any

from hypothesis import given, settings
from hypothesis import strategies as st

from agent.compaction.attempt import _LEAN_TAIL_KEEP_TOOL_ROUNDS, demote_stale_tail_tools
from agent.compaction.stubs import (
    _PRUNE_MIN_CHARS,
    _TOOL_RESULT_SUMMARIZERS,
    _extract_pruned_skill_names,
    _skill_pruned_marker,
    _summarize_tool_result,
    with_persisted_output_path,
)
from tools.results import _build_persisted_message

SPILLED_PATH = "/tmp/hermes-spillover/parts.txt"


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


# --- persisted tool output (spillover): the shared summary boundary keeps the path -------------------

def _spilled_result(preview_lines: int = 2) -> str:
    """A tool result the way ``tools.results.maybe_persist_tool_result`` leaves it after spillover
    (the exact ``<persisted-output>`` block shape ``_build_persisted_message`` emits)."""
    preview = "\n".join(f"log line {i}" for i in range(preview_lines))
    return _build_persisted_message(preview, has_more=True, original_size=250_000, file_path=SPILLED_PATH)


def test_terminal_summary_of_spilled_result_keeps_path_within_prune_bound():
    out = _summarize_tool_result("terminal", json.dumps({"command": "make all"}), _spilled_result())
    assert f"Full output saved to: {SPILLED_PATH}" in out
    assert out.count("Full output saved to:") == 1
    assert len(out) < _PRUNE_MIN_CHARS  # the terminal stub's documented bound


def test_execute_code_summary_of_spilled_result_keeps_path():
    out = _summarize_tool_result("execute_code", json.dumps({"code": "print(1)"}), _spilled_result())
    assert f"Full output saved to: {SPILLED_PATH}" in out
    assert out.count("Full output saved to:") == 1


def test_generic_tool_summary_of_spilled_result_keeps_path():
    # A tool with no dedicated renderer: the generic fallback must not drop the spillover pointer.
    out = _summarize_tool_result("web_fetch_exotic", json.dumps({"url": "https://example.com"}), _spilled_result())
    assert out.startswith("[web_fetch_exotic]")
    assert f"Full output saved to: {SPILLED_PATH}" in out


def test_repeated_pruning_keeps_exactly_one_path_reference():
    content = _spilled_result()
    first = _summarize_tool_result("terminal", json.dumps({"command": "make all"}), content)
    second = _summarize_tool_result("terminal", json.dumps({"command": "make all"}), content)
    assert second == first and second.count(f"Full output saved to: {SPILLED_PATH}") == 1
    # Re-summarising a summary that already carries the line never duplicates it.
    again = with_persisted_output_path(first, content)
    assert again == first
    # A later prune taking the stub itself for input finds no persisted block and appends nothing.
    stub_pass = _summarize_tool_result("terminal", json.dumps({"command": "make all"}), first)
    assert stub_pass.count("Full output saved to:") == 1


def test_lean_tail_demotion_keeps_the_persisted_path(monkeypatch):
    import tools.results as _tr

    monkeypatch.setattr(_tr, "_archive_backend", lambda: None)  # no archive side channel under test
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "run it"},
        {"role": "assistant", "content": "",
         "tool_calls": [{"id": "c0", "type": "function",
                         "function": {"name": "terminal", "arguments": json.dumps({"command": "make all"})}}]},
        {"role": "tool", "tool_call_id": "c0", "tool_name": "terminal", "content": _spilled_result(200)},
    ]
    for i in range(_LEAN_TAIL_KEEP_TOOL_ROUNDS):  # newer small rounds keep theirs; the spilled one is older
        messages += [
            {"role": "assistant", "content": "",
             "tool_calls": [{"id": f"c{i}", "type": "function",
                             "function": {"name": "terminal", "arguments": json.dumps({"command": f"step {i}"})}}]},
            {"role": "tool", "tool_call_id": f"c{i}", "tool_name": "terminal",
             "content": json.dumps({"output": "ok", "exit_code": 0})},
        ]
    demoted, count = demote_stale_tail_tools(messages, 0, "s1")
    assert count == 1
    body = demoted[2]["content"]
    assert isinstance(body, str)
    assert body.count(f"Full output saved to: {SPILLED_PATH}") == 1


def test_result_without_persisted_block_is_summarized_without_a_spurious_line():
    content = json.dumps({"output": "all good\n", "exit_code": 0, "error": None})
    for tool_name in ("terminal", "execute_code", "web_fetch_exotic"):
        out = _summarize_tool_result(tool_name, "{}", content)
        assert "Full output saved to:" not in out

