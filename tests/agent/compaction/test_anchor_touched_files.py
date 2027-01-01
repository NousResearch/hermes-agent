"""Files the compacted tool calls read or edited survive in the Anchor Index, exact.

The ``files`` category regex-harvests message text, so a file named only as a tool call's ``path`` argument
(a ``read_file``/``write_file``/``patch`` target never echoed in prose or in a result) never reached it, nor did
any extension outside the regex's list. The ``touched`` category lists those paths from the arguments themselves
(``tool_call_paths``), most recent first, and carries across compactions like every other category.
"""

from __future__ import annotations

import json
from unittest.mock import patch

from agent.compaction.anchors import _LEAN_ANCHOR_HEADING, anchor_index_entries, build_anchor_index
from agent.compaction.context_compressor import ContextCompressor
from agent.compaction.skills import _build_anchor_index


def _call(name: str, call_id: str = "c1", **arguments) -> dict:
    return {"role": "assistant", "content": "", "tool_calls": [
        {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}]}


def _result(call_id: str = "c1") -> dict:
    return {"role": "tool", "tool_call_id": call_id, "content": "1|ok"}


def _lean_compressor() -> ContextCompressor:
    with patch("agent.compaction.context_compressor.get_model_context_length", return_value=100_000):
        compressor = ContextCompressor(model="test/model", quiet_mode=True, tail_mode="lean")
    compressor._session_id = "sess-touched"
    return compressor


def test_touched_lists_paths_the_files_regex_cannot_see():
    turns = [
        _call("read_file", "c1", path="apps/games/hello/main.blood"), _result("c1"),
        _call("patch", "c2", path="guide/concurrency.md", old_string="a", new_string="b"), _result("c2"),
    ]
    index = _build_anchor_index(turns)
    assert "touched: guide/concurrency.md, apps/games/hello/main.blood" in index
    assert "files:" not in index  # neither path appears in any message text the regex harvests


def test_touched_is_most_recent_first_and_deduped():
    from agent.compaction.anchors import tool_call_paths

    turns = [
        _call("write_file", "c1", path="a.py", content="x"), _call("read_file", "c2", path="b.py"),
        _call("write_file", "c3", path="a.py", content="y"),
    ]
    assert tool_call_paths(turns) == ["b.py", "a.py"]  # one entry per path, ordered by its last touch
    assert "touched: a.py, b.py" in _build_anchor_index(turns)  # the index renders the latest touch first


def test_touched_carries_into_the_next_index():
    from agent.compaction.anchors import _TOUCHED_LABEL

    # ``tool_call_paths`` orders by last touch (oldest last-touch first); the index renders that reversed and
    # keeps the order when the next compaction carries the entries.
    entries = anchor_index_entries(build_anchor_index("", touched=["a.py", "b.py"]))
    assert [(e.label, e.value) for e in entries] == [(_TOUCHED_LABEL, "b.py"), (_TOUCHED_LABEL, "a.py")]
    second = build_anchor_index("", carried=entries, touched=["c.py"])
    assert "touched: c.py, b.py, a.py" in second


def test_only_explicit_path_arguments_are_touched():
    from agent.compaction.anchors import tool_call_paths

    turns = [
        _call("terminal", "c1", command="ls apps/x.py"),  # a command that mentions a path is not a path argument
        _call("read_file", "c2", path="https://example.invalid/y.py"),  # a URL
        _call("write_file", "c3", path=" ", content="x"),  # blank
        _call("read_file", "c4", path=42),  # not a string
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c5", "type": "function", "function": {"name": "read_file", "arguments": "["}}]},
        {"role": "tool", "tool_call_id": "c6", "content": "", "tool_calls": [
            {"function": {"name": "write_file", "arguments": json.dumps({"path": "not-assistant.py"})}}]},
    ]
    assert tool_call_paths(turns) == []


def test_finished_summary_lists_touched_files_in_lean_mode():
    compressor = _lean_compressor()
    turns = [_call("write_file", "c1", path="apps/games/hello/main.blood", content="x"), _result("c1")]
    summary = compressor._finished_summary("## Goal\nShip it.", turns, 2_000, [])
    assert _LEAN_ANCHOR_HEADING in summary
    assert "touched: apps/games/hello/main.blood" in summary
