"""Ingest-time tool-output folding, driven through the real producers: the MCP result renderer, the terminal tool."""
from __future__ import annotations

import json
import shlex
import sys

import pytest
from mcp import types

from agent.tool_dispatch_helpers import (
    _UPSTREAM_ELISION_NOTICE,
    fold_tool_result_at_ingest,
    make_tool_result_message,
    untrusted_bridge_entry,
)
from tools.mcp.handlers import _render_call_tool_result
from tools.terminal_tool import terminal_tool

MCP_TOOL = "mcp__github__list_issues"
ROWS = [
    {"id": 100 + i, "title": f"Item {i}", "price": 10.5, "labels": [], "assignee": None if i % 2 else "alice",
     "html_url": f"https://example.com/issues/{i}", "note": ""}
    for i in range(30)
]


def _handler_json(text: str | None, structured=None, *, is_error: bool = False) -> str:
    content = [types.TextContent(type="text", text=text)] if text else []
    return _render_call_tool_result(
        types.CallToolResult(content=content, structuredContent=structured, isError=is_error), "github", for_model=True)


def _shown(content: str, name: str = MCP_TOOL, **kwargs) -> str:
    """What the model reads of a result: the row's content without the untrusted-data wrapper."""
    body = make_tool_result_message(name, content, "call_1", **kwargs)["content"]
    return body.split("\n\n", 1)[1].removesuffix("\n</untrusted_tool_result>")


def _unfold(value):
    if isinstance(value, dict):
        if value.keys() == {"_columns", "_rows"}:
            return [dict(zip(value["_columns"], row, strict=True)) for row in value["_rows"]]
        return {key: _unfold(item) for key, item in value.items()}
    return value


def _run(output: str, exit_code: int = 0) -> str:
    """The real terminal tool's result for a command that prints exactly *output*."""
    script = f"import sys; sys.stdout.buffer.write({output.encode()!r}); sys.stdout.flush(); sys.exit({exit_code})"
    return terminal_tool(f"{shlex.quote(sys.executable)} -c {shlex.quote(script)}")


@pytest.mark.parametrize("text, structured", [
    (json.dumps(ROWS), None),
    (json.dumps({"items": ROWS, "total": 30}, indent=2), None),
    (json.dumps(ROWS), {"result": ROWS}),
    (json.dumps({"items": ROWS}), {"items": ROWS}),
    ("Found 30 issues", {"items": ROWS}),
    (None, {"items": ROWS}),
    (None, {"data": {"issues": ROWS}}),
], ids=["array text", "object text", "sdk-wrapped list", "dual emit", "prose + structured", "structured only", "nested"])
def test_every_shape_the_mcp_handler_emits_folds_without_loss(text, structured):
    raw = _handler_json(text, structured)
    shown = _shown(raw)
    before, after = json.loads(raw), json.loads(shown)
    assert "_columns" in shown and len(shown) < len(raw) * 0.75
    assert after.keys() == before.keys()
    if text and text[0] in "[{":  # JSON text stays a string in ``result``
        before["result"], after["result"] = json.loads(before["result"]), json.loads(after["result"])
    assert _unfold({key: _unfold(value) for key, value in after.items()}) == before


def test_mcp_result_called_through_the_bridge_folds():
    raw = _handler_json(json.dumps(ROWS))
    source = untrusted_bridge_entry("tool_call", {"calls": [{"name": MCP_TOOL, "arguments": {}}]})
    shown = _shown(raw, "tool_call", untrusted_source=source)
    assert _unfold(json.loads(json.loads(shown)["result"])) == ROWS
    assert len(shown) < len(raw)


def test_text_part_of_an_image_bearing_mcp_result_folds_and_keeps_what_follows_the_json():
    raw = _handler_json(json.dumps(ROWS) + "\nMEDIA:/tmp/shot.png")
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}
    text, kept = make_tool_result_message(MCP_TOOL, [{"type": "text", "text": raw}, image], "call_1")["content"]
    assert "_columns" in text["text"] and "MEDIA:/tmp/shot.png" in text["text"]
    assert kept == image


@pytest.mark.parametrize("rows, extra", [
    ([{**row, "has_more": True} for row in ROWS], {}),
    (ROWS, {"has_more": True}),
    (ROWS, {"note": "... 50 more items"}),
], ids=["row flag", "top flag", "marker text"])
@pytest.mark.parametrize("as_text", [True, False])
def test_a_folded_partial_listing_still_says_it_is_incomplete(rows, extra, as_text):
    payload = {"items": rows, **extra}
    shown = _shown(_handler_json(json.dumps(payload)) if as_text else _handler_json(None, payload))
    assert "_columns" in shown
    assert shown.endswith(_UPSTREAM_ELISION_NOTICE) and shown.count(_UPSTREAM_ELISION_NOTICE) == 1


def test_text_appended_after_the_envelope_survives_folding():
    hint = "\n\n[Subdirectory context: src/AGENTS.md]\n{not json"
    mcp = _shown(_handler_json(json.dumps(ROWS)) + hint)
    assert "_columns" in mcp and mcp.endswith(hint)
    terminal = fold_tool_result_at_ingest("terminal", _run("warning: unused x\n" * 40) + hint)
    assert "identical lines omitted" in terminal and terminal.endswith(hint)


@pytest.mark.parametrize("raw", [
    _handler_json(json.dumps(ROWS), is_error=True),
    _handler_json(json.dumps({"error": "partial failure", "items": ROWS})),
    _handler_json(None, {"isError": True, "items": ROWS}),
    json.dumps({"error": "partial failure", "result": json.dumps(ROWS)}),
    _handler_json(json.dumps([*ROWS, {"id": 1}])),
    _handler_json(json.dumps([*ROWS, {**ROWS[0], "extra": None}])),
    _handler_json(json.dumps(ROWS).replace("10.5", "0.12345678901234567890123")),
    _handler_json(json.dumps(ROWS).replace('"note": ""', '"note": "", "note": "x"')),
    _handler_json(json.dumps(ROWS).replace('"note": ""', '"note": "\\ud83d"')),
    _handler_json("plain prose. " * 60),
], ids=["failed call", "error in text", "error in structured", "error beside text",
        "missing key", "extra key", "long decimal", "duplicate key", "lone surrogate", "prose"])
def test_mcp_results_that_cannot_fold_losslessly_are_unchanged(raw):
    assert _shown(raw) == raw


@pytest.mark.parametrize("output, kept", [
    ("".join(f"test_case_{i} FAILED expected 3 got 4\r\r\n" for i in range(12)),
     [f"test_case_{i} FAILED" for i in range(12)]),
    ("\r".join(f"record {i} value {i * 7}" for i in range(40)), [f"record {i} value {i * 7}" for i in range(40)]),
    ("".join(f"id{i},name{i}\r\n" for i in range(40)), [f"id{i},name{i}" for i in range(40)]),
], ids=["CR CR LF lines", "CR-separated records", "CRLF lines"])
def test_carriage_returns_never_cost_terminal_output(output, kept):
    raw = _run(output)
    shown = make_tool_result_message("terminal", raw, "call_1")["content"]
    assert shown == raw
    assert all(text in json.loads(shown)["output"] for text in kept)


def test_repeated_terminal_lines_fold_to_a_count():
    raw = _run("start\n" + "\x1b[33mwarning: unused x\x1b[0m\n" * 20 + "}\n}\n}\n" + "PASS tests/test_core.py\n" * 2)
    shown = make_tool_result_message("terminal", raw, "call_1")["content"]
    assert json.loads(shown) == {**json.loads(raw), "output": "\n".join([
        "start", "warning: unused x", "... [19 identical lines omitted]", "}", "}", "}",
        "PASS tests/test_core.py", "PASS tests/test_core.py"])}


def test_escape_codes_in_raw_terminal_text_never_take_output_with_them():
    raw = ("\x1b[?25l\x1b]8;;https://example.com\x1b\\linked text\x1b]8;;\x1b\\\nimportant line\n\x1b]0;title\x07"
           + "\n".join(f"\x1b[32mok\x1b[0m {i}" for i in range(30)))
    assert fold_tool_result_at_ingest("terminal", raw) == "\n".join(
        ["linked text", "important line", *(f"ok {i}" for i in range(30))])


def test_failures_previews_and_other_tools_are_unchanged():
    failed = _run("FAIL\n" * 100, exit_code=1)
    assert json.loads(failed)["exit_code"] == 1
    traceback = "Traceback (most recent call last):\n" + "\x1b[31m  File 'a.py', line 1\x1b[0m\n" * 20 + "ValueError: boom"
    preview = "<persisted-output>\n" + "\x1b[31msame line\x1b[0m\n" * 40
    for name, content in [("terminal", failed), ("terminal", traceback), ("terminal", preview),
                          ("read_file", "\x1b[32mraw file with ansi\x1b[0m\n" * 20)]:
        assert fold_tool_result_at_ingest(name, content) == content
