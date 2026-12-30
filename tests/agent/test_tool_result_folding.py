"""Tests for lossless ingest-time tool-output folding in make_tool_result_message."""
from __future__ import annotations

import json

from agent.tool_dispatch_helpers import make_tool_result_message
from agent.tool_result_folding import fold_tool_result_at_ingest


def test_terminal_ansi_cr_and_repeat_folding():
    raw = "\n".join(
        [f"\x1b[32mCompiling\x1b[0m mod_{i}\r\x1b[32mCompiled\x1b[0m mod_{i}" for i in range(15)]
        + ["\x1b[33mwarning: unused x\x1b[0m"] * 20
        + ["\x1b[32mPASS\x1b[0m tests/test_core.py"]
    )
    msg = make_tool_result_message("terminal", raw, "call_1")
    out = msg["content"]
    assert "\x1b[" not in out
    assert "\r" not in out
    assert "Compiled mod_14" in out
    assert "PASS tests/test_core.py" in out
    assert "[19 identical lines omitted]" in out
    assert len(out) < len(raw)


def test_mcp_json_columnar_folding_preserves_all_non_empty_fields():
    rows = [
        {
            "id": 100 + i,
            "title": f"Item {i}",
            "state": "open" if i % 2 == 0 else "closed",
            "milestone": None,
            "avatar_url": f"https://example.com/u/{i}",
            "notes": "",
        }
        for i in range(10)
    ]
    raw = json.dumps(rows, indent=2)
    folded = fold_tool_result_at_ingest("mcp__github__list_issues", raw)
    parsed = json.loads(folded)
    assert parsed["_columns"] == ["id", "title", "state"]
    assert len(parsed["_rows"]) == 10
    assert parsed["_rows"][7] == [107, "Item 7", "closed"]
    assert len(folded) < len(raw) * 0.4


def test_error_payloads_and_non_target_tools_are_untouched():
    traceback = "Traceback (most recent call last):\n" + ("  File 'a.py', line 1\n" * 20) + "ValueError: boom"
    assert fold_tool_result_at_ingest("terminal", traceback) == traceback

    nonzero_json = json.dumps({"exit_code": 1, "output": "\x1b[31mFAIL\x1b[0m\n" * 30})
    assert fold_tool_result_at_ingest("terminal", nonzero_json) == nonzero_json

    read_body = "\x1b[32mraw file with ansi\x1b[0m\n" * 20
    assert fold_tool_result_at_ingest("read_file", read_body) == read_body
