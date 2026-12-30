"""Tests for lossless ingest-time tool-output folding in make_tool_result_message."""
from __future__ import annotations

import json

from agent.tool_dispatch_helpers import fold_tool_result_at_ingest, make_tool_result_message


def test_terminal_json_and_bare_ansi_cr_osc8_and_repeat_folding():
    raw_output = "\n".join(
        [f"\x1b[32mCompiling\x1b[0m mod_{i}\r\x1b[32mCompiled\x1b[0m mod_{i}" for i in range(15)]
        + ["\x1b]8;;https://example.com\x1b\\linked text\x1b]8;;\x1b\\"]
        + ["\x1b[33mwarning: unused x\x1b[0m"] * 20
        + ["\x1b[32mPASS\x1b[0m tests/test_core.py"]
    )
    raw_json = json.dumps({"output": raw_output, "exit_code": 0})
    msg = make_tool_result_message("terminal", raw_json, "call_1")
    parsed = json.loads(msg["content"])
    out = parsed["output"]
    assert parsed["exit_code"] == 0
    assert "\x1b[" not in out
    assert "\r" not in out
    assert "Compiling mod_0" not in out
    assert "Compiled mod_0" in out
    assert "linked text" in out
    assert "PASS tests/test_core.py" in out
    assert "[19 identical lines omitted]" in out
    assert len(msg["content"]) < len(raw_json)


def test_mcp_json_columnar_folding_is_strictly_lossless_for_arrays_and_envelopes():
    rows = [
        {
            "id": 100 + i,
            "title": f"Item {i}",
            "state": "open" if i % 2 == 0 else "closed",
            "assignee": None if i == 0 else "alice",
            "html_url": f"https://example.com/issues/{i}",
        }
        for i in range(10)
    ]
    raw_env = json.dumps({"items": rows, "has_more": True}, indent=2)
    msg = make_tool_result_message("mcp__github__list_issues", raw_env, "call_2")
    assert "more" in msg["content"].lower() or "truncated" in msg["content"].lower()

    folded_env = json.loads(fold_tool_result_at_ingest("mcp__github__list_issues", raw_env))
    assert folded_env["has_more"] is True
    col = folded_env["items"]
    assert col["_columns"] == ["id", "title", "state", "assignee", "html_url"]
    reconstructed = [dict(zip(col["_columns"], r)) for r in col["_rows"]]
    assert reconstructed == rows
    assert len(json.dumps(folded_env)) < len(raw_env) * 0.55


def test_error_payloads_including_trailing_exit_code_are_untouched():
    traceback = "Traceback (most recent call last):\n" + ("  File 'a.py', line 1\n" * 20) + "ValueError: boom"
    assert fold_tool_result_at_ingest("terminal", traceback) == traceback

    nonzero_json = json.dumps({"output": "\x1b[31mFAIL\x1b[0m\n" * 50, "exit_code": 1})
    assert fold_tool_result_at_ingest("terminal", nonzero_json) == nonzero_json

    read_body = "\x1b[32mraw file with ansi\x1b[0m\n" * 20
    assert fold_tool_result_at_ingest("read_file", read_body) == read_body
