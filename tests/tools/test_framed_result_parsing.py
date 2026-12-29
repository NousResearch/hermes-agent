"""Code that parses a tool result reads it the same with and without the untrusted-data block around it."""

import json

import pytest

from agent.compaction.context_compressor import _summarize_tool_result
from agent.subagents.results import _looks_like_error_output
from agent.tool_dispatch_helpers import make_tool_result_message
from tools.builtin.files.models import SearchMatch, SearchResult
from tools.builtin.files.tool import read_file_tool
from tools.results import (
    BudgetConfig, enforce_turn_budget, extract_persisted_path, pageable_archive_text, write_pruned_original,
)

OPEN, CLOSE = "<untrusted_tool_result ", "</untrusted_tool_result>"
READ = json.dumps({"content": "\n".join(f"{i}|row {i} of a page" for i in range(1, 301)), "total_lines": 300})


def _row(name: str, body: str, framed: bool) -> dict:
    row = make_tool_result_message(name, body, "call_1", untrusted_source="web_extract" if framed else None)
    assert row["content"].startswith(OPEN) is framed
    return row


def _search(matches: int) -> str:
    result = SearchResult(matches=[SearchMatch("page.md", i, "needle " * 30) for i in range(matches)],
                          total_count=61, truncated=True)
    return json.dumps(result.to_dict(densify=True))


@pytest.mark.parametrize("framed", [False, True])
@pytest.mark.parametrize("matches", [3, 60])  # as a list of matches, and as one text block
@pytest.mark.parametrize("spilled", [False, True])
def test_a_compacted_search_keeps_its_count_and_truncation(framed, matches, spilled):
    row = _row("search_files", _search(matches), framed)
    if spilled:
        enforce_turn_budget([row], config=BudgetConfig(turn_budget=100, preview_size=1000))
        assert row["content"].startswith("<persisted-output>")
        assert (OPEN in row["content"], CLOSE in row["content"]) == (framed, framed)  # the preview stays marked
    assert _summarize_tool_result("search_files", "{}", row["content"]).endswith("at least 61 matches (truncated)")


def test_a_framed_read_over_the_turn_budget_is_saved_line_by_line():
    row = _row("read_file", READ, True)
    enforce_turn_budget([row], config=BudgetConfig(turn_budget=100))
    with open(extract_persisted_path(row["content"]), encoding="utf-8") as saved:
        text = saved.read()

    assert "\n150|row 150 of a page\n" in text
    assert text.startswith(OPEN) and text.endswith(CLOSE)


def test_a_pruned_framed_read_pages_line_by_line(monkeypatch):
    monkeypatch.setenv("TERMINAL_ENV", "local")
    path, _ = write_pruned_original(_row("read_file", READ, True)["content"], "s1", "read_file", "call_1")
    page = json.loads(read_file_tool(path, task_id="framed-archive"))

    assert "|150|row 150 of a page\n" in page["content"]
    assert OPEN in page["content"] and CLOSE in page["content"]


@pytest.mark.parametrize("body", [
    json.dumps({"result": "first line of it\nsecond line", "_meta": {"cursor": 1}}),
    json.dumps([{"id": i} for i in range(20)])])
def test_a_framed_archive_pages_like_a_plain_one_inside_its_block(body):
    framed, _ = pageable_archive_text(_row("mcp__crm__list", body, True)["content"], "a.txt", 2000)
    plain, _ = pageable_archive_text(body, "a.json", 2000)

    assert plain.count("\n") > 3 and plain in framed
    assert framed.startswith(OPEN) and framed.endswith(CLOSE)


def test_a_failed_x_search_counts_as_an_error_in_a_subagent_trace():
    failed = json.dumps({"success": False, "tool": "x_search", "error": "request timed out after 120 seconds"})
    answered = json.dumps({"success": True, "tool": "x_search", "answer": "error: is what the post says"})

    assert _looks_like_error_output(make_tool_result_message("x_search", failed, "call_1")["content"])
    assert not _looks_like_error_output(make_tool_result_message("x_search", answered, "call_1")["content"])
