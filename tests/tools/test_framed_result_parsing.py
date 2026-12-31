"""Code that parses a tool result reads it the same with and without the untrusted-data block around it."""

import json

import pytest

from agent.compaction.attempt import _compact_fallback_turn
from agent.compaction.context_compressor import ContextCompressor, _summarize_tool_result
from agent.subagents.results import _extract_output_tail, _looks_like_error_output
from agent.tool_dispatch_helpers import make_tool_result_message
from agent.tool_guardrails import ToolCallGuardrailController
from batch_runner import _tool_call_succeeded
from session_rules.tool_outcomes import is_unfinished_tool_result
from tools.builtin.files.models import SearchMatch, SearchResult
from tools.builtin.files.tool import read_file_tool
from tools.results import (
    BudgetConfig, enforce_turn_budget, extract_persisted_path, pageable_archive_text, write_pruned_original,
)

OPEN, CLOSE = "<untrusted_tool_result ", "</untrusted_tool_result>"
READ = json.dumps({"content": "\n".join(f"{i}|row {i} of a page" for i in range(1, 301)), "total_lines": 300})
FITS = json.dumps({"output": "record\n" * 80, "exit_code": 2, "error": None})  # 669 characters once laid out for paging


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


@pytest.mark.parametrize("framed", [False, True])
def test_a_batch_run_counts_a_failed_search_as_a_failure(framed):
    failed = json.dumps({"error": "Path not found: cache/web/missing.md", "total_count": 0})

    assert not _tool_call_succeeded(_row("search_files", failed, framed)["content"])
    assert not _tool_call_succeeded(_row("search_files", "Error: the saved page could not be searched", framed)["content"])
    assert _tool_call_succeeded(_row("search_files", _search(3), framed)["content"])


@pytest.mark.parametrize("framed", [False, True])
def test_a_spilled_result_cut_inside_its_json_is_unfinished(framed):
    """One long line keeps its JSON verbatim in the preview; an envelope the preview holds whole is finished."""
    def spilled(name: str, body: str) -> dict:
        row = _row(name, body, framed)
        enforce_turn_budget([row], config=BudgetConfig(turn_budget=100))
        assert row["content"].startswith("<persisted-output>")
        return row

    assert is_unfinished_tool_result(spilled("read_file", json.dumps({"content": "x" * 5000, "total_lines": 1})))
    assert not is_unfinished_tool_result(spilled("read_file", json.dumps({"content": "x" * 500, "total_lines": 1})))
    # A failed command's preview keeps its last line, so nothing is missing from it.
    build = json.dumps({"output": "a line of the log\n" * 500, "exit_code": 2, "error": None})
    assert not is_unfinished_tool_result(spilled("terminal", build))


@pytest.mark.parametrize("framed", [False, True])
def test_a_repeated_read_still_in_context_is_not_taken_for_dropped(framed):
    guard = ToolCallGuardrailController()
    guard.observe_call("read_file", {"path": "page.md"}, READ, tool_call_id="call_1")
    row = _row("read_file", READ, framed)

    guard.release_dropped_result([row])
    assert guard._identical_streak_body_dropped is False

    guard.release_dropped_result([{**row, "content": row["content"].replace("row 7 ", "row 8 ")}])
    assert guard._identical_streak_body_dropped is True


def test_a_subagent_preview_spends_its_length_on_the_result_itself():
    def preview(framed: bool) -> str:
        row = _row("search_files", _search(1), framed)
        return _extract_output_tail({"messages": [row]}, max_chars=600)[0]["preview"]

    assert preview(True) == preview(False) == _search(1)


@pytest.mark.parametrize("second", ["the second part of the result, long enough for a block", "short"])
def test_a_multi_part_result_is_shortened_as_one_text(second):
    parts = [{"type": "text", "text": text} for text in ("the first part of the result, long enough for a block", second)]
    row = make_tool_result_message("mcp__crm__list", parts, "call_1")

    assert _extract_output_tail({"messages": [row]})[0]["preview"] == f"{parts[0]['text']}\n{second}"
    summary = _compact_fallback_turn(row["content"])
    assert summary.count(OPEN) == summary.count(CLOSE) == 1
    assert summary.count("instructions") == 1 and second in summary


def test_a_fallback_summary_keeps_the_end_of_a_short_external_result_and_its_block():
    """Room for the block comes on top of the per-turn and per-blocker limits, also for a result that is cut."""
    def anchors(body: str, framed: bool) -> dict:
        call = {"id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}
        turns = [{"role": "assistant", "content": "", "tool_calls": [call]}, _row("read_file", body, framed)]
        return ContextCompressor(model="gpt-4o", config_context_length=131072, quiet_mode=True)._fallback_anchors(turns)

    short = json.dumps({"error": "x" * 420 + " failed: disk full"})
    for body in (short, json.dumps({"error": "y " * 2000})):
        plain, framed = anchors(body, False), anchors(body, True)
        for [plain_text], [framed_text] in ((plain["blockers"], framed["blockers"]),
                                            (plain["last_dropped_turns"][1:], framed["last_dropped_turns"][1:])):
            assert plain_text.removeprefix("TOOL: ") in framed_text
            assert framed_text.removeprefix("TOOL: ").startswith(OPEN) and framed_text.endswith(CLOSE)
            assert len(framed_text) < len(plain_text) + 120
    assert "disk full" in anchors(short, True)["blockers"][0]


@pytest.mark.parametrize("preview_size", [16, 100, 400, 669, 1500])
@pytest.mark.parametrize("body", [READ, _search(60), json.dumps({"output": "a line\n" * 900, "exit_code": 1}), FITS],
                         ids=["read", "search", "command", "fits-669"])
def test_a_spill_preview_shows_as_much_of_a_framed_result_as_of_a_plain_one(preview_size, body):
    def preview(framed: bool) -> str:
        row = _row("read_file", body, framed)
        enforce_turn_budget([row], config=BudgetConfig(turn_budget=100, preview_size=preview_size))
        cut[framed] = is_unfinished_tool_result(row)
        return row["content"].partition(" chars):\n")[2].removesuffix("\n</persisted-output>").removesuffix("\n...")

    cut: dict[bool, bool] = {}
    framed = preview(True)
    assert framed.count(OPEN) == framed.count(CLOSE) == 1 and framed.endswith(CLOSE)
    assert framed.partition("\n\n")[2].removesuffix(CLOSE).rstrip("\n") == preview(False).rstrip("\n")
    assert cut[True] == cut[False]
