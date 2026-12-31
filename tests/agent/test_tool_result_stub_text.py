"""Recovery stubs retain the details needed to decide whether to open the original."""

import json

from agent.compaction.context_compressor import _PRUNE_MIN_CHARS, _is_summary_stub, _summarize_tool_result


def _summary(name, args, body):
    return _summarize_tool_result(name, json.dumps(args), body)


def test_search_page_preserves_lower_bound():
    args = {"pattern": "needle", "path": "src"}
    result = {"total_count": 2, "matches": [{"content": "needle"}]}
    assert _summary("search_files", args, json.dumps(result)).endswith(" -> 2 matches")
    result.update(truncated=True, total_count_is_lower_bound=True)
    assert _summary("search_files", args, json.dumps(result)).endswith(" -> at least 2 matches (truncated)")


def test_search_count_survives_hints_and_spillover():
    from tools.builtin.files.models import SearchMatch, SearchResult
    from tools.results import _build_persisted_message, _pageable_text, generate_preview

    hint = '\n\n[Subdirectory context discovered: src/AGENTS.md]\n{"total_count": 99}'
    assert _summary("search_files", {}, '{"total_count": 1}' + hint).endswith(" -> 1 matches")
    result = SearchResult(matches=[SearchMatch("src/file", i, "needle" * 10) for i in range(1, 2001)],
                          total_count=2001, truncated=True)
    body = _pageable_text(json.dumps(result.to_dict(densify=True))).content
    preview, more = generate_preview(body)
    assert more
    stored = _build_persisted_message(preview, more, len(body), "results.txt")
    for content in (stored + hint, preview):
        assert _summary("search_files", {}, content).endswith(" -> at least 2001 matches (truncated)")
    assert _summary("search_files", {}, "unknown" + hint).endswith(" -> ? matches")


def test_search_collection_spills_keep_exact_and_bounded_counts():
    from agent.compaction.stubs import unread_excerpt_stub
    from tools.builtin.files.models import SearchResult
    from tools.results import maybe_persist_tool_result

    paths = [f"src/{'x' * 180}{i}" for i in range(600)]
    for result, expected in (
        (SearchResult(files=paths, total_count=600), " -> 600 matches"),
        (SearchResult(counts=dict.fromkeys(paths, 1), total_count=601, truncated=True),
         " -> at least 601 matches (truncated)"),
    ):
        body = maybe_persist_tool_result(json.dumps(result.to_dict()), "search_files", "search-page")
        assert body.startswith("<persisted-output>")
        summary = _summary("search_files", {}, body)
        assert summary.endswith(expected)
        assert unread_excerpt_stub("search_files", "{}", body).startswith(summary)


def test_non_search_large_text_with_total_count_still_unwraps():
    from tools.results import _pageable_text

    output = "\n".join(f"line {i}" for i in range(2000))
    page = _pageable_text(json.dumps({"total_count": 3, "matches": ["a"], "output": output}))
    assert page.content.count("\n") >= 2000 and not page.preview_lead
    assert "line 1999" in page.content and '"text_field": "output"' in page.content


def test_failing_terminal_uses_decoded_lines_and_last_nonempty_line():
    last = "FAILED tests/test_example.py::test_x - AssertionError"
    output = "\n".join([f"progress {i}" for i in range(37)] + [last]) + "\n"
    body = json.dumps({"output": output, "exit_code": 1})
    assert _summary("terminal", {"command": "pytest tests/test_example.py -q"}, body) == (
        "[terminal] ran `pytest tests/test_example.py -q` -> exit 1, 38 lines output | last: " + last)


def test_terminal_stub_stays_under_the_prune_floor():
    """A stub at or over the floor would be summarised again by a later pass and lose its exit code."""
    body = json.dumps({"output": "ERROR " + "y" * 300, "exit_code": 127})
    stub = _summary("terminal", {"command": "c" * 200}, body)
    assert len(stub) < _PRUNE_MIN_CHARS
    assert "-> exit 127, 1 line output | last: ERROR yyy" in stub


def test_refused_terminal_call_is_not_summarised_as_ran(tmp_path):
    """A call the terminal tool refused before execution stays "did not run" in both stubs, so the
    model never reads a compacted refusal as a command that ran and failed."""
    from agent.compaction.stubs import unread_excerpt_stub
    from tools.terminal_tool import terminal_tool

    marker = tmp_path / "receipt"
    args = {"command": f"printf OK > {marker}", "workdir": str(tmp_path / "missing")}
    body = terminal_tool(**args, task_id="refused-workdir-stub")
    assert not marker.exists()
    stub = _summary("terminal", args, body)
    assert stub.startswith("[terminal] did not run `printf OK > ")
    assert "| workdir " in stub and "exit" not in stub and len(stub) < _PRUNE_MIN_CHARS
    assert unread_excerpt_stub("terminal", json.dumps(args), body) == stub


def test_static_fallback_keeps_refusals_did_not_run(tmp_path):
    """The deterministic fallback must not turn a refusal into "ran": not when the refusal envelope is
    long enough to be elided, nor when an earlier prune already replaced it with its archived or unread
    stub. A real exit 126 (also as an unread excerpt) still reads ran, keeping only the stub's summary
    line, and an envelope that only quotes the markers in its output is parsed as output."""
    from agent.compaction.context_compressor import ContextCompressor
    from agent.compaction.stubs import unread_excerpt_stub
    from agent.message_metadata import mark_unread_excerpt
    from tools.results import ARCHIVE_POINTER_SEP
    from tools.terminal_tool import terminal_tool

    args = {"command": "printf OK > receipt", "workdir": str(tmp_path / ("x" * 220) / ("y" * 220) / "missing")}
    refused = terminal_tool(args["command"], workdir=args["workdir"], task_id="refused-long-workdir-fallback")
    assert len(refused) > 700  # past _FALLBACK_TURN_MAX_CHARS, so the old path parsed an elided envelope
    archived = _summary("terminal", args, refused) + ARCHIVE_POINTER_SEP + "~/.hermes/cache/pruned/t-1.txt"
    quoted = json.dumps({"output": f'{{"executed": false}}{ARCHIVE_POINTER_SEP}~/.hermes/cache/pruned/q.txt',
                         "exit_code": 0})
    ran_126 = json.dumps({"output": "\n".join(f"row {i}" for i in range(400)) + "\nEXCERPT-TAIL", "exit_code": 126})
    rows = [{"content": body} for body in (refused, archived, json.dumps({"output": "", "exit_code": 126}), quoted)]
    for body in (refused, ran_126):  # what the pressure pass leaves for an unread round (#137105)
        mark_unread_excerpt(row := {"content": unread_excerpt_stub("terminal", json.dumps(args), body)})
        rows.append(row)
    assert "EXCERPT-TAIL" in rows[-1]["content"]
    blocked = _summary("terminal", {"command": "printf first\nprintf second"}, json.dumps({"status": "blocked", "error": "locked skill"}))
    archived_block = blocked + ARCHIVE_POINTER_SEP + "~/.hermes/cache/pruned/t-2.txt"
    turns = []
    for i, row in enumerate(rows):
        call = {"id": f"t{i}", "type": "function", "function": {"name": "terminal", "arguments": json.dumps(args)}}
        turns += [{"role": "assistant", "content": "", "tool_calls": [call]}, {**row, "role": "tool", "tool_call_id": f"t{i}"}]
    compressor = ContextCompressor(model="gpt-4o", config_context_length=131072, quiet_mode=True)
    actions = [a for a in compressor._fallback_anchors(turns)["completed"] if "[terminal]" in a]
    blocked_actions = compressor._fallback_anchors([turns[0], {**turns[1], "content": archived_block}])["completed"]
    assert "printf first printf second` BLOCKED, not run" in blocked_actions[-1]
    assert [a.split("] ", 1)[1].split(" `")[0] for a in actions] == [
        "did not run", "did not run", "ran", "ran", "did not run", "ran"]
    assert "-> exit 126" in actions[2] and "-> exit 0" in actions[3]
    assert "-> exit 126, 401 lines output | last: EXCERPT-TAIL" in actions[5]
    assert "demoted unread" not in actions[5] and "row 1" not in actions[5] and len(actions[5]) < _PRUNE_MIN_CHARS


def test_delegate_batch_names_count_and_first_goal():
    tasks = [{"goal": "a" * 80}, {"goal": "second"}, {"goal": "third"}]
    stub = _summary("delegate_task", {"tasks": tasks}, "done")
    assert stub == "[delegate_task] 3 tasks, first: '" + "a" * 57 + "...' (4 chars result)"
    assert _is_summary_stub(stub)


def test_generic_mcp_stub_keeps_issue_number():
    stub = _summary("mcp_github_get_issue", {"owner": "org", "repo": "project", "issue_number": 123}, "done")
    assert stub == "[mcp_github_get_issue] owner=org repo=project issue_number=123 (4 chars result)"
    assert _is_summary_stub(stub)


def test_session_search_stub_names_each_shape():
    """The stub follows ``_dispatch``: browse, discover, read, scroll, and in-session search (#88042)."""
    browse = _summary("session_search", {}, "done")
    assert browse == "[session_search] mode=browse query='?' limit=10 (4 chars result)"
    discover = _summary("session_search", {"query": "retry semantics", "limit": 3}, "ok")
    assert discover == "[session_search] mode=discover query='retry semantics' limit=3 (2 chars result)"
    read = _summary("session_search", {"session_id": "sess-1", "limit": 4}, "body")
    assert read == "[session_search] mode=read query='?' session_id=sess-1 (4 chars result)"
    assert "limit=" not in read
    scroll = _summary(
        "session_search",
        {"query": "retry", "limit": 5, "session_id": "sess-1", "around_message_id": 42},
        "x" * 10,
    )
    assert scroll == (
        "[session_search] mode=scroll query='retry' session_id=sess-1 around_message_id=42 (10 chars result)"
    )
    assert "limit=" not in scroll
    search = _summary("session_search", {"query": "retry", "session_id": "sess-1"}, "ok")
    assert search == "[session_search] mode=search query='retry' limit=3 session_id=sess-1 (2 chars result)"
    assert _is_summary_stub(browse) and _is_summary_stub(search)


def test_session_search_stub_reports_the_clamped_limit():
    """Browse, discover, and search clamp limit to 1–10; a missing limit uses the tool default."""
    assert "limit=10" in _summary("session_search", {"query": "retry", "limit": 99}, "ok")
    assert "limit=1" in _summary("session_search", {"limit": 0}, "ok")
    assert "limit=10" in _summary("session_search", {"limit": "nope"}, "ok")
    assert "limit=3" in _summary("session_search", {"query": "retry"}, "ok")


def test_session_search_stub_keeps_the_failure_suffix():
    body = json.dumps({"error": "index unavailable"})
    stub = _summary("session_search", {"query": "voice"}, body)
    assert "mode=discover" in stub
    assert "query='voice'" in stub
    assert "FAILED: index unavailable" in stub
    assert _is_summary_stub(stub)


def test_session_search_stub_stays_under_the_summary_ceiling():
    """A pasted transcript in ``query`` must not push the stub past the 400-character recogniser."""
    from agent.compaction.context_compressor import ContextCompressor

    query = "HEAD\n" + ("q" * 2_000) + "\nTAIL"
    body = "y" * 5_000
    stub = _summary(
        "session_search",
        {"query": query, "session_id": "s" * 500, "around_message_id": 10**30},
        body,
    )
    assert len(stub) < 400
    assert "\n" not in stub
    assert "TAIL" not in stub and "y" * 100 not in stub
    assert "limit=" not in stub
    assert f"({len(body):,} chars result)" in stub
    assert _is_summary_stub(stub)

    messages = [{"role": "tool", "tool_call_id": "c1", "content": body}]
    calls = {0: ("session_search", json.dumps({"query": query}))}
    assert ContextCompressor._demote_tool_result_at(messages, 0, calls, _PRUNE_MIN_CHARS) is True
    assert messages[0]["content"] == _summary("session_search", {"query": query}, body)
    assert ContextCompressor._demote_tool_result_at(messages, 0, calls, _PRUNE_MIN_CHARS) is False


def test_generic_argument_preview_has_a_total_budget():
    args = {f"arg{i}": "v" * 80 for i in range(10)}
    stub = _summary("custom", args, "done")
    expected = (" arg0=" + "v" * 40 + " arg1=" + "v" * 40 + " arg2=" + "v" * 22)
    assert len(expected) == 120
    assert stub == "[custom]" + expected + " (4 chars result)"
    assert "\n" not in stub and len(stub) < 400
    assert _is_summary_stub(stub)
