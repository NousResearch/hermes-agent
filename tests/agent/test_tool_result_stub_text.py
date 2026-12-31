"""Recovery stubs retain the details needed to decide whether to open the original."""

import hashlib
import json

from agent.compaction.context_compressor import (
    ContextCompressor, _PRUNE_MIN_CHARS, _is_summary_stub, _summarize_tool_result,
)
from agent.tool_dispatch_helpers import _maybe_append_elision_notice, _maybe_wrap_untrusted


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


def _payload_hash(text):
    return hashlib.md5(text.encode("utf-8"), usedforsecurity=False).hexdigest()[:12]


def test_generic_mcp_stub_keeps_issue_number():
    stub = _summary("mcp_github_get_issue", {"owner": "org", "repo": "project", "issue_number": 123}, "done")
    assert stub == (
        "[mcp_github_get_issue] owner=org repo=project issue_number=123 "
        f"hash={_payload_hash('done')} lines=1 (4 chars result)"
    )
    assert _is_summary_stub(stub)


def test_mcp_result_keeps_a_document_hash_through_the_wrapper():
    """The same document hashes the same with or without the untrusted wrapper (#88042)."""
    document = "HEADTOKEN\n" + ("x" * 20_000) + "\nTAILTOKEN"
    raw = json.dumps({"result": document})
    wrapped = _maybe_wrap_untrusted("mcp__vault__read", raw)
    assert wrapped.startswith("<untrusted_tool_result")
    stub = _summary("mcp__vault__read", {"path": "notes/a.md"}, wrapped)
    bare = _summary("mcp__vault__read", {"path": "notes/a.md"}, raw)
    other = _summary("mcp__vault__read", {"path": "notes/a.md"}, json.dumps({"result": document + "!"}))
    assert f"hash={_payload_hash(document)}" in stub
    assert f"hash={_payload_hash(document)}" in bare
    assert f"hash={_payload_hash(document + '!')}" in other
    assert "TAILTOKEN" not in stub and "HEADTOKEN" not in stub
    assert "untrusted_tool_result" not in stub
    assert len(stub) < 400 and "\n" not in stub
    assert _is_summary_stub(stub)

    messages = [{"role": "tool", "tool_call_id": "c1", "content": wrapped}]
    calls = {0: ("mcp__vault__read", json.dumps({"path": "notes/a.md"}))}
    assert ContextCompressor._demote_tool_result_at(messages, 0, calls, _PRUNE_MIN_CHARS) is True
    assert messages[0]["content"] == stub
    assert ContextCompressor._demote_tool_result_at(messages, 0, calls, _PRUNE_MIN_CHARS) is False


def test_wrapped_mcp_failure_keeps_the_verdict_without_the_reason():
    """A wrapped MCP error stays FAILED, and the external reason stays out of the stub."""
    reason = "vault unavailable: timeout"
    wrapped = _maybe_wrap_untrusted("mcp__vault__read", json.dumps({"error": reason}))
    assert wrapped.startswith("<untrusted_tool_result")
    stub = _summary("mcp__vault__read", {"path": "notes/missing.md"}, wrapped)
    assert stub.endswith(" FAILED")
    assert reason not in stub
    assert "FAILED:" not in stub
    assert _is_summary_stub(stub)


def test_mcp_fingerprint_includes_distinct_structured_content():
    """Same text with different structuredContent is a different stored result."""
    text = "row summary"
    left = json.dumps({"result": text, "structuredContent": {"rows": [1, 2]}})
    right = json.dumps({"result": text, "structuredContent": {"rows": [9]}})
    same = json.dumps({"result": text, "structuredContent": {"rows": [1, 2]}, "_meta": {"page": 2}})
    left_stub = _summary("mcp__vault__read", {}, left)
    right_stub = _summary("mcp__vault__read", {}, right)
    same_stub = _summary("mcp__vault__read", {}, same)
    assert left_stub != right_stub
    assert left_stub.split(" hash=", 1)[1].split(" ", 1)[0] == same_stub.split(" hash=", 1)[1].split(" ", 1)[0]
    assert text not in left_stub


def test_mcp_hash_and_verdict_ignore_notes_appended_after_the_payload():
    """The elision notice and subdirectory hints are host text, not part of the document."""
    document = "row\n" * 400
    paged = json.dumps({"result": document, "_meta": {"has_more": True}})
    noted = _maybe_append_elision_notice(paged)
    assert noted != paged and "hermes note" in noted
    plain = json.dumps({"result": document})
    hinted = plain + "\n\n[Subdirectory context discovered: notes/AGENTS.md]\nnotes"
    for raw in (noted, hinted):
        stub = _summary("mcp__vault__read", {}, _maybe_wrap_untrusted("mcp__vault__read", raw))
        assert f"hash={_payload_hash(document)} lines=401 " in stub

    failed = json.dumps({"error": "boom"}) + "\n\n[Subdirectory context discovered: notes/AGENTS.md]\nnotes"
    wrapped = _maybe_wrap_untrusted("mcp__vault__read", failed)
    assert wrapped.startswith("<untrusted_tool_result")
    stub = _summary("mcp__vault__read", {}, wrapped)
    assert stub.endswith(" FAILED")
    assert "boom" not in stub
    assert "FAILED:" not in stub


def test_generic_argument_preview_has_a_total_budget():
    args = {f"arg{i}": "v" * 80 for i in range(10)}
    stub = _summary("custom", args, "done")
    expected = (" arg0=" + "v" * 40 + " arg1=" + "v" * 40 + " arg2=" + "v" * 22)
    assert len(expected) == 120
    assert stub == "[custom]" + expected + " (4 chars result)"
    assert "\n" not in stub and len(stub) < 400
    assert _is_summary_stub(stub)
