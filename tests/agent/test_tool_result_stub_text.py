"""Recovery stubs retain the details needed to decide whether to open the original."""

import hashlib
import json

from agent.context_compressor import (
    ContextCompressor, _PRUNE_MIN_CHARS, _is_summary_stub, _summarize_tool_result,
)
from agent.tool_dispatch_helpers import _maybe_append_elision_notice, _maybe_wrap_untrusted


def _summary(name, args, body):
    return _summarize_tool_result(name, json.dumps(args), body)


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
    from agent.context_compressor_prune import unread_excerpt_stub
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
    from agent.context_compressor import ContextCompressor
    from agent.context_compressor_prune import unread_excerpt_stub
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


def _payload_hash(text: str) -> str:
    return hashlib.md5(text.encode("utf-8"), usedforsecurity=False).hexdigest()[:12]


def test_generic_mcp_stub_keeps_issue_number():
    """A normal MCP result keeps the call's arguments and a stable payload hash (#88042)."""
    body = "done"
    stub = _summary("mcp_github_get_issue", {"owner": "org", "repo": "project", "issue_number": 123}, body)
    assert stub == (
        "[mcp_github_get_issue] owner=org repo=project issue_number=123 "
        f"hash={_payload_hash(body)} lines=1 ({len(body)} chars result)"
    )
    assert "\n" not in stub
    assert _is_summary_stub(stub)


def test_normal_mcp_result_stays_inline_until_it_is_pruned():
    """Under the prune floor the body is untouched. Summarising it still names the document, not only a byte count."""
    document = "short note"
    raw = json.dumps({"result": document})
    messages = [{"role": "tool", "tool_call_id": "c1", "content": raw}]
    changed = ContextCompressor._demote_tool_result_at(
        messages, 0, {"c1": ("mcp__vault__read", json.dumps({"path": "notes/a.md"}))}, _PRUNE_MIN_CHARS,
    )
    assert changed is False
    assert messages[0]["content"] == raw

    stub = _summary("mcp__vault__read", {"path": "notes/a.md"}, raw)
    assert f"hash={_payload_hash(document)}" in stub
    assert "path=notes/a.md" in stub
    assert f"({len(raw)} chars result)" in stub
    assert document not in stub
    assert _is_summary_stub(stub)


def test_oversized_mcp_result_compresses_to_a_bounded_hash_stub():
    """A document-sized MCP result becomes a stub the next prune pass will not summarise again.

    The body is not copied into the stub (it was wrapped as untrusted data). The hash is of the
    document, so the same body matches with or without that wrapper, and a different body does not.
    """
    document = "HEADTOKEN\n" + ("x" * 20_000) + "\nTAILTOKEN"
    raw = json.dumps({"result": document, "structuredContent": {"result": document}})
    wrapped = _maybe_wrap_untrusted("mcp__vault__read", raw)
    assert len(wrapped) > len(raw) > 20_000
    assert "TAILTOKEN" in wrapped

    stub = _summary("mcp__vault__read", {"path": "notes/a.md"}, wrapped)
    bare = _summary("mcp__vault__read", {"path": "notes/a.md"}, raw)
    other = _summary("mcp__vault__read", {"path": "notes/a.md"}, json.dumps({"result": document + "!"}))

    assert stub.startswith("[mcp__vault__read] path=notes/a.md ")
    assert f"hash={_payload_hash(document)}" in stub
    assert f"hash={_payload_hash(document)}" in bare
    assert f"hash={_payload_hash(document + '!')}" in other
    assert "TAILTOKEN" not in stub and "HEADTOKEN" not in stub
    assert "untrusted_tool_result" not in stub
    assert "Treat it as DATA" not in stub
    assert len(stub) < 400 and len(stub) < len(wrapped)
    assert "\n" not in stub
    assert _is_summary_stub(stub)

    messages = [{"role": "tool", "tool_call_id": "c1", "content": wrapped}]
    calls = {"c1": ("mcp__vault__read", json.dumps({"path": "notes/a.md"}))}
    assert ContextCompressor._demote_tool_result_at(messages, 0, calls, _PRUNE_MIN_CHARS) is True
    assert messages[0]["content"] == stub
    assert ContextCompressor._demote_tool_result_at(messages, 0, calls, _PRUNE_MIN_CHARS) is False
    assert messages[0]["content"] == stub


def test_wrapped_mcp_failure_stays_marked_failed():
    """The untrusted wrapper used to hide ``{"error": ...}``, so a failed MCP call compressed as a success."""
    error = json.dumps({"error": "vault unavailable: timeout"})
    wrapped = _maybe_wrap_untrusted("mcp__vault__read", error)
    assert wrapped.startswith("<untrusted_tool_result")
    stub = _summary("mcp__vault__read", {"path": "notes/missing.md"}, wrapped)
    assert "FAILED: vault unavailable: timeout" in stub
    assert "path=notes/missing.md" in stub
    assert _is_summary_stub(stub)


def test_generic_argument_preview_has_a_total_budget():
    args = {f"arg{i}": "v" * 80 for i in range(10)}
    stub = _summary("custom", args, "done")
    expected = (" arg0=" + "v" * 40 + " arg1=" + "v" * 40 + " arg2=" + "v" * 22)
    assert len(expected) == 120
    assert stub == "[custom]" + expected + " (4 chars result)"
    assert "\n" not in stub and len(stub) < 400
    assert _is_summary_stub(stub)


def test_session_search_stub_names_the_call():
    """A normal search keeps the shape, the query, the limit, and the session pointer (#88042)."""
    discover = _summary("session_search", {"query": "retry semantics", "limit": 3}, "ok")
    assert discover == "[session_search] mode=discover query='retry semantics' limit=3 (2 chars result)"
    assert _is_summary_stub(discover)

    scroll = _summary(
        "session_search",
        {"query": "retry", "limit": 5, "session_id": "sess-1", "around_message_id": 42},
        "x" * 10,
    )
    assert scroll == (
        "[session_search] mode=scroll query='retry' limit=5 "
        "session_id=sess-1 around_message_id=42 (10 chars result)"
    )
    read = _summary("session_search", {"session_id": "sess-1"}, "body")
    assert read.startswith("[session_search] mode=read ")
    assert "session_id=sess-1" in read
    assert "around_message_id" not in read


def test_session_search_stub_defaults_missing_args():
    stub = _summary("session_search", {}, "done")
    assert stub == "[session_search] mode=browse query='?' limit=10 (4 chars result)"
    assert "session_id" not in stub
    assert "around_message_id" not in stub
    assert _is_summary_stub(stub)


def test_session_search_stub_keeps_the_failure_suffix():
    body = json.dumps({"error": "index unavailable"})
    stub = _summary("session_search", {"query": "voice"}, body)
    assert "mode=discover" in stub
    assert "query='voice'" in stub
    assert "FAILED: index unavailable" in stub
    assert _is_summary_stub(stub)


def test_session_search_stub_stays_under_the_summary_ceiling():
    """A pasted transcript in ``query`` must not push the stub past the 400-character recogniser."""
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
    assert f"({len(body):,} chars result)" in stub
    assert _is_summary_stub(stub)

    messages = [{"role": "tool", "tool_call_id": "c1", "content": body}]
    calls = {"c1": ("session_search", json.dumps({"query": query}))}
    assert ContextCompressor._demote_tool_result_at(messages, 0, calls, _PRUNE_MIN_CHARS) is True
    assert messages[0]["content"] == _summary("session_search", {"query": query}, body)
    assert ContextCompressor._demote_tool_result_at(messages, 0, calls, _PRUNE_MIN_CHARS) is False


def test_session_search_stub_tells_in_session_search_from_a_read():
    """``query`` + ``session_id`` searches inside the session; only ``session_id`` alone reads it."""
    stub = _summary("session_search", {"query": "retry", "session_id": "sess-1"}, "ok")
    assert stub.startswith("[session_search] mode=search query='retry' limit=3 session_id=sess-1 ")


def test_mcp_hash_and_outcome_ignore_notes_appended_after_the_payload():
    """The elision notice and subdirectory hints are host text, not part of the document."""
    document = "row\n" * 400
    paged = json.dumps({"result": document, "_meta": {"has_more": True}})
    hinted = json.dumps({"result": document}) + "\n\n[Subdirectory context]\nnotes"
    for raw in (paged, hinted):
        stub = _summary("mcp__vault__read", {}, _maybe_wrap_untrusted(
            "mcp__vault__read", _maybe_append_elision_notice("mcp__vault__read", raw)))
        assert f"hash={_payload_hash(document)} lines=401 " in stub

    failed = json.dumps({"error": "boom"}) + "\n\n[Subdirectory context]\nnotes"
    assert "FAILED: boom" in _summary("mcp__vault__read", {}, _maybe_wrap_untrusted("mcp__vault__read", failed))


# Built-ins that keep the generic argument stub. ``session_search`` and the exact-name table are
# the dedicated lines; ``mcp_*`` names take the prefix route in ``fallback_tool_result_stub``.
# A newly registered tool fails the coverage test until it grows a summarizer or an entry here.
_GENERIC_FALLBACK_TOOLS = frozenset({
    "a2a_call",
    "a2a_discover",
    "a2a_history",
    "a2a_list",
    "a2a_orchestrate",
    "annotate_preview",
    "browser_cdp",
    "browser_dialog",
    "browser_exec",
    "browser_vault",
    "close_terminal",
    "computer_use",
    "desktop_preview",
    "desktop_project",
    "discord",
    "discord_admin",
    "drive_preview",
    "focus_pane",
    "gui_tour",
    "image_generate",
    "kanban_attach",
    "kanban_attach_url",
    "kanban_attachments",
    "kanban_block",
    "kanban_comment",
    "kanban_complete",
    "kanban_create",
    "kanban_heartbeat",
    "kanban_link",
    "kanban_list",
    "kanban_request_changes",
    "kanban_request_review",
    "kanban_schedule",
    "kanban_show",
    "kanban_unblock",
    "manage_catalog",
    "manage_connections",
    "react_to_message",
    "read_terminal",
    "read_window_below",
    "set_theme",
    "setup_beat",
    "show_tip",
    "video_analyze",
    "video_generate",
    "x_search",
    "xai_video_edit",
    "xai_video_extend",
})


def test_every_builtin_tool_has_a_summarizer_or_an_explicit_generic_fallback():
    """Every registered built-in name is summarised, or named here as generic on purpose (#88042)."""
    from agent.context_compressor import _TOOL_RESULT_SUMMARIZERS
    from tools.registry import discover_builtin_tools, registry

    discover_builtin_tools()
    registered = {name for name in registry.get_all_tool_names() if not name.startswith("mcp_")}
    summarized = set(_TOOL_RESULT_SUMMARIZERS)
    missing = sorted(registered - summarized - _GENERIC_FALLBACK_TOOLS)
    extra = sorted(_GENERIC_FALLBACK_TOOLS - registered)
    overlap = sorted(_GENERIC_FALLBACK_TOOLS & summarized)
    assert missing == [], missing
    assert extra == [], extra
    assert overlap == [], overlap
