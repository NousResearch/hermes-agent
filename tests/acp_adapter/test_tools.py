"""Tests for acp_adapter.tools — tool kind mapping and ACP content building."""

import json


import pytest

from agent.subagents.steer_notice import missed_steer_note
from acp_adapter.tools import (
    build_tool_complete,
    build_tool_start,
    build_tool_title,
    extract_locations,
    get_tool_kind,
)
from acp.schema import (
    ContentToolCallContent,
    ToolCallLocation,
    ToolCallStart,
    ToolCallProgress,
)


# ---------------------------------------------------------------------------
# TOOL_KIND_MAP coverage
# ---------------------------------------------------------------------------


COMMON_HERMES_TOOLS = ["read_file", "search_files", "terminal", "patch", "write_file", "process"]


class TestToolKindMap:


    def test_unknown_tool_returns_other_kind(self):
        assert get_tool_kind("nonexistent_tool_xyz") == "other"


# ---------------------------------------------------------------------------
# build_tool_title
# ---------------------------------------------------------------------------


class TestBuildToolTitle:

    def test_terminal_title_truncates_long_command(self):
        long_cmd = "x" * 200
        title = build_tool_title("terminal", {"command": long_cmd})
        assert len(title) < 120
        assert "..." in title


    def test_unknown_tool_uses_name(self):
        title = build_tool_title("some_new_tool", {"foo": "bar"})
        assert title == "some_new_tool"

    @pytest.mark.parametrize(
        "tool_name, args",
        [
            ("terminal", {"command": "git status --short"}),
            ("read_file", {"path": "/etc/hosts", "offset": 10}),
            ("search_files", {"pattern": "TODO", "path": "src"}),
            ("web_search", {"query": "hermes agent acp"}),
            ("execute_code", {"code": "\nfrom hermes_tools import terminal\nprint('done')"}),
            ("skill_view", {"name": "github", "file_path": "references/x.md"}),
        ],
    )
    def test_title_derives_from_display_preview(self, tool_name, args):
        """ACP titles are the shared agent.display preview, not a parallel per-tool table."""
        from agent.display import build_tool_preview

        assert build_tool_preview(tool_name, args, max_len=80) in build_tool_title(tool_name, args)


# ---------------------------------------------------------------------------
# build_tool_start
# ---------------------------------------------------------------------------


class TestBuildToolStart:
    def test_build_tool_start_for_patch(self):
        """patch start should not duplicate the edit-approval diff."""
        args = {
            "path": "src/main.py",
            "old_string": "print('hello')",
            "new_string": "print('world')",
        }
        result = build_tool_start("tc-1", "patch", args)
        assert isinstance(result, ToolCallStart)
        assert result.kind == "edit"
        assert len(result.content) >= 1
        item = result.content[0]
        assert isinstance(item, ContentToolCallContent)
        assert "src/main.py" in item.content.text


    def test_v4a_patch_start_defers_the_diff_to_the_approval_card(self):
        body = ("*** Begin Patch\n*** Update File: src/app.py\n@@\n-old line\n+new line\n"
                "*** Add File: src/new.py\n+hello\n*** End Patch")
        result = build_tool_start("tc-1", "patch", {"mode": "patch", "patch": body})
        assert [item.type for item in result.content] == ["content"]

    def test_start_carries_programmatic_tool_name_in_meta_on_the_wire(self):
        """Clients (Zed) read the real tool name from ``_meta.tool_name``; the title is a human sentence.

        Dumped with the SDK's exact notification serializer flags so a post-construction
        attribute that pydantic did not mark as set would be caught here."""
        result = build_tool_start("tc-meta", "read_file", {"path": "src/main.py"})
        wire = result.model_dump(mode="json", by_alias=True, exclude_none=True, exclude_unset=True)
        assert wire["_meta"] == {"tool_name": "read_file"}
        assert wire["title"] != "read_file"

    def test_render_failure_fallback_still_carries_tool_name_meta(self, monkeypatch):
        """The minimal fallback start (title/content builder blew up) keeps the programmatic name too."""
        import acp_adapter.tools as tools_mod

        def _boom(*_a, **_k):
            raise ValueError("render failed")

        monkeypatch.setattr(tools_mod, "_build_tool_start", _boom)
        result = build_tool_start("tc-bad", "terminal", {"command": "ls"})
        assert result.title == "terminal"
        assert result.field_meta == {"tool_name": "terminal"}

    def test_build_tool_start_for_browser_navigate(self):
        """browser_navigate should emit a polished start event."""
        args = {"url": "https://x.com"}
        result = build_tool_start("tc-browser-start", "browser_navigate", args)
        assert isinstance(result, ToolCallStart)
        assert "https://x.com" in result.title
        assert result.kind == "fetch"
        assert "https://x.com" in result.content[0].content.text
        assert result.raw_input is None


# ---------------------------------------------------------------------------
# build_tool_complete
# ---------------------------------------------------------------------------


class TestBuildToolComplete:
    def test_build_tool_complete_for_terminal(self):
        """Completed terminal call should include output text."""
        result = build_tool_complete("tc-2", "terminal", "total 42\ndrwxr-xr-x 2 root root 4096 ...")
        assert isinstance(result, ToolCallProgress)
        assert result.status == "completed"
        assert len(result.content) >= 1
        content_item = result.content[0]
        assert isinstance(content_item, ContentToolCallContent)
        assert "total 42" in content_item.content.text
        assert result.raw_output is None


    def test_build_tool_complete_marks_returncode_nonzero_as_failed(self):
        result = build_tool_complete("tc-fail", "execute_code", '{"output": "bad", "returncode": 2}')
        assert result.status == "failed"


    def test_build_tool_complete_for_search_files_formats_matches(self):
        result = build_tool_complete(
            "tc-search",
            "search_files",
            '{"total_count":2,"matches":[{"path":"README.md","line":3,"content":"TODO: fix this"},{"path":"src/app.py","line":9,"content":"needle"}],"truncated":true}\n\n[Hint: Results truncated. Use offset=12 to see more.]',
        )
        text = result.content[0].content.text
        assert "README.md:3" in text
        assert "TODO: fix this" in text
        assert "Results truncated" in text
        assert result.raw_output is None


    def test_delegate_result_renders_each_typed_missed_steer_once_beside_summary_and_error(self):
        """A steer accepted after a child's last delivery boundary rides only as the typed ``missed_steer``
        field; the ACP delegation result names it with the single owner's wording, after the exact summary."""
        summary = '{"city": "Berlin"}'
        result = build_tool_complete("tc-deleg", "delegate_task", json.dumps({"results": [
            {"task_index": 0, "status": "completed", "summary": summary, "missed_steer": "use metric units"},
            {"task_index": 1, "status": "failed", "summary": "", "error": "boom", "missed_steer": "check auth"},
            {"task_index": 2, "status": "completed", "summary": "plain"},
        ]}))
        text = result.content[0].content.text
        first, second, third = text.split("\n\n")[1:]
        assert first.splitlines()[1:] == [summary, missed_steer_note("use metric units")]
        assert second.splitlines()[1:] == ["Error: boom", missed_steer_note("check auth")]
        assert "steer did not land" not in third
        assert text.count("steer did not land") == 2


    def test_build_tool_complete_generically_formats_unknown_json_dict_without_raw_output(self):
        result = build_tool_complete(
            "tc-recall-search",
            "memory_archive_search",
            '{"results":[{"id":"obs-1","status":"active","content":"Recall should render as a readable summary."}],"trust":"lower-trust archive evidence"}',
        )
        text = result.content[0].content.text
        assert "lower-trust archive evidence" in text
        assert "Recall should render as a readable summary" in text
        assert "{\"results\"" not in text
        assert result.raw_output is None


# ---------------------------------------------------------------------------
# extract_locations
# ---------------------------------------------------------------------------


class TestExtractLocations:
    def test_extract_locations_with_path(self):
        args = {"path": "src/app.py", "offset": 42}
        locs = extract_locations(args)
        assert len(locs) == 1
        assert isinstance(locs[0], ToolCallLocation)
        assert locs[0].path == "src/app.py"
        assert locs[0].line == 42

    def test_extract_locations_without_path(self):
        args = {"command": "echo hi"}
        locs = extract_locations(args)
        assert locs == []

    def test_search_files_pagination_offset_is_not_a_line(self):
        locs = extract_locations({"path": "src", "pattern": "x", "offset": 50}, "search_files")
        assert [(loc.path, loc.line) for loc in locs] == [("src", None)]

    def test_completed_patch_points_at_first_changed_line(self):
        diff = "--- a//repo/f.txt\n+++ b//repo/f.txt\n@@ -2,5 +2,5 @@\n b\n c\n d\n-e\n+E\n f\n"
        ok = json.dumps({"success": True, "diff": diff, "resolved_path": "/repo/f.txt"})
        done = build_tool_complete("tc-p", "patch", ok, function_args={"path": "f.txt"})
        assert [(loc.path, loc.line) for loc in done.locations] == [("/repo/f.txt", 5)]
        failed = build_tool_complete("tc-p2", "patch", json.dumps({"error": "old_string not found"}))
        assert failed.locations is None

    def test_added_text_that_looks_like_a_diff_header_is_not_a_file(self):
        diff = "--- a//repo/f.txt\n+++ b//repo/f.txt\n@@ -1,3 +1,4 @@\n a\n-old\n+++ marker\n+next\n b\n"
        ok = json.dumps({"success": True, "diff": diff, "resolved_path": "/repo/f.txt"})
        done = build_tool_complete("tc-h", "patch", ok)
        assert [(loc.path, loc.line) for loc in done.locations] == [("/repo/f.txt", 2)]

    def test_a_file_added_after_an_update_starts_at_line_one(self):
        """``_apply_add`` writes no ``@@`` row, so the new file must not keep the updated file's line."""
        diff = "--- a//repo/f.txt\n+++ b//repo/f.txt\n@@ -80,2 +80,2 @@\n-e\n+E\n f\n--- /dev/null\n+++ b//repo/new.txt\n+one\n+two"
        done = build_tool_complete("tc-m", "patch", json.dumps({"success": True, "diff": diff}))
        assert [(loc.path, loc.line) for loc in done.locations] == [("/repo/f.txt", 80), ("/repo/new.txt", 1)]

    def test_a_deleted_file_is_not_a_place_to_open(self):
        diff = "--- a//repo/gone.txt\n+++ /dev/null\n@@ -1,1 +0,0 @@\n-old\n"
        done = build_tool_complete("tc-d", "patch", json.dumps(
            {"success": True, "diff": diff, "resolved_path": "/repo/gone.txt"}))
        assert not done.locations
