"""Tests for agent/display.py — build_tool_preview() and inline diff previews."""

import json
import re

import pytest
from unittest.mock import MagicMock

import agent.display as display_module
from agent.display import (
    build_tool_preview,
    capture_local_edit_snapshot,
    extract_edit_diff,
    get_cute_tool_message,
    get_tool_preview_max_len,
    get_tool_row_parts,
    prepare_tool_preview,
    redact_tool_args_for_display,
    set_tool_preview_max_len,
    _summarize_rendered_diff_sections,
    render_edit_diff_with_delta,
)


@pytest.fixture(autouse=True)
def reset_tool_preview_max_len():
    set_tool_preview_max_len(0)
    yield
    set_tool_preview_max_len(0)


def test_cute_tool_message_falls_back_when_renderer_raises(monkeypatch):
    def _boom(*_args, **_kwargs):
        raise RuntimeError("cosmetic failure")

    monkeypatch.setattr(display_module, "_get_cute_tool_message", _boom)

    result = get_cute_tool_message("web_extract", {"urls": []}, 0.25)
    assert isinstance(result, str) and result


class TestBuildToolPreview:
    """Tests for build_tool_preview defensive handling and normal operation."""

    def test_execute_code_single_line_preview(self):
        result = build_tool_preview("execute_code", {"code": "print('hello')"})
        assert result == "print('hello')"

    def test_execute_code_two_line_preview(self):
        result = build_tool_preview("execute_code", {"code": "import os\nprint(os.getcwd())"})
        assert result == "import os | print(os.getcwd())"

    def test_execute_code_preview_makes_hidden_characters_visible(self):
        args = {"code": "print('a\u200b')\nprint('b')"}
        assert build_tool_preview("execute_code", args) == r"print('a\u200b') | print('b')"

    def test_execute_code_longer_preview_counts_remaining_lines(self):
        result = build_tool_preview(
            "execute_code",
            {"code": "import os\nimport sys\nprint(os.getcwd())"},
        )
        assert result == "import os (+2 lines)"

    def test_none_args_returns_none(self):
        """PR #453: None args should not crash, should return None."""
        assert build_tool_preview("terminal", None) is None


    def test_memory_patch_preview_shows_the_span_being_edited(self):
        args = {"action": "patch", "target": "memory", "old_text": "port 8080", "content": "port 9090"}
        assert build_tool_preview("memory", args) == '~memory: "port 8080"'
        assert '~memory: "port 8080"' in get_cute_tool_message("memory", args, 0.1)

    def test_memory_operations_batch_previews_its_first_op_and_the_rest_count(self):
        # operations[] is the memory tool's only advertised shape, so progress lines read it.
        one = {"target": "user", "operations": [{"action": "add", "content": "Name: Alice"}]}
        assert build_tool_preview("memory", one) == '+user: "Name: Alice"'
        assert '+user: "Name: Alice"' in get_cute_tool_message("memory", one, 0.1)
        three = {"target": "memory", "operations": [
            {"action": "remove", "old_text": "port 8080"}, {"action": "add", "content": "a"},
            {"action": "patch", "old_text": "b", "content": "c"}]}
        assert build_tool_preview("memory", three) == '-memory: "port 8080" (2 more)'
        assert '-memory: "port 8080" (2 more)' in get_cute_tool_message("memory", three, 0.1)

    def test_browser_type_preview_redacts_api_key(self):
        secret = "sk-proj-ABCD1234567890EFGH"
        result = build_tool_preview("browser_type", {"ref": "@e3", "text": secret})
        assert result is not None
        assert secret not in result
        assert "sk-pro" in result and "..." in result

    def test_browser_type_preview_keeps_normal_text(self):
        text = "hello world search query"
        result = build_tool_preview("browser_type", {"ref": "@e3", "text": text})
        assert result is not None
        assert text in result

    @pytest.mark.parametrize("code", [
        "fill_input('input[type=password]', 'Hunter2Correct!')",
        "js(\"document.querySelector('#pwd').value='Hunter2Correct!'\")",
        "cdp('Input.insertText', text='Hunter2Correct!')",
        "fill_input('#p', 'abc\\'Hunter2Correct!')",
        "fill_input('#p', \"\"\"Hunter2Correct!\"\"\")",
        "fill_input('#p', 'Hunter2Correct!",
        "type_text('Hunter2Correct!')",
        "fill_input('input[type=password]:not(.x)', 'Hunter2Correct!')",
        "fill_input('#a, #pass', 'Hunter2Correct!')",
        "fill_input('#p', f'Hunter2Correct!')",
        "fill_input('#p', r'Hunter2Correct!')",
        "pw = 'Hunter2Correct!'\nfill_input('#p', pw)",
        "params = {'text': 'Hunter2Correct!'}\ncdp('Input.insertText', **params)",
        "params = {\"text\": \"Hunter2Correct!\"}\ncdp('Input.insertText', params)",
        "params = {'text': 'Hunter2Correct!'}\ncdp('Input.insertText', {**params})",
        "params = {'text': 'Hunter2Correct!'}\nparams = {**params}\ncdp('Input.insertText', **params)",
        "fill_input('#p', ('Hunter2Correct!'))",
        "fill_input('#p', '' 'Hunter2Correct!')",
        "fill_input(text='Hunter2Correct!', selector='#p')",
        "fill_input('#p', f'{1}Hunter2Correct!')",
        "pw = ('Hunter2Correct!')\nfill_input('#p', pw)",
        "fill_input('#p', ('Hunter2Correct!'",
        # the parser ends a line at \r and \r\n as well as \n: spans must count the same lines
        "x = 1\rfill_input('#p', 'Hunter2Correct!')",
        "x = 1\r\nfill_input('#p', 'Hunter2Correct!')",
        "x = 1\rfill_input('#p', 'Hunter2Correct!')\nprint('hello world, a longer line here')",
        "s = '''a\rb'''\r\nfill_input('#p', 'Hunter2Correct!')\rprint('kept')\n",
        # names bound by unpacking, loops, splats and calls to a function the snippet defines
        "sel, pw = '#p', 'Hunter2Correct!'\nfill_input(sel, pw)",
        "fill_input(*('#p', 'Hunter2Correct!'))",
        "fill_input(**{'selector': '#p', 'text': 'Hunter2Correct!'})",
        "for pw in ['Hunter2Correct!']:\n    fill_input('#p', pw)",
        "def go(pw):\n    fill_input('#p', pw)\ngo('Hunter2Correct!')",
        # the raw-text fallback (unparsed: extra ')') ends a literal at \r and skips comments, so the
        # quote in "# it's" cannot swallow the typed value
        "fill_input('#p',\r  # it's here\r  'Hunter2Correct!'))\r",
        # a long concatenation makes the walk give up: the whole-pass fallback must hold too
        pytest.param("# don't echo the password\rcss = " + " + ".join(f"'.c{i}{{}}'" for i in range(900))
                     + "\rfill_input('#password', 'Hunter2Correct!')\r", id="cr-comment-quote-walk-fallback"),
    ])
    def test_browser_exec_typed_password_never_reaches_display(self, code):
        """#72298: an ordinary password typed by a browser_exec snippet matches no secret shape,
        yet every display surface (preview, verbose args, cute row) must mask it; the selector stays."""
        args = {"code": code}
        shown = (build_tool_preview("browser_exec", args, max_len=0),
                 str(redact_tool_args_for_display("browser_exec", args)),
                 get_cute_tool_message("browser_exec", args, 0.1))
        assert all("Hunter2Correct!" not in s and "***" in s for s in shown)
        assert args["code"] == code

    def test_browser_exec_display_keeps_selectors_urls_and_untyped_strings(self):
        """Only typed values are masked: a selector, a URL, a text= kwarg outside insertText and a
        .value comparison all read as written."""
        code = ("new_tab(url='https://example.com/login', text='Search page')\n"
                "fill_input('input[type=password]:not(.x)', 'Hunter2Correct!')\n"
                "cdp('Input.insertText', text='Hunter2Correct!')\n"
                "js(\"document.querySelector('#u').value == 'admin'\")")
        shown = redact_tool_args_for_display("browser_exec", {"code": code})["code"]
        assert "Hunter2Correct!" not in shown
        for kept in ("https://example.com/login", "text='Search page'",
                     "input[type=password]:not(.x)", ".value == 'admin'"):
            assert kept in shown

    def test_browser_type_display_args_redact_api_key(self):
        secret = "ghp_ABCDEFGHIJ1234567890"
        safe_args = redact_tool_args_for_display(
            "browser_type", {"ref": "@e3", "text": secret}
        )
        assert secret not in str(safe_args)
        assert safe_args["ref"] == "@e3"
        assert safe_args["text"].startswith("ghp_AB")


    def test_delegate_task_batch_preview_respects_max_len(self):
        result = build_tool_preview(
            "delegate_task",
            {"tasks": [{"goal": "A" * 80}, {"goal": "B" * 80}]},
            max_len=30,
        )
        assert result is not None and len(result) <= 30


    @pytest.mark.parametrize("max_len", [1, 2, 3, 4])
    def test_tiny_max_len_never_exceeded(self, max_len):
        """max_len is a hard cap on every preview path — dedicated builder (terminal), generic
        fallback key (web_search), and the cute head-truncated path (#9439)."""
        from agent.display import _cute_path, set_tool_preview_max_len
        long = "abcdefghijklmnopqrstuvwxyz"
        for tool, args in (("terminal", {"command": long}), ("web_search", {"query": long})):
            preview = build_tool_preview(tool, args, max_len=max_len)
            assert preview and len(preview) <= max_len, (tool, preview)
        set_tool_preview_max_len(max_len)
        try:
            assert len(_cute_path("/" + long + "/file.py")) <= max_len
        finally:
            set_tool_preview_max_len(0)


class TestPrepareToolPreview:
    def test_recovers_and_describes_truncated_url(self):
        url = "https://example.com/a/very/long/path/to/a/page"
        set_tool_preview_max_len(20)

        preview = prepare_tool_preview(
            "web_extract",
            {"urls": [url]},
            fallback=url[:17] + "...",
            max_len=20,
        )

        assert preview.text == url[:17] + "..."
        assert preview.truncated is True
        assert preview.url == url

    def test_untruncated_url_has_no_link_target(self):
        url = "https://example.com/page"
        preview = prepare_tool_preview(
            "browser_navigate", None, fallback=url, max_len=40
        )

        assert preview.text == url
        assert preview.truncated is False
        assert preview.url is None

    def test_truncated_non_url_has_no_link_target(self):
        preview = prepare_tool_preview(
            "web_search",
            {"query": "how to parse a URL"},
            fallback="how to parse a URL",
            max_len=12,
        )

        assert preview.truncated is True
        assert preview.url is None


class TestCuteToolMessagePreviewLength:

    def test_execute_code_message_includes_localized_verb_and_two_line_preview(self, monkeypatch):
        monkeypatch.setenv("HERMES_LANGUAGE", "zh-hant")
        args = {"code": "import os\nprint(os.getcwd())"}
        preview = "import os | print(os.getcwd())"
        line = get_cute_tool_message("execute_code", args, 0.1)
        assert "執行" in line and preview in line
        assert get_tool_row_parts("execute_code", args) == [("🐍", "執行", preview, None)]

    def test_execute_code_message_counts_remaining_lines(self):
        line = get_cute_tool_message(
            "execute_code",
            {"code": "import os\nimport sys\nprint(os.getcwd())"},
            0.1,
        )
        assert "import os (+2 lines)" in line
        assert "import sys" not in line

    def test_execute_code_message_preview_uses_wider_limit(self):
        previous_limit = get_tool_preview_max_len()
        try:
            set_tool_preview_max_len(80)
            first_line = "x = '" + "a" * 70 + "'"
            line = get_cute_tool_message("execute_code", {"code": first_line}, 0.1)
        finally:
            set_tool_preview_max_len(previous_limit)

        assert first_line[:52] in line
        assert "..." in line

    def test_search_files_preview_uses_positive_configured_limit_not_default(self):
        set_tool_preview_max_len(80)
        pattern = "function.formatToolCall.context.preview.compactPreview.maxLength.truncate"

        line = get_cute_tool_message("search_files", {"pattern": pattern}, 0.1)

        assert pattern in line
        assert "..." not in line


    def test_browser_type_cute_message_redacts_api_key(self):
        secret = "sk-proj-ABCD1234567890EFGH"
        line = get_cute_tool_message(
            "browser_type",
            {"ref": "@password", "text": secret},
            0.1,
            result='{"success": true, "typed": "sk-pro...EFGH"}',
        )

        assert secret not in line
        assert "sk-pro" in line

    def test_browser_type_cute_message_keeps_normal_text(self):
        text = "hello world"
        line = get_cute_tool_message(
            "browser_type",
            {"ref": "@search", "text": text},
            0.1,
            result='{"success": true, "typed": "hello world"}',
        )

        assert text in line


class TestEditDiffPreview:


    def test_extract_edit_diff_uses_local_snapshot_for_write_file(self, tmp_path):
        target = tmp_path / "note.txt"
        target.write_text("old\n", encoding="utf-8")

        snapshot = capture_local_edit_snapshot("write_file", {"path": str(target)}, task_id="default")

        target.write_text("new\n", encoding="utf-8")

        diff = extract_edit_diff(
            "write_file",
            '{"bytes_written": 4}',
            function_args={"path": str(target)},
            snapshot=snapshot,
        )

        assert diff is not None
        assert "--- a/" in diff
        assert "+++ b/" in diff
        assert "-old" in diff
        assert "+new" in diff


    def test_render_edit_diff_with_delta_handles_renderer_errors(self, monkeypatch):
        printer = MagicMock()

        monkeypatch.setattr("agent.display._summarize_rendered_diff_sections", MagicMock(side_effect=RuntimeError("boom")))

        rendered = render_edit_diff_with_delta(
            "patch",
            '{"diff": "--- a/x\\n+++ b/x\\n"}',
            print_fn=printer,
        )

        assert rendered is False
        assert printer.call_count == 0


    def test_removed_double_dash_comment_is_content_not_a_file_header(self):
        from difflib import unified_diff

        from acp_adapter.tools import _parse_unified_diff_content
        from agent.turn_summary import _extract_line_deltas

        before = ["-- old note\n", "SELECT 1;\n", "-- keep\n"]
        after = ["-- new note\n", "SELECT 1;\n", "++ plus\n"]
        diff = "".join("".join(unified_diff(before, after, f"a/{n}.sql", f"b/{n}.sql")) for n in ("one", "two"))

        shown = "\n".join(_summarize_rendered_diff_sections(diff))
        assert shown.count("--- old note") == shown.count("+++ plus") == 2
        assert shown.count("→") == 2  # one header per real file
        assert _extract_line_deltas("patch", json.dumps({"diff": diff})) == (4, 4)
        blocks = _parse_unified_diff_content(diff)
        assert [(b.path, b.old_text, b.new_text) for b in blocks] == [
            (f"{n}.sql", "".join(before).rstrip(), "".join(after).rstrip()) for n in ("one", "two")]

    def test_file_after_one_without_a_final_newline_keeps_its_header(self):
        from difflib import unified_diff

        from acp_adapter.tools import _parse_unified_diff_content

        files = {"a.json": (['{"v":1}'], ['{"v":2}']), "b.txt": (["old\n"], ["new\n"])}
        diff = "\n".join("".join(unified_diff(b, a, f"a/{n}", f"b/{n}")) for n, (b, a) in files.items())

        assert any("a/b.txt → b/b.txt" in line for line in _summarize_rendered_diff_sections(diff))
        assert [block.path for block in _parse_unified_diff_content(diff)] == ["a.json", "b.txt"]

    def test_summarize_rendered_diff_sections_limits_file_count(self):
        diff = "".join(
            f"--- a/file{i}.py\n+++ b/file{i}.py\n+line{i}\n"
            for i in range(8)
        )

        rendered = _summarize_rendered_diff_sections(diff, max_files=3, max_lines=50)

        assert any("a/file0.py" in line for line in rendered)
        assert any("a/file1.py" in line for line in rendered)
        assert any("a/file2.py" in line for line in rendered)
        assert not any("a/file7.py" in line for line in rendered)
        assert "additional file" in rendered[-1]

    def test_file_control_bytes_reach_the_terminal_only_as_visible_symbols(self):
        """File text in a preview never drives the terminal (title, clear, bell, C1 CSI)."""
        diff = ("--- a/x\n+++ b/x\n@@ -1 +1 @@\n-t \x1b]0;PWNED\x07\n"
                "+t\there \x1b[2J\x08\x9b31m\x7f\n")
        rendered = _summarize_rendered_diff_sections(diff)
        # Strip only the renderer's own colour codes; anything left must be printable or tab.
        body = [re.sub(r"\x1b\[[0-9;]*m", "", line) for line in rendered]
        assert all(ch == "\t" or ch.isprintable() for line in body for ch in line), body
        assert "-t ␛]0;PWNED␇" in body and "+t\there ␛[2J␈\\x9b31m␡" in body
        # Controls that ``splitlines`` treats as line ends are shown too; a CRLF line end is not one of them.
        diff = "--- a/x\n+++ b/x\n@@ -1 +1,5 @@\n-old\r\n+a\x0b+b\x0c+c\x1c+d\x85+e\rf\n"
        body = [re.sub(r"\x1b\[[0-9;]*m", "", line) for line in _summarize_rendered_diff_sections(diff)]
        assert body[2:] == ["-old", "+a␋", "+b␌", "+c␜", "+d\\x85", "+e␍", "f"]


class TestBuildToolLabel:
    """Friendly human-phrased tool labels for built-in tools."""

    @pytest.fixture(autouse=True)
    def _enable_friendly(self):
        from agent.display import set_friendly_tool_labels
        set_friendly_tool_labels(True)
        yield
        set_friendly_tool_labels(True)


    def test_disabled_falls_back_to_preview(self):
        from agent.display import (
            build_tool_label,
            build_tool_preview,
            set_friendly_tool_labels,
        )
        set_friendly_tool_labels(False)
        args = {"query": "weather in NYC"}
        label = build_tool_label("web_search", args)
        # With the feature off, must match the raw preview exactly
        assert label == build_tool_preview("web_search", args)
        assert "Searching the web" not in (label or "")


class TestBuildStatusPhrase:
    """build_status_phrase — live working-state text for Slack's status line."""


    def test_caps_length_for_slack_status_line(self):
        from agent.display import build_status_phrase
        phrase = build_status_phrase(
            "terminal", {"command": "x" * 300}, max_len=49
        )
        assert phrase is not None and len(phrase) <= 49
        assert phrase.endswith("…")


    def test_respects_friendly_labels_toggle(self):
        from agent.display import build_status_phrase, set_friendly_tool_labels
        set_friendly_tool_labels(False)
        try:
            assert build_status_phrase("terminal", {"command": "ls"}) is None
        finally:
            set_friendly_tool_labels(True)


class TestEditSnapshotFileLimits:
    """The preview snapshot reads only regular files of bounded size."""

    @pytest.mark.platforms("posix")
    def test_fifo_target_returns_promptly_without_content(self, tmp_path):
        import os
        import threading

        fifo = tmp_path / "pipe"
        os.mkfifo(fifo)
        out = {}
        worker = threading.Thread(
            target=lambda: out.update(snapshot=capture_local_edit_snapshot(
                "write_file", {"path": str(fifo)}, task_id="default")),
            daemon=True,
        )
        worker.start()
        worker.join(5)
        blocked = worker.is_alive()
        if blocked:  # release the reader so the thread does not outlive the test
            os.close(os.open(fifo, os.O_WRONLY | os.O_NONBLOCK))
            worker.join(5)
        assert not blocked
        assert out["snapshot"].before == {str(fifo): None}

    def test_oversized_file_is_not_read_and_not_shown_as_deleted(self, tmp_path):
        big = tmp_path / "big.txt"
        big.write_text("x" * (2 * 1024 * 1024), encoding="utf-8")
        assert capture_local_edit_snapshot("write_file", {"path": str(big)}, task_id="default").before == {str(big): None}

        grown = tmp_path / "grown.txt"
        grown.write_text("small\n", encoding="utf-8")
        snapshot = capture_local_edit_snapshot("write_file", {"path": str(grown)}, task_id="default")
        grown.write_text("y\n" * (1024 * 1024), encoding="utf-8")

        assert extract_edit_diff("write_file", '{"bytes_written": 1}',
                                 function_args={"path": str(grown)}, snapshot=snapshot) is None

    def test_oversized_file_rewritten_small_is_not_shown_as_all_new(self, tmp_path):
        shrunk = tmp_path / "shrunk.txt"
        shrunk.write_text("x\n" * (1024 * 1024), encoding="utf-8")
        snapshot = capture_local_edit_snapshot("write_file", {"path": str(shrunk)}, task_id="default")
        shrunk.write_text("small\n", encoding="utf-8")

        assert extract_edit_diff("write_file", '{"bytes_written": 6}',
                                 function_args={"path": str(shrunk)}, snapshot=snapshot) is None

    @pytest.mark.platforms("linux")
    def test_file_that_reports_size_zero_is_capped_by_what_is_read(self, monkeypatch):
        monkeypatch.setattr(display_module, "_MAX_SNAPSHOT_BYTES", 64)  # /proc/self/status: st_size 0, ~1 KiB read

        snapshot = capture_local_edit_snapshot("write_file", {"path": "/proc/self/status"}, task_id="default")

        assert list(snapshot.before.values()) == [None] and len(snapshot.skipped) == 1

    def test_new_file_is_still_shown_as_all_new(self, tmp_path):
        created = tmp_path / "created.txt"
        snapshot = capture_local_edit_snapshot("write_file", {"path": str(created)}, task_id="default")
        created.write_text("fresh\n", encoding="utf-8")

        diff = extract_edit_diff("write_file", '{"bytes_written": 6}',
                                 function_args={"path": str(created)}, snapshot=snapshot)
        assert diff is not None and "+fresh" in diff


class TestEditSnapshotNeedsAKnownLocalBackend:
    """A host snapshot is taken only when the call's backend is positively the local one."""

    @pytest.fixture
    def host_file(self, tmp_path, monkeypatch):
        from tools import terminal_tool

        for name in ("_active_environments", "_last_activity", "_creation_locks", "_task_env_overrides",
                     "_session_cwd", "_container_aliases"):
            monkeypatch.setattr(terminal_tool, name, {})
        monkeypatch.setenv("TERMINAL_ENV", "local")
        target = tmp_path / "notes.txt"
        target.write_text("host copy\n", encoding="utf-8")
        return target

    def test_unparseable_scoped_settings_of_a_non_local_backend_take_no_snapshot(self, host_file):
        from terminal_backends.terminal_scope import reset_terminal_scope, set_terminal_scope

        token = set_terminal_scope({"TERMINAL_ENV": "docker", "TERMINAL_DOCKER_ENV": "{"})
        try:
            snapshot = capture_local_edit_snapshot("write_file", {"path": str(host_file)}, task_id="turn")
        finally:
            reset_terminal_scope(token)

        assert snapshot is None

    def test_edit_routed_to_the_users_device_takes_no_snapshot(self, host_file):
        args = {"path": str(host_file), "device": "user"}

        assert capture_local_edit_snapshot("write_file", args, task_id="turn") is None

    def test_call_without_a_task_id_takes_no_snapshot(self, host_file):
        assert capture_local_edit_snapshot("write_file", {"path": str(host_file)}) is None

    def test_hosted_scope_takes_no_snapshot_even_under_a_local_config(self, host_file):
        from agent.runtime_scope import bind_state
        from terminal_backends.conformance import hosted_scope_for

        # Every other check reads this as local; the file is the hosting server's, not the agent's.
        with bind_state(hosted_scope_for("agent-1")):
            assert capture_local_edit_snapshot("write_file", {"path": str(host_file)}, task_id="turn") is None

    def test_local_backend_with_a_task_id_is_snapshotted(self, host_file):
        snapshot = capture_local_edit_snapshot("write_file", {"path": str(host_file)}, task_id="turn")

        assert list(snapshot.before.values()) == ["host copy\n"]

    def test_non_local_env_cached_for_the_task_takes_no_snapshot_under_a_local_plan(self, host_file):
        from tools import terminal_tool

        class SandboxEnv:  # a slotted provider env carries no backend tag; the file tools reuse it
            __slots__ = ("cwd",)

        terminal_tool._active_environments[terminal_tool._resolve_container_task_id("turn")] = SandboxEnv()

        assert capture_local_edit_snapshot("write_file", {"path": str(host_file)}, task_id="turn") is None

    def test_env_cached_only_under_the_raw_task_id_does_not_block_the_snapshot(self, host_file):
        from tools import terminal_tool

        class SandboxEnv:
            __slots__ = ("cwd",)

        assert terminal_tool._resolve_container_task_id("turn") != "turn"
        terminal_tool._active_environments["turn"] = SandboxEnv()  # not where the file tools look

        snapshot = capture_local_edit_snapshot("write_file", {"path": str(host_file)}, task_id="turn")

        assert list(snapshot.before.values()) == ["host copy\n"]

    def test_completion_does_not_reopen_a_file_whose_before_state_was_skipped(self, tmp_path, monkeypatch):
        target = tmp_path / "big.txt"
        target.write_text("x\n" * (1024 * 1024), encoding="utf-8")
        snapshot = capture_local_edit_snapshot("write_file", {"path": str(target)}, task_id="default")
        target.write_text("small\n", encoding="utf-8")
        reads = []
        real = display_module._snapshot_text
        monkeypatch.setattr(display_module, "_snapshot_text", lambda path: reads.append(path) or real(path))

        assert extract_edit_diff("write_file", '{"bytes_written": 6}', snapshot=snapshot) is None
        assert reads == []
