"""Tests for tools/results.py -- 3-layer tool result persistence."""

import json
import os
import subprocess
import sys

import pytest
from unittest.mock import MagicMock, patch

from tools.results import (
    DEFAULT_PREVIEW_SIZE_CHARS,
    BudgetConfig,
)
from tools.results import (
    PERSISTED_OUTPUT_TAG,
    PERSISTED_OUTPUT_CLOSING_TAG,
    STORAGE_DIR,
    _build_persisted_message,
    _pageable_text,
    _resolve_storage_dir,
    _safe_result_filename,
    _write_to_sandbox,
    cleanup_spillover_cache,
    enforce_turn_budget,
    extract_persisted_path,
    generate_preview,
    get_spillover_dir,
    maybe_persist_tool_result,
    pageable_archive_text,
    write_pruned_original,
)

# ── generate_preview ──────────────────────────────────────────────────

class TestGeneratePreview:
    def test_short_content_unchanged(self):
        text = "short result"
        preview, has_more = generate_preview(text)
        assert preview == text
        assert has_more is False

    def test_exact_boundary(self):
        text = "x" * DEFAULT_PREVIEW_SIZE_CHARS
        preview, has_more = generate_preview(text)
        assert preview == text
        assert has_more is False

# ── _write_to_sandbox ─────────────────────────────────────────────────

class TestWriteToSandbox:
    def test_success(self, tmp_path):
        env = MagicMock()
        env.execute.return_value = {"output": "", "returncode": 0}
        remote = str(tmp_path / "shared" / "hermes-results" / "abc.txt")
        if sys.platform != "win32":
            # Run the real commands so the owner-only modes are observed, not
            # pattern-matched.
            def _bash(cmd, timeout=None, stdin_data=None, **_kw):
                r = subprocess.run(["bash", "-c", cmd], input=stdin_data or "",
                                   capture_output=True, text=True, timeout=timeout, check=False)
                return {"output": r.stdout + r.stderr, "returncode": r.returncode}
            env.execute.side_effect = _bash
        result = _write_to_sandbox("hello world", remote, env)
        assert result is True
        cmd = env.execute.call_args_list[0][0][0]
        if sys.platform != "win32":
            # The storage dir sits under shared temp and holds tool output that
            # can contain secrets: dir and archive are owner-only.
            assert os.stat(os.path.dirname(remote)).st_mode & 0o777 == 0o700
            assert os.stat(remote).st_mode & 0o777 == 0o600
            with open(remote, encoding="utf-8") as fh:
                assert fh.read() == "hello world"
        # Content travels through stdin, NOT inside the command string —
        # otherwise large content would hit Linux's 128 KB MAX_ARG_STRLEN
        # ceiling on `bash -c <cmd>` (#22906).
        assert "hello world" not in cmd
        assert env.execute.call_args_list[0][1]["stdin_data"] == "hello world"

    def test_large_content_via_stdin(self):
        """Regression: 200 KB content exceeds Linux MAX_ARG_STRLEN (128 KB).
        It must travel via stdin, never inside the command string."""
        env = MagicMock()
        env.execute.return_value = {"output": "", "returncode": 0}
        big = "x" * 200_000
        _write_to_sandbox(big, "/tmp/hermes-results/big.txt", env)
        cmd = env.execute.call_args_list[0][0][0]
        assert len(cmd) < 1_000  # cmd is just `mkdir -p X && cat > Y`
        assert env.execute.call_args_list[0][1]["stdin_data"] == big

    def test_path_with_spaces_is_quoted(self):
        env = MagicMock()
        env.execute.return_value = {"output": "", "returncode": 0}
        remote_path = "/tmp/hermes results/abc file.txt"
        _write_to_sandbox("content", remote_path, env)
        cmd = env.execute.call_args_list[0][0][0]
        assert "'/tmp/hermes results'" in cmd
        assert "'/tmp/hermes results/abc file.txt'" in cmd

    def test_shell_metacharacters_neutralized(self):
        """Paths with shell metacharacters must be quoted to prevent injection."""
        env = MagicMock()
        env.execute.return_value = {"output": "", "returncode": 0}
        malicious_path = "/tmp/hermes-results/$(whoami).txt"
        _write_to_sandbox("content", malicious_path, env)
        cmd = env.execute.call_args_list[0][0][0]
        # The $() must not appear unquoted — shlex.quote wraps it
        assert "'/tmp/hermes-results/$(whoami).txt'" in cmd

    def test_semicolon_injection_neutralized(self):
        env = MagicMock()
        env.execute.return_value = {"output": "", "returncode": 0}
        malicious_path = "/tmp/x; rm -rf /; echo .txt"
        _write_to_sandbox("content", malicious_path, env)
        cmd = env.execute.call_args_list[0][0][0]
        # The semicolons must be inside quotes, not acting as command separators
        assert "'/tmp/x; rm -rf /; echo .txt'" in cmd

    @pytest.mark.parametrize(
        "stdin_mode, probed, ok",
        [
            ("pipe", 512, False),      # short write: bytes lost
            ("pipe", 171, False),      # pipe backends must be exact
            ("heredoc", 171, False),   # heredoc stdin is byte-exact too; a +1 is a loss, not the old newline
            ("host", 3, False),        # host spillover: os.stat says only 3 bytes landed
            ("host", None, True),      # host spillover: real write, real stat
        ],
    )
    def test_size_probe_decides_lossless(self, stdin_mode, probed, ok):
        """An archive that is not byte-exact is discarded — never
        referenced to the model (port of lobehub/lobehub#18258). Multibyte content pins the
        comparison to UTF-8 bytes (170 here, 130 chars), on both the sandbox and host paths."""
        import os

        from tools.results import _write_to_spillover

        content = "héllo wörld ✓" * 10
        assert len(content.encode("utf-8")) == 170 != len(content)
        if stdin_mode == "host":
            filename = "tc_verify_host.txt"
            real_stat = os.stat

            def fake_stat(p, *a, **kw):
                if probed is not None and str(p).endswith(filename):
                    return type("S", (), {"st_size": probed})()
                return real_stat(p, *a, **kw)

            with patch("tools.results.os.stat", side_effect=fake_stat):
                path = _write_to_spillover(content, filename)
            assert (path is not None) is ok
            assert (get_spillover_dir() / filename).exists() is ok
            if path is not None:
                with open(path, encoding="utf-8") as fh:
                    assert fh.read() == content
            return
        env = MagicMock()
        env._stdin_mode = stdin_mode
        env.execute.side_effect = [
            {"output": "", "returncode": 0},          # write
            {"output": f"{probed}\n", "returncode": 0},  # wc -c
            {"output": "", "returncode": 0},          # rm -f cleanup (mismatch only)
        ]
        assert _write_to_sandbox(content, "/tmp/hermes-results/p.txt", env) is ok
        if not ok:
            rm_cmd = env.execute.call_args_list[2][0][0]
            assert rm_cmd.startswith("rm -f ") and "/tmp/hermes-results/p.txt" in rm_cmd
        else:
            assert env.execute.call_count == 2

    def test_unprobeable_backend_is_best_effort_success(self):
        """No wc / probe crash must not discard a likely-good archive."""
        env = MagicMock()
        env.execute.side_effect = [
            {"output": "", "returncode": 0},
            RuntimeError("exec transport gone"),
        ]
        assert _write_to_sandbox("data", "/tmp/hermes-results/np.txt", env) is True

class TestResolveStorageDir:
    def test_defaults_to_storage_dir_without_env(self):
        assert _resolve_storage_dir(None) == STORAGE_DIR

    def test_uses_env_temp_dir_when_available(self):
        env = MagicMock()
        env.get_temp_dir.return_value = "/var/host/tmp"
        assert _resolve_storage_dir(env) == "/var/host/tmp/hermes-results"

class TestSafeResultFilename:
    def test_preserves_normal_tool_call_id(self):
        assert _safe_result_filename("tc_456") == "tc_456.txt"

    def test_replaces_path_and_shell_metacharacters(self):
        filename = _safe_result_filename("../outside/$(whoami);x")
        assert filename.startswith("outside_whoami_x_")
        assert filename.endswith(".txt")
        assert "/" not in filename
        assert "$" not in filename
        assert ";" not in filename

# ── _build_persisted_message ──────────────────────────────────────────

class TestBuildPersistedMessage:
    def test_structure(self):
        msg = _build_persisted_message(
            preview="first 100 chars...",
            has_more=True,
            original_size=50_000,
            file_path="/tmp/hermes-results/test123.txt",
        )
        assert msg.startswith(PERSISTED_OUTPUT_TAG)
        assert msg.endswith(PERSISTED_OUTPUT_CLOSING_TAG)
        assert "/tmp/hermes-results/test123.txt" in msg
        assert "read_file" in msg
        assert "first 100 chars..." in msg
        assert "..." in msg  # has_more indicator

    def test_message_conditions_the_do_not_rerequest_promise(self):
        """#126351: the pointer must not promise the file forever, and the recovery line
        must never tell the model to blindly re-run the producing tool — that call may
        have been a mutation whose effect already landed."""
        msg = _build_persisted_message(
            preview="preview", has_more=True, original_size=50_000,
            file_path="/tmp/hermes-results/test123.txt")
        assert "re-run the original tool" not in msg
        assert "inspect the current state before retrying" in msg

# ── maybe_persist_tool_result ─────────────────────────────────────────

class TestMaybePersistToolResult:
    def test_below_threshold_returns_unchanged(self):
        content = "small result"
        result = maybe_persist_tool_result(
            content=content,
            tool_name="terminal",
            tool_use_id="tc_123",
            env=None,
            threshold=50_000,
        )
        assert result == content

    def test_above_threshold_with_env_persists(self):
        env = MagicMock()
        env.execute.return_value = {"output": "", "returncode": 0}
        content = "x" * 60_000
        result = maybe_persist_tool_result(
            content=content,
            tool_name="terminal",
            tool_use_id="tc_456",
            env=env,
            threshold=30_000,
        )
        assert PERSISTED_OUTPUT_TAG in result
        assert "tc_456.txt" in result
        assert len(result) < len(content)

    def test_persists_unwrapped_content_via_stdin(self):
        import json
        env = MagicMock()
        # Readability probe fails -> falls back to the in-sandbox write,
        # whose size probe returns unparseable output (best-effort success).
        env.execute.side_effect = [
            {"output": "", "returncode": 1},
            {"output": "", "returncode": 0},
            {"output": "", "returncode": 1},  # wc -c size probe: no answer
        ]
        env.get_temp_dir.return_value = ""
        raw = "line1\nline2\n" * 5_000
        content = json.dumps({"output": raw, "exit_code": 0, "error": None})
        result = maybe_persist_tool_result(
            content=content,
            tool_name="terminal",
            tool_use_id="tc_json",
            env=env,
            threshold=30_000,
        )
        assert PERSISTED_OUTPUT_TAG in result
        # Content is delivered through stdin (no longer embedded in the
        # command string — see test_large_content_via_stdin for why).
        assert env.execute.call_args_list[1][1]["stdin_data"].endswith("</tool-result-metadata>\n\n" + raw)

    def test_tool_use_id_cannot_escape_storage_dir(self):
        env = MagicMock()
        # Readability probe fails -> in-sandbox write is the reference path.
        env.execute.side_effect = [
            {"output": "", "returncode": 1},
            {"output": "", "returncode": 0},
            {"output": "", "returncode": 1},  # wc -c size probe: no answer
        ]
        env.get_temp_dir.return_value = ""
        content = "x" * 60_000
        result = maybe_persist_tool_result(
            content=content,
            tool_name="terminal",
            tool_use_id="../outside/$(whoami);x",
            env=env,
            threshold=30_000,
        )
        cmd = env.execute.call_args_list[1][0][0]
        target = cmd.split("cat > ", 1)[1].split(" <<", 1)[0]

        from tools.results import STORAGE_DIR

        assert f"Full output saved to: {STORAGE_DIR}/outside_whoami_x_" in result
        assert f"{STORAGE_DIR}/../" not in result
        assert target.startswith(f"{STORAGE_DIR}/outside_whoami_x_")
        assert "/../" not in target
        assert "$(whoami)" not in target
        assert ";" not in target

    def test_threshold_zero_forces_persist(self):
        env = MagicMock()
        env.execute.return_value = {"output": "", "returncode": 0}
        content = "even short content"
        result = maybe_persist_tool_result(
            content=content,
            tool_name="terminal",
            tool_use_id="tc_zero",
            env=env,
            threshold=0,
        )
        # Any non-empty content with threshold=0 should be persisted
        assert PERSISTED_OUTPUT_TAG in result

# ── enforce_turn_budget ───────────────────────────────────────────────

class TestEnforceTurnBudget:
    def test_under_budget_no_changes(self):
        msgs = [
            {"role": "tool", "tool_call_id": "t1", "content": "small"},
            {"role": "tool", "tool_call_id": "t2", "content": "also small"},
        ]
        result = enforce_turn_budget(msgs, env=None, config=BudgetConfig(turn_budget=200_000))
        assert result[0]["content"] == "small"
        assert result[1]["content"] == "also small"

    def test_medium_result_regression(self):
        """6 results of 42K chars each (252K total) — each under 100K default
        threshold but aggregate exceeds 200K budget. L3 should persist."""
        env = MagicMock()
        env.execute.return_value = {"output": "", "returncode": 0}
        msgs = [
            {"role": "tool", "tool_call_id": f"t{i}", "content": "x" * 42_000}
            for i in range(6)
        ]
        enforce_turn_budget(msgs, env=env, config=BudgetConfig(turn_budget=200_000))
        # At least some results should be persisted to get under 200K
        persisted_count = sum(
            1 for m in msgs if PERSISTED_OUTPUT_TAG in m["content"]
        )
        assert persisted_count >= 2  # Need to shed at least ~52K

    def test_empty_messages(self):
        result = enforce_turn_budget([], env=None, config=BudgetConfig(turn_budget=200_000))
        assert result == []

    def test_multimodal_results_count_their_text_and_spill_it(self):
        """Image-bearing results are part lists: the aggregate counts their text characters (not the number of
        parts) and spills the big text part, keeping images and the short notes inline."""
        img = {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AAAA"}}
        msgs = [{"role": "tool", "tool_call_id": f"mm{i}",
                 "content": [{"type": "text", "text": "x" * 60_000}, {"type": "text", "text": "scale note"}, img]}
                for i in range(6)]
        enforce_turn_budget(msgs, env=None, config=BudgetConfig(turn_budget=200_000))
        assert sum(PERSISTED_OUTPUT_TAG in m["content"][0]["text"] for m in msgs) >= 2
        assert all(m["content"][1]["text"] == "scale note" and m["content"][2] == img for m in msgs)

    def test_a_whole_skill_over_the_budget_spills_only_what_the_rest_of_the_batch_exceeds(self):
        """skill_view loads whole and sits outside the turn budget: a skill bigger than the budget neither
        spills itself nor forces every small sibling result out to make room it can't free."""
        env = MagicMock()
        env.execute.return_value = {"output": "", "returncode": 0}
        skill = "s" * 250_000
        msgs = [{"role": "tool", "tool_call_id": "sk", "name": "skill_view", "content": skill},
                {"role": "tool", "tool_call_id": "ok", "name": "terminal", "content": "done"},
                {"role": "tool", "tool_call_id": "b1", "name": "terminal", "content": "x" * 120_000},
                {"role": "tool", "tool_call_id": "b2", "name": "terminal", "content": "y" * 110_000}]
        enforce_turn_budget(msgs, env=env, config=BudgetConfig(turn_budget=200_000))
        assert msgs[0]["content"] == skill and msgs[1]["content"] == "done"
        assert PERSISTED_OUTPUT_TAG in msgs[2]["content"]
        assert msgs[3]["content"] == "y" * 110_000

    @pytest.mark.parametrize("multimodal", [False, True])
    def test_large_result_quoting_the_tag_is_spilled_before_a_small_sibling(self, multimodal):
        quoting = f'TAG = "{PERSISTED_OUTPUT_TAG}"\n{PERSISTED_OUTPUT_TAG}\n' + "x" * 30_000
        msgs = [
            {"role": "tool", "tool_call_id": "big",
             "content": [{"type": "text", "text": quoting}] if multimodal else quoting},
            {"role": "tool", "tool_call_id": "small", "content": "small sibling"},
        ]
        enforce_turn_budget(msgs, env=None, config=BudgetConfig(turn_budget=10_000))
        big = msgs[0]["content"][0]["text"] if multimodal else msgs[0]["content"]
        with open(extract_persisted_path(big), encoding="utf-8") as fh:
            assert fh.read() == quoting
        assert msgs[1]["content"] == "small sibling"

    @pytest.mark.parametrize("call_id", ["call_1", "call:1/" + "a" * 200])
    @pytest.mark.parametrize("tool_name", ["terminal", "web_extract", "mcp_srv_tool"])
    @pytest.mark.parametrize("shape", ["plain", "parts", "joined", "json"])
    def test_spilled_result_keeps_its_original_file(self, shape, tool_name, call_id):
        """Spill, build the message the way the executor does, then enforce: the file still holds the original."""
        from agent.tool_dispatch_helpers import make_tool_result_message
        config = BudgetConfig(turn_budget=1)
        originals = {call_id: "first " * 30_000, f"{call_id}_part1": "second " * 30_000}
        spilled = [maybe_persist_tool_result(text, tool_name, rid, config=config) for rid, text in originals.items()]
        content = {
            "plain": spilled[0] + "\n\nappended note",
            "parts": [{"type": "text", "text": text} for text in spilled],
            "joined": "\n".join(["caption", *spilled]),
            "json": json.dumps({"error": "no image input", "text_summary": spilled[0]}),
        }[shape]
        message = make_tool_result_message(tool_name, content, call_id)
        before = message["content"]
        enforce_turn_budget([message], env=None, config=config)
        assert message["content"] == before
        for text, original in zip(spilled, originals.values()):
            with open(extract_persisted_path(text), encoding="utf-8") as fh:
                assert fh.read() == original

    @pytest.mark.parametrize("tool_name, raw_ids", [
        ("web_extract", ["call_untrusted_tool_result_1"]),  # the wrapper rewrites this token inside the saved path
        ("terminal", ["|abc", ""]),  # the message id is normalised to "" after the spill
        ("terminal", ["same", "same"]),
    ])
    def test_budget_never_writes_over_a_saved_original(self, tool_name, raw_ids):
        from agent.tool_dispatch_helpers import make_tool_result_message
        config = BudgetConfig(turn_budget=1)
        saved, messages = {}, []
        for n, raw_id in enumerate(raw_ids):
            original = f"result {n} " * 20_000
            spilled = maybe_persist_tool_result(original, tool_name, raw_id, config=config, threshold=1)
            saved[extract_persisted_path(spilled)] = original  # equal ids: the later save already won
            messages.append(make_tool_result_message(tool_name, spilled, raw_id))
        enforce_turn_budget(messages, env=None, config=config)
        for path, original in saved.items():
            with open(path, encoding="utf-8") as fh:
                assert fh.read() == original

    def test_budget_spill_of_a_small_part_keeps_a_later_parts_original(self):
        from agent.tool_executor import _persist_multimodal_text_parts
        config = BudgetConfig(default_result_size=10_000, turn_budget=1)
        texts = ["A" * 30_000, "small b", "C" * 30_000]
        envelope = {"_multimodal": True, "content": [{"type": "text", "text": text} for text in texts]}
        parts = _persist_multimodal_text_parts(envelope, "terminal", "mm", None, config)["content"]
        paths = [extract_persisted_path(parts[i]["text"]) for i in (0, 2)]
        enforce_turn_budget([{"role": "tool", "tool_call_id": "mm", "content": parts}], env=None, config=config)
        for path, original in zip(paths, (texts[0], texts[2])):
            with open(path, encoding="utf-8") as fh:
                assert fh.read() == original

    def test_results_sharing_an_id_are_saved_separately(self):
        messages = [{"role": "tool", "tool_call_id": "same", "content": char * 30_000} for char in "ab"]
        enforce_turn_budget(messages, env=None, config=BudgetConfig(turn_budget=1))
        for message, char in zip(messages, "ab"):
            with open(extract_persisted_path(message["content"]), encoding="utf-8") as fh:
                assert fh.read() == char * 30_000

    @pytest.mark.parametrize("ids", [{"tool_call_id": "same"}, {"tool_call_id": None}, {}])
    @pytest.mark.parametrize("multimodal", [False, True])
    def test_enforcing_a_slice_again_keeps_every_original(self, multimodal, ids):
        config = BudgetConfig(turn_budget=1)
        texts = [char * 30_000 for char in "abc"]
        messages = [{"role": "tool", **ids, "content": [{"type": "text", "text": t}] if multimodal else t} for t in texts]
        enforce_turn_budget(messages, env=None, config=config)
        once = [message["content"] for message in messages]
        for start in range(3):
            enforce_turn_budget(messages[start:], env=None, config=config)
        assert [message["content"] for message in messages] == once
        for content, text in zip(once, texts):
            with open(extract_persisted_path(content[0]["text"] if multimodal else content), encoding="utf-8") as fh:
                assert fh.read() == text

    def test_a_later_turn_reusing_a_call_id_keeps_the_earlier_original(self):
        paths = []
        for char in "ab":
            message = {"role": "tool", "tool_call_id": "same", "content": char * 30_000}
            enforce_turn_budget([message], env=None, config=BudgetConfig(turn_budget=1))
            paths.append(extract_persisted_path(message["content"]))
        for path, char in zip(paths, "ab"):
            with open(path, encoding="utf-8") as fh:
                assert fh.read() == char * 30_000

    @pytest.mark.parametrize("content", [{PERSISTED_OUTPUT_TAG: 1}, {"a": 1}, None])
    def test_content_that_is_not_text_does_not_stop_a_large_sibling(self, content):
        messages = [{"role": "tool", "tool_call_id": "odd", "content": content},
                    {"role": "tool", "tool_call_id": "big", "content": "x" * 30_000}]
        enforce_turn_budget(messages, env=None, config=BudgetConfig(turn_budget=0))
        assert messages[0]["content"] == content
        assert extract_persisted_path(messages[1]["content"])

    @pytest.mark.parametrize("multimodal", [False, True])
    def test_enforcing_twice_changes_nothing_more(self, multimodal):
        text = "x" * 30_000
        message = {"role": "tool", "tool_call_id": "c", "content": [{"type": "text", "text": text}] if multimodal else text}
        config = BudgetConfig(turn_budget=1)
        enforce_turn_budget([message], env=None, config=config)
        once = message["content"]
        path = extract_persisted_path(once[0]["text"] if multimodal else once)
        files = sorted(get_spillover_dir().iterdir())
        with open(path, encoding="utf-8") as fh:
            assert fh.read() == text
        enforce_turn_budget([message], env=None, config=config)
        assert message["content"] == once
        assert sorted(get_spillover_dir().iterdir()) == files

    @pytest.mark.parametrize("shape", ["plain", "parts", "json", "json in json", "json u000a", "json u000A in json",
                                       "crlf", "crlf json", "crlf json in json", "crlf json u000d", "crlf six json deep"])
    @pytest.mark.parametrize("saved_as", ["call_B", "call_B_observed_0123", "renamed"])
    def test_a_saved_message_is_left_alone_whatever_name_it_was_saved_under(self, saved_as, shape):
        """The executor saves a rebuilt row under an id of its own."""
        config = BudgetConfig(turn_budget=1)
        text = maybe_persist_tool_result("x" * 60_000, "terminal", saved_as, config=config, threshold=1)
        crlf = six_deep = text.replace("\n", "\r\n")
        for _ in range(6):
            six_deep = json.dumps({"r": six_deep})
        content = {"plain": text, "crlf": crlf, "crlf six json deep": six_deep, "crlf json": json.dumps({"text_summary": crlf}),
                   "crlf json in json": json.dumps({"result": json.dumps({"text_summary": crlf})}),
                   "crlf json u000d": json.dumps({"text_summary": crlf}).replace("\\r\\n", "\\u000d\\u000a"),
                   "parts": [{"type": "text", "text": text}], "json": json.dumps({"text_summary": text}),
                   "json in json": json.dumps({"result": json.dumps({"text_summary": text})}),
                   "json u000a": json.dumps({"text_summary": text}).replace("\\n", "\\u000a"),
                   "json u000A in json": json.dumps({"result": json.dumps({"text_summary": text}).replace("\\n", "\\u000A")})}[shape]
        message = {"role": "tool", "tool_call_id": "call_B", "content": content}
        files = sorted(get_spillover_dir().iterdir())
        enforce_turn_budget([message], env=None, config=config)
        assert message["content"] == content
        assert sorted(get_spillover_dir().iterdir()) == files

    def test_header_words_far_from_the_tag_do_not_make_a_saved_message(self):
        text = PERSISTED_OUTPUT_TAG + "." * 81 + "This tool result was too large (" + "x" * 30_000
        message = {"role": "tool", "tool_call_id": "c", "content": text}
        enforce_turn_budget([message], env=None, config=BudgetConfig(turn_budget=1))
        with open(extract_persisted_path(message["content"]), encoding="utf-8") as fh:
            assert fh.read() == text

    @pytest.mark.parametrize("multimodal", [False, True])
    @pytest.mark.parametrize("grown", ["hint", "joined"])
    def test_a_saved_message_that_grew_large_is_left_alone(self, grown, multimodal):
        """A directory hint can add 32k characters, and flattened parts can join many saved messages. Saving that again
        would hide the original's path from the retention sweep and its outcome from is_unfinished_tool_result."""
        spilled = [maybe_persist_tool_result("x" * 60_000, "terminal", f"call_{n}", threshold=1) for n in range(20)]
        text = spilled[0] + "\n\n" + "hint " * 6_000 if grown == "hint" else "caption " * 500 + "\n".join(spilled)
        content = [{"type": "text", "text": text}] if multimodal else text
        message = {"role": "tool", "tool_call_id": "call_0", "content": content}
        files = sorted(get_spillover_dir().iterdir())
        enforce_turn_budget([message], env=None, config=BudgetConfig(turn_budget=1))
        assert message["content"] == content
        assert sorted(get_spillover_dir().iterdir()) == files

    @pytest.mark.parametrize("multimodal", [False, True])
    def test_a_failed_save_of_equal_text_leaves_the_earlier_file_whole(self, multimodal):
        from tools import results
        text, config = "x" * 30_000, BudgetConfig(turn_budget=1)
        first, second = ({"role": "tool", "tool_call_id": "same", "content": [{"type": "text", "text": text}] if multimodal else text}
                         for _ in range(2))
        enforce_turn_budget([first], env=None, config=config)
        real_stat = os.stat

        def failing_stat(path, *args, **kwargs):
            if str(path).endswith(".txt"):
                raise OSError("disk error after the write")
            return real_stat(path, *args, **kwargs)

        with patch.object(results.os, "stat", failing_stat):
            enforce_turn_budget([second], env=None, config=config)
        kept, failed = (m["content"][0]["text"] if multimodal else m["content"] for m in (first, second))
        assert extract_persisted_path(failed) is None
        with open(extract_persisted_path(kept), encoding="utf-8") as fh:
            assert fh.read() == text
        assert len(list(get_spillover_dir().iterdir())) == 2  # the failed save went to a file of its own

    def test_a_large_skill_view_is_never_saved_by_the_budget(self):
        skill, other = ({"role": "tool", "name": name, "tool_call_id": name, "content": "x" * 50_000}
                        for name in ("skill_view", "terminal"))
        enforce_turn_budget([skill, other], env=None, config=BudgetConfig(turn_budget=1))
        assert skill["content"] == "x" * 50_000
        assert extract_persisted_path(other["content"])

    def test_a_malformed_call_id_is_saved(self):
        message = {"role": "tool", "tool_call_id": "call_\ud800", "content": "x" * 30_000}
        enforce_turn_budget([message], env=None, config=BudgetConfig(turn_budget=1))
        assert extract_persisted_path(message["content"])

    def test_small_turn_with_structured_content_is_left_alone(self):
        messages = [{"role": "tool", "tool_call_id": "a", "content": {"a": 1}}]
        assert enforce_turn_budget(messages, env=None, config=BudgetConfig()) == [
            {"role": "tool", "tool_call_id": "a", "content": {"a": 1}}]

    @pytest.mark.parametrize("call_id", ["call_1", "call:1/" + "a" * 200])
    @pytest.mark.parametrize("shape", ["joined", "json"])
    def test_later_part_reference_survives_flattening_when_the_first_save_failed(self, shape, call_id):
        """The first part's write fails (inline preview, no file), so the flattened text names only ``_part1``."""
        from agent.tool_dispatch_helpers import make_tool_result_message
        from agent.tool_executor import _persist_multimodal_text_parts
        from tools import results
        config = BudgetConfig(default_result_size=10_000, turn_budget=1)
        envelope = {"_multimodal": True, "content": [{"type": "text", "text": char * 30_000} for char in "ab"]}
        real_write, failures = results._write_to_spillover, [None]
        with patch.object(results, "_write_to_spillover",
                          lambda *args, **kw: failures.pop() if failures else real_write(*args, **kw)):
            parts = _persist_multimodal_text_parts(envelope, "terminal", call_id, None, config)["content"]
        first, later = (part["text"] for part in parts)
        assert extract_persisted_path(first) is None and extract_persisted_path(later)
        content = f"{first}\n{later}" if shape == "joined" else json.dumps({"text_summary": f"{first}\n{later}"})
        message = make_tool_result_message("terminal", content, call_id)
        enforce_turn_budget([message], env=None, config=config)
        assert message["content"] == content

# ── Per-tool threshold integration ────────────────────────────────────

class TestPerToolThresholds:
    """Verify registry wiring for per-tool thresholds."""

    def test_read_file_registry_cap_is_finite(self):
        """read_file must keep a finite registry cap (Layer 2 safety net)."""
        from tools.registry import registry
        try:
            import tools.builtin.files.tool
            val = registry.get_max_result_size("read_file", default=0)
            # float('inf') disables the Layer 2 result-size guard.
            assert 0 < val < float("inf"), val
        except ImportError:
            pytest.skip("file_tools not importable in test env")

    def test_search_files_threshold(self):
        from tools.registry import registry
        try:
            import tools.builtin.files.tool
            val = registry.get_max_result_size("search_files", default=0)
            assert 0 < val < float("inf"), val
        except ImportError:
            pytest.skip("file_tools not importable in test env")

# ── Host-side spillover ($HERMES_HOME/cache/spillover) ────────────────

class TestSpillover:
    @pytest.fixture(autouse=True)
    def _isolated_home(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
        # Reset the once-per-process prune flag so each test is independent.
        import tools.results as trs
        monkeypatch.setattr(trs, "_spillover_pruned_homes", set())
        yield

    def test_env_none_persists_to_spillover(self):
        """No active sandbox env (MCP-only / cron session) must persist
        host-side instead of inline-truncating — the guglielmo bundle bug."""
        content = "x" * 60_000
        result = maybe_persist_tool_result(
            content=content,
            tool_name="tool_call",
            tool_use_id="tc_mcp_1",
            env=None,
            threshold=30_000,
        )
        assert PERSISTED_OUTPUT_TAG in result
        assert "could not be saved" not in result
        spill_file = get_spillover_dir() / "tc_mcp_1.txt"
        assert spill_file.exists()
        assert spill_file.read_text(encoding="utf-8") == content
        assert str(spill_file) in result

    def test_local_env_persists_to_spillover_not_sandbox(self):
        """LocalEnvironment routes host-side: no env.execute() shell-out."""
        from terminal_backends.local import LocalEnvironment

        env = MagicMock(spec=LocalEnvironment)
        env.uses_host_filesystem = LocalEnvironment.uses_host_filesystem
        content = "y" * 60_000
        result = maybe_persist_tool_result(
            content=content,
            tool_name="terminal",
            tool_use_id="tc_local_1",
            env=env,
            threshold=30_000,
        )
        assert PERSISTED_OUTPUT_TAG in result
        assert (get_spillover_dir() / "tc_local_1.txt").exists()
        env.execute.assert_not_called()

    def test_remote_env_probe_success_references_mounted_path(self):
        """Remote env: host-side write is canonical; when the sandbox can read
        the mounted/synced spillover path, the reference uses it and no
        in-sandbox copy is written."""
        env = MagicMock()  # not a LocalEnvironment
        env.execute.return_value = {"output": "", "returncode": 0}  # probe OK
        content = "z" * 60_000
        result = maybe_persist_tool_result(
            content=content,
            tool_name="terminal",
            tool_use_id="tc_remote_1",
            env=env,
            threshold=30_000,
        )
        assert PERSISTED_OUTPUT_TAG in result
        # Canonical host copy always exists now.
        assert (get_spillover_dir() / "tc_remote_1.txt").exists()
        # Only the readability probe ran — no cat-into-sandbox call.
        assert env.execute.call_count == 1
        assert "test -r" in env.execute.call_args[0][0]

    def test_remote_env_probe_failure_falls_back_to_sandbox_write(self):
        """Persistent containers without the spillover mount still get a
        readable in-sandbox copy."""
        env = MagicMock()
        env.execute.side_effect = [
            {"output": "", "returncode": 1},  # probe: not readable
            {"output": "", "returncode": 0},  # cat > sandbox path
            {"output": "60000\n", "returncode": 0},  # wc -c verification
        ]
        env.get_temp_dir.return_value = "/tmp"
        content = "z" * 60_000
        result = maybe_persist_tool_result(
            content=content,
            tool_name="terminal",
            tool_use_id="tc_remote_2",
            env=env,
            threshold=30_000,
        )
        assert PERSISTED_OUTPUT_TAG in result
        assert "/tmp/hermes-results/tc_remote_2.txt" in result
        assert env.execute.call_count == 3
        # Host canonical copy exists regardless.
        assert (get_spillover_dir() / "tc_remote_2.txt").exists()

    def test_spillover_write_failure_falls_back_to_inline(self, monkeypatch):
        import tools.results as trs
        monkeypatch.setattr(trs, "_write_to_spillover", lambda *a, **k: None)
        content = "w" * 60_000
        result = maybe_persist_tool_result(
            content=content,
            tool_name="tool_call",
            tool_use_id="tc_fail_1",
            env=None,
            threshold=30_000,
        )
        assert "could not be saved" in result
        assert PERSISTED_OUTPUT_TAG not in result

    def test_cleanup_spillover_cache_removes_old_keeps_new(self):
        import os
        import time as _time

        spill_dir = get_spillover_dir()
        spill_dir.mkdir(parents=True, exist_ok=True)
        old = spill_dir / "old.txt"
        new = spill_dir / "new.txt"
        old.write_text("old", encoding="utf-8")
        new.write_text("new", encoding="utf-8")
        stale = _time.time() - (48 * 3600)
        os.utime(old, (stale, stale))

        removed = cleanup_spillover_cache(max_age_hours=24)

        assert removed == 1
        assert not old.exists()
        assert new.exists()

    def test_gateway_housekeeping_keeps_spills_for_the_retention_window(self, monkeypatch):
        """#126351: the hourly gateway sweep must not apply the 24h media age to spills — a
        25h-old unreferenced spill survives, a 100-day orphan is still reclaimed."""
        import os
        import time as _time

        import tools.results as trs
        from gateway.run_housekeeping_disk import housekeeping_media_caches
        spill_dir = get_spillover_dir()
        spill_dir.mkdir(parents=True, exist_ok=True)
        recent, orphan = spill_dir / "recent.txt", spill_dir / "orphan.txt"
        for path, hours in ((recent, 25), (orphan, 100 * 24)):
            path.write_text("spill", encoding="utf-8")
            stale = _time.time() - hours * 3600
            os.utime(path, (stale, stale))

        monkeypatch.setattr(trs, "_spillover_retention_hours", lambda: 90 * 24)
        housekeeping_media_caches()

        assert recent.exists()
        assert not orphan.exists()

    def test_retention_hours_reads_session_retention_days(self, monkeypatch):
        import hermes_cli.config
        import tools.results as trs

        monkeypatch.setattr(
            hermes_cli.config, "load_config_readonly",
            lambda: {"sessions": {"retention_days": 7}})
        assert trs._spillover_retention_hours() == 7 * 24

    def test_retention_hours_defaults_and_falls_back(self, monkeypatch):
        import hermes_cli.config
        import tools.results as trs

        monkeypatch.setattr(hermes_cli.config, "load_config_readonly", dict)
        assert trs._spillover_retention_hours() == 90 * 24

        def _boom():
            raise RuntimeError("config unreadable")

        monkeypatch.setattr(hermes_cli.config, "load_config_readonly", _boom)
        assert trs._spillover_retention_hours() == trs.SPILLOVER_MAX_AGE_HOURS

        monkeypatch.setattr(
            hermes_cli.config, "load_config_readonly",
            lambda: {"sessions": {"retention_days": -5}})
        assert trs._spillover_retention_hours() == trs.SPILLOVER_MAX_AGE_HOURS

        # 0 is a legal prune setting (ended sessions go at once) but open sessions survive it;
        # a 0h spill window would delete the file the first spill just wrote.
        monkeypatch.setattr(
            hermes_cli.config, "load_config_readonly",
            lambda: {"sessions": {"retention_days": 0}})
        assert trs._spillover_retention_hours() == trs.SPILLOVER_MAX_AGE_HOURS

        # YAML ``.inf`` / ``.nan`` parse as floats; int() on them raises and used to
        # silently kill every sweep after the once-per-home flag was set.
        monkeypatch.setattr(
            hermes_cli.config, "load_config_readonly",
            lambda: {"sessions": {"retention_days": float("inf")}})
        assert trs._spillover_retention_hours() == trs.SPILLOVER_MAX_AGE_HOURS
        monkeypatch.setattr(
            hermes_cli.config, "load_config_readonly",
            lambda: {"sessions": {"retention_days": float("nan")}})
        assert trs._spillover_retention_hours() == trs.SPILLOVER_MAX_AGE_HOURS

    def test_cleanup_missing_dir_returns_zero(self):
        assert cleanup_spillover_cache() == 0

    def test_first_spill_prunes_expired_files(self, monkeypatch):
        """The once-per-process prune fires on the first host-side spill."""
        import os
        import time as _time

        import tools.results as trs
        spill_dir = get_spillover_dir()
        spill_dir.mkdir(parents=True, exist_ok=True)
        old = spill_dir / "ancient.txt"
        old.write_text("ancient", encoding="utf-8")
        stale = _time.time() - (48 * 3600)
        os.utime(old, (stale, stale))

        # The prune default is the session retention window (>= 24h), so pin a
        # one-day retention to prove the sweep actually fires on a 48h-old file.
        monkeypatch.setattr(trs, "_spillover_retention_hours", lambda: 24)
        maybe_persist_tool_result(
            content="v" * 60_000,
            tool_name="tool_call",
            tool_use_id="tc_prune_1",
            env=None,
            threshold=30_000,
        )

        assert not old.exists()
        assert (spill_dir / "tc_prune_1.txt").exists()

    def test_read_file_on_pruned_archive_says_expired(self, tmp_path, monkeypatch):
        """A pruned archive's pointer read via read_file says "expired", not a generic miss;
        an ordinary missing file keeps the plain not-found result."""
        monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
        monkeypatch.chdir(tmp_path)
        from tools.builtin.files.tool import read_file_tool
        out = maybe_persist_tool_result(content="z" * 50_000, tool_name="terminal",
                                        tool_use_id="tc_expired_1", env=None, threshold=30_000)
        path = extract_persisted_path(out)
        assert path
        os.remove(path)

        expired = json.loads(read_file_tool(path, task_id="t_expired_archive"))
        plain = json.loads(read_file_tool(str(tmp_path / "nope.txt"), task_id="t_expired_archive"))

        assert expired["error"].startswith("File not found:")
        assert expired.get("expired") is True and "expired" in expired["hint"]
        assert "expired" not in plain and "expired" not in (plain.get("hint") or "")

# ── recovery hint in the persisted preview ────────────────────────────

# ── MCP envelope unwrapping (#90426) ──────────────────────────────────

class TestPageableText:
    """Only the MCP handler's own envelope shape is unwrapped; every other JSON stays opaque."""

    def test_single_result_envelope_is_unwrapped(self):
        assert _pageable_text(json.dumps({"result": "line one\nline two"})).content == "line one\nline two"

    def test_literal_mcp_trailer_is_not_structured_metadata(self):
        marker = "\n\n<mcp-result-metadata>\n"
        end = "\n</mcp-result-metadata>\n"
        fields = {"structuredContent": {"status": "pass"}}
        rendered = _pageable_text(json.dumps({"result": "report", **fields})).content
        assert rendered == "report" + marker + json.dumps(fields, indent=1) + end
        for text in (rendered, rendered + marker + "{}" + end, "π\n" + rendered):
            for extras in ({}, fields):
                page = _pageable_text(json.dumps({"result": text, **extras}))
                body, sep, trailer = page.content.rpartition(marker)
                assert sep and body == text
                assert trailer.endswith(end) and json.loads(trailer[:-len(end)]) == extras

    @pytest.mark.parametrize("value", ["see <mcp-result-metadata> for details", "\n\n<mcp-result-metadata>\n",
                                       "\u2028\u2028<mcp-result-metadata>\u2028"])
    def test_json_mentioning_mcp_tag_stays_parseable(self, value):
        report = {"label": value, "rows": list(range(11000))}
        text = json.dumps(report, indent=1, ensure_ascii=False)
        page = _pageable_text(json.dumps({"result": text}))
        assert json.loads(page.content) == report
        assert page.content == text and not page.preview_lead

    def test_json_marker_check_does_not_convert_large_integers(self):
        text = '{"label":"\u2028\u2028<mcp-result-metadata>\u2028","large":' + '9' * 5000 + '}'
        page = _pageable_text(json.dumps({"result": text}))
        assert page.content == text and not page.preview_lead

    def test_mcp_fields_cannot_insert_marker_lines_in_numbered_view(self):
        value = "α\u2028<mcp-result-metadata>\x85\\u2028\u2029β"
        fields = {"structuredContent": {value: [value]}, "_meta": {"label": value}}
        view, _ = pageable_archive_text(json.dumps({"result": "report", **fields}), "archive.json", 2000)
        lines = view.splitlines()
        assert lines.count("<mcp-result-metadata>") == 1
        assert json.loads("\n".join(lines[3:-1])) == fields
        assert "α" in view

    def test_deep_report_and_quoted_copy_remain_distinct(self):
        depth = 20000
        text = "[" * depth + '"' + "x" * 51000 + '"' + "]" * depth
        actual = _pageable_text(json.dumps({"result": text, "structuredContent": {"status": "pass"}}))
        literal = _pageable_text(json.dumps({"result": actual.content}))
        assert literal.text == actual.content
        assert literal.trail.endswith("\n{}\n</mcp-result-metadata>\n")
        valid = text.replace("xxx", "\u2028\u2028<mcp-result-metadata>\u2028", 1)
        assert _pageable_text(json.dumps({"result": valid})).content == valid

    @pytest.mark.parametrize("ending", ["", "\n"])
    @pytest.mark.parametrize("gap", ["\n", "\n\n"])
    def test_xml_root_named_like_metadata_stays_parseable(self, ending, gap):
        text = ('<?xml version="1.0"?>' + gap + '<mcp-result-metadata>\n{part one}\n' + '<entry>example</entry>\n' * 2500
                + '{part two}\n</mcp-result-metadata>' + ending)
        for report in (text, text.replace("{part one}", '{\n "structuredContent": ').replace("{part two}", "}")):
            page = _pageable_text(json.dumps({"result": report}))
            assert page.content == report and not page.preview_lead

    def test_envelope_metadata_is_kept_after_the_text(self):
        out = _pageable_text(json.dumps({"result": "text\n", "structuredContent": {"answer": 42}})).content
        text, marker, tail = out.partition("\n\n<mcp-result-metadata>\n")
        assert text == "text\n"
        assert marker
        assert json.loads(tail.split("\n</mcp-result-metadata>")[0]) == {"structuredContent": {"answer": 42}}

    @pytest.mark.parametrize(
        "content",
        [
            json.dumps({"output": "line\n", "exit_code": 0}),      # ordinary tool JSON
            json.dumps({"result": "line\n", "exit_code": 0}),      # unknown sibling key
            json.dumps([{"result": "line\n"}]),                    # not an object
            json.dumps({"result": {"blob": "line\n"}}),            # structuredContent-only style
            json.dumps({"structuredContent": {"a": 1}}),           # no model-facing text at all
            json.dumps({"result": ""}),                            # empty text
            "not json at all",
            "plain text result",
        ],
    )
    def test_unrecognized_content_is_verbatim(self, content):
        assert _pageable_text(content).content == content

class TestMcpEnvelopeSpillover:
    """An oversized MCP result spills its pageable text, not one escaped JSON line (#90426)."""

    @pytest.fixture(autouse=True)
    def _isolated_home(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
        import tools.results as trs
        monkeypatch.setattr(trs, "_spillover_pruned_homes", set())
        yield

    def test_envelope_spills_real_newlines(self):
        markdown = "# Research guide\n\n" + "pageable content\n" * 4_000
        envelope = json.dumps({"result": markdown}, ensure_ascii=False)
        assert len(envelope) > 30_000

        result = maybe_persist_tool_result(
            content=envelope, tool_name="mcp__archive__read_guide", tool_use_id="tc_mcp_text",
            env=None, threshold=30_000)

        assert PERSISTED_OUTPUT_TAG in result
        spill_file = get_spillover_dir() / "tc_mcp_text.txt"
        assert spill_file.read_text(encoding="utf-8") == markdown
        # read_file offset/limit is only usable if the preview is the text too.
        preview = result.split("Preview (first", 1)[1]
        assert "# Research guide" in preview
        assert "\\n" not in preview

    @pytest.mark.parametrize("newline", ["\n", "\r\n", "\r", "\u2028", "\x85"])
    @pytest.mark.parametrize("strip_final", [False, True])
    def test_archive_read_distinguishes_quoted_trailer(self, newline, strip_final):
        from tools.builtin.files.tool import read_file_tool

        actual = json.dumps({"result": "row α", "structuredContent": {"status": "pass"}})
        quote = _pageable_text(actual).content
        if strip_final:
            quote = quote.rstrip("\n")
        quote = quote.replace("\n", newline)
        literal = json.dumps({"result": quote})
        pages = []
        for i, raw in enumerate((actual, literal)):
            path, _ = write_pruned_original(raw, "report", "mcp__test__report", str(i))
            with open(path, "rb") as archive:
                assert archive.read() == raw.encode()
            pages.append(json.loads(read_file_tool(path, task_id="archive_quote"))["content"])
        assert pages[0] != pages[1]
        assert "Only the final" in pages[1] and "Only the final" not in pages[0]
        assert _pageable_text(literal).text == quote

    def test_quoted_boundary_explained_in_preview_and_pruned_view(self):
        report = "body line\n" * 5000
        for quoted, suffix in [(True, "\n\n<mcp-result-metadata>\n{}\n</mcp-result-metadata>\n"),
                               (False, "see <mcp-result-metadata> for details")]:
            raw = json.dumps({"result": report + suffix})
            preview = maybe_persist_tool_result(content=raw, tool_name="mcp__probe__report",
                                               tool_use_id=f"tc_quote_{quoted}", env=None, threshold=30000)
            view, _ = pageable_archive_text(raw, "archive.json", 2000)
            notice = "Only the final <mcp-result-metadata> block is metadata"
            assert (notice in preview) == quoted
            assert view.startswith(notice) == quoted
            assert view.endswith(_pageable_text(raw).content)

    def test_unicode_metadata_does_not_clip_plain_spill(self):
        label = "a" * 1976 + "\u2028ENDVALUE"
        raw = json.dumps({"result": "line\n" * 9000, "structuredContent": {"label": label}})
        preview = maybe_persist_tool_result(content=raw, tool_name="mcp__probe__report",
                                            tool_use_id="tc_unicode", env=None)
        from tools.builtin.files.tool import read_file_tool
        page = json.loads(read_file_tool(extract_persisted_path(preview), offset=9001, limit=20,
                                         task_id="unicode_spill"))
        assert "ENDVALUE" in page["content"] and not page.get("truncated_lines")

    def test_wrapping_cannot_turn_quoted_fields_into_real_fields(self):
        body = "z" * 2001 + "\n" + "x" * 2000
        actual = json.dumps({"result": body, "structuredContent": {"status": "pass"}})
        literal = json.dumps({"result": body + "\u2028" + _pageable_text(actual).trail[2:]})
        real, quoted = [pageable_archive_text(raw, "a.json", 2000)[0] for raw in (actual, literal)]
        assert real.splitlines() != quoted.splitlines()

    @pytest.mark.parametrize("width", [32, 80, 2000])
    def test_copy_of_wrapped_escape_is_not_metadata(self, width):
        def view(raw):
            return pageable_archive_text(raw, "report.json", width)[0].splitlines()

        xml = ('<?xml version="1.0"?>\n\n<mcp-result-metadata>\n{\n<entry>' + "a" * (width - 15)
               + '</entry>\n}\n</mcp-result-metadata>')
        assert view(json.dumps({"result": xml})) == xml.splitlines()
        for suffix in ("\nB", "\tB", "\\B", "\x01B"):
            field = "A" * (width - len('  "s": "') - 1) + suffix
            original = json.dumps({"result": "report", "structuredContent": {"s": field}})
            lines = view(original)
            assert lines[5].endswith("\\")
            assert view(json.dumps({"result": "\n".join(lines)})) != lines

    def test_wrap_inside_quoted_object_header(self):
        for sep in ("\u2028", "\x85", "\r", "\v"):
            prefix = sep * 2 + "<mcp-result-metadata>" + sep + "{"
            body = "y" * 2001 + "\n" + "x" * (2000 - len(prefix))
            real = json.dumps({"result": body, "structuredContent": {"status": "pass"}})
            rest = _pageable_text(real).trail.split("{\n", 1)[1]
            literal = json.dumps({"result": body + prefix + rest})
            a, b = [pageable_archive_text(r, "a.json", 2000)[0] for r in (real, literal)]
            assert a.splitlines() != b.splitlines()

    def test_metadata_survives_after_the_text(self):
        markdown = "body line\n" * 5_000
        envelope = json.dumps({"result": markdown, "structuredContent": {"count": 5_000}})
        maybe_persist_tool_result(
            content=envelope, tool_name="mcp__archive__structured", tool_use_id="tc_mcp_meta",
            env=None, threshold=30_000)

        spill = (get_spillover_dir() / "tc_mcp_meta.txt").read_text(encoding="utf-8")
        text, _, tail = spill.partition("\n\n<mcp-result-metadata>\n")
        assert text == markdown
        assert json.loads(tail.split("\n</mcp-result-metadata>")[0]) == {"structuredContent": {"count": 5_000}}

    def test_builtin_tool_spills_newlines_and_metadata(self):
        output = "terminal output line\n" * 2_000
        content = json.dumps({"output": output, "exit_code": 0, "error": None})
        result = maybe_persist_tool_result(
            content=content, tool_name="terminal", tool_use_id="tc_terminal_text",
            env=None, threshold=30_000)

        assert PERSISTED_OUTPUT_TAG in result
        spill = (get_spillover_dir() / "tc_terminal_text.txt").read_text(encoding="utf-8")
        head, _, text = spill.partition("\n</tool-result-metadata>\n\n")
        assert text == output
        assert json.loads(head.removeprefix("<tool-result-metadata>\n")) == {
            "error": None, "exit_code": 0, "text_field": "output"}
        assert '"exit_code": 0' in result

    def test_lists_and_dicts_follow_the_text_so_the_preview_shows_it(self):
        body = "# Big skill\n\n" + "".join(f"Step {i}: do the thing carefully.\n" for i in range(3_000))
        payload = {
            "success": True,
            "name": "big-skill",
            "description": "Use when testing spill layout.",
            "tags": ["Testing", "Spill"],
            "content": body,
            "skill_dir": "/srv/skills/testing/big-skill",
            "linked_files": {"references": [f"references/topic-{i}.md" for i in range(60)]},
            "usage_hint": "To view linked files, call skill_view(name, file_path).",
            "metadata": {"hermes": {"tags": ["Testing"], "related_skills": []}},
        }
        result = maybe_persist_tool_result(
            content=json.dumps(payload, ensure_ascii=False), tool_name="skill_view",
            tool_use_id="tc_skill_layout", env=None, threshold=30_000)

        preview = result.split("Preview (first", 1)[1]
        assert body[:1_000] in preview
        assert '"name": "big-skill"' in preview
        spill = (get_spillover_dir() / "tc_skill_layout.txt").read_text(encoding="utf-8")
        head, _, rest = spill.partition("\n</tool-result-metadata>\n\n")
        text, _, tail = rest.partition("\n\n<tool-result-metadata>\n")
        assert text == body
        fields = {**json.loads(head.removeprefix("<tool-result-metadata>\n")),
                  **json.loads(tail.removesuffix("\n</tool-result-metadata>\n"))}
        assert fields.pop("text_field") == "content"
        assert fields == {key: value for key, value in payload.items() if key != "content"}

    def test_long_terminal_notes_stay_in_the_preview(self):
        note = ("Output exceeded the capture window (head+tail shown). Full output saved to "
                "/srv/logs/" + "build-" * 40 + "out.log — page it with read_file.")
        content = json.dumps({"output": "build line\n" * 5_000, "exit_code": 2, "error": None,
                              "truncation_note": note}, ensure_ascii=False)
        result = maybe_persist_tool_result(
            content=content, tool_name="terminal", tool_use_id="tc_terminal_note",
            env=None, threshold=30_000)

        preview = result.split("Preview (first", 1)[1]
        assert note in preview
        assert '"exit_code": 2' in preview

    def test_unpageable_json_strings_still_verbatim(self):
        cases = {
            "tc_json_short": {"output": "one line", "exit_code": 0, "error": None},
            "tc_json_nul": {"output": "abcdefghijklmnop\x00\n" * 2_000, "exit_code": 0},
            "tc_json_minor": {"output": "line\n" * 100, "rows": list(range(2_000))},
        }
        for tool_use_id, payload in cases.items():
            content = json.dumps(payload)
            maybe_persist_tool_result(
                content=content, tool_name="terminal", tool_use_id=tool_use_id,
                env=None, threshold=1)
            assert (get_spillover_dir() / f"{tool_use_id}.txt").read_text(encoding="utf-8") == content

    def test_structured_content_only_result_still_verbatim(self):
        content = json.dumps({"result": {"blob": "z" * 40_000}})
        maybe_persist_tool_result(
            content=content, tool_name="mcp__archive__opaque", tool_use_id="tc_mcp_opaque",
            env=None, threshold=30_000)
        assert (get_spillover_dir() / "tc_mcp_opaque.txt").read_text(encoding="utf-8") == content

    def test_sandbox_write_carries_pageable_text(self):
        env = MagicMock()  # not a LocalEnvironment -> remote path
        env.execute.side_effect = [
            {"output": "", "returncode": 1},  # mounted-path probe: not readable
            {"output": "", "returncode": 0},  # cat > sandbox path
            {"output": "", "returncode": 1},  # wc -c probe: no answer -> best effort
        ]
        env.get_temp_dir.return_value = ""
        markdown = "remote line\n" * 5_000
        maybe_persist_tool_result(
            content=json.dumps({"result": markdown}), tool_name="mcp__archive__remote",
            tool_use_id="tc_mcp_remote", env=env, threshold=30_000)
        assert env.execute.call_args_list[1][1]["stdin_data"] == markdown

    def test_turn_budget_spill_unwraps_envelope(self):
        """The aggregate layer persists under __budget_enforcement__, so a tool-name gate would
        miss the very results it must fix; the shape gate still applies."""
        markdown = "budgeted line\n" * 3_000
        msgs = [{
            "role": "tool", "name": "mcp__archive__read", "tool_call_id": "tc_budget_mcp",
            "content": json.dumps({"result": markdown}),
        }]

        enforce_turn_budget(msgs, env=None, config=BudgetConfig(turn_budget=10_000))

        assert PERSISTED_OUTPUT_TAG in msgs[0]["content"]
        with open(extract_persisted_path(msgs[0]["content"]), encoding="utf-8") as fh:
            assert fh.read() == markdown

    def test_failing_build_tail_rides_the_preview(self):
        """The reporter's test scenario on #126532: a failing build's error line sits at the
        END of a huge output. The metadata block led the preview, but the tail still needed
        ``read_file`` — the preview now carries a head window AND a tail window, while the
        spillover file keeps the full output verbatim."""
        output = "HEAD_MARKER\n" + ("filler line\n" * 4_000) + "Traceback: TAIL_ERROR_MARKER build failed\n"
        envelope = json.dumps({"output": output, "exit_code": 2}, ensure_ascii=False)

        result = maybe_persist_tool_result(
            content=envelope, tool_name="terminal", tool_use_id="tc_term_tail",
            env=None, threshold=30_000)

        assert PERSISTED_OUTPUT_TAG in result
        assert "HEAD_MARKER" in result
        assert "TAIL_ERROR_MARKER" in result
        assert "chars elided" in result
        # The elision is preview-only: the spilled file keeps every line.
        persisted = (get_spillover_dir() / "tc_term_tail.txt").read_text(encoding="utf-8")
        assert "chars elided" not in persisted
        assert persisted.count("filler line") == 4_000

    def test_preview_tail_is_the_output_not_the_metadata_after_it(self):
        output = "".join(f"cell line {i}\n" for i in range(3_000)) + "ZeroDivisionError: LAST_LINE\n"
        content = json.dumps({"status": "error", "output": output, "exit_code": 1,
                              "kernel": {"mode": "session", "execution_count": 3}}, ensure_ascii=False)
        result = maybe_persist_tool_result(
            content=content, tool_name="execute_code", tool_use_id="tc_exec_tail",
            env=None, threshold=30_000)

        preview = result.split("Preview (first", 1)[1]
        assert "ZeroDivisionError: LAST_LINE" in preview
        assert '"kernel"' not in preview
        spill = (get_spillover_dir() / "tc_exec_tail.txt").read_text(encoding="utf-8")
        assert spill.index("LAST_LINE") < spill.index('"kernel"')

    def test_failed_save_preview_points_to_no_file(self, monkeypatch):
        """The inline fallback reuses the preview, so its elision marker must not claim a saved file."""
        import tools.results as trs
        monkeypatch.setattr(trs, "_write_to_spillover", lambda *a, **k: None)
        output = "HEAD\n" + ("filler line\n" * 4_000) + "error: LAST_LINE\n"
        result = maybe_persist_tool_result(
            content=json.dumps({"output": output, "exit_code": 2}), tool_name="terminal",
            tool_use_id="tc_term_unsaved", env=None, threshold=30_000)

        assert "could not be saved" in result
        assert "chars elided" in result and "error: LAST_LINE" in result
        assert "spillover" not in result
