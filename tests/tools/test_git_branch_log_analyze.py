"""Tests for git_branch and log_analyze tools."""

import json
import os
import tempfile
import time
from unittest.mock import MagicMock, patch

import pytest


# ---------------------------------------------------------------------------
# git_branch tests
# ---------------------------------------------------------------------------


class TestGitBranchToolsetNotInCore:
    """git_branch must not be in _HERMES_CORE_TOOLS — it's opt-in via the git toolset."""

    def test_git_branch_not_in_core_tools(self):
        from tools.toolsets import _HERMES_CORE_TOOLS
        assert "git_branch" not in _HERMES_CORE_TOOLS

    def test_git_branch_in_git_toolset(self):
        from tools.toolsets import TOOLSETS
        assert "git" in TOOLSETS
        assert "git_branch" in TOOLSETS["git"]["tools"]

    def test_log_analyze_not_in_core_tools(self):
        from tools.toolsets import _HERMES_CORE_TOOLS
        assert "log_analyze" not in _HERMES_CORE_TOOLS

    def test_log_analyze_in_monitoring_toolset(self):
        from tools.toolsets import TOOLSETS
        assert "monitoring" in TOOLSETS
        assert "log_analyze" in TOOLSETS["monitoring"]["tools"]


class TestGitBranchBackendRouting:
    """git_branch must run through the configured terminal backend, not host subprocess."""

    def _fake(self, monkeypatch, output="", exit_code=0, error=None):
        calls = []

        def fake_terminal(command, **kwargs):
            calls.append({"command": command, **kwargs})
            return json.dumps({"output": output, "exit_code": exit_code, "error": error})

        import tools.terminal_tool as terminal_mod
        monkeypatch.setattr(terminal_mod, "terminal_tool", fake_terminal)

        def no_host_subprocess(*a, **k):
            raise AssertionError("git_branch must not call host subprocess directly")

        import subprocess
        monkeypatch.setattr(subprocess, "run", no_host_subprocess)
        monkeypatch.setattr(subprocess, "Popen", no_host_subprocess)
        return calls

    def test_list_routes_through_terminal_backend(self, monkeypatch):
        calls = self._fake(monkeypatch, output="* main\n  feature\n  remotes/origin/main")
        from tools.git_branch import git_branch
        result = json.loads(git_branch(operation="list", cwd="/some/project", task_id="task-9"))
        assert result["success"] is True
        assert result["current_branch"] == "main"
        assert "feature" in result["branches"]
        assert calls and calls[0]["command"] == "git branch -a"
        assert calls[0]["workdir"] == "/some/project"
        assert calls[0]["task_id"] == "task-9"

    def test_mutations_route_through_terminal_backend(self, monkeypatch):
        from tools.git_branch import git_branch
        cases = [
            ("create", {"branch_name": "feature-x", "start_point": "main"}, "git checkout -b feature-x main"),
            ("switch", {"branch_name": "feature-x"}, "git checkout feature-x"),
            ("delete", {"branch_name": "feature-x"}, "git branch -d feature-x"),
            ("delete", {"branch_name": "feature-x", "force": True}, "git branch -D feature-x"),
        ]
        for op, kwargs, expected_cmd in cases:
            calls = self._fake(monkeypatch, output="")
            result = json.loads(git_branch(operation=op, **kwargs))
            assert result["success"] is True, (op, result)
            assert calls and calls[0]["command"] == expected_cmd

    def test_force_delete_routes_to_approval_gate_denial(self, monkeypatch):
        """git branch -D is decided by the terminal approval path, not a host subprocess."""
        calls = self._fake(
            monkeypatch,
            output="BLOCKED: git branch -D feature requires approval but no interactive user or gateway is present",
            exit_code=None,
            error="BLOCKED: approval required",
        )
        from tools.git_branch import git_branch
        result = json.loads(git_branch(operation="delete", branch_name="feature", force=True))
        assert result["success"] is False
        assert result["approval_required"] is True
        assert "approval" in result["error"].lower()
        assert calls and calls[0]["command"] == "git branch -D feature"

    def test_invalid_branch_name_rejected_before_backend(self, monkeypatch):
        calls = self._fake(monkeypatch, output="")
        from tools.git_branch import git_branch
        for bad in ["feature; rm -rf /", "--help", "bad name", "../evil", "a..b"]:
            result = json.loads(git_branch(operation="create", branch_name=bad))
            assert result["success"] is False
            assert "Invalid branch_name" in result["error"]
        assert calls == []


class TestGitBranchOperations:
    """Basic git_branch operation tests (mocked terminal backend)."""

    def test_list_branches(self, monkeypatch):
        from tools.git_branch import _run_git
        import tools.terminal_tool as terminal_mod
        calls = []

        def fake_terminal(command, **kwargs):
            calls.append((command, kwargs))
            return json.dumps({"output": "* main\n  feature", "exit_code": 0, "error": None})

        monkeypatch.setattr(terminal_mod, "terminal_tool", fake_terminal)
        result = _run_git(["branch", "-a"], "/tmp")
        assert result["success"] is True
        assert "main" in result["stdout"]
        assert calls and calls[0][0] == "git branch -a"

    def test_unknown_operation(self):
        from tools.git_branch import git_branch
        result = json.loads(git_branch(operation="bogus"))
        assert result["success"] is False
        assert "Unknown operation" in result["error"]

    def test_create_requires_branch_name(self):
        from tools.git_branch import git_branch
        result = json.loads(git_branch(operation="create"))
        assert result["success"] is False
        assert "branch_name required" in result["error"]

    def test_delete_requires_branch_name(self):
        from tools.git_branch import git_branch
        result = json.loads(git_branch(operation="delete"))
        assert result["success"] is False
        assert "branch_name required" in result["error"]

    def test_switch_requires_branch_name(self):
        from tools.git_branch import git_branch
        result = json.loads(git_branch(operation="switch"))
        assert result["success"] is False
        assert "branch_name required" in result["error"]


# ---------------------------------------------------------------------------
# log_analyze tests
# ---------------------------------------------------------------------------


class TestLogAnalyze:
    """log_analyze tool tests."""

    def test_file_not_found(self):
        from tools.log_analyze import log_analyze
        result = json.loads(log_analyze(file_path="/nonexistent/file.log"))
        assert result["success"] is False
        assert "not found" in result["error"].lower()

    def test_not_a_file(self):
        from tools.log_analyze import log_analyze
        with tempfile.TemporaryDirectory() as tmpdir:
            result = json.loads(log_analyze(file_path=tmpdir))
            assert result["success"] is False
            assert "not a file" in result["error"].lower()

    def test_analyze_log_file(self):
        from tools.log_analyze import log_analyze
        with tempfile.NamedTemporaryFile(mode="w", suffix=".log", delete=False) as f:
            f.write("2024-01-01 INFO Starting app\n")
            f.write("2024-01-01 ERROR Something failed\n")
            f.write("2024-01-01 INFO Done\n")
            tmpfile = f.name
        try:
            result = json.loads(log_analyze(file_path=tmpfile))
            assert result["success"] is True
            assert result["total_lines"] == 3
        finally:
            os.unlink(tmpfile)

    def test_filter_by_level(self):
        from tools.log_analyze import log_analyze
        with tempfile.NamedTemporaryFile(mode="w", suffix=".log", delete=False) as f:
            f.write("2024-01-01 INFO Starting app\n")
            f.write("2024-01-01 ERROR Something failed\n")
            f.write("2024-01-01 INFO Done\n")
            tmpfile = f.name
        try:
            result = json.loads(log_analyze(file_path=tmpfile, level="ERROR"))
            assert result["success"] is True
            assert result["filtered_count"] == 1
        finally:
            os.unlink(tmpfile)

    def test_search_pattern(self):
        from tools.log_analyze import log_analyze
        with tempfile.NamedTemporaryFile(mode="w", suffix=".log", delete=False) as f:
            f.write("2024-01-01 INFO Starting app\n")
            f.write("2024-01-01 ERROR DB connection failed\n")
            f.write("2024-01-01 INFO Done\n")
            tmpfile = f.name
        try:
            result = json.loads(log_analyze(file_path=tmpfile, search_pattern="DB"))
            assert result["success"] is True
            assert result["filtered_count"] == 1
        finally:
            os.unlink(tmpfile)

    def test_statistics(self):
        from tools.log_analyze import log_analyze
        with tempfile.NamedTemporaryFile(mode="w", suffix=".log", delete=False) as f:
            f.write("2024-01-01 INFO Starting app\n")
            f.write("2024-01-01 ERROR Something failed\n")
            f.write("2024-01-01 INFO Done\n")
            tmpfile = f.name
        try:
            result = json.loads(log_analyze(file_path=tmpfile, statistics=True))
            assert result["success"] is True
            assert "statistics" in result
            assert result["statistics"]["total"] == 3
        finally:
            os.unlink(tmpfile)

    def test_invalid_regex(self):
        from tools.log_analyze import log_analyze
        with tempfile.NamedTemporaryFile(mode="w", suffix=".log", delete=False) as f:
            f.write("test line\n")
            tmpfile = f.name
        try:
            result = json.loads(log_analyze(file_path=tmpfile, search_pattern="[invalid"))
            assert result["success"] is False
            assert "regex" in result["error"].lower()
        finally:
            os.unlink(tmpfile)


class TestLogAnalyzeLevelParsing:
    """Level extraction must be a word-boundary, case-insensitive token match."""

    def test_call_install_all_not_misclassified(self):
        from tools.log_analyze import _parse_log_line
        assert _parse_log_line("2026-01-01 call failed")["level"] is None
        assert _parse_log_line("2026-01-01 install all packages")["level"] is None
        parsed = _parse_log_line("2026-01-01 INFO call install all")
        assert parsed["level"] == "INFO"
        assert parsed["message"] == "call install all"

    def test_lowercase_level_token_parsed_case_insensitively(self):
        from tools.log_analyze import _parse_log_line
        parsed = _parse_log_line("info hello world")
        assert parsed["level"] == "INFO"
        assert parsed["message"] == "hello world"
        parsed_warn = _parse_log_line("2026-01-01 warning disk almost full")
        assert parsed_warn["level"] == "WARNING"
        assert parsed_warn["message"] == "disk almost full"
        assert _parse_log_line("WARN short warning")["level"] == "WARN"

    def test_level_filter_lowercase_and_call_lines(self, tmp_path):
        from tools.log_analyze import log_analyze
        p = tmp_path / "app.log"
        p.write_text(
            "2026-01-01 call failed\n"
            "info hello world\n"
            "2026-01-01 INFO call install all\n"
            "ERROR: boom\n"
        )
        data = json.loads(log_analyze(str(p), level="INFO"))
        assert data["success"] is True
        assert data["filtered_count"] == 2
        assert all("call failed" not in line for line in data["lines"])
        stats = json.loads(log_analyze(str(p), statistics=True))
        by_level = stats["statistics"]["by_level"]
        assert by_level.get("UNKNOWN") == 1  # "call failed" has no level token
        assert by_level.get("INFO") == 2
        assert by_level.get("ERROR") == 1
        assert "ALL" not in by_level
