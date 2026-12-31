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
            ("switch", {"branch_name": "feature-x"}, "git switch feature-x"),
            ("delete", {"branch_name": "feature-x"}, "git branch -d feature-x"),
            ("delete", {"branch_name": "feature-x", "force": True}, "git branch -D feature-x"),
        ]
        for op, kwargs, expected_cmd in cases:
            calls = self._fake(monkeypatch, output="")
            result = json.loads(git_branch(operation=op, **kwargs))
            assert result["success"] is True, (op, result)
            assert calls and calls[0]["command"] == expected_cmd
            # Omitted cwd must stay None so the backend/session directory is used.
            assert calls[0]["workdir"] is None

    def test_availability_check_uses_execution_backend(self, monkeypatch):
        import tools.terminal_tool as terminal_mod
        from tools.git_branch import check_git_branch_requirements

        calls = []

        def fake_terminal(command, **kwargs):
            calls.append((command, kwargs))
            return json.dumps({"output": "git version 2.55", "exit_code": 0, "error": None})

        monkeypatch.setattr(terminal_mod, "terminal_tool", fake_terminal)
        assert check_git_branch_requirements() is True
        assert calls and calls[0][0] == "git --version"

        monkeypatch.setattr(
            terminal_mod, "terminal_tool",
            lambda command, **kwargs: json.dumps({"output": "", "exit_code": 127, "error": "git: not found"}),
        )
        assert check_git_branch_requirements() is False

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


class TestGitBranchRealRepo:
    def test_switch_missing_branch_matching_tracked_file_does_not_restore_file(self, tmp_path):
        """`git switch` refuses a missing branch even when a tracked file has that name."""
        import shutil
        import subprocess

        if shutil.which("git") is None:
            pytest.skip("git not available")
        repo = tmp_path / "repo"
        repo.mkdir()

        def git(*args):
            subprocess.run(
                ["git", "-C", str(repo), *args], check=False, capture_output=True, text=True,
            )

        git("init", "-q")
        git("config", "user.email", "test@example.com")
        git("config", "user.name", "Test")
        (repo / "feature-x").write_text("committed content\n")
        git("add", "feature-x")
        git("commit", "-q", "-m", "init")
        (repo / "feature-x").write_text("UNSTAGED EDIT MUST SURVIVE\n")

        from tools.git_branch import git_branch

        result = json.loads(git_branch(operation="switch", branch_name="feature-x", cwd=str(repo)))
        assert result["success"] is False
        assert "reference" in result["error"].lower() or "switch" in result["error"].lower()
        # `git checkout feature-x` would have restored the committed content and discarded this edit.
        assert (repo / "feature-x").read_text() == "UNSTAGED EDIT MUST SURVIVE\n"


class TestLogAnalyzeBackendAndLevels:
    def test_schema_level_enum_and_warn_warning_alias(self, tmp_path):
        from tools.log_analyze import LOG_ANALYZE_SCHEMA, log_analyze

        enum = LOG_ANALYZE_SCHEMA["parameters"]["properties"]["level"]["enum"]
        for lvl in ("DEBUG", "INFO", "WARN", "WARNING", "ERROR", "CRITICAL", "FATAL", "ALL"):
            assert lvl in enum
        p = tmp_path / "levels.log"
        p.write_text(
            "2026-01-01 WARN short\n"
            "2026-01-01 WARNING long\n"
            "2026-01-01 CRITICAL bad\n"
            "2026-01-01 FATAL worse\n"
            "2026-01-01 DEBUG fine\n"
        )
        warn = json.loads(log_analyze(str(p), level="WARN"))
        assert warn["filtered_count"] == 2
        warning = json.loads(log_analyze(str(p), level="WARNING"))
        assert warning["filtered_count"] == 2
        assert json.loads(log_analyze(str(p), level="CRITICAL"))["filtered_count"] == 1
        assert json.loads(log_analyze(str(p), level="FATAL"))["filtered_count"] == 1
        assert json.loads(log_analyze(str(p), level="DEBUG"))["filtered_count"] == 1

    def test_task_relative_path_uses_task_resolution(self, tmp_path, monkeypatch):
        import terminal_backends.workspace_paths as wp
        from tools.log_analyze import log_analyze

        task_root = tmp_path / "tasklogs"
        task_root.mkdir()
        (task_root / "app.log").write_text("2026-01-01 INFO relative-ok\n")
        cwd_dir = tmp_path / "cwd"
        cwd_dir.mkdir()
        monkeypatch.chdir(cwd_dir)
        calls = []

        def fake_resolve(filepath, task_id="default"):
            calls.append((filepath, task_id))
            if filepath == "app.log" and task_id == "task-log":
                return task_root / "app.log"
            raise AssertionError(f"unexpected resolve {filepath!r} for {task_id!r}")

        monkeypatch.setattr(wp, "_resolve_path_for_task", fake_resolve)
        data = json.loads(log_analyze("app.log", level="INFO", task_id="task-log"))
        assert data["success"] is True
        assert data["filtered_count"] == 1
        assert data["lines"] == ["2026-01-01 INFO relative-ok"]
        assert calls == [("app.log", "task-log")]

    def test_non_host_backend_reads_through_file_ops(self, tmp_path, monkeypatch):
        import tools.builtin.files.tool as file_tool
        from tools.builtin.files.models import ReadResult
        from tools.log_analyze import log_analyze

        class FakeOps:
            def __init__(self):
                self.calls = []

            def read_file_raw(self, path):
                self.calls.append(path)
                return ReadResult(
                    content="2026-01-01 ERROR remote-line\n2026-01-01 INFO remote-ok\n",
                    file_size=60,
                )

        ops = FakeOps()
        monkeypatch.setattr(file_tool, "_file_ops_uses_host_paths", lambda fo: False)
        monkeypatch.setattr(file_tool, "_get_file_ops", lambda task_id="default": ops)
        data = json.loads(log_analyze("remote.log", level="ERROR", task_id="container-1"))
        assert data["success"] is True
        assert data["filtered_count"] == 1
        assert data["lines"] == ["2026-01-01 ERROR remote-line"]
        assert data["backend"] == "FakeOps"
        assert len(ops.calls) == 1 and ops.calls[0].endswith("remote.log")

    def test_streams_lines_and_retains_only_limit(self, tmp_path):
        from tools.log_analyze import log_analyze

        p = tmp_path / "big.log"
        p.write_text("".join(f"2026-01-01 INFO line {i}\n" for i in range(1000)))
        data = json.loads(log_analyze(str(p), level="INFO", limit=5, statistics=True))
        assert data["success"] is True
        assert data["total_lines"] == 1000
        assert data["filtered_count"] == 1000
        assert data["returned_count"] == 5
        assert len(data["lines"]) == 5
        assert data["statistics"]["total"] == 1000
        assert data["statistics"]["by_level"]["INFO"] == 1000


class TestRegistryDiscovery:
    def test_fresh_registry_discovers_and_dispatches_git_branch_log_analyze(self, tmp_path):
        import os
        import subprocess
        import sys
        from pathlib import Path

        log_file = tmp_path / "app.log"
        log_file.write_text("2026-01-01 INFO discovered-line\n")
        home = tmp_path / "hermes_home"
        home.mkdir()
        repo_root = Path(__file__).resolve().parents[2]
        env = dict(os.environ)
        env["HERMES_HOME"] = str(home)
        code = f'''
import json, sys
import tools.registry as reg
assert "tools.git_branch" not in sys.modules
assert "tools.log_analyze" not in sys.modules
imported = reg.discover_builtin_tools()
assert "tools.git_branch" in imported and "tools.log_analyze" in imported
for name, toolset in (("git_branch", "git"), ("log_analyze", "monitoring")):
    entry = reg.registry.get_entry(name)
    assert entry is not None and entry.toolset == toolset, (name, entry)
# Dispatch both handlers without importing either implementation in this script.
bogus = json.loads(reg.registry.dispatch("git_branch", {{"operation": "bogus"}}))
assert bogus["success"] is False and "Unknown operation" in bogus["error"], bogus
analyzed = json.loads(reg.registry.dispatch(
    "log_analyze", {{"file_path": {str(log_file)!r}, "level": "INFO"}},
))
assert analyzed["success"] is True and analyzed["filtered_count"] == 1, analyzed
print("ok")
'''
        proc = subprocess.run(
            [sys.executable, "-c", code], cwd=str(repo_root), env=env,
            capture_output=True, text=True, timeout=240, check=False,
        )
        assert proc.returncode == 0, proc.stderr[-2000:] + proc.stdout[-2000:]
        assert "ok" in proc.stdout

    def test_git_and_monitoring_in_configurable_and_default_off_lists(self):
        import tools.toolsets as ts
        configurable = {entry[0] for entry in ts.CONFIGURABLE_TOOLSETS}
        assert {"git", "monitoring"} <= configurable
        assert {"git", "monitoring"} <= ts._DEFAULT_OFF_TOOLSETS
