"""Tests for diff_analyze tool."""

import json
import os
import pytest
import tempfile
from unittest.mock import patch, MagicMock


class TestDiffAnalyze:
    def test_check_requirements(self):
        from tools.diff_analyze import check_diff_analyze_requirements
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(returncode=0)
            result = check_diff_analyze_requirements()
            assert result is True

    def test_check_requirements_git_not_available(self):
        from tools.diff_analyze import check_diff_analyze_requirements
        with patch("subprocess.run") as mock_run:
            mock_run.side_effect = FileNotFoundError()
            result = check_diff_analyze_requirements()
            assert result is False

    def test_diff_analyze_basic(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(
                stdout="diff --git a/test.py b/test.py\n--- a/test.py\n+++ b/test.py\n+print('hello')",
                returncode=0,
                stderr="",
            )
            from tools.diff_analyze import diff_analyze
            output = diff_analyze()
            data = json.loads(output)
            assert data["success"] is True

    def test_diff_analyze_with_base_target(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(
                stdout="diff --git a/test.py b/test.py\n+new line",
                returncode=0,
                stderr="",
            )
            from tools.diff_analyze import diff_analyze
            output = diff_analyze(base="main", target="feature")
            data = json.loads(output)
            assert data["success"] is True
            assert data["base"] == "main"
            assert data["target"] == "feature"

    def test_diff_analyze_summary_mode(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(
                stdout="1 file changed, 10 insertions, 5 deletions",
                returncode=0,
                stderr="",
            )
            from tools.diff_analyze import diff_analyze
            output = diff_analyze(summary=True)
            data = json.loads(output)
            assert data["success"] is True
            assert "summary" in data

    def test_diff_analyze_full_mode(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(
                stdout="diff --git a/test.py b/test.py\n+print('hello')",
                returncode=0,
                stderr="",
            )
            from tools.diff_analyze import diff_analyze
            output = diff_analyze(summary=False)
            data = json.loads(output)
            assert data["success"] is True
            assert "diff" in data

    def test_diff_analyze_file_filter(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(
                stdout="diff --git a/main.py b/main.py\n+code",
                returncode=0,
                stderr="",
            )
            from tools.diff_analyze import diff_analyze
            output = diff_analyze(file_filter="*.py")
            data = json.loads(output)
            assert data["success"] is True

    def test_parse_numstat_basic(self):
        from tools.diff_analyze import _parse_numstat
        numstat = "10\t5\tfile.py\n3\t1\tanother.py\n"
        stats = _parse_numstat(numstat)
        assert stats["files_changed"] == 2
        assert stats["insertions"] == 13
        assert stats["deletions"] == 6

    def test_parse_numstat_binary_file(self):
        from tools.diff_analyze import _parse_numstat
        numstat = "-\t-\timage.png\n4\t2\tsrc/main.py\n"
        stats = _parse_numstat(numstat)
        assert stats["files_changed"] == 2
        assert stats["insertions"] == 4
        assert stats["deletions"] == 2

    def test_parse_numstat_empty(self):
        from tools.diff_analyze import _parse_numstat
        assert _parse_numstat("") == {"files_changed": 0, "insertions": 0, "deletions": 0}

    def test_parse_numstat_single_file(self):
        from tools.diff_analyze import _parse_numstat
        stats = _parse_numstat("42\t0\tpackage.json")
        assert stats == {"files_changed": 1, "insertions": 42, "deletions": 0}

    def test_diff_analyze_uses_numstat_for_stats(self, tmp_path, monkeypatch):
        from tools.diff_analyze import diff_analyze
        monkeypatch.chdir(tmp_path)
        call_count = 0

        def mock_run(args, **kwargs):
            nonlocal call_count
            call_count += 1
            if "--numstat" in args:
                return MagicMock(stdout="10\t5\tfile.py", returncode=0, stderr="")
            return MagicMock(stdout="diff --git a/file.py b/file.py\n+line", returncode=0, stderr="")

        with patch("subprocess.run", side_effect=mock_run):
            data = json.loads(diff_analyze())
            assert data["success"] is True
            assert data["stats"]["files_changed"] == 1
            assert data["stats"]["insertions"] == 10
            assert data["stats"]["deletions"] == 5


class TestDiffAnalyzeSchema:
    def test_schema_has_required_fields(self):
        from tools.diff_analyze import DIFF_ANALYZE_SCHEMA
        assert DIFF_ANALYZE_SCHEMA["name"] == "diff_analyze"
        assert "parameters" in DIFF_ANALYZE_SCHEMA
        props = DIFF_ANALYZE_SCHEMA["parameters"]["properties"]
        assert "base" in props
        assert "target" in props
        assert "file_filter" in props
        assert "summary" in props
        assert "task_id" in props


class TestDiffAnalyzeRealGit:
    @staticmethod
    def _init_repo(tmp_path):
        import shutil
        import subprocess
        if shutil.which("git") is None:
            pytest.skip("git not available")
        repo = tmp_path / "repo"
        repo.mkdir()
        for args in (
            ["init", "-q"],
            ["config", "user.email", "test@example.com"],
            ["config", "user.name", "Test"],
            ["config", "core.autocrlf", "false"],
        ):
            subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)
        (repo / "note.py").write_bytes(b"def greet():\n    return 'hello'\n")
        subprocess.run(["git", "-C", str(repo), "add", "note.py"], check=True, capture_output=True)
        subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "init"], check=True, capture_output=True)
        return repo

    def test_utf8_content_diff_not_dropped_on_windows(self, tmp_path):
        """A real diff containing UTF-8 not representable in cp1252 must not be dropped."""
        repo = self._init_repo(tmp_path)
        # U+2713 is valid UTF-8 but has no cp1252 mapping (Windows locale decoding failed).
        (repo / "note.py").write_bytes("def greet():\n    return 'hello ✓'\n".encode())
        from tools.diff_analyze import diff_analyze
        data = json.loads(diff_analyze(cwd=str(repo), summary=False))
        assert data["success"] is True, data
        assert data["stats"]["files_changed"] == 1
        assert data["stats"]["insertions"] == 1
        assert data["stats"]["deletions"] == 1
        assert "✓" in data["diff"]

    def test_real_git_failure_returns_error_not_empty_success(self, tmp_path):
        repo = self._init_repo(tmp_path)
        from tools.diff_analyze import diff_analyze
        data = json.loads(diff_analyze(base="does-not-exist-ref", target="HEAD", cwd=str(repo)))
        assert data["success"] is False
        assert data["error"]
        assert "git diff failed" in data["error"]

    def test_non_git_directory_returns_error(self, tmp_path):
        import shutil
        if shutil.which("git") is None:
            pytest.skip("git not available")
        work = tmp_path / "not_a_repo"
        work.mkdir()
        from tools.diff_analyze import diff_analyze
        data = json.loads(diff_analyze(cwd=str(work)))
        assert data["success"] is False
        assert data["error"]

    def test_mixed_staged_and_unstaged_changes_compare_head_to_worktree(self, tmp_path):
        import subprocess
        repo = self._init_repo(tmp_path)
        (repo / "other.py").write_bytes(b"other = 0\n")
        subprocess.run(["git", "-C", str(repo), "add", "other.py"], check=True, capture_output=True)
        subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "track other"], check=True, capture_output=True)
        # Staged edit + unstaged edit on the same file, plus an unstaged edit elsewhere.
        (repo / "note.py").write_bytes(b"staged_py = 1\ndef greet():\n    return 'hello'\n")
        subprocess.run(["git", "-C", str(repo), "add", "note.py"], check=True, capture_output=True)
        (repo / "note.py").write_bytes(b"staged_py = 1\nunstaged_py = 2\ndef greet():\n    return 'hello'\n")
        (repo / "other.py").write_bytes(b"other = 3\n")
        from tools.diff_analyze import diff_analyze
        data = json.loads(diff_analyze(cwd=str(repo), summary=False))
        assert data["success"] is True, data
        assert data["base"] == "HEAD" and data["target"] == "working tree"
        assert data["stats"]["files_changed"] == 2
        assert data["stats"]["insertions"] == 3
        assert data["stats"]["deletions"] == 1
        assert "staged_py" in data["diff"]
        assert "unstaged_py" in data["diff"]
        assert "other = 3" in data["diff"]
        assert {fc["file"] for fc in data["file_changes"]} == {"note.py", "other.py"}

    def test_target_without_base_is_not_ignored(self, tmp_path):
        import subprocess
        repo = self._init_repo(tmp_path)
        (repo / "note.py").write_bytes(b"def greet():\n    return 'hello'\nsecond = 2\n")
        subprocess.run(["git", "-C", str(repo), "add", "note.py"], check=True, capture_output=True)
        subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "second"], check=True, capture_output=True)
        from tools.diff_analyze import diff_analyze
        data = json.loads(diff_analyze(cwd=str(repo), target="HEAD~1", summary=False))
        assert data["success"] is True, data
        assert data["base"] == "HEAD"
        assert data["target"] == "HEAD~1"
        assert data["stats"]["files_changed"] == 1
        assert data["diff"]

    def test_file_filter_applies_same_pathspec_to_patch_and_totals(self, tmp_path):
        import subprocess
        repo = self._init_repo(tmp_path)
        (repo / "src").mkdir()
        (repo / "src" / "app.py").write_bytes(b"app = 1\n")
        (repo / "src" / "lib.py").write_bytes(b"lib = 1\n")
        (repo / "notes.md").write_bytes(b"notes\n")
        subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True, capture_output=True)
        subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "add files"], check=True, capture_output=True)
        (repo / "src" / "app.py").write_bytes(b"app = 1\napp2 = 2\n")
        (repo / "src" / "lib.py").write_bytes(b"lib = 1\nlib2 = 2\n")
        (repo / "notes.md").write_bytes(b"notes\nmore notes\n")
        from tools.diff_analyze import diff_analyze
        full = json.loads(diff_analyze(cwd=str(repo), file_filter="*.py", summary=False))
        assert full["success"] is True, full
        assert full["stats"] == {"files_changed": 2, "insertions": 2, "deletions": 0}
        assert {fc["file"] for fc in full["file_changes"]} == {"src/app.py", "src/lib.py"}
        assert full["file_types"] == {".py": 2}
        assert "notes.md" not in full["diff"]
        summary = json.loads(diff_analyze(cwd=str(repo), file_filter="*.md", summary=True))
        assert summary["success"] is True
        assert summary["stats"] == {"files_changed": 1, "insertions": 1, "deletions": 0}
        assert summary["file_types"] == {".md": 1}

    def test_non_local_backend_refused(self, tmp_path, monkeypatch):
        from tools.diff_analyze import diff_analyze
        monkeypatch.setattr(
            "terminal_backends.workspace_paths._terminal_env_type_for_task",
            lambda task_id="default": "docker",
        )
        data = json.loads(diff_analyze(cwd=str(tmp_path)))
        assert data["success"] is False
        assert "local host" in data["error"]
        assert "docker" in data["error"]

    def test_normal_discovery_dispatch(self, tmp_path):
        from tools.registry import discover_builtin_tools, registry
        repo = self._init_repo(tmp_path)
        (repo / "note.py").write_text("def greet():\n    return 'updated'\n")
        discover_builtin_tools()
        entry = registry.get_entry("diff_analyze")
        assert entry is not None and entry.toolset == "git"
        data = json.loads(registry.dispatch("diff_analyze", {"cwd": str(repo), "summary": True}))
        assert data["success"] is True
        assert data["stats"]["files_changed"] == 1