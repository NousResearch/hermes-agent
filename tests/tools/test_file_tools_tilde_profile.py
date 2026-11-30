"""Regression tests for profile-aware tilde expansion in file tools.

The bug (#48552): in-process file tools (write_file, read_file, patch,
search_files) resolved ``~`` via ``os.path.expanduser()``, which reads the
gateway process's ``HOME``.  In profile mode (Docker, systemd, s6) the gateway
``HOME`` differs from the profile ``HOME`` that interactive sessions use, so
``~`` expanded to the wrong directory and file operations failed with
"no such file or directory".

The fix adds ``_expand_tilde()`` which delegates to
``hermes_constants.get_subprocess_home()`` — the same policy the terminal tool
uses for subprocess environments.

See: https://github.com/NousResearch/hermes-agent/issues/48552
"""

import os
from pathlib import Path
from unittest.mock import patch

import pytest

import tools.file_tools_paths as ft
from tools import terminal_tool


# ---------------------------------------------------------------------------
# _expand_tilde() unit tests
# ---------------------------------------------------------------------------

class TestExpandTilde:
    """Verify the _expand_tilde() helper resolves ~ to the profile home."""

    @pytest.mark.platforms("linux")
    def test_tilde_expands_to_profile_home(self):
        """When get_subprocess_home returns a value, ~/path uses it."""
        with patch("hermes_constants.get_subprocess_home", return_value="/opt/data/profiles/coder/home"):
            result = ft._expand_tilde("~/scratch/file.txt")
        assert result == "/opt/data/profiles/coder/home/scratch/file.txt"


    def test_empty_path_unchanged(self):
        """Empty string returns empty."""
        with patch("hermes_constants.get_subprocess_home", return_value="/opt/data/profiles/coder/home"):
            assert ft._expand_tilde("") == ""


# ---------------------------------------------------------------------------
# Integration: _resolve_path_for_task uses profile home
# ---------------------------------------------------------------------------

class TestResolvePathUsesProfileHome:
    """Verify _resolve_path_for_task resolves ~ to the profile home."""

    def test_relative_tilde_resolves_to_profile_home(self, tmp_path, monkeypatch):
        """A ~/path argument resolves under the profile home, not process HOME."""
        profile_home = tmp_path / "profile_home"
        profile_home.mkdir()
        process_home = tmp_path / "process_home"
        process_home.mkdir()

        monkeypatch.setenv("HOME", str(process_home))
        monkeypatch.setattr(terminal_tool, "_session_cwd", {})

        with patch("hermes_constants.get_subprocess_home", return_value=str(profile_home)):
            resolved = ft._resolve_path_for_task("~/test_file.txt", task_id="test")

        assert str(resolved).startswith(str(profile_home))
        assert "process_home" not in str(resolved)

    def test_absolute_tilde_in_workspace_root(self, tmp_path, monkeypatch):
        """A workspace root specified with ~ resolves to profile home."""
        profile_home = tmp_path / "profile_home"
        profile_home.mkdir()
        process_home = tmp_path / "process_home"
        process_home.mkdir()

        monkeypatch.setenv("HOME", str(process_home))
        monkeypatch.setattr(terminal_tool, "_session_cwd", {})

        with patch("hermes_constants.get_subprocess_home", return_value=str(profile_home)):
            # _resolve_base_dir uses the workspace root from config; if it contains ~,
            # it should resolve to profile home
            resolved = ft._resolve_path_for_task("~/data/config.json", task_id="test")

        assert str(profile_home) in str(resolved)
        assert str(process_home) not in str(resolved)


class TestContainerTildeUsesBackendHome:
    """A non-hosted container expands ``~`` inside the container, not on this host."""

    def test_live_backend_home_is_not_joined_under_the_container_cwd(self, monkeypatch):
        from types import SimpleNamespace

        host_home = r"C:\Users\Admin"
        env = SimpleNamespace(_remote_home="/home/sandbox")
        monkeypatch.setattr(ft, "_uses_container_paths", lambda task_id="default": True)
        monkeypatch.setattr(ft, "_authoritative_workspace_root", lambda task_id="default": "/workspace")
        monkeypatch.setattr("tools.environments.sandbox_scope.hosted_scope", lambda: None)
        monkeypatch.setattr("tools.terminal_tool_lifecycle.get_active_env", lambda task_id: env)
        monkeypatch.setattr("hermes_constants.get_subprocess_home", lambda: host_home)

        resolved = str(ft._resolve_path_for_task("~/notes.txt", task_id="task"))

        assert resolved == "/home/sandbox/notes.txt"
        assert "C:" not in resolved
        assert not resolved.startswith("/workspace/")

    def test_docker_without_a_live_env_uses_the_image_home(self, monkeypatch):
        host_home = r"C:\Users\Admin"
        monkeypatch.setattr(ft, "_uses_container_paths", lambda task_id="default": True)
        monkeypatch.setattr(ft, "_terminal_env_type_for_task", lambda task_id="default": "docker")
        monkeypatch.setattr(ft, "_authoritative_workspace_root", lambda task_id="default": "/workspace")
        monkeypatch.setattr("tools.environments.sandbox_scope.hosted_scope", lambda: None)
        monkeypatch.setattr("tools.terminal_tool_lifecycle.get_active_env", lambda task_id: None)
        monkeypatch.setattr("hermes_constants.get_subprocess_home", lambda: host_home)

        resolved = str(ft._resolve_path_for_task("~/notes.txt", task_id="task"))

        assert resolved == "/root/notes.txt"
        assert "C:" not in resolved
        assert not resolved.startswith("/workspace/")
