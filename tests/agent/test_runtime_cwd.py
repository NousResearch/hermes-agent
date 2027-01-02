"""Tests for agent/runtime_cwd.py — the single source of truth for the agent working directory."""

import os
from pathlib import Path

import pytest

import agent.runtime_cwd as rt
import logging

from agent.runtime_cwd import (
    REMOTE_TERMINAL_BACKENDS,
    clear_session_cwd,
    resolve_agent_cwd,
    resolve_context_cwd,
    scope_terminal_cwd,
    set_session_cwd,
)


def _raise_oserror(*args, **kwargs):
    raise OSError("cwd gone")


class TestResolveAgentCwd:
    def test_propagates_oserror_from_getcwd(self, monkeypatch):
        # The fallback arm calls os.getcwd(), which can raise OSError (deleted cwd).
        # The resolver must NOT swallow it — build_environment_hints owns the
        # try/except OSError guard at the call site (prompt_builder.py:805).
        monkeypatch.delenv("TERMINAL_CWD", raising=False)
        monkeypatch.setattr(rt.os, "getcwd", _raise_oserror)
        with pytest.raises(OSError):
            resolve_agent_cwd()


class TestResolveContextCwd:
    def test_expands_leading_tilde(self, monkeypatch):
        monkeypatch.setenv("TERMINAL_CWD", "~")
        assert resolve_context_cwd() == Path(os.path.expanduser("~"))



class TestSessionCwdOverride:
    """The #29531 per-session arm: a contextvar cwd wins over TERMINAL_CWD so a
    multi-session gateway can pin each session to its own folder."""

    def test_session_cwd_overrides_terminal_cwd(self, monkeypatch, tmp_path):
        other = tmp_path / "other"
        other.mkdir()
        monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
        token = set_session_cwd(str(other))
        try:
            assert resolve_agent_cwd() == other
            assert resolve_context_cwd() == other
            assert resolve_context_cwd(include_session_override=False) == tmp_path
        finally:
            rt._SESSION_CWD.reset(token)


    def test_clear_session_cwd_restores_terminal_cwd(self, monkeypatch, tmp_path):
        other = tmp_path / "other"
        other.mkdir()
        monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
        token = set_session_cwd(str(other))
        try:
            clear_session_cwd()
            assert resolve_agent_cwd() == tmp_path
        finally:
            rt._SESSION_CWD.reset(token)


class TestRemoteTerminalBackendCwd:
    """TERMINAL_CWD names a path inside the container/remote host on non-local backends."""

    @pytest.mark.parametrize("backend", sorted(REMOTE_TERMINAL_BACKENDS))
    def test_missing_remote_terminal_cwd_is_ignored_without_warning(
        self, monkeypatch, caplog, backend,
    ):
        monkeypatch.setenv("TERMINAL_ENV", backend)
        monkeypatch.setenv("TERMINAL_CWD", "/nonexistent-container-workspace")
        with caplog.at_level(logging.WARNING, logger="agent.runtime_cwd"):
            assert resolve_context_cwd() is None
            assert resolve_agent_cwd() == Path(os.getcwd())
        assert "TERMINAL_CWD does not exist" not in caplog.text
        assert scope_terminal_cwd() == "/nonexistent-container-workspace"

    @pytest.mark.parametrize("backend", ["docker", "ssh"])
    def test_colliding_local_dir_is_not_resolved_on_remote_backend(
        self, monkeypatch, tmp_path, backend,
    ):
        monkeypatch.setenv("TERMINAL_ENV", backend)
        monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
        assert resolve_context_cwd() is None
        assert resolve_agent_cwd() == Path(os.getcwd())

    def test_local_backend_still_warns_for_missing_terminal_cwd(self, monkeypatch, caplog):
        monkeypatch.setenv("TERMINAL_ENV", "local")
        monkeypatch.setenv("TERMINAL_CWD", "/nonexistent-local-workspace")
        with caplog.at_level(logging.WARNING, logger="agent.runtime_cwd"):
            assert resolve_context_cwd() is None
            assert resolve_agent_cwd() == Path(os.getcwd())
        assert "TERMINAL_CWD does not exist: /nonexistent-local-workspace" in caplog.text

    def test_docker_mount_cwd_to_workspace_resolves_existing_host_dir(
        self, monkeypatch, tmp_path, caplog,
    ):
        monkeypatch.setenv("TERMINAL_ENV", "docker")
        monkeypatch.setenv("TERMINAL_DOCKER_MOUNT_CWD_TO_WORKSPACE", "true")
        monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
        with caplog.at_level(logging.WARNING, logger="agent.runtime_cwd"):
            assert resolve_context_cwd() == tmp_path
            assert resolve_agent_cwd() == tmp_path
        assert "TERMINAL_CWD does not exist" not in caplog.text

    def test_docker_mount_cwd_to_workspace_skips_warning_for_missing_container_path(
        self, monkeypatch, caplog,
    ):
        monkeypatch.setenv("TERMINAL_ENV", "docker")
        monkeypatch.setenv("TERMINAL_DOCKER_MOUNT_CWD_TO_WORKSPACE", "true")
        monkeypatch.setenv("TERMINAL_CWD", "/nonexistent-container-workspace")
        with caplog.at_level(logging.WARNING, logger="agent.runtime_cwd"):
            assert resolve_context_cwd() is None
            assert resolve_agent_cwd() == Path(os.getcwd())
        assert "TERMINAL_CWD does not exist" not in caplog.text

    def test_docker_windows_drive_path_resolves_when_existing_without_mount_flag(
        self, monkeypatch, caplog,
    ):
        monkeypatch.setenv("TERMINAL_ENV", "docker")
        monkeypatch.delenv("TERMINAL_DOCKER_MOUNT_CWD_TO_WORKSPACE", raising=False)
        monkeypatch.setenv("TERMINAL_CWD", "C:/nonexistent-win-workspace")
        with caplog.at_level(logging.WARNING, logger="agent.runtime_cwd"):
            assert resolve_context_cwd() is None
            assert resolve_agent_cwd() == Path(os.getcwd())
        assert "TERMINAL_CWD does not exist" not in caplog.text

        monkeypatch.setattr(Path, "is_dir", lambda self: str(self) == "C:/existing-win-workspace")
        monkeypatch.setenv("TERMINAL_CWD", "C:/existing-win-workspace")
        assert resolve_context_cwd() == Path("C:/existing-win-workspace")
        assert resolve_agent_cwd() == Path("C:/existing-win-workspace")

    @pytest.mark.parametrize("flag", ["is_remote", "is_container"])
    def test_plugin_remote_or_container_backend_skips_local_validation(
        self, monkeypatch, caplog, flag,
    ):
        import agent.terminal_env_registry as ter

        monkeypatch.setenv("TERMINAL_ENV", "custom-cloud")
        monkeypatch.setenv("TERMINAL_CWD", "/remote-only-dir")
        monkeypatch.setattr(
            ter,
            "provider_flag",
            lambda b, attr, default=None: b == "custom-cloud" and attr == flag,
        )
        with caplog.at_level(logging.WARNING, logger="agent.runtime_cwd"):
            assert resolve_context_cwd() is None
            assert resolve_agent_cwd() == Path(os.getcwd())
        assert "TERMINAL_CWD does not exist" not in caplog.text

    def test_multiplexed_terminal_scope_overrides_process_env(self, monkeypatch, tmp_path, caplog):
        from terminal_backends.terminal_scope import reset_terminal_scope, set_terminal_scope

        monkeypatch.setenv("TERMINAL_ENV", "local")
        monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
        token = set_terminal_scope({"TERMINAL_ENV": "docker", "TERMINAL_CWD": "/workspace"})
        try:
            with caplog.at_level(logging.WARNING, logger="agent.runtime_cwd"):
                assert resolve_context_cwd() is None
                assert resolve_agent_cwd() == Path(os.getcwd())
                assert scope_terminal_cwd() == "/workspace"
        finally:
            reset_terminal_scope(token)
        assert "TERMINAL_CWD does not exist" not in caplog.text

        monkeypatch.setenv("TERMINAL_ENV", "docker")
        token = set_terminal_scope({"TERMINAL_ENV": "local", "TERMINAL_CWD": str(tmp_path)})
        try:
            assert resolve_context_cwd() == tmp_path
            assert resolve_agent_cwd() == tmp_path
        finally:
            reset_terminal_scope(token)

