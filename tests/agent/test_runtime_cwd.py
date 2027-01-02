"""Tests for agent/runtime_cwd.py — the single source of truth for the agent working directory."""

import os
from pathlib import Path

import pytest

import agent.runtime_cwd as rt
from agent.runtime_cwd import (
    clear_session_cwd,
    resolve_agent_cwd,
    resolve_context_cwd,
    set_session_cwd,
)
from hermes_constants import reset_hermes_home_override, set_hermes_home_override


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


class TestMissingCwdWarning:
    """The skills watch resolves every published project scope on each poll: a deleted project must
    not add a log line per lookup."""

    @staticmethod
    def _warnings(caplog, folder):
        return [r for r in caplog.records if r.levelname == "WARNING" and str(folder) in r.getMessage()]

    @pytest.mark.parametrize("source", ["session", "TERMINAL_CWD"])
    def test_repeated_lookups_warn_once_per_folder(self, monkeypatch, tmp_path, caplog, source):
        gone, also_gone = tmp_path / "gone", tmp_path / "also-gone"
        monkeypatch.delenv("TERMINAL_CWD", raising=False)
        for folder in (gone, also_gone, gone, also_gone):
            token = set_session_cwd(str(folder) if source == "session" else "")
            if source == "TERMINAL_CWD":
                monkeypatch.setenv("TERMINAL_CWD", str(folder))
            try:
                assert resolve_context_cwd() is None
                assert resolve_agent_cwd() == Path.cwd()
            finally:
                rt.reset_session_cwd(token)
        assert len(self._warnings(caplog, gone)) == 1
        assert len(self._warnings(caplog, also_gone)) == 1

    def test_a_folder_that_came_back_and_vanished_again_warns_again(self, monkeypatch, tmp_path, caplog):
        folder = tmp_path / "project"
        monkeypatch.setenv("TERMINAL_CWD", str(folder))
        resolve_context_cwd()
        folder.mkdir()
        assert resolve_context_cwd() == folder
        folder.rmdir()
        resolve_context_cwd()
        resolve_context_cwd()
        assert len(self._warnings(caplog, folder)) == 2

    def test_each_profile_gets_its_own_warning(self, monkeypatch, tmp_path, caplog):
        # One process serves many profiles and routes each log record to its own profile's files.
        gone = tmp_path / "gone"
        monkeypatch.setenv("TERMINAL_CWD", str(gone))
        for home in ("a", "b", "a", "b"):
            token = set_hermes_home_override(tmp_path / home)
            try:
                resolve_context_cwd()
            finally:
                reset_hermes_home_override(token)
        assert len(self._warnings(caplog, gone)) == 2

    def test_the_folder_looked_up_longest_ago_is_forgotten_past_the_bound(self, monkeypatch, tmp_path, caplog):
        monkeypatch.setattr(rt, "_MAX_REPORTED_MISSING", 2)
        watched, deleted, newer = (tmp_path / name for name in ("watched", "deleted", "newer"))
        for folder in (watched, deleted, watched, newer, watched, deleted):
            monkeypatch.setenv("TERMINAL_CWD", str(folder))
            resolve_context_cwd()
        assert len(self._warnings(caplog, watched)) == 1
        assert len(self._warnings(caplog, deleted)) == 2
