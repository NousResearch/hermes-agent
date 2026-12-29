"""HERMES_WRITE_SAFE_ROOT must honor the active profile secret scope (#136204).

A desktop/gateway-served profile's ``.env`` is installed as a secret scope, never
exported to ``os.environ``, so the shared process's plain env read ignored that
profile's write limit. These tests pin the resolution order:

1. a scoped value wins over the process env (the routed profile's own limit);
2. a scope miss — or an explicitly empty scoped value, which on its own would
   resolve to an unrestricted root set — falls back to the process env (a
   deployment-wide limit keeps constraining profiles that set none, or set the
   variable to the empty string; the fallback is fail-closed);
3. an unscoped multiplexed reader (outside any turn scope) still sees the
   process env instead of refusing to classify writes;
4. single-profile CLI behavior (no scope, multiplex off) is unchanged.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from agent import file_safety as fs
from agent.runtime_scope import bind_state, scope_for_profile
from agent.secret_scope import (
    reset_multiplex_context,
    reset_secret_scope,
    set_multiplex_active,
    set_multiplex_context,
    set_secret_scope,
)
from tools.builtin.files.tool import write_file_tool


@pytest.fixture
def multiplex():
    token = set_multiplex_context(True)
    try:
        yield
    finally:
        reset_multiplex_context(token)


@pytest.fixture
def launch_limit(monkeypatch, tmp_path):
    """A process-wide (launch profile / deployment) write limit."""
    launch_root = tmp_path / "launch-allowed"
    launch_root.mkdir()
    monkeypatch.setenv("HERMES_WRITE_SAFE_ROOT", str(launch_root))
    return launch_root


def _bind_demo_scope(tmp_path: Path, value: str | None) -> object:
    """Install the routed profile's secret scope; ``None`` means its ``.env`` has no key."""
    mapping = {} if value is None else {"HERMES_WRITE_SAFE_ROOT": value}
    return set_secret_scope(mapping, profile_home=str(tmp_path / "profiles" / "demo"))


class TestScopedSafeRootResolution:
    def test_scoped_profile_limit_wins_over_process_env(
        self, tmp_path, multiplex, launch_limit
    ):
        demo_root = tmp_path / "demo-allowed"
        demo_root.mkdir()
        outside = tmp_path / "outside"
        outside.mkdir()
        token = _bind_demo_scope(tmp_path, str(demo_root))
        try:
            assert fs.is_write_denied(str(outside / "f.txt")) is True
            assert fs.is_write_denied(str(demo_root / "f.txt")) is False
            # The launch root is NOT part of the scoped limit anymore.
            assert fs.is_write_denied(str(launch_limit / "f.txt")) is True
        finally:
            reset_secret_scope(token)

    def test_scope_miss_keeps_process_env_limit(
        self, tmp_path, multiplex, launch_limit
    ):
        other = tmp_path / "other"
        other.mkdir()
        token = _bind_demo_scope(tmp_path, None)
        try:
            assert fs.get_safe_write_roots() == {os.path.realpath(str(launch_limit))}
            assert fs.is_write_denied(str(other / "f.txt")) is True
            assert fs.is_write_denied(str(launch_limit / "f.txt")) is False
        finally:
            reset_secret_scope(token)

    @pytest.mark.parametrize("value", ["", os.pathsep])
    def test_scoped_value_without_a_root_keeps_process_env_limit(
        self, tmp_path, multiplex, launch_limit, value
    ):
        other = tmp_path / "other"
        other.mkdir()
        # An explicitly empty scoped value must not clear the deployment-wide
        # limit: an empty HERMES_WRITE_SAFE_ROOT is indistinguishable from a
        # mis-set one, and dropping to "no roots configured" would disable the
        # safe-root check entirely for that profile.
        token = _bind_demo_scope(tmp_path, value)
        try:
            assert fs.get_safe_write_roots() == {os.path.realpath(str(launch_limit))}
            assert fs.is_write_denied(str(other / "f.txt")) is True
            assert fs.is_write_denied(str(launch_limit / "f.txt")) is False
        finally:
            reset_secret_scope(token)

    def test_unscoped_multiplex_reader_still_sees_process_env(
        self, tmp_path, multiplex, launch_limit
    ):
        other = tmp_path / "other"
        other.mkdir()
        # No secret scope installed: an out-of-turn reader must not crash or
        # silently lose the deployment-wide limit.
        assert fs.get_safe_write_roots() == {os.path.realpath(str(launch_limit))}
        assert fs.is_write_denied(str(other / "f.txt")) is True

    def test_denied_error_names_the_scoped_roots(
        self, tmp_path, multiplex, launch_limit
    ):
        demo_root = tmp_path / "demo-allowed"
        demo_root.mkdir()
        target = tmp_path / "outside" / "f.txt"
        token = _bind_demo_scope(tmp_path, str(demo_root))
        try:
            messages = [fs.get_write_denied_error(str(target)),
                        fs.get_write_denied_error(str(target), verb="Delete", entry=True)]
        finally:
            reset_secret_scope(token)
        for message in messages:
            assert message is not None
            assert str(demo_root) in message
            assert str(launch_limit) not in message

    def test_single_profile_cli_reads_process_env(self, tmp_path, monkeypatch):
        allowed = tmp_path / "cli-allowed"
        allowed.mkdir()
        monkeypatch.setenv("HERMES_WRITE_SAFE_ROOT", str(allowed))
        assert fs.get_safe_write_roots() == {os.path.realpath(str(allowed))}
        assert fs.is_write_denied(str(tmp_path / "elsewhere" / "f.txt")) is True
        assert fs.is_write_denied(str(allowed / "f.txt")) is False


def test_served_profiles_own_env_file_limits_its_file_tools(tmp_path, monkeypatch):
    """Two profiles served by one process, bound from their real ``.env`` files as a turn binds
    them: each one's file tools obey its own limit, and the one that sets none stays unlimited."""
    root = tmp_path / "hermes"
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.delenv("HERMES_WRITE_SAFE_ROOT", raising=False)
    drafts = tmp_path / "drafts"
    drafts.mkdir()
    limited, free = root / "profiles" / "limited", root / "profiles" / "free"
    for home in (limited, free):
        home.mkdir(parents=True)
        (home / "config.yaml").write_text("{}\n", encoding="utf-8")
    (limited / ".env").write_text(f"HERMES_WRITE_SAFE_ROOT='{drafts}'\n", encoding="utf-8")

    def write(home: Path, target: Path) -> str:
        with bind_state(scope_for_profile(home), hydrate_secrets=False):
            return json.loads(write_file_tool(str(target), "x", task_id=home.name)).get("error") or ""

    set_multiplex_active(True)
    try:
        assert "outside HERMES_WRITE_SAFE_ROOT" in write(limited, tmp_path / "limited.txt")
        assert write(limited, drafts / "ok.txt") == ""
        assert write(free, tmp_path / "free.txt") == ""
    finally:
        set_multiplex_active(False)
    assert not (tmp_path / "limited.txt").exists()
    assert (drafts / "ok.txt").exists() and (tmp_path / "free.txt").exists()
