"""A turn run under another profile's home (the desktop cron ticker, a pooled backend) dispatches
through that home's plugin manager, so that home's config guards must be live there."""

from __future__ import annotations

import json
import logging
import stat

import pytest

from agent.shell_hooks import registry
from hermes_cli import plugins
from hermes_constants import pin_process_hermes_home, reset_hermes_home_override, set_hermes_home_override

pytestmark = pytest.mark.platforms("posix")  # the guard is a /bin/sh script


@pytest.fixture
def guarded_home(tmp_path):
    """A routed profile home with one approved, fail-closed guard that blocks every terminal call."""
    home = tmp_path / "profiles" / "worker"
    home.mkdir(parents=True)
    script = home / "guard.sh"
    script.write_text(
        '#!/bin/sh\ncat >/dev/null\necho "{\\"decision\\":\\"block\\",\\"reason\\":\\"guarded:'
        '$HERMES_HOME:${HERMES_PROFILE:-unset}\\"}"\n', encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    config = (f"hooks:\n  pre_tool_call:\n    - matcher: terminal\n      command: {script}\n"
              "      timeout: 10\n      fail_closed: true\n")
    (home / "config.yaml").write_text(config, encoding="utf-8")
    approvals = {"approvals": [{"event": "pre_tool_call", "command": str(script)}]}
    (home / "shell-hooks-allowlist.json").write_text(json.dumps(approvals), encoding="utf-8")
    token = set_hermes_home_override(str(home))
    try:
        yield home
    finally:
        reset_hermes_home_override(token)
        registry.reset_for_tests()


def _messages():
    results = plugins.invoke_hook("pre_tool_call", tool_name="terminal", args={"command": "ls"}, session_id="s")
    return [r["message"] for r in results if isinstance(r, dict) and r.get("action") == "block"]


def test_a_routed_homes_guard_runs_on_its_first_tool_call(guarded_home):
    assert any(m.startswith(f"guarded:{guarded_home}") for m in _messages())


def test_the_guard_runs_once_per_call_however_often_the_home_dispatches(guarded_home):
    _messages()
    assert len(_messages()) == 1


def test_a_guard_approved_later_arms_without_a_restart(guarded_home):
    allowlist = guarded_home / "shell-hooks-allowlist.json"
    approved = allowlist.read_text(encoding="utf-8")
    allowlist.write_text('{"approvals": []}', encoding="utf-8")
    assert _messages() == []
    allowlist.write_text(approved, encoding="utf-8")
    assert len(_messages()) == 1


def test_the_guard_never_sees_the_launch_profiles_name(guarded_home, monkeypatch):
    monkeypatch.setenv("HERMES_PROFILE", "default")
    assert _messages() == [f"guarded:{guarded_home}:unset"]


def test_a_failed_arm_is_reported_and_retried(guarded_home, monkeypatch, caplog):
    def broken(_load):
        raise OSError("config unreadable")

    with monkeypatch.context() as patched, caplog.at_level(logging.WARNING):
        patched.setattr(registry, "sync_from_config", broken)
        _messages()
    assert "config unreadable" in caplog.text
    assert len(_messages()) == 1


def test_a_host_that_mirrors_the_served_home_still_arms_it(guarded_home, tmp_path, monkeypatch):
    """Hermes WebUI pins its launch home and mirrors the served profile into ``HERMES_HOME``."""
    monkeypatch.setenv("HERMES_HOME", str(guarded_home))
    pin_process_hermes_home(tmp_path / "launch")
    try:
        assert len(_messages()) == 1
    finally:
        pin_process_hermes_home(None)


def test_an_environment_failure_blocks_a_fail_closed_guard(guarded_home, monkeypatch):
    from terminal_backends import local

    def broken(**_kwargs):
        raise RuntimeError("scope/config failure")

    monkeypatch.setattr(local, "build_subprocess_env", broken)
    [message] = _messages()
    assert "failed closed: scope/config failure" in message


def test_an_unchanged_home_is_not_synced_again(guarded_home, monkeypatch):
    _messages()

    def unexpected(_load):
        raise AssertionError("synced again")

    monkeypatch.setattr(registry, "sync_from_config", unexpected)
    assert len(_messages()) == 1
    assert registry._armed_homes


def test_a_hook_dispatch_failure_is_warned_about(monkeypatch, caplog):
    from types import SimpleNamespace

    from agent import tool_executor

    def broken(*_args, **_kwargs):
        raise RuntimeError("dispatch broke")

    monkeypatch.setattr(plugins, "_dispatch_pre_tool_call_hooks", broken)
    ref = SimpleNamespace(name="terminal", args={"command": "ls"}, trace=[], id="c", call_id="c")
    with caplog.at_level(logging.WARNING):
        assert tool_executor._pre_tool_block(SimpleNamespace(), ref) == (None, ref.args)
    assert "pre_tool_call hooks failed for terminal" in caplog.text
