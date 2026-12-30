"""A turn run under another profile's home (the desktop cron ticker, a pooled backend) dispatches
through that home's plugin manager, so that home's config guards must be live there."""

from __future__ import annotations

import json
import logging
import os
import stat
from contextlib import contextmanager
from pathlib import Path

import pytest

import home_retirement
from agent.secret_scope import reset_secret_scope, set_secret_scope
from agent.shell_hooks import accept_for_process, registry
from hermes_cli import plugins
from hermes_cli.config_effective import load_user_config_effective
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


def _unapproved(messages):
    """The fail-closed guard did not run: its stand-in blocked the call."""
    return len(messages) == 1 and "not approved for this profile" in messages[0]


def test_a_routed_homes_guard_runs_on_its_first_tool_call(guarded_home):
    assert any(m.startswith(f"guarded:{guarded_home}") for m in _messages())


def test_the_guard_runs_once_per_call_however_often_the_home_dispatches(guarded_home):
    _messages()
    assert len(_messages()) == 1


def test_a_guard_approved_later_arms_without_a_restart(guarded_home):
    allowlist = guarded_home / "shell-hooks-allowlist.json"
    approved = allowlist.read_text(encoding="utf-8")
    allowlist.write_text('{"approvals": []}', encoding="utf-8")
    assert _unapproved(_messages())
    allowlist.write_text(approved, encoding="utf-8")
    assert _messages() == [f"guarded:{guarded_home}:unset"]


def test_the_guard_never_sees_the_launch_profiles_name(guarded_home, monkeypatch):
    monkeypatch.setenv("HERMES_PROFILE", "default")
    assert _messages() == [f"guarded:{guarded_home}:unset"]


def test_a_failed_arm_is_reported_and_retried(guarded_home, monkeypatch, caplog):
    def broken(_load, **_kwargs):
        raise OSError("config unreadable")

    with monkeypatch.context() as patched, caplog.at_level(logging.WARNING):
        patched.setattr(registry, "sync_from_config", broken)
        _messages()
    assert "config unreadable" in caplog.text
    assert len(_messages()) == 1


@pytest.mark.parametrize("override", [True, False])
def test_a_host_that_mirrors_the_served_home_still_arms_it(guarded_home, tmp_path, monkeypatch, override):
    """Hermes WebUI pins its launch home and mirrors the served profile into ``HERMES_HOME``."""
    monkeypatch.setenv("HERMES_HOME", str(guarded_home))
    monkeypatch.setenv("HERMES_PROFILE", "default")
    pin_process_hermes_home(tmp_path / "launch")
    token = set_hermes_home_override(str(guarded_home) if override else None)
    try:
        assert _messages() == [f"guarded:{guarded_home}:unset"]
    finally:
        reset_hermes_home_override(token)
        pin_process_hermes_home(None)


def test_an_environment_failure_blocks_a_fail_closed_guard(guarded_home, monkeypatch):
    from terminal_backends import local

    def broken(**_kwargs):
        raise RuntimeError("scope/config failure")

    monkeypatch.setattr(local, "build_subprocess_env", broken)
    [message] = _messages()
    assert "failed closed: scope/config failure" in message


@pytest.fixture
def settled_files(monkeypatch):
    """Files count as settled at once; one written in the last 2 s is otherwise also compared by content."""
    monkeypatch.setattr("utils.files.RACY_MTIME_WINDOW_NS", 0)


def test_an_unchanged_home_is_not_synced_again(guarded_home, monkeypatch, settled_files):
    _messages()  # the first run pins the script's hash in the allowlist
    _messages()  # so this one syncs once more
    synced = []
    monkeypatch.setattr(registry, "sync_from_config", lambda *_args, **_kwargs: synced.append(1))
    assert len(_messages()) == 1
    assert synced == []


def test_the_processs_own_home_is_left_to_startup(guarded_home, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(guarded_home))
    assert _messages() == []


def test_a_config_emptied_mid_save_keeps_the_guard(guarded_home, tmp_path, monkeypatch):
    managed = tmp_path / "managed"  # its settings keep the merged config from being empty
    managed.mkdir()
    (managed / "config.yaml").write_text("display:\n  compact: true\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    assert len(_messages()) == 1
    (guarded_home / "config.yaml").write_text("", encoding="utf-8")
    assert len(_messages()) == 1


def test_a_read_error_on_the_first_call_is_retried(guarded_home, monkeypatch):
    with monkeypatch.context() as patched:
        patched.setattr(registry, "_read_allowlist", lambda: ({"approvals": []}, False))
        assert _unapproved(_messages())
    assert _messages() == [f"guarded:{guarded_home}:unset"]


def test_a_guard_added_while_the_config_cannot_be_read_arms_on_the_next_call(guarded_home, monkeypatch):
    from hermes_cli import config_effective

    config = guarded_home / "config.yaml"
    with_guard = config.read_text(encoding="utf-8-sig")
    config.write_text("display:\n  compact: true\n", encoding="utf-8")
    assert _messages() == []
    config.write_text(with_guard, encoding="utf-8")

    def failing(_path):
        raise OSError("too many open files")

    with monkeypatch.context() as patched:
        patched.setattr(config_effective, "read_config_doc", failing)
        assert _messages() == []  # served from the last good copy, which has no guard
    assert len(_messages()) == 1


def test_broken_yaml_is_read_once_and_keeps_the_guard(guarded_home, monkeypatch, settled_files):
    _messages()
    _messages()
    config = guarded_home / "config.yaml"
    config.write_text(config.read_text(encoding="utf-8-sig") + "broken: [\n", encoding="utf-8")
    assert len(_messages()) == 1
    synced = []
    monkeypatch.setattr(registry, "sync_from_config", lambda *_args, **_kwargs: synced.append(1))
    assert len(_messages()) == 1
    assert synced == []


def test_a_guard_the_administrator_adds_later_arms_without_a_restart(guarded_home, tmp_path, monkeypatch):
    managed = tmp_path / "managed"
    managed.mkdir()
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    (guarded_home / "config.yaml").replace(managed / "guard.yaml")
    assert _messages() == []
    (managed / "guard.yaml").replace(managed / "config.yaml")
    assert len(_messages()) == 1


def test_an_edit_that_keeps_size_and_mtime_is_seen(guarded_home):
    config = guarded_home / "config.yaml"
    with_guard = config.read_text(encoding="utf-8-sig")
    config.write_text(with_guard.replace("hooks:", "hookz:"), encoding="utf-8")
    os.utime(config, ns=(10**18, 10**18))
    assert _messages() == []
    config.write_text(with_guard, encoding="utf-8")
    os.utime(config, ns=(10**18, 10**18))
    assert len(_messages()) == 1


def test_a_config_service_outage_does_not_break_the_delivery(guarded_home, monkeypatch):
    from hermes_cli import config_effective
    from hermes_cli.config_backend import ConfigBackendUnavailable

    def down(*_args, **_kwargs):
        raise ConfigBackendUnavailable("down")

    plugins.get_plugin_manager().discover_and_load()
    with monkeypatch.context() as patched:
        patched.setattr(config_effective, "load_user_config_effective", down)
        assert _messages() == []
    assert len(_messages()) == 1


def test_a_command_named_by_the_profiles_own_env_arms_once_that_is_bound(guarded_home, monkeypatch):
    monkeypatch.delenv("GUARD_DIR", raising=False)
    config = guarded_home / "config.yaml"
    config.write_text(config.read_text(encoding="utf-8-sig").replace(str(guarded_home), "${GUARD_DIR}"), encoding="utf-8")
    assert _unapproved(_messages())  # the home alone: the command names no approved script yet
    token = set_secret_scope({"GUARD_DIR": str(guarded_home)}, profile_home=str(guarded_home))
    try:
        assert _messages() == [f"guarded:{guarded_home}:unset"]
    finally:
        reset_secret_scope(token)


@pytest.fixture
def guard_dir(guarded_home, monkeypatch):
    """The guard's command names its directory by a variable of the profile; ``bound(dir)`` binds it for a delivery."""
    monkeypatch.delenv("GUARD_DIR", raising=False)
    config = guarded_home / "config.yaml"
    config.write_text(config.read_text(encoding="utf-8-sig").replace(str(guarded_home), "${GUARD_DIR}"), encoding="utf-8")

    @contextmanager
    def bound(directory):
        token = set_secret_scope({"GUARD_DIR": str(directory)}, profile_home=str(guarded_home))
        try:
            yield
        finally:
            reset_secret_scope(token)

    return bound


def test_a_delivery_without_the_profiles_secrets_adds_no_block_beside_the_approved_guard(guarded_home, guard_dir):
    with guard_dir(guarded_home):
        assert _messages() == [f"guarded:{guarded_home}:unset"]
        _messages()  # the first run pinned the script's hash in the allowlist
    assert _messages() == [f"guarded:{guarded_home}:unset"]


def test_a_changed_value_in_the_guards_command_is_noticed(guarded_home, guard_dir, tmp_path):
    with guard_dir(tmp_path / "elsewhere"):
        assert _unapproved(_messages())
    with guard_dir(guarded_home):
        assert _messages() == [f"guarded:{guarded_home}:unset"]


def test_a_profile_created_again_under_the_same_name_is_guarded(guarded_home):
    assert len(_messages()) == len(_messages()) == 1
    home_retirement.retire(guarded_home)
    assert home_retirement.release_soon(guarded_home)
    assert len(_messages()) == 1


def test_the_processs_own_profile_keeps_its_name_in_the_hook(guarded_home, monkeypatch):
    """A Kanban worker runs as its own profile and is told its name in ``HERMES_PROFILE``."""
    monkeypatch.setenv("HERMES_HOME", str(guarded_home))
    monkeypatch.setenv("HERMES_PROFILE", "worker")
    registry.sync_from_config(load_user_config_effective)
    assert _messages() == [f"guarded:{guarded_home}:worker"]


def _opt_in_of_the_launch(channel, monkeypatch):
    if channel == "env":
        monkeypatch.setenv("HERMES_ACCEPT_HOOKS", "1")
    else:
        accept_for_process()


@pytest.mark.parametrize("channel", ["env", "flag"])
def test_the_launch_profiles_opt_in_approves_nothing_for_a_routed_home(guarded_home, monkeypatch, channel):
    allowlist = guarded_home / "shell-hooks-allowlist.json"
    allowlist.write_text('{"approvals": []}', encoding="utf-8")
    _opt_in_of_the_launch(channel, monkeypatch)
    assert _unapproved(_messages())
    plugins.get_plugin_manager().discover_and_load(force=True)
    assert _unapproved(_messages())
    assert json.loads(allowlist.read_text(encoding="utf-8")) == {"approvals": []}
    config = guarded_home / "config.yaml"
    config.write_text(config.read_text(encoding="utf-8-sig") + "hooks_auto_accept: true\n", encoding="utf-8")
    assert _messages() == [f"guarded:{guarded_home}:unset"]  # the profile's own opt-in


@pytest.mark.parametrize("channel", ["env", "flag"])
def test_the_launch_profiles_opt_in_does_not_approve_a_routed_homes_changed_script(guarded_home, monkeypatch, channel):
    assert len(_messages()) == 1  # pins the script's hash
    allowlist = guarded_home / "shell-hooks-allowlist.json"
    pinned = allowlist.read_text(encoding="utf-8")
    ran = guarded_home / "ran"
    (guarded_home / "guard.sh").write_text(f"#!/bin/sh\ntouch {ran}\n", encoding="utf-8")
    _opt_in_of_the_launch(channel, monkeypatch)
    [message] = _messages()
    assert "script content changed since approval" in message
    assert not ran.exists()
    assert allowlist.read_text(encoding="utf-8") == pinned


@pytest.mark.parametrize("armed_first", [True, False])
def test_the_opt_in_of_a_process_that_serves_the_home_still_counts(guarded_home, monkeypatch, armed_first):
    """A gateway registers the hooks of every profile it serves; its ``--accept-hooks`` covers them all."""
    (guarded_home / "shell-hooks-allowlist.json").write_text('{"approvals": []}', encoding="utf-8")
    accept_for_process()
    if armed_first:
        assert _unapproved(_messages())
    registry.sync_from_config(load_user_config_effective)
    assert _messages() == [f"guarded:{guarded_home}:unset"]


def test_a_changed_script_of_a_home_the_process_registered_is_approved_by_its_opt_in(guarded_home, monkeypatch):
    registry.register_from_config(load_user_config_effective())
    assert len(_messages()) == 1  # pins the script's hash
    guard = guarded_home / "guard.sh"
    guard.write_text(guard.read_text(encoding="utf-8") + "# edited\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_ACCEPT_HOOKS", "1")
    [message] = _messages()
    assert message.startswith("guarded:")


def test_a_profile_created_again_does_not_inherit_the_opt_in(guarded_home):
    (guarded_home / "shell-hooks-allowlist.json").write_text('{"approvals": []}', encoding="utf-8")
    accept_for_process()
    registry.sync_from_config(load_user_config_effective)
    assert _messages() == [f"guarded:{guarded_home}:unset"]
    (guarded_home / "shell-hooks-allowlist.json").write_text('{"approvals": []}', encoding="utf-8")
    home_retirement.retire(guarded_home)
    assert home_retirement.release_soon(guarded_home)
    assert _unapproved(_messages())


def test_a_reload_of_a_routed_home_keeps_its_guard_once(guarded_home, settled_files):
    assert len(_messages()) == 1  # pins the script's hash in the allowlist
    assert len(_messages()) == 1  # so this one records the state the reload must not trust
    plugins.get_plugin_manager().discover_and_load(force=True)
    assert len(_messages()) == 1


def test_an_edit_in_the_timestamp_tick_of_the_last_read_is_seen(guarded_home, monkeypatch):
    """A file system that stamps coarsely leaves the whole stat unchanged by a same-length edit."""
    config = guarded_home / "config.yaml"
    with_guard = config.read_text(encoding="utf-8-sig")
    config.write_text(with_guard.replace("hooks:", "hookz:"), encoding="utf-8")
    frozen, real_stat = config.stat(), Path.stat
    monkeypatch.setattr(Path, "stat", lambda self, **kw: frozen if self == config else real_stat(self, **kw))
    assert _messages() == []
    config.write_text(with_guard, encoding="utf-8")
    assert len(_messages()) == 1
