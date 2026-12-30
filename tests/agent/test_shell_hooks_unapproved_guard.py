"""A ``fail_closed`` guard means "block the tool call when the guard cannot run". A guard nobody approved
for the profile cannot run, so its tool calls are blocked until it is approved, without running it."""

from __future__ import annotations

import argparse
import json
import stat

import pytest

from agent import shell_hooks
from agent.shell_hooks import consent, registry
from hermes_cli import plugins
from hermes_constants import reset_hermes_home_override, set_hermes_home_override

pytestmark = pytest.mark.platforms("posix")  # the guard is a /bin/sh script


def _guard(home, name="guard.sh"):
    """A guard that leaves a marker when it runs and blocks with ``guard ran``."""
    script = home / name
    script.write_text(f'#!/bin/sh\ncat >/dev/null\ntouch "{home / "ran"}"\n'
                      'echo "{\\"decision\\":\\"block\\",\\"reason\\":\\"guard ran\\"}"\n', encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    return str(script)


def _cfg(command, *, fail_closed=True, matcher="terminal"):
    return {"hooks": {"pre_tool_call": [{"matcher": matcher, "command": command, "fail_closed": fail_closed}]}}


def _approve(home, *commands):
    approvals = {"approvals": [{"event": "pre_tool_call", "command": c} for c in commands]}
    (home / "shell-hooks-allowlist.json").write_text(json.dumps(approvals), encoding="utf-8")


def _blocks(tool_name="terminal"):
    results = plugins.invoke_hook("pre_tool_call", tool_name=tool_name, args={"command": "ls"}, session_id="s")
    return [r["message"] for r in results if isinstance(r, dict) and r.get("action") == "block"]


@pytest.fixture
def home(tmp_path, monkeypatch):
    """The process's own profile home, no approvals yet."""
    h = tmp_path / "home"
    h.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(h))
    for name in ("HERMES_ACCEPT_HOOKS", "HERMES_SAFE_MODE", "HERMES_IGNORE_USER_CONFIG"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(plugins.get_plugin_manager(), "_hooks", {})
    shell_hooks.reset_for_tests()
    yield h
    shell_hooks.reset_for_tests()


def test_a_process_that_cannot_ask_blocks_the_guards_tools_without_running_it(home, caplog):
    command = _guard(home)
    assert registry.register_from_config(_cfg(command)) == []
    [message] = _blocks()
    assert command in message and "not approved for this profile" in message and "--accept-hooks" in message
    assert _blocks("web_search") == []  # the matcher still decides what the guard judges
    assert not (home / "ran").exists()
    assert "blocked until it is approved" in caplog.text


def test_a_hook_that_is_not_fail_closed_is_still_only_skipped(home):
    registry.register_from_config(_cfg(_guard(home), fail_closed=False))
    assert _blocks() == []
    assert not (home / "ran").exists()


def test_the_gateway_blocks_until_the_guard_is_approved_then_runs_it(home):
    command = _guard(home)
    cfg = _cfg(command)
    registry.sync_from_config(lambda: cfg)
    registry.sync_from_config(lambda: cfg)  # idempotent
    [message] = _blocks()
    assert "not approved for this profile" in message
    assert not (home / "ran").exists()
    _approve(home, command)
    registry.sync_from_config(lambda: cfg)
    assert _blocks() == ["guard ran"]
    assert (home / "ran").exists()


def test_a_call_in_progress_stays_blocked_while_its_guard_is_approved(home):
    """The call has collected its hooks, so the guard wired meanwhile does not judge it: the block must."""
    command = _guard(home)
    cfg = _cfg(command)

    def approve_during_the_call(**_kwargs):
        _approve(home, command)
        registry.sync_from_config(lambda: cfg)

    hooks = plugins.get_plugin_manager()._hooks
    hooks["pre_tool_call"] = [approve_during_the_call]
    registry.sync_from_config(lambda: cfg)
    [message] = _blocks()
    assert "not approved for this profile" in message
    hooks["pre_tool_call"].remove(approve_during_the_call)
    assert _blocks() == ["guard ran"]  # the next call has the guard alone


def test_an_approval_landing_during_a_registration_leaves_no_block_beside_the_guard(home, monkeypatch):
    """``register_from_config`` reads consent before it takes the lock; the gateway's sync can wire the guard between."""
    command = _guard(home)
    cfg = _cfg(command)
    read = registry.allowlisted_pairs

    def approved_right_after_the_read():
        pairs = read()
        _approve(home, command)
        registry.sync_from_config(lambda: cfg)
        return pairs

    monkeypatch.setattr(registry, "allowlisted_pairs", approved_right_after_the_read)
    registry.register_from_config(cfg)
    assert _blocks() == ["guard ran"]


def test_a_block_whose_registration_was_forgotten_gives_way_to_the_guard(home):
    """A forced plugin reload forgets what is registered; a block wired meanwhile must not outlive the approval."""
    command = _guard(home)
    cfg = _cfg(command)
    registry.register_from_config(cfg)
    registry._forget_home_registrations(registry._registered, registry._registered_lock)
    _approve(home, command)
    registry.register_from_config(cfg)
    assert _blocks() == ["guard ran"]


def test_a_guard_approved_through_a_registration_blocks_again_once_revoked(home):
    command = _guard(home)
    cfg = _cfg(command)
    registry.register_from_config(cfg)
    _approve(home, command)
    registry.register_from_config(cfg)
    assert _blocks() == ["guard ran"]
    _approve(home)
    registry.sync_from_config(lambda: cfg)
    [message] = _blocks()
    assert "not approved for this profile" in message


def test_a_revoked_guard_blocks_again(home):
    command = _guard(home)
    cfg = _cfg(command)
    _approve(home, command)
    registry.sync_from_config(lambda: cfg)
    assert _blocks() == ["guard ran"]
    _approve(home)
    registry.sync_from_config(lambda: cfg)
    [message] = _blocks()
    assert "not approved for this profile" in message


def test_removing_the_unapproved_guard_from_the_config_frees_its_tools(home):
    cfg = _cfg(_guard(home))
    registry.sync_from_config(lambda: cfg)
    assert len(_blocks()) == 1
    registry.sync_from_config(lambda: {"hooks": {}, "model": "kept"})
    assert _blocks() == []


def test_switching_fail_closed_off_frees_the_unapproved_guards_tools(home):
    command = _guard(home)
    registry.sync_from_config(lambda: _cfg(command))
    assert len(_blocks()) == 1
    registry.sync_from_config(lambda: _cfg(command, fail_closed=False))
    assert _blocks() == []


def test_a_removed_guard_frees_its_tools_while_the_allowlist_cannot_be_read(home):
    cfg = _cfg(_guard(home))
    (home / "shell-hooks-allowlist.json").write_text("{half a file", encoding="utf-8")
    registry.sync_from_config(lambda: cfg)
    assert len(_blocks()) == 1
    registry.sync_from_config(lambda: {"hooks": {}, "model": "kept"})
    assert _blocks() == []


def test_the_block_follows_the_switch_that_turns_shell_hooks_off(home, monkeypatch):
    """Where a real hook does not run by policy (a hosted scope), its stand-in does not block either."""
    registry.register_from_config(_cfg(_guard(home)))
    assert len(_blocks()) == 1
    monkeypatch.setattr("tools.context.host_feature_enabled", lambda name: name != "shell_hooks")
    assert _blocks() == []


def test_an_approved_guard_keeps_running_while_the_allowlist_cannot_be_read(home):
    command = _guard(home)
    cfg = _cfg(command)
    _approve(home, command)
    registry.sync_from_config(lambda: cfg)
    (home / "shell-hooks-allowlist.json").write_text("{half a file", encoding="utf-8")
    registry.sync_from_config(lambda: cfg)
    assert _blocks() == ["guard ran"]


def _fresh_worker_process():
    """What a worker process starts with: nothing registered, no opt-in of the gateway's."""
    shell_hooks.reset_for_tests()
    plugins.get_plugin_manager()._hooks.clear()


def _gateway_accepts_a_guard_added_after_its_start(home):
    """``hermes gateway run --accept-hooks``, then the guard is added to config.yaml and re-synced."""
    command = _guard(home)
    cfg = {**_cfg(command), "model": "kept"}
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
    shell_hooks.accept_for_process()
    registry.sync_from_config(lambda: cfg)
    assert _blocks() == ["guard ran"]
    return cfg


def test_a_guard_the_gateways_accept_hooks_accepts_later_runs_in_a_managed_worker(home, tmp_path):
    from gateway.session_policy import build_policy, register_worker_hooks
    cfg = _gateway_accepts_a_guard_added_after_its_start(home)
    _fresh_worker_process()
    launch = {"cwd": str(tmp_path), "model": "m", "provider": "custom", "base_url": "http://127.0.0.1:9/v1"}
    register_worker_hooks(build_policy(launch, {"hooks": cfg["hooks"]}))
    assert _blocks() == ["guard ran"]


def test_a_guard_the_gateways_accept_hooks_accepts_later_runs_in_a_cron_worker(home):
    from gateway.run_startup import GatewayStartupMixin
    _gateway_accepts_a_guard_added_after_its_start(home)
    _fresh_worker_process()
    GatewayStartupMixin._register_config_hooks("failed")
    assert _blocks() == ["guard ran"]


def test_a_resync_under_another_opt_in_saves_no_approval(home, monkeypatch):
    """HERMES_ACCEPT_HOOKS and hooks_auto_accept reach the workers themselves; only the gateway's flag does not."""
    monkeypatch.setenv("HERMES_ACCEPT_HOOKS", "1")
    cfg = {**_cfg(_guard(home)), "hooks_auto_accept": True}
    registry.sync_from_config(lambda: cfg)
    assert _blocks() == ["guard ran"]
    assert not (home / "shell-hooks-allowlist.json").exists()


def test_the_gateways_accept_hooks_does_not_replace_an_allowlist_it_cannot_read(home):
    allowlist = home / "shell-hooks-allowlist.json"
    allowlist.write_text("{half a file", encoding="utf-8")
    shell_hooks.accept_for_process()
    cfg = _cfg(_guard(home))
    registry.sync_from_config(lambda: cfg)
    assert _blocks() == ["guard ran"]
    assert allowlist.read_text(encoding="utf-8") == "{half a file"


def test_an_approval_that_cannot_be_saved_does_not_stop_the_gateways_sync(home, caplog):
    """The allowlist's lock file cannot be opened: the gateway still runs the guard and applies the other changes."""
    old, new = _guard(home, "old.sh"), _guard(home, "new.sh")
    _approve(home, old)
    registry.sync_from_config(lambda: _cfg(old, matcher="web_search"))
    assert _blocks("web_search") == ["guard ran"]
    lock = home / "shell-hooks-allowlist.json.lock"
    lock.unlink(missing_ok=True)
    lock.mkdir()
    shell_hooks.accept_for_process()
    registry.sync_from_config(lambda: _cfg(new))
    assert _blocks() == ["guard ran"]
    assert _blocks("web_search") == []
    assert "could not be saved" in caplog.text


def test_a_command_with_a_nul_byte_does_not_stop_the_gateways_sync(home, caplog):
    """Its approval cannot be saved (its script has no path); the other guard and the removal still apply."""
    old, new = _guard(home, "old.sh"), _guard(home, "new.sh")
    _approve(home, old)
    registry.sync_from_config(lambda: _cfg(old, matcher="web_search"))
    cfg = _cfg(new)
    cfg["hooks"]["pre_tool_call"].insert(0, {"matcher": "read_file", "command": f"sh {home}/a\0b.sh"})
    shell_hooks.accept_for_process()
    registry.sync_from_config(lambda: cfg)
    assert _blocks() == ["guard ran"]
    assert _blocks("web_search") == []
    assert "could not be saved" in caplog.text


@pytest.mark.parametrize("fault", ["lock file", "lock file, script changed", "nul byte", "time stamp"])
def test_a_gateway_launch_keeps_its_accept_hooks_when_an_approval_cannot_be_saved(home, fault, caplog, monkeypatch):
    """The flag holds for the gateway's life: the guard runs after the launch, a re-sync and a plugin reload."""
    from hermes_cli.main import _prepare_agent_startup
    cfg = {**_cfg(_guard(home)), "model": "kept"}
    if fault.startswith("lock file"):
        (home / "shell-hooks-allowlist.json.lock").mkdir()
        if "changed" in fault:
            entry = {"event": "pre_tool_call", "command": str(home / "guard.sh"), "script_hash_at_approval": "older"}
            (home / "shell-hooks-allowlist.json").write_text(json.dumps({"approvals": [entry]}), encoding="utf-8")
    elif fault == "time stamp":  # one Python cannot represent; few file systems can store it
        def out_of_range(_command):
            raise OverflowError("timestamp out of range for platform time_t")
        monkeypatch.setattr(consent, "script_mtime_iso", out_of_range)
    else:
        cfg["hooks"]["pre_tool_call"].insert(0, {"matcher": "read_file", "command": f"sh {home}/a\0b.sh"})
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
    _prepare_agent_startup(argparse.Namespace(command="gateway", gateway_command="run", accept_hooks=True))
    assert _blocks() == ["guard ran"]
    registry.sync_from_config(lambda: cfg)
    assert _blocks() == ["guard ran"]
    plugins.get_plugin_manager().discover_and_load(force=True)
    assert _blocks() == ["guard ran"]
    assert "could not be saved" in caplog.text


def test_a_plugin_reload_keeps_a_launch_approval_that_could_not_be_saved(home, tmp_path):
    cfg = {**_cfg(_guard(home)), "model": "kept"}
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
    (home / "shell-hooks-allowlist.json.lock").mkdir()
    shell_hooks.accept_for_launch(cfg)
    registry.sync_from_config(lambda: cfg)
    assert _blocks() == ["guard ran"]
    plugins.get_plugin_manager().discover_and_load(force=True)
    assert _blocks() == ["guard ran"]
    other = tmp_path / "other"  # the approval was given for one profile
    other.mkdir()
    token = set_hermes_home_override(str(other))
    try:
        registry.register_from_config(cfg)
        [message] = _blocks()
        assert "not approved for this profile" in message
    finally:
        reset_hermes_home_override(token)


@pytest.fixture
def routed(tmp_path):
    """Another profile's home, served by this process, with one unapproved fail-closed guard."""
    h = tmp_path / "profiles" / "worker"
    h.mkdir(parents=True)
    entry = f"hooks:\n  pre_tool_call:\n    - matcher: terminal\n      command: {_guard(h)}\n      fail_closed: true\n"
    (h / "config.yaml").write_text(entry, encoding="utf-8")
    token = set_hermes_home_override(str(h))
    try:
        yield h
    finally:
        reset_hermes_home_override(token)
        registry.reset_for_tests()


def test_a_routed_profiles_unapproved_guard_blocks_and_gives_way_once_approved(routed):
    [message] = _blocks()
    assert "not approved for this profile" in message
    assert not (routed / "ran").exists()
    _approve(routed, str(routed / "guard.sh"))
    assert _blocks() == ["guard ran"]


def test_the_gateways_accept_hooks_saves_no_approval_for_a_profile_it_does_not_serve(routed):
    """The flag speaks for the profiles the gateway serves, not for one that is only armed on delivery."""
    shell_hooks.accept_for_process()
    [message] = _blocks()
    assert "not approved for this profile" in message
    assert not (routed / "shell-hooks-allowlist.json").exists()


def test_switching_fail_closed_off_frees_a_routed_profiles_tools(routed):
    assert len(_blocks()) == 1
    config = routed / "config.yaml"
    config.write_text(config.read_text(encoding="utf-8").replace("fail_closed: true", "fail_closed: false"), encoding="utf-8")
    assert _blocks() == []


def test_a_routed_profiles_block_outlives_an_entry_that_no_longer_parses(routed):
    assert len(_blocks()) == 1
    config = routed / "config.yaml"
    config.write_text(config.read_text(encoding="utf-8").replace("command: ", "comand: "), encoding="utf-8")
    assert len(_blocks()) == 1
    config.write_text("model: kept\n", encoding="utf-8")
    assert _blocks() == []
