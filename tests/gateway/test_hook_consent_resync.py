"""#132993: a running gateway registers a shell hook once its consent is recorded, and drops it
once revoked, without a restart or a session open, for the launch profile of a single-profile
gateway and for a profile a multiplexer serves. Hooks only: adapters are never rebuilt for it."""
import asyncio
from pathlib import Path

import pytest

from agent import shell_hooks
from gateway.config import GatewayConfig
from gateway.run import GatewayRunner, _profile_runtime_scope
from tests.waiting import async_wait_until


def _hooks_in(home: Path) -> list[str]:
    """``guard`` for the approved hook, ``stand-in`` for the block an unapproved fail_closed guard leaves."""
    from hermes_cli.plugins import get_plugin_manager
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override
    token = set_hermes_home_override(str(home))
    try:
        return ["stand-in" if cb.__name__.startswith("shell_hook_unapproved[") else "guard"
                for cb in get_plugin_manager()._hooks.get("pre_tool_call", []) if getattr(cb, "shell_hook_key", None)]
    finally:
        reset_hermes_home_override(token)


def _approve(home: Path, command: str, approve: bool) -> None:
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override
    token = set_hermes_home_override(str(home))
    try:
        shell_hooks.record_approval("pre_tool_call", command) if approve else shell_hooks.revoke(command)
    finally:
        reset_hermes_home_override(token)


@pytest.mark.asyncio
@pytest.mark.parametrize("multiplex", [False, True])
async def test_consent_change_registers_and_revokes_hook_without_restart(tmp_path, monkeypatch, multiplex):
    launch = tmp_path / ".hermes"
    profile = launch / "profiles" / "guarded"
    profile.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(launch))
    monkeypatch.delenv("HERMES_ACCEPT_HOOKS", raising=False)
    shell_hooks.reset_for_tests()
    command = str(tmp_path / "guard.sh")
    hook_cfg = f"hooks:\n  pre_tool_call:\n    - command: {command}\n      fail_closed: true\n"
    target = profile if multiplex else launch
    (target / "config.yaml").write_text(hook_cfg, encoding="utf-8")

    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(multiplex_profiles=multiplex)
    runner._running = True
    runner._served_profile_homes = {"guarded": profile} if multiplex else None
    passes = []

    async def _reconcile(**_kw):  # runs once per watcher pass when multiplexing
        passes.append(1)
        return {}

    runner.reconcile_served_profiles = _reconcile

    async def _passes(n):
        start = len(passes)
        await async_wait_until(lambda: len(passes) >= start + n, timeout=10, what="watcher passes")

    watcher = asyncio.create_task(runner._profile_reconcile_watcher(interval=0.01))
    try:
        if multiplex:
            await _passes(2)
        assert _hooks_in(target) == (["stand-in"] if multiplex else [])  # no consent yet: never run, its tools blocked

        _approve(target, command, True)
        await async_wait_until(lambda: _hooks_in(target) == ["guard"], timeout=10, what="hook registered")
        if multiplex:
            await _passes(3)  # later passes with unchanged consent never double-register
        assert _hooks_in(target) == ["guard"]

        _approve(target, command, False)
        await async_wait_until(lambda: _hooks_in(target) == ["stand-in"], timeout=10, what="hook unregistered")
        assert bool(passes) == multiplex

        # Consent landing while config.yaml is unreadable applies nothing; its recovery alone,
        # with no further allowlist edit, must still register the hook.
        (target / "config.yaml").rename(target / "config.yaml.bak")
        _approve(target, command, True)
        if multiplex:
            await _passes(2)
        assert _hooks_in(target) == ["stand-in"]
        (target / "config.yaml.bak").rename(target / "config.yaml")
        await async_wait_until(lambda: _hooks_in(target) == ["guard"], timeout=10, what="hook after config recovery")
    finally:
        runner._running = False
        watcher.cancel()
        await asyncio.gather(watcher, return_exceptions=True)
        shell_hooks.reset_for_tests()


@pytest.mark.asyncio
async def test_a_guard_removed_from_the_managed_config_frees_its_tools(tmp_path, monkeypatch):
    """The administrator's config.yaml is part of a home's config, but no file of the home changes with it."""
    home, managed = tmp_path / ".hermes", tmp_path / "managed"
    home.mkdir()
    managed.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    monkeypatch.delenv("HERMES_ACCEPT_HOOKS", raising=False)
    shell_hooks.reset_for_tests()
    (home / "config.yaml").write_text("model: kept\n", encoding="utf-8")
    guard = f"hooks:\n  pre_tool_call:\n    - command: {tmp_path / 'guard.sh'}\n      fail_closed: true\n"
    (managed / "config.yaml").write_text(guard, encoding="utf-8")
    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(multiplex_profiles=False)
    runner._served_profile_homes = None
    try:
        await runner._sync_hooks_on_consent_change()
        assert _hooks_in(home) == ["stand-in"]
        (managed / "config.yaml").write_text("display:\n  compact: true\n", encoding="utf-8")
        await runner._sync_hooks_on_consent_change()
        assert _hooks_in(home) == []
    finally:
        shell_hooks.reset_for_tests()


@pytest.mark.asyncio
async def test_a_guard_named_by_a_variable_added_to_the_profiles_env_gives_way_once_it_resolves(tmp_path, monkeypatch):
    launch = tmp_path / ".hermes"
    profile = launch / "profiles" / "guarded"
    profile.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(launch))
    monkeypatch.delenv("HERMES_ACCEPT_HOOKS", raising=False)
    monkeypatch.delenv("GUARD_DIR", raising=False)
    shell_hooks.reset_for_tests()
    (profile / "config.yaml").write_text(
        "hooks:\n  pre_tool_call:\n    - command: ${GUARD_DIR}/guard.sh\n      fail_closed: true\n", encoding="utf-8")
    _approve(profile, f"{tmp_path}/guard.sh", True)
    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(multiplex_profiles=True)
    runner._served_profile_homes = {"guarded": profile}
    try:
        await runner._sync_hooks_on_consent_change()
        assert _hooks_in(profile) == ["stand-in"]
        (profile / ".env").write_text(f"GUARD_DIR={tmp_path}\n", encoding="utf-8")
        await runner._sync_hooks_on_consent_change()
        assert _hooks_in(profile) == ["guard"]

        # A turn that began before the edit still holds the old value: its next tool call changes nothing.
        with _profile_runtime_scope(profile):
            shell_hooks.arm_routed_home()
            (profile / ".env").write_text(f"GUARD_DIR={tmp_path}/new\n", encoding="utf-8")
            _approve(profile, f"{tmp_path}/new/guard.sh", True)
            await runner._sync_hooks_on_consent_change()
            with _profile_runtime_scope(profile):
                shell_hooks.arm_routed_home()
            assert _hooks_in(profile) == ["guard"]
            shell_hooks.arm_routed_home()
            assert _hooks_in(profile) == ["guard"]
    finally:
        shell_hooks.reset_for_tests()


@pytest.mark.parametrize("read", ["signature", "load"])
def test_a_home_whose_config_is_unavailable_does_not_stop_the_other_homes(tmp_path, monkeypatch, read):
    from gateway import run, run_profile_reconcile
    from hermes_cli.config_backend import ConfigBackendUnavailable
    down, up = tmp_path / "down", tmp_path / "up"
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    shell_hooks.reset_for_tests()
    for home in (down, up):
        home.mkdir()
        (home / "config.yaml").write_text("model: kept\n", encoding="utf-8")
    owner, name = (run_profile_reconcile, "_config_signature") if read == "signature" else (run, "_load_gateway_config")
    real = getattr(owner, name)

    def unavailable(path):
        if "down" in path.parts:
            raise ConfigBackendUnavailable("HTTP 503")
        return real(path)

    monkeypatch.setattr(owner, name, unavailable)
    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(multiplex_profiles=True)
    assert set(runner._resync_changed_hook_consent([down, up], {})) == {str(up)}
    shell_hooks.reset_for_tests()
