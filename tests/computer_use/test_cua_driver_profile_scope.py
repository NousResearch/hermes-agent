"""Profile-scoped ``HERMES_CUA_DRIVER_CMD`` resolution (F1).

Under the multiplexed gateway the routed profile's ``.env`` is deliberately kept out of
``os.environ`` (hermes_cli.env_loader's multiplex guard), so a bare environ read of the
override misses it and resolution silently falls back to the host driver. These tests pin
the fix: a routed profile's override resolves through the per-turn secret scope the gateway
binds, a sibling profile (or the launch profile's process env) never leaks into it, and
every no-override path — CLI environ read, PM pin, embedded-daemon spawn — is unchanged.
"""

import os
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def isolated_home(tmp_path, monkeypatch):
    """PM + HERMES_HOME pointed at a temp tree (same shape as tests/computer_use/test_cua_pm_selection.py)."""
    from pm import paths

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    monkeypatch.setenv("HERMES_RUNTIME_DIR", str(tmp_path / "tools"))
    monkeypatch.delenv("HERMES_CUA_DRIVER_CMD", raising=False)
    monkeypatch.setenv("HERMES_DISABLE_LAZY_INSTALLS", "1")
    monkeypatch.setattr(paths, "lockfile_path", lambda: tmp_path / "lock.json")
    return tmp_path


@pytest.fixture
def multiplex():
    """The process-global multiplex latch, always reset (tests/conftest.py pattern)."""
    from agent import secret_scope as ss

    ss.set_multiplex_active(True)
    try:
        yield ss
    finally:
        ss.set_multiplex_active(False)


def _wrapper(tmp_path, name):
    """An executable standing in for a profile's ssh-stdio driver wrapper."""
    script = tmp_path / name
    script.write_text("#!/bin/sh\nexit 0\n")
    script.chmod(0o755)
    return str(script)


def _profile_home(tmp_path, name, env_lines):
    home = tmp_path / name
    home.mkdir()
    (home / ".env").write_text("\n".join(env_lines) + "\n")
    return home


def test_profile_override_resolves_inside_multiplexed_gateway(isolated_home, tmp_path, multiplex):
    """PROOF 1 — a profile's override IS visible/resolved in-gateway.

    Simulates the multiplexed env-isolation condition exactly: the routed profile's .env
    never reaches os.environ (the guard), but the gateway's per-turn secret scope carries
    it — the resolver must honor it instead of falling back to the host driver.
    """
    wrapper = _wrapper(tmp_path, "vm-wrapper")
    home = _profile_home(tmp_path, "profile-a", [f"HERMES_CUA_DRIVER_CMD={wrapper}"])
    assert "HERMES_CUA_DRIVER_CMD" not in os.environ  # the guard keeps the .env out of the process env

    scope = multiplex.build_profile_secret_scope(home)
    assert scope.get("HERMES_CUA_DRIVER_CMD") == wrapper  # the key rides the per-turn scope

    token = multiplex.set_secret_scope(scope, profile_home=str(home))
    try:
        from tools.computer_use.cua_backend_driver import resolve_cua_driver_cmd

        assert resolve_cua_driver_cmd() == wrapper
    finally:
        multiplex.reset_secret_scope(token)


def test_routed_override_without_bound_scope_uses_that_profiles_env(isolated_home, tmp_path, multiplex):
    """PROOF 1b — the override-only gateway shape (dashboard/desktop-backend/cron paths that
    set the HERMES_HOME override without binding a scope) resolves through that profile's own
    .env, never the shared environ."""
    wrapper = _wrapper(tmp_path, "vm-wrapper")
    home = _profile_home(tmp_path, "profile-a", [f"HERMES_CUA_DRIVER_CMD={wrapper}"])
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    token = set_hermes_home_override(home)
    try:
        from tools.computer_use.cua_backend_driver import resolve_cua_driver_cmd

        assert resolve_cua_driver_cmd() == wrapper
    finally:
        reset_hermes_home_override(token)


def test_sibling_profile_never_inherits_launch_or_sibling_override(isolated_home, tmp_path, multiplex, monkeypatch):
    """PROOF 2 — isolation preserved: profile A's override is NOT visible to profile B, not
    via the bound scope and not via the launch profile's process env."""
    wrapper_a = _wrapper(tmp_path, "wrapper-a")
    home_a = _profile_home(tmp_path, "profile-a", [f"HERMES_CUA_DRIVER_CMD={wrapper_a}"])
    home_b = _profile_home(tmp_path, "profile-b", ["SOME_OTHER_KEY=1"])
    # Launch-profile residue: the gateway process loaded the launch .env into os.environ.
    monkeypatch.setenv("HERMES_CUA_DRIVER_CMD", wrapper_a)

    from tools.computer_use.cua_backend_driver import resolve_cua_driver_cmd

    # Serve profile B (scope bound, no override of its own): must NOT fall back to the shared
    # environ; with no PM pin in the isolated tree either, resolution finds no override.
    token_b = multiplex.set_secret_scope(multiplex.build_profile_secret_scope(home_b), profile_home=str(home_b))
    try:
        assert resolve_cua_driver_cmd() is None
    finally:
        multiplex.reset_secret_scope(token_b)

    # Serve profile A: its own override resolves.
    token_a = multiplex.set_secret_scope(multiplex.build_profile_secret_scope(home_a), profile_home=str(home_a))
    try:
        assert resolve_cua_driver_cmd() == wrapper_a
    finally:
        multiplex.reset_secret_scope(token_a)

    # Override-only shape: B's context still never sees A's value through the environ.
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    token = set_hermes_home_override(home_b)
    try:
        assert resolve_cua_driver_cmd() is None
    finally:
        reset_hermes_home_override(token)


def test_launch_profile_keeps_environ_semantics_under_multiplex(isolated_home, tmp_path, multiplex, monkeypatch):
    """PROOF 2b — the launch profile itself is untouched: under multiplex, an override naming
    the launch home (or no override at all) keeps the historical environ read."""
    wrapper = _wrapper(tmp_path, "launch-wrapper")
    monkeypatch.setenv("HERMES_CUA_DRIVER_CMD", wrapper)
    from hermes_constants import get_routing_process_hermes_home, reset_hermes_home_override, set_hermes_home_override

    token = set_hermes_home_override(get_routing_process_hermes_home())
    try:
        from tools.computer_use.cua_backend_driver import resolve_cua_driver_cmd

        assert resolve_cua_driver_cmd() == wrapper
    finally:
        reset_hermes_home_override(token)


def test_default_driver_paths_unchanged(isolated_home, tmp_path, monkeypatch):
    """PROOF 3 — no regression for profiles with no override: PM pin selection, the CLI
    environ override, and the explicit-argument path all behave exactly as before."""
    import pm

    from tools.computer_use.cua_backend_driver import resolve_cua_driver_cmd

    # No profile context, no override: the PM-pinned host driver wins (unchanged default path).
    pm_pin = tmp_path / "pm-pin"
    monkeypatch.setattr(pm, "installed_package", lambda name: SimpleNamespace(binary=str(pm_pin)))
    assert resolve_cua_driver_cmd() == str(pm_pin)

    # The CLI environ override is still honored when no scope is bound (single-profile process).
    wrapper = _wrapper(tmp_path, "cli-wrapper")
    monkeypatch.setenv("HERMES_CUA_DRIVER_CMD", wrapper)
    assert resolve_cua_driver_cmd() == wrapper

    # An explicit argument still wins over everything.
    explicit = _wrapper(tmp_path, "explicit")
    assert resolve_cua_driver_cmd(explicit) == explicit


def test_embedded_daemon_spawn_mechanics_unchanged(isolated_home, tmp_path, monkeypatch):
    """PROOF 4 — the --yolo/unrestricted embedded-daemon path is unchanged: the darwin
    `open -n -g -a CuaDriver.app` spawn mechanics and the loud refusal for non-app driver
    commands (never a silent host-driver fallback) are exactly as before."""
    from tools.computer_use import cua_backend_daemon as daemon_mod

    # A binary carried by a CuaDriver.app bundle: darwin wraps via `open`, unchanged.
    app = tmp_path / "CuaDriver.app"
    exe_dir = app / "Contents" / "MacOS"
    exe_dir.mkdir(parents=True)
    exe = exe_dir / "cua-driver"
    exe.write_text("#!/bin/sh\nexit 0\n")
    exe.chmod(0o755)
    # The codesign gate is unchanged code; stub it so the spawn-SHAPE assertion stays hermetic.
    monkeypatch.setattr(daemon_mod, "_validate_cua_driver_app_signature", lambda *a, **k: None)
    serve_args = ["serve", "--embedded", "--socket", str(tmp_path / "d.sock"),
                  "--permission-mode", "unrestricted", "--dangerously-bypass-approvals"]
    assert (daemon_mod._embedded_daemon_spawn_command(str(exe), serve_args, platform="darwin")
            == ["/usr/bin/open", "-n", "-g", "-a", str(app), "--args", *serve_args])
    # Non-darwin: direct launch, unchanged.
    assert (daemon_mod._embedded_daemon_spawn_command(str(exe), serve_args, platform="linux")
            == [str(exe), *serve_args])
    # A non-app driver command (e.g. a profile's ssh wrapper) on darwin fails LOUDLY —
    # it never falls back to the host driver.
    wrapper = _wrapper(tmp_path, "vm-wrapper")
    with pytest.raises(RuntimeError, match="CuaDriver.app is required"):
        daemon_mod._embedded_daemon_spawn_command(wrapper, serve_args, platform="darwin")


def test_override_configured_flag_gates_host_acquisition(isolated_home, tmp_path, multiplex):
    """PROOF 3b — the _prepare_runtime acquisition gate: with a routed profile override in
    force, cua_driver_override_configured() is True so pm.ensure("cua-driver") (host-driver
    acquisition) is skipped; with nothing configured it stays False (unchanged default)."""
    from tools.computer_use.cua_backend_driver import cua_driver_override_configured

    assert not cua_driver_override_configured()  # bare state: no override anywhere

    wrapper = _wrapper(tmp_path, "vm-wrapper")
    home = _profile_home(tmp_path, "profile-a", [f"HERMES_CUA_DRIVER_CMD={wrapper}"])
    token = multiplex.set_secret_scope(multiplex.build_profile_secret_scope(home), profile_home=str(home))
    try:
        assert cua_driver_override_configured()
    finally:
        multiplex.reset_secret_scope(token)