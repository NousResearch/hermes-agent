"""HERMES_SERVE_HEADLESS is private to ``hermes serve`` and must not leak to children (#158262).

Every child environment factory (terminal tool, background commands, ``hermes_subprocess_env``,
``build_subprocess_env``, ``served_profile_child_env``, ``gateway_child_env``,
``host_gateway_child_env``, ``restart_watcher_env``, ``strip_supervisor_markers``, and
``spawn_unmanaged_gateway``) drops ``HERMES_SERVE_HEADLESS`` so shells and gateways spawned
below ``hermes serve`` never inherit the headless flag.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import pytest

from hermes_cli.gateway_restart_env import restart_watcher_env
from hermes_cli.gateway_runtime_start import strip_supervisor_markers
from terminal_backends import local
from tests.tools._child_env_fixtures import child_env as child_env  # noqa: PLC0414 -- pytest fixture import
from tests.tools._child_env_fixtures import observe_terminal


def _has_serve_headless(env: dict[str, str]) -> bool:
    return any(key.upper() == "HERMES_SERVE_HEADLESS" for key in env)


@pytest.mark.usefixtures("child_env")
def test_child_and_gateway_env_builders_drop_serve_headless(tmp_path, monkeypatch):
    """All subprocess and gateway child-env builders strip HERMES_SERVE_HEADLESS (any casing)."""
    root = Path(os.environ["HERMES_HOME"])
    named = root / "profiles" / "work"
    named.mkdir(parents=True)
    monkeypatch.setenv("HERMES_SERVE_HEADLESS", "1")
    monkeypatch.setenv("HERMES_KEEP_SENTINEL", "preserved")

    mixed_base = {**os.environ, "hermes_serve_headless": "1"}
    built = [
        ("hermes_subprocess_env", local.hermes_subprocess_env()),
        ("hermes_subprocess_env(creds)", local.hermes_subprocess_env(inherit_credentials=True)),
        ("hermes_subprocess_env(mixed)", local.hermes_subprocess_env(base_env=mixed_base)),
        ("build_subprocess_env(scrub)", local.build_subprocess_env()),
        ("build_subprocess_env(noscrub)", local.build_subprocess_env(scrub_secrets=False)),
        ("build_subprocess_env(mixed)", local.build_subprocess_env(mixed_base, scrub_secrets=False)),
        ("_sanitize_subprocess_env", local._sanitize_subprocess_env(dict(os.environ))),
        ("served_profile_child_env", local.served_profile_child_env(inherit_credentials=True)),
        ("served_profile_child_env(base)", local.served_profile_child_env(base=mixed_base, inherit_credentials=True)),
        ("gateway_child_env", local.gateway_child_env(named)),
        ("gateway_child_env(base)", local.gateway_child_env(named, base=mixed_base)),
        ("host_gateway_child_env", local.host_gateway_child_env()),
        ("restart_watcher_env(host)", restart_watcher_env(["gateway", "run", "--replace"], host=True, home=None)),
        ("restart_watcher_env(profile)", restart_watcher_env(
            ["--profile", "work", "gateway", "run", "--replace"], host=False, home=str(named)
        )),
        ("strip_supervisor_markers", strip_supervisor_markers({"HERMES_SERVE_HEADLESS": "1", "HERMES_KEEP_SENTINEL": "preserved"})),
    ]
    for label, env in built:
        assert not _has_serve_headless(env), f"{label} leaked HERMES_SERVE_HEADLESS"
        assert env.get("HERMES_KEEP_SENTINEL") == "preserved", f"{label} dropped unrelated env"

    # Launching process keeps its own flag intact.
    assert os.environ.get("HERMES_SERVE_HEADLESS") == "1"


@pytest.mark.usefixtures("child_env")
def test_agent_terminal_child_does_not_inherit_serve_headless(tmp_path, monkeypatch):
    """A shell command run by an agent under ``hermes serve`` never sees HERMES_SERVE_HEADLESS."""
    import tempfile

    monkeypatch.setenv("HERMES_SERVE_HEADLESS", "1")
    for var in ("TMPDIR", "TEMP", "TMP"):
        monkeypatch.setenv(var, str(tmp_path))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    terminal = local.LocalEnvironment(cwd=str(tmp_path), timeout=30)
    try:
        seen = observe_terminal(terminal, ["HERMES_SERVE_HEADLESS"])
    finally:
        terminal.cleanup()

    assert seen == {"HERMES_SERVE_HEADLESS": None}


@pytest.mark.platforms("linux")
@pytest.mark.spawns_gateway_lookalike
def test_unmanaged_daemon_spawn_drops_serve_headless(tmp_path, monkeypatch):
    """spawn_unmanaged_gateway strips HERMES_SERVE_HEADLESS without mutating parent env."""
    from hermes_cli import gateway_runtime_start as start

    home = tmp_path / "home"
    home.mkdir(mode=0o700)
    witness = home / "env.json"
    executable = tmp_path / "owned-interpreter"
    executable.write_text(
        "#!" + sys.executable + "\nimport json, os\n"
        + f"open({str(witness)!r}, 'w').write(json.dumps({{'HERMES_SERVE_HEADLESS': os.environ.get('HERMES_SERVE_HEADLESS')}}))\n",
        encoding="utf-8",
    )
    executable.chmod(0o700)
    monkeypatch.setattr(sys, "executable", str(executable))
    monkeypatch.setenv("HERMES_SERVE_HEADLESS", "1")

    child = start.spawn_unmanaged_gateway(home, deadline=time.monotonic() + 5)
    try:
        assert child.wait(timeout=10) == 0
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=5)

    assert json.loads(witness.read_text(encoding="utf-8")) == {"HERMES_SERVE_HEADLESS": None}
    assert os.environ.get("HERMES_SERVE_HEADLESS") == "1"
