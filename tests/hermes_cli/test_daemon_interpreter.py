"""An auto-started gateway runs on PM's committed Python, never on the client's interpreter.

A client on another Python (a pre-PM 3.11 shim after an update) spawned the daemon on its own
``sys.executable``, so the daemon booted a dependency generation built for a different ABI and
crash-looped while every client kept respawning it the same way (#144290).
"""
import json
import sys
import time

import pytest


def _recording_interpreter(path, witness):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"#!/bin/sh\necho \"$0\" > {witness}\n", encoding="utf-8")
    path.chmod(0o700)


def _commit_an_environment(root):
    """A dependency environment committed for this install under the Hermes root *root*, as PM
    records one after a sync."""
    from pathlib import Path

    from hermes_cli._startup_fast import project_root_str
    from pm.environments import install_key
    state = root / "installs" / install_key(Path(project_root_str()))
    generation = state / "environments" / "g1"
    generation.mkdir(parents=True)
    (generation / "pyvenv.cfg").write_text(f"version = {sys.version_info[0]}.{sys.version_info[1]}.0\n",
                                           encoding="utf-8")
    (state / "facts.json").write_text(json.dumps({"packages": {"venv": {"environment": str(generation)}}}),
                                      encoding="utf-8")


@pytest.mark.platforms("linux")
@pytest.mark.spawns_gateway_lookalike  # stub interpreters record their path then exit; reaped below
def test_unmanaged_daemon_boots_on_the_committed_python(tmp_path, monkeypatch):
    from hermes_cli import gateway_runtime_start as start
    store = tmp_path / "store"
    store.mkdir()
    (store / "facts.json").write_text(json.dumps({"packages": {"python": {"entry": "py"}}}), encoding="utf-8")
    witness = tmp_path / "ran.txt"
    _recording_interpreter(store / "py" / "bin" / "python3", witness)
    client = tmp_path / "client-python"
    _recording_interpreter(client, witness)
    monkeypatch.setenv("HERMES_RUNTIME_DIR", str(store))
    monkeypatch.setattr(sys, "executable", str(client))
    home = tmp_path / "home"
    home.mkdir(mode=0o700)
    _commit_an_environment(home)

    child = start.spawn_unmanaged_gateway(home, deadline=time.monotonic() + 5)
    try:
        assert child.wait(timeout=10) == 0
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=5)
    assert witness.read_text(encoding="utf-8").strip() == str(store / "py" / "bin" / "python3")


@pytest.mark.platforms("linux")
@pytest.mark.spawns_gateway_lookalike  # stub interpreters record their path then exit; reaped below
def test_an_install_with_nothing_committed_keeps_the_clients_interpreter(tmp_path, monkeypatch):
    """A checkout that runs on its own environment, on a computer whose tool store records a Python
    (an installed Hermes beside it, or ``HERMES_RUNTIME_DIR``): nothing is committed for this install,
    so the bare store Python would exit with nothing to import. The client's interpreter carries the
    packages."""
    from hermes_cli import gateway_runtime_start as start
    store = tmp_path / "store"
    store.mkdir()
    (store / "facts.json").write_text(json.dumps({"packages": {"python": {"entry": "py"}}}), encoding="utf-8")
    witness = tmp_path / "ran.txt"
    _recording_interpreter(store / "py" / "bin" / "python3", witness)
    client = tmp_path / "checkout-venv" / "bin" / "python"
    _recording_interpreter(client, witness)
    monkeypatch.setenv("HERMES_RUNTIME_DIR", str(store))
    monkeypatch.setattr(sys, "executable", str(client))
    home = tmp_path / "home"
    home.mkdir(mode=0o700)

    child = start.spawn_unmanaged_gateway(home, deadline=time.monotonic() + 5)
    try:
        assert child.wait(timeout=10) == 0
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=5)
    assert witness.read_text(encoding="utf-8").strip() == str(client)


@pytest.mark.platforms("linux")
@pytest.mark.spawns_gateway_lookalike  # stub interpreters record their path then exit; reaped below
def test_the_daemons_home_decides_not_the_clients(tmp_path, monkeypatch):
    """The daemon selects its environment under the root of the home it is started for. An
    environment committed under the client's own root is not one the daemon will find there."""
    from hermes_constants import get_default_hermes_root

    from hermes_cli import gateway_runtime_start as start
    store = tmp_path / "store"
    store.mkdir()
    (store / "facts.json").write_text(json.dumps({"packages": {"python": {"entry": "py"}}}), encoding="utf-8")
    witness = tmp_path / "ran.txt"
    _recording_interpreter(store / "py" / "bin" / "python3", witness)
    client = tmp_path / "checkout-venv" / "bin" / "python"
    _recording_interpreter(client, witness)
    monkeypatch.setenv("HERMES_RUNTIME_DIR", str(store))
    monkeypatch.setattr(sys, "executable", str(client))
    _commit_an_environment(get_default_hermes_root())
    home = tmp_path / "another-root"
    home.mkdir(mode=0o700)

    child = start.spawn_unmanaged_gateway(home, deadline=time.monotonic() + 5)
    try:
        assert child.wait(timeout=10) == 0
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=5)
    assert witness.read_text(encoding="utf-8").strip() == str(client)


@pytest.mark.platforms("linux")
@pytest.mark.spawns_gateway_lookalike  # stub interpreters record their path then exit; reaped below
def test_named_install_state_keeps_the_launchers_prepared_python(tmp_path, monkeypatch):
    """A launcher that named an install state runs Hermes on an interpreter it prepared; under that
    state bootstrap selects no recorded environment, so the bare store Python could not start."""
    from hermes_cli import gateway_runtime_start as start
    store = tmp_path / "store"
    store.mkdir()
    (store / "facts.json").write_text(json.dumps({"packages": {"python": {"entry": "py"}}}), encoding="utf-8")
    witness = tmp_path / "ran.txt"
    _recording_interpreter(store / "py" / "bin" / "python3", witness)
    prepared = tmp_path / "prepared" / "bin" / "python"
    _recording_interpreter(prepared, witness)
    monkeypatch.setenv("HERMES_RUNTIME_DIR", str(store))
    monkeypatch.setenv("HERMES_INSTALL_STATE_DIR", str(tmp_path / "named-state"))
    monkeypatch.setattr(sys, "executable", str(prepared))
    home = tmp_path / "home"
    home.mkdir(mode=0o700)
    _commit_an_environment(home)  # the named state alone must keep the prepared interpreter

    child = start.spawn_unmanaged_gateway(home, deadline=time.monotonic() + 5)
    try:
        assert child.wait(timeout=10) == 0
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=5)
    assert witness.read_text(encoding="utf-8").strip() == str(prepared)


@pytest.mark.platforms("linux")
@pytest.mark.spawns_gateway_lookalike  # stub interpreters record their path then exit; reaped below
def test_unreadable_record_keeps_the_store_python(tmp_path, monkeypatch):
    """A corrupt dependency record still starts on the store's Python so the daemon's own boot
    reports the damage with its repair remedy."""
    from pathlib import Path

    from hermes_cli import gateway_runtime_start as start
    from hermes_cli._startup_fast import project_root_str
    from pm.environments import install_key

    store = tmp_path / "store"
    store.mkdir()
    (store / "facts.json").write_text(json.dumps({"packages": {"python": {"entry": "py"}}}), encoding="utf-8")
    witness = tmp_path / "ran.txt"
    _recording_interpreter(store / "py" / "bin" / "python3", witness)
    client = tmp_path / "checkout-venv" / "bin" / "python"
    _recording_interpreter(client, witness)
    monkeypatch.setenv("HERMES_RUNTIME_DIR", str(store))
    monkeypatch.setattr(sys, "executable", str(client))
    home = tmp_path / "home"
    state = home / "installs" / install_key(Path(project_root_str()))
    state.mkdir(parents=True)
    (state / "facts.json").write_text("{not json", encoding="utf-8")

    child = start.spawn_unmanaged_gateway(home, deadline=time.monotonic() + 5)
    try:
        assert child.wait(timeout=10) == 0
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=5)
    assert witness.read_text(encoding="utf-8").strip() == str(store / "py" / "bin" / "python3")


@pytest.mark.platforms("linux")
@pytest.mark.spawns_gateway_lookalike  # stub interpreters record their path then exit; reaped below
def test_profile_home_uses_its_root_committed_environment(tmp_path, monkeypatch):
    """A named profile home (<root>/profiles/<name>) selects the environment committed under its
    owning root, so its daemon runs on the store's Python."""
    from hermes_cli import gateway_runtime_start as start

    store = tmp_path / "store"
    store.mkdir()
    (store / "facts.json").write_text(json.dumps({"packages": {"python": {"entry": "py"}}}), encoding="utf-8")
    witness = tmp_path / "ran.txt"
    _recording_interpreter(store / "py" / "bin" / "python3", witness)
    client = tmp_path / "checkout-venv" / "bin" / "python"
    _recording_interpreter(client, witness)
    monkeypatch.setenv("HERMES_RUNTIME_DIR", str(store))
    monkeypatch.setattr(sys, "executable", str(client))
    root_home = tmp_path / "root"
    _commit_an_environment(root_home)
    profile_home = root_home / "profiles" / "work"
    profile_home.mkdir(parents=True, mode=0o700)

    child = start.spawn_unmanaged_gateway(profile_home, deadline=time.monotonic() + 5)
    try:
        assert child.wait(timeout=10) == 0
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=5)
    assert witness.read_text(encoding="utf-8").strip() == str(store / "py" / "bin" / "python3")


def test_committed_venv_under_falls_back_to_payload_venv(tmp_path):
    """A sealed payload with no recorded facts under the daemon's home still reports its bundled
    environment."""
    from pm.environments import committed_venv_under

    payload = tmp_path / "payload"
    repo = payload / "repo"
    venv = payload / "venv"
    repo.mkdir(parents=True)
    venv.mkdir(parents=True)
    (payload / "manifest.json").write_text(
        json.dumps({"repo": "repo", "venv": "venv", "store": "store", "runtime": {"commands": {"hermes": "bin/hermes"}}}),
        encoding="utf-8",
    )
    home = tmp_path / "home"
    home.mkdir(mode=0o700)

    assert committed_venv_under(repo, home) == venv.resolve()
