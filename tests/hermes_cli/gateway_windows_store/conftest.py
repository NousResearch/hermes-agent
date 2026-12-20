"""Fixtures for a Microsoft Store install's sign-in launcher (#154335)."""
from pathlib import Path
from types import SimpleNamespace

import pytest

import gateway.status as gateway_status
from hermes_cli import gateway, gateway_windows, gateway_windows_store
from hermes_cli import gateway_runtime_service as service
from tests.hermes_cli.gateway_windows_store.packaged import PYTHON, as_unpackaged


@pytest.fixture
def store(tmp_path, monkeypatch):
    """A canary Store install: its CLI launcher, and so its alias, is ``hermes-canary``. ``present``
    holds the alias paths that exist."""
    home = tmp_path / "custom-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("ProgramFiles", r"C:\Program Files")
    monkeypatch.delenv("ProgramW6432", raising=False)
    monkeypatch.setenv("LOCALAPPDATA", r"C:\Users\Sam\AppData\Local")
    monkeypatch.setattr(gateway, "get_python_path", lambda: PYTHON)
    monkeypatch.setattr(gateway_windows_store, "_alias_name", lambda: "hermes-canary")
    present: set[str] = set()
    monkeypatch.setattr(gateway_windows_store, "alias_present", lambda path: path in present)
    return SimpleNamespace(home=home, present=present)


@pytest.fixture
def broken(store, monkeypatch):
    """A launcher spec that runs the bundled python.exe directly (no package identity at sign-in),
    and a Startup-folder ``.lnk`` chaining to it. The interpreter is still there (same package version)."""
    from tests.hermes_cli.test_gateway_migrate_backends_windows import _lnk

    name = f"Hermes_Gateway_{service.service_suffix(store.home)}"
    cmd = store.home / "gateway-service" / f"{name}.cmd"
    cmd.parent.mkdir()
    spec = gateway_windows.launcher_spec_path(cmd)
    with monkeypatch.context() as old_build:
        as_unpackaged(old_build)
        gateway_windows._write_launcher_scripts(gateway_windows._render_launchers(gateway_windows._launcher_settings(store.home), cmd))
    startup = store.home / "Startup" / f"{name}.lnk"
    startup.parent.mkdir()
    startup.write_bytes(_lnk(gateway_windows.gui_python_for(PYTHON), f'--startup "{spec}"'))
    real_exists = Path.exists
    monkeypatch.setattr(Path, "exists", lambda path, *a, **k: str(path) == PYTHON or real_exists(path, *a, **k))
    # The verified launcher runs ``hermes-canary.exe``: the process-table matcher must know that name.
    monkeypatch.setattr(gateway_status, "cli_launcher_names", lambda: frozenset({"hermes", "hermes.exe", "hermes-canary.exe"}))
    gateway_status._gateway_command_subcommand.cache_clear()
    yield SimpleNamespace(**vars(store), name=name, cmd=cmd, spec=spec, startup=startup)
    gateway_status._gateway_command_subcommand.cache_clear()
