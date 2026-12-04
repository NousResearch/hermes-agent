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
    holds the alias paths that exist; ``foreign`` the ones whose link starts another package."""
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
    foreign: set[str] = set()
    monkeypatch.setattr(gateway_windows_store, "alias_starts_package", lambda path, family: path not in foreign)
    return SimpleNamespace(home=home, present=present, foreign=foreign)


@pytest.fixture
def broken(store, monkeypatch):
    """What ``gateway install`` wrote before this fix: the launcher runs the bundled python.exe, and a
    Startup-folder entry chains to it. The interpreter is still there (same package version)."""
    name = f"Hermes_Gateway_{service.service_suffix(store.home)}"
    cmd = store.home / "gateway-service" / f"{name}.cmd"
    cmd.parent.mkdir()
    with monkeypatch.context() as old_build:
        as_unpackaged(old_build)  # renders what the build before this fix wrote
        gateway_windows._write_launcher_scripts(gateway_windows._render_launchers(gateway_windows._launcher_settings(store.home), cmd))
    startup = store.home / "Startup" / f"{name}.vbs"
    startup.parent.mkdir()
    startup.write_text(gateway_windows._build_startup_launcher(cmd), encoding="utf-16", newline="")
    real_exists = Path.exists
    monkeypatch.setattr(Path, "exists", lambda path, *a, **k: str(path) == PYTHON or real_exists(path, *a, **k))
    # The verified launcher runs ``hermes-canary.exe``: the process-table matcher must know that name.
    monkeypatch.setattr(gateway_status, "cli_launcher_names", lambda: frozenset({"hermes", "hermes.exe", "hermes-canary.exe"}))
    gateway_status._gateway_command_subcommand.cache_clear()
    yield SimpleNamespace(**vars(store), name=name, cmd=cmd, vbs=cmd.with_suffix(".vbs"), startup=startup)
    gateway_status._gateway_command_subcommand.cache_clear()
