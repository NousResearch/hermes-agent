"""Fixtures for a Microsoft Store install's sign-in launcher (#154335)."""
from types import SimpleNamespace

import pytest

from hermes_cli import gateway, gateway_windows_store
from tests.hermes_cli.gateway_windows_store.packaged import PYTHON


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
