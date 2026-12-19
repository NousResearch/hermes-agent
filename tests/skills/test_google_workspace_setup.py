"""Google Workspace setup delegates dependency ownership to PM."""

from __future__ import annotations

import errno
import importlib.util
import json
import sys
import types
from pathlib import Path
from unittest.mock import Mock

import pm
import pytest


SETUP_PATH = (
    Path(__file__).resolve().parents[2]
    / "optional-skills/productivity/google-workspace/scripts/setup.py"
)


@pytest.fixture()
def setup_module(monkeypatch):
    # setup.py exposes sibling imports for direct script execution.
    monkeypatch.syspath_prepend(str(SETUP_PATH.parent))
    spec = importlib.util.spec_from_file_location("google_workspace_setup", SETUP_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("error", [None, pm.InstallError("venv", "sync refused")])
def test_explicit_install_uses_pm_and_reports_restart(setup_module, monkeypatch, capsys, error):
    sync = Mock(side_effect=error)
    monkeypatch.setattr(pm, "sync_venv", sync)
    # Even a successful old-interpreter probe must not bypass explicit sync.
    monkeypatch.setattr(pm, "ensure_import", Mock(side_effect=AssertionError("not a sync")))
    monkeypatch.setattr("subprocess.check_call", Mock(side_effect=AssertionError("ambient install")))

    assert setup_module.install_deps() is (error is None)
    sync.assert_called_once_with(["google"], explicit=True)
    output = capsys.readouterr().out
    if error is None:
        assert "restart" in output.lower()
    else:
        assert "sync refused" in output


def test_auth_uses_pm_import_check(setup_module, monkeypatch):
    ensure = Mock()
    monkeypatch.setattr(pm, "ensure_import", ensure)
    monkeypatch.setattr(pm, "sync_venv", Mock(side_effect=AssertionError("explicit sync during auth")))
    monkeypatch.setattr("subprocess.check_call", Mock(side_effect=AssertionError("ambient install")))

    setup_module._ensure_deps()

    ensure.assert_called_once_with("google")


def test_check_auth_continues_in_memory_when_persist_fails(setup_module, monkeypatch, tmp_path, capsys):
    token_path = tmp_path / "google_token.json"
    token_path.write_text(
        '{"token": "ya29.old", "scopes": ["https://www.googleapis.com/auth/drive"]}',
        encoding="utf-8",
    )
    monkeypatch.setattr(setup_module, "TOKEN_PATH", token_path)
    monkeypatch.setattr(setup_module, "_ensure_deps", lambda: None)

    class RefreshingCredentials:
        expired = True
        refresh_token = "1//refresh"
        valid = False

        def refresh(self, _request):
            self.expired = False
            self.valid = True

        def to_json(self):
            return json.dumps({
                "token": "ya29.fresh",
                "refresh_token": "1//refresh",
                "token_uri": "https://oauth2.googleapis.com/token",
                "client_id": "client-id",
                "client_secret": "client-secret",
                "scopes": list(setup_module.SCOPES),
            })

    class CredentialsFactory:
        @staticmethod
        def from_authorized_user_file(filename):
            assert filename == str(token_path)
            return RefreshingCredentials()

    google_module = types.ModuleType("google")
    oauth2_module = types.ModuleType("google.oauth2")
    credentials_module = types.ModuleType("google.oauth2.credentials")
    credentials_module.Credentials = CredentialsFactory
    auth_module = types.ModuleType("google.auth")
    transport_module = types.ModuleType("google.auth.transport")
    requests_module = types.ModuleType("google.auth.transport.requests")
    requests_module.Request = lambda: object()

    monkeypatch.setitem(sys.modules, "google", google_module)
    monkeypatch.setitem(sys.modules, "google.oauth2", oauth2_module)
    monkeypatch.setitem(sys.modules, "google.oauth2.credentials", credentials_module)
    monkeypatch.setitem(sys.modules, "google.auth", auth_module)
    monkeypatch.setitem(sys.modules, "google.auth.transport", transport_module)
    monkeypatch.setitem(sys.modules, "google.auth.transport.requests", requests_module)

    def fail_persist(_path, _data):
        raise OSError(errno.EROFS, "Read-only file system")

    monkeypatch.setattr(setup_module, "write_private_json", fail_persist)

    assert setup_module.check_auth() is True
    captured = capsys.readouterr()
    assert "AUTHENTICATED" in captured.out
    assert "partial" not in captured.out
    assert "WARNING:" in captured.err
    assert "in-memory credentials" in captured.err
