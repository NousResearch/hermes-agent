"""Regression tests for Google Workspace read-only OAuth mode."""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path
from unittest.mock import Mock

import pytest


SETUP_PATH = (
    Path(__file__).resolve().parents[2]
    / "optional-skills/productivity/google-workspace/scripts/setup.py"
)


@pytest.fixture()
def setup_module(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(SETUP_PATH.parent))
    spec = importlib.util.spec_from_file_location("google_workspace_modes_test", SETUP_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    module.CLIENT_SECRET_PATH = tmp_path / "google_client_secret.json"
    module.TOKEN_PATH = tmp_path / "google_token.json"
    module.PENDING_AUTH_PATH = tmp_path / "google_oauth_pending.json"
    module.LAST_AUTH_URL_PATH = tmp_path / "google_oauth_last_url.txt"
    module.CLIENT_SECRET_PATH.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(module, "_ensure_deps", lambda: None)

    captured = {}

    class FakeFlow:
        code_verifier = "verifier"

        @classmethod
        def from_client_secrets_file(cls, path, *, scopes, **kwargs):
            captured["scopes"] = list(scopes)
            captured["kwargs"] = kwargs
            return cls()

        def authorization_url(self, **kwargs):
            return "https://example.test/auth", "state-123"

    flow_module = types.ModuleType("google_auth_oauthlib.flow")
    flow_module.Flow = FakeFlow
    oauth_module = types.ModuleType("google_auth_oauthlib")
    oauth_module.flow = flow_module
    monkeypatch.setitem(sys.modules, "google_auth_oauthlib", oauth_module)
    monkeypatch.setitem(sys.modules, "google_auth_oauthlib.flow", flow_module)
    return module, captured


def test_read_only_scopes_compose_with_services(setup_module):
    module, _ = setup_module
    scopes = module._service_scopes("email,calendar", mode="read-only")

    assert scopes == [
        module._SCOPE + "gmail.readonly",
        module._SCOPE + "calendar.readonly",
    ]
    assert all(scope.endswith(".readonly") for scope in scopes)
    assert module._service_scopes("email", mode="full") == module.SERVICE_SCOPES["gmail"]


def test_read_only_auth_url_records_mode_and_requested_scopes(setup_module):
    module, captured = setup_module
    requested = [
        module._SCOPE + "gmail.readonly",
        module._SCOPE + "calendar.readonly",
    ]

    module.get_auth_url(requested, mode="read-only", services="email,calendar")

    assert captured["scopes"] == requested
    pending = json.loads(module.PENDING_AUTH_PATH.read_text(encoding="utf-8"))
    assert pending["mode"] == "read-only"
    assert pending["services"] == "email,calendar"
    assert pending["scopes"] == requested


def test_read_only_downgrade_requires_revocation(setup_module, capsys):
    module, captured = setup_module
    module.TOKEN_PATH.write_text(json.dumps({"scopes": module.FULL_SCOPES}), encoding="utf-8")

    with pytest.raises(SystemExit) as failure:
        module.get_auth_url([module._SCOPE + "gmail.readonly"], mode="read-only")

    assert failure.value.code == 2
    assert "revoke" in capsys.readouterr().out
    assert "scopes" not in captured


def test_full_mode_still_merges_saved_scopes(setup_module):
    module, captured = setup_module
    saved = module._SCOPE + "calendar.readonly"
    module.TOKEN_PATH.write_text(json.dumps({"scopes": [saved]}), encoding="utf-8")
    requested = module._SCOPE + "gmail.send"

    module.get_auth_url([requested], mode="full")

    assert captured["scopes"] == [requested, saved]


@pytest.mark.parametrize("mode", ["read-only", "drafts"])
def test_exchange_rejects_broader_granted_scopes(setup_module, capsys, mode):
    module, _ = setup_module
    requested = [module._SCOPE + "gmail.readonly"]
    if mode == "drafts":
        requested.append(module._SCOPE + "gmail.drafts.create")
    broader = [*requested, module._SCOPE + "gmail.send"]

    class BroadCredentials:
        granted_scopes = broader

        def to_json(self):
            return json.dumps({
                "token": "new-token",
                "refresh_token": "refresh",
                "client_id": "id",
                "client_secret": "secret",
                "token_uri": "https://oauth2.googleapis.com/token",
                "scopes": self.granted_scopes,
            })

    class BroadFlow:
        code_verifier = "verifier"
        credentials = BroadCredentials()

        @classmethod
        def from_client_secrets_file(cls, *args, **kwargs):
            return cls()

        def fetch_token(self, **kwargs):
            return None

    sys.modules["google_auth_oauthlib.flow"].Flow = BroadFlow
    module.PENDING_AUTH_PATH.write_text(json.dumps({
        "state": "state-123",
        "code_verifier": "verifier",
        "redirect_uri": module.REDIRECT_URI,
        "scopes": requested,
        "mode": mode,
        "services": "email",
    }), encoding="utf-8")

    with pytest.raises(SystemExit) as failure:
        module.exchange_auth_code("authorization-code")

    assert failure.value.code == 1
    assert not module.TOKEN_PATH.exists()
    assert f"outside {mode} mode" in capsys.readouterr().out


def test_live_check_probes_gmail_for_readonly_token(setup_module, monkeypatch):
    module, _ = setup_module
    readonly = module._SCOPE + "gmail.readonly"
    module.TOKEN_PATH.write_text(json.dumps({"scopes": [readonly]}), encoding="utf-8")
    monkeypatch.setattr(module, "check_auth", lambda **kwargs: True)

    service = Mock()
    service.users.return_value.labels.return_value.list.return_value.execute.return_value = {}
    build = Mock(return_value=service)
    discovery = types.ModuleType("googleapiclient.discovery")
    discovery.build = build
    googleapiclient = types.ModuleType("googleapiclient")
    googleapiclient.discovery = discovery
    credentials_module = types.ModuleType("google.oauth2.credentials")
    credentials_factory = Mock()
    credentials_factory.from_authorized_user_file.return_value = object()
    credentials_module.Credentials = credentials_factory
    monkeypatch.setitem(sys.modules, "googleapiclient", googleapiclient)
    monkeypatch.setitem(sys.modules, "googleapiclient.discovery", discovery)
    monkeypatch.setitem(sys.modules, "google.oauth2.credentials", credentials_module)

    assert module.check_auth_live(required=[readonly], mode="read-only") is True
    assert build.call_args.args[0] == "gmail"


def test_cli_read_only_auth_url_passes_mode_and_services(setup_module, monkeypatch):
    module, captured = setup_module
    monkeypatch.setattr(sys, "argv", [
        str(SETUP_PATH),
        "--auth-url",
        "--services",
        "email",
        "--mode",
        "read-only",
    ])

    module.main()

    assert captured["scopes"] == [module._SCOPE + "gmail.readonly"]
    pending = json.loads(module.PENDING_AUTH_PATH.read_text(encoding="utf-8"))
    assert pending["mode"] == "read-only"
    assert pending["services"] == "email"


def test_check_auth_read_only_does_not_demand_write_scopes(setup_module, monkeypatch, capsys):
    module, _ = setup_module
    readonly = module._SCOPE + "gmail.readonly"
    module.TOKEN_PATH.write_text(json.dumps({
        "token": "token",
        "refresh_token": "refresh",
        "scopes": [readonly],
        "requested_scopes": [readonly],
        "mode": "read-only",
    }), encoding="utf-8")

    class ValidCredentials:
        valid = True
        expired = False
        refresh_token = "refresh"

    credentials_module = types.ModuleType("google.oauth2.credentials")
    credentials_factory = Mock()
    credentials_factory.from_authorized_user_file.return_value = ValidCredentials()
    credentials_module.Credentials = credentials_factory
    google_module = types.ModuleType("google")
    oauth2_module = types.ModuleType("google.oauth2")
    oauth2_module.credentials = credentials_module
    google_module.oauth2 = oauth2_module
    auth_module = types.ModuleType("google.auth")
    transport_module = types.ModuleType("google.auth.transport")
    requests_module = types.ModuleType("google.auth.transport.requests")
    requests_module.Request = lambda: object()
    transport_module.requests = requests_module
    auth_module.transport = transport_module
    google_module.auth = auth_module
    for name, fake_module in {
        "google": google_module,
        "google.oauth2": oauth2_module,
        "google.oauth2.credentials": credentials_module,
        "google.auth": auth_module,
        "google.auth.transport": transport_module,
        "google.auth.transport.requests": requests_module,
    }.items():
        monkeypatch.setitem(sys.modules, name, fake_module)

    assert module.check_auth(mode="read-only") is True
    output = capsys.readouterr().out
    assert "AUTHENTICATED" in output
    assert "partial" not in output


def test_drafts_scopes_include_only_draft_create_write_capability(setup_module):
    module, _ = setup_module
    scopes = module._service_scopes("email,calendar", mode="drafts")

    assert scopes == [
        module._SCOPE + "gmail.readonly",
        module._SCOPE + "gmail.drafts.create",
        module._SCOPE + "calendar.readonly",
    ]
    assert module._SCOPE + "gmail.send" not in scopes
    assert module._SCOPE + "gmail.modify" not in scopes
    assert module._SCOPE + "gmail.compose" not in scopes


def test_drafts_auth_url_records_mode(setup_module):
    module, captured = setup_module
    requested = module._service_scopes("email", mode="drafts")

    module.get_auth_url(requested, mode="drafts", services="email")

    assert captured["scopes"] == requested
    pending = json.loads(module.PENDING_AUTH_PATH.read_text(encoding="utf-8"))
    assert pending["mode"] == "drafts"
    assert pending["scopes"] == requested


def test_drafts_downgrade_requires_revocation(setup_module, capsys):
    module, captured = setup_module
    module.TOKEN_PATH.write_text(json.dumps({"scopes": module.FULL_SCOPES}), encoding="utf-8")

    with pytest.raises(SystemExit) as failure:
        module.get_auth_url(module._service_scopes("email", mode="drafts"), mode="drafts")

    assert failure.value.code == 2
    assert "revoke" in capsys.readouterr().out
    assert "scopes" not in captured


def test_cli_drafts_auth_url_is_accepted(setup_module, monkeypatch):
    module, captured = setup_module
    monkeypatch.setattr(sys, "argv", [
        str(SETUP_PATH),
        "--auth-url",
        "--services",
        "email",
        "--mode",
        "drafts",
    ])

    module.main()

    assert captured["scopes"] == module._service_scopes("email", mode="drafts")
    pending = json.loads(module.PENDING_AUTH_PATH.read_text(encoding="utf-8"))
    assert pending["mode"] == "drafts"
