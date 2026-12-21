"""The post-move check compares the gateway's sign-in providers with the old backend's list. When that list
could not be read (``/api/health`` answered, ``/api/auth/providers`` did not), the apply refuses before any
change (exit 3) instead of stopping the old backend and failing its own check afterwards."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from hermes_cli import gateway_migrate_backends_apply as engine
from hermes_cli import webapp_access
from tests.hermes_cli.test_gateway_migrate_backends_apply import (
    FakeHost, _args, _config_files, _listener, _nothing_applied,
)


def test_an_unreadable_provider_list_is_refused_before_the_old_backend_stops(home, capsys, monkeypatch):
    (home / "config.yaml").write_text("webapp: {enabled: true, port: 9120}\n", encoding="utf-8")
    host = FakeHost(home)
    real = host.http_status

    def providers_unreadable(dial, port):
        status = real(dial, port)
        return {**status, "auth_providers": None} if status and host.old["active"] else status

    monkeypatch.setattr(host, "http_status", providers_unreadable)
    before = _config_files(home)

    code = engine.cmd_apply(host, _args())

    out = capsys.readouterr().out
    assert code == engine.EXIT_BLOCKED, out
    _nothing_applied(host, home, before)
    assert host.old == {"enabled": True, "active": True}
    assert "/api/auth/providers" in out and "Nothing changed" in out, out


def test_a_readable_provider_list_still_moves(home):
    assert engine.cmd_apply(FakeHost(home), _args()) == engine.EXIT_OK


def test_the_post_move_check_reads_an_unknown_provider_list_as_not_verified(home):
    """A record that holds the unknown list (``providers: null``) is a check that fails with a reason, never a
    TypeError."""
    host = FakeHost(home)
    assert engine.cmd_apply(host, _args()) == engine.EXIT_OK
    manifest = engine.read_manifest(home)
    manifest["auth_before"]["providers"] = None

    assert "unknown" in engine.gateway_serving(host, manifest)


_CALLBACK = "https://dash.example:9119/proxy/auth/callback"
_CLIENT = "HERMES_DASHBOARD_OAUTH_CLIENT_ID"


class NousHost(FakeHost):
    launcher = False
    redirect = _CALLBACK
    client = "agent:webapp"

    def process_env(self, pid):
        return {**super().process_env(pid), **({_CLIENT: "agent:dashboard"} if self.launcher else {})}

    def http_status(self, host, port):
        status = super().http_status(host, port)
        return {**status, "auth_providers": ["nous"]} if status else None

    def gateway_status(self, host, port):
        status = super().gateway_status(host, port)
        return {**status, "auth_providers": ["nous"]} if status else None

    def nous_redirect(self, host, port, callback):
        self._change("check_redirect")
        return self.redirect, self.client


@pytest.fixture
def registration(home):
    (home / "config.yaml").write_text(
        "dashboard:\n  public_url: https://dash.example:9119/proxy/\nwebapp:\n  enabled: true\n  port: 9120\n",
        encoding="utf-8")
    path = home / "webapp" / "sign-in-registration.json"
    path.parent.mkdir()
    path.write_text(json.dumps({"own_client": True, "client_id": "agent:webapp", "portal": "https://portal.example",
                                "callback": _CALLBACK.replace("9119", "9120")}), encoding="utf-8-sig")
    return path


@pytest.mark.parametrize("source,rollback", [("launcher", False), ("dotenv", True)])
def test_dashboard_client_replaces_stale_registration_offline_and_undo_restores_bytes(
        home, registration, monkeypatch, source, rollback):
    host = NousHost(home)
    host.launcher = source == "launcher"
    if not host.launcher:
        (home / ".env").write_text(f"{_CLIENT}=agent:dashboard\n", encoding="utf-8")
    host.client = "agent:dashboard"
    host.gateway_lies = rollback
    original = registration.read_bytes()
    before = _config_files(home)
    register = Mock(side_effect=AssertionError("unexpected Portal registration"))
    monkeypatch.setattr(webapp_access, "_register_nous_sign_in", register)
    stop = host.old_stop
    observed = []

    def at_stop(rec):
        manifest = engine.read_manifest(home)
        assert manifest is not None
        backup = Path(manifest["backups"]["registration"])
        observed.append((registration.exists(), backup.parent, backup.read_bytes()))
        stop(rec)

    monkeypatch.setattr(host, "old_stop", at_stop)
    assert engine.cmd_apply(host, _args(dry_run=True)) == engine.EXIT_OK
    assert registration.read_bytes() == original and not engine.manifest_path(home).exists()
    assert engine.cmd_apply(host, _args()) == (engine.EXIT_ROLLED_BACK if rollback else engine.EXIT_OK)
    assert observed == [(False, home / "backend_migration", original)]
    register.assert_not_called()
    if not rollback:
        assert not registration.exists() and host.webapp_settings().public_url == _CALLBACK.removesuffix("/auth/callback")
        assert "agent:dashboard" not in engine.manifest_path(home).read_text(encoding="utf-8-sig")
        assert engine.restore(host, yes=True) == engine.EXIT_OK
    assert registration.read_bytes() == original and _config_files(home) == before


@pytest.mark.parametrize("offline", [False, True])
def test_without_dashboard_client_registers_only_after_verify_or_warns(home, registration, monkeypatch, capsys, offline):
    host = NousHost(home)
    original = registration.read_bytes()

    def register(callback, *, target_home, portal_override=None):
        host._change("register")
        if offline:
            raise webapp_access.WebappAccessError("offline")
        record = json.loads(registration.read_text(encoding="utf-8-sig"))
        record["callback"] = callback
        registration.write_text(json.dumps(record), encoding="utf-8")
        return record

    spy = Mock(side_effect=register)
    monkeypatch.setattr(webapp_access, "_register_nous_sign_in", spy)
    assert engine.cmd_apply(host, _args()) == engine.EXIT_OK
    spy.assert_called_once_with(_CALLBACK, target_home=home)
    assert host.calls.index("check_redirect") < host.calls.index("register")
    assert ("hermes webapp register" in capsys.readouterr().out) is offline
    assert ("hermes webapp register" in engine.status_payload(host)["message"]) is offline
    assert engine.restore(host, yes=True) == engine.EXIT_OK
    if offline:
        spy.assert_called_once()  # no callback change to undo
    assert registration.read_bytes() == original


@pytest.mark.parametrize("offline", [False, True], ids=["online", "offline"])
def test_restore_resyncs_owned_portal_callback_or_leaves_it_retryable(home, registration, monkeypatch, capsys, offline):
    from hermes_cli import auth, dashboard_register

    host = NousHost(home)
    original = registration.read_bytes()
    prior = json.loads(original)
    portal = prior["portal"]
    posts = []

    def post(*, existing_client_id, portal_base_url, custom_redirect_uri, **kwargs):
        posts.append((existing_client_id, portal_base_url, custom_redirect_uri))
        if offline and len(posts) == 2:
            raise OSError("offline")
        return {"client_id": existing_client_id}

    monkeypatch.setattr(auth, "resolve_nous_access_token", lambda: "test")
    monkeypatch.setattr(dashboard_register, "_register_self_hosted_client", post)
    monkeypatch.setenv("HERMES_DASHBOARD_PORTAL_URL", portal)
    assert engine.cmd_apply(host, _args()) == engine.EXIT_OK
    assert posts == [(host.client, portal, _CALLBACK)]
    capsys.readouterr()
    monkeypatch.setenv("HERMES_DASHBOARD_PORTAL_URL", "https://other.example")
    assert engine.restore(host, yes=True) == engine.EXIT_OK
    assert host.webapp_settings().port == 9120
    if offline:
        assert not webapp_access._registration(home).get("callback")
        assert webapp_access.sign_in_client(home) == (host.client, portal)
        assert "hermes webapp register" in capsys.readouterr().out
        assert "hermes webapp register" in engine.status_payload(host)["message"]
        retry = webapp_access._register_nous_sign_in(prior["callback"], target_home=home, portal_override=portal)
        assert not retry["unchanged"]
    else:
        assert registration.read_bytes() == original
    assert posts[1:] == [(host.client, portal, prior["callback"])] * (2 if offline else 1)


def test_wrong_live_callback_rolls_back_without_contacting_portal(home, registration, monkeypatch, capsys):
    host = NousHost(home)
    host.redirect = _CALLBACK.replace("9119", "9120")
    spy = Mock()
    monkeypatch.setattr(webapp_access, "_register_nous_sign_in", spy)
    assert engine.cmd_apply(host, _args()) == engine.EXIT_ROLLED_BACK
    assert "callback" in capsys.readouterr().out
    spy.assert_not_called()


def test_legacy_keep_manifest_still_restores_but_does_not_exempt_provider_parity(home):
    host = FakeHost(home)
    before = _config_files(home)
    assert engine.cmd_apply(host, _args()) == engine.EXIT_OK
    m = engine.read_manifest(home)
    assert m is not None
    m.update(keep_webapp_address=True, new_address="127.0.0.1:9120")
    m["dial"]["new_port"] = 9120
    engine.write_manifest(home, m)
    m["auth_before"]["providers"] = ["nous"]
    assert "no longer listed" in (engine.gateway_serving(host, m) or "")
    assert engine.restore(host, yes=True) == engine.EXIT_OK
    assert _config_files(home) == before


def test_local_callback_probe_reads_the_redirect_but_never_follows_it(home):
    from urllib.parse import urlencode
    params = urlencode({"redirect_uri": _CALLBACK, "client_id": "agent:webapp"})
    with _listener(lambda path: (302, {"Location": f"/authorize?{params}"}, b"")) as listener:
        result = FakeHost(home).nous_redirect("127.0.0.1", listener.port, _CALLBACK)
    assert result == (_CALLBACK, "agent:webapp")
    assert listener.seen == ["/auth/login?provider=nous"]


def test_matching_registration_is_not_moved_or_registered_again(home, registration, monkeypatch):
    host = NousHost(home)
    host.launcher = True
    saved = registration.read_bytes().replace(b"9120", b"9119")
    registration.write_bytes(saved)
    register = Mock()
    monkeypatch.setattr(webapp_access, "_register_nous_sign_in", register)
    assert engine.cmd_apply(host, _args()) == engine.EXIT_OK
    assert registration.read_bytes() == saved
    register.assert_not_called()


def test_undo_does_not_overwrite_a_new_registration(home, registration):
    host = NousHost(home)
    host.launcher, host.client = True, "agent:dashboard"
    assert engine.cmd_apply(host, _args()) == engine.EXIT_OK
    registration.write_bytes(b"{}")
    calls = list(host.calls)
    assert engine.restore(host, yes=True) == engine.EXIT_BLOCKED
    assert host.calls == calls and registration.read_bytes() == b"{}"
