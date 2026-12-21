"""The dry run says what a browser gets at the moved address before anyone confirms the move."""

from __future__ import annotations

import pytest

from hermes_cli import gateway_migrate_backends_browser as browser
from hermes_cli import gateway_migrate_backends_plan as plan_mod
from tests.hermes_cli.test_gateway_migrate_backends_apply import FakeHost

_LAUNCH = "run `hermes -p default webapp` on this computer"
_RESTORE = "`hermes -p default gateway migrate --backends --restore` puts the old backend back on its address."


def _text(host) -> str:
    return "\n".join(plan_mod.format_plan(plan_mod.build_plan(host), dry_run=True))


def test_a_loopback_backend_without_sign_in_names_the_webapp_command(home, monkeypatch):
    host = FakeHost(home, host="127.0.0.1")
    monkeypatch.setattr(host, "http_status", lambda h, p: {"ok": True, "auth_required": False, "auth_providers": []})

    text = _text(host)

    assert "  sign-in:       not required" in text
    assert ("127.0.0.1:9119 serves the Webapp (the browser version of Hermes Desktop); the Web Dashboard's "
            "pages (") in text
    assert "are not served at that address." in text and "no longer" not in text
    assert f"No sign-in is set up on this loopback address, so typing or reloading it does not open the Webapp: {_LAUNCH}" in text
    assert "signs in once more" not in text
    assert "To keep the Web Dashboard at this address, do not move it." in text and _RESTORE in text


def test_a_backend_that_asks_for_sign_in_gets_no_webapp_command(home):
    text = _text(FakeHost(home, host="0.0.0.0"))

    assert "  sign-in:       required (interactive providers: basic)" in text
    assert "0.0.0.0:9119 serves the Webapp (the browser version of Hermes Desktop); the Web Dashboard's pages (" in text
    assert "    • Each browser signs in once more (new cookies)." in text
    assert "hermes -p default webapp" not in text and "one-use link" not in text
    assert "    • Old-protocol WebSocket clients and loopback page-token clients stop working." in text
    assert "To keep the Web Dashboard at this address, do not move it." in text and _RESTORE in text


_STOPPED_UNIT = {"UnitFileState": "enabled", "ActiveState": "inactive",
                 "ExecStart": "{ path=/venv/bin/hermes ; argv[]=/venv/bin/hermes dashboard --host 127.0.0.1 "
                              "--port 9119 ; }"}
_WEBAPP_AT = "model:\n  default: fake-model\nwebapp:\n  enabled: true\n  host: 127.0.0.1\n  port: {port}\n"
_UNSET = object()


def _plan_for(home, monkeypatch, *, bind="127.0.0.1", health=_UNSET, stopped=False, prior_port=None, public_url=""):
    if prior_port:
        (home / "config.yaml").write_text(_WEBAPP_AT.format(port=prior_port), encoding="utf-8")
    if public_url:
        (home / "config.yaml").write_text(f"model:\n  default: fake-model\ndashboard:\n  public_url: {public_url}\n",
                                          encoding="utf-8")
    host = FakeHost(home, host=bind)
    if health is not _UNSET:
        monkeypatch.setattr(host, "http_status", lambda h, p: health)
    if stopped:
        host.old["active"] = False
        monkeypatch.setattr(host, "default_home", lambda *_: True)
        monkeypatch.setattr(host, "unit_props", lambda *a: dict(_STOPPED_UNIT))
    return plan_mod.build_plan(host)


_OPEN = {"ok": True, "auth_required": False, "auth_providers": []}


@pytest.mark.parametrize(("case", "kw", "expected"), [
    ("loopback, old sign-in not required", {"health": _OPEN}, "launch"),
    ("loopback, old sign-in unknown", {"health": None}, "launch"),
    ("loopback, old backend stopped", {"stopped": True, "health": None}, "launch"),
    ("moving on loopback", {"health": _OPEN, "prior_port": 9120}, "launch"),
    ("wildcard", {"bind": "0.0.0.0"}, "signIn"),
    ("one LAN address", {"bind": "192.168.7.20"}, "signIn"),
    ("copied public URL with a public host", {"public_url": "https://public.example/"}, "signIn"),
])
def test_the_way_in_follows_the_address_the_webapp_will_serve(home, monkeypatch, case, kw, expected):
    """The way in is decided by the gateway's own listener predicates for the address the Webapp takes,
    never by the old backend's sign-in state."""
    from hermes_cli.web_server_boundary import public_hosts_engage_gate, public_url_hosts, should_require_auth
    plan = _plan_for(home, monkeypatch, **kw)
    text = "\n".join(plan_mod.format_plan(plan, dry_run=True))
    gate_off = not (should_require_auth(plan.new_host)
                    or public_hosts_engage_gate(public_url_hosts(plan.public_url or "")))

    said = "launch" if "one-use link" in text else "signIn" if "signs in once more" in text else "stays"

    assert said == expected, case
    assert (said == "launch") == gate_off, case


def test_a_webapp_moving_addresses_names_both_and_how_to_undo(home, monkeypatch):
    text = "\n".join(plan_mod.format_plan(_plan_for(home, monkeypatch, health=_OPEN, prior_port=9120), dry_run=True))
    assert "from 127.0.0.1:9120 to 127.0.0.1:9119" in text and "--restore" in text
    assert "stays on" not in text


def test_steps_to_follow_by_hand_never_promise_the_restore_command(home, monkeypatch):
    """A move the command does not carry out leaves no record to restore from."""
    host = FakeHost(home, host="127.0.0.1")
    monkeypatch.setattr(host, "gateway_state", lambda: {"kind": None, "installed": False, "enabled": False,
                                                        "active": False, "running_pid": None, "unit": None})
    plan = plan_mod.build_plan(host)
    text = "\n".join(plan_mod.format_plan(plan, dry_run=True))

    assert plan.unsupported and plan.unsupported[0][2], "a by-hand plan with its steps"
    assert "After a move, in the browser:" in text
    assert "    • To keep the Web Dashboard at this address, do not carry out the move." in text
    assert "--restore" not in text


_CLIENT = "HERMES_DASHBOARD_OAUTH_CLIENT_ID"


def test_verify_sign_in_checks_the_expanded_dashboard_client(home, monkeypatch):
    host = FakeHost(home)
    (home / ".env").write_text("INSTANCE=dashboard\nHERMES_DASHBOARD_OAUTH_CLIENT_ID=agent:${INSTANCE}\n",
                               encoding="utf-8")
    monkeypatch.setattr(host, "gateway_environment", lambda: ({}, None))
    monkeypatch.setattr(host, "nous_redirect", lambda h, p, callback: (callback, "agent:dashboard"))
    manifest = {"nous_callback": "https://dash.example/auth/callback"}
    assert browser.verify_sign_in(host, manifest, "127.0.0.1", 9119) is None

    monkeypatch.setattr(host, "nous_redirect", lambda h, p, callback: (callback, "agent:other"))
    assert browser.verify_sign_in(host, manifest, "127.0.0.1", 9119) == (
        "the gateway is not using the expected Nous sign-in client")


@pytest.mark.parametrize("prefix,value,gateway,carry,expected", [
    pytest.param("INSTANCE=${NAME}\nID=agent:${INSTANCE}\nINSTANCE=later\n", "${ID}", {"NAME": "service"}, {},
                 "agent:service", id="chain"),
    pytest.param("", "${INSTANCE}", {}, {}, "agent:config", id="missing"),
    pytest.param("", "agent:$${INSTANCE}", {"INSTANCE": "service"}, {}, "agent:$service", id="dollar"),
    pytest.param("", "agent:${HERMES_DASHBOARD_INSTANCE}", {"HERMES_DASHBOARD_INSTANCE": "service"},
                 {"HERMES_DASHBOARD_INSTANCE": "launcher"}, "agent:launcher", id="carry"),
    pytest.param("", "", {}, {}, "agent:config", id="empty"),
    pytest.param("", "agent:literal", {}, {}, "agent:literal", id="literal"),
])
def test_dashboard_client_uses_gateway_not_shell(home, monkeypatch, prefix, value, gateway, carry, expected):
    host = FakeHost(home)
    monkeypatch.setenv("INSTANCE", "agent:shell")
    monkeypatch.setattr(host, "gateway_environment", lambda: (gateway, None))
    (home / "config.yaml").write_text("dashboard:\n  oauth:\n    client_id: agent:config\n", encoding="utf-8")
    (home / ".env").write_text(f"{prefix}{_CLIENT}={value}\n", encoding="utf-8")
    assert browser._dashboard_client(host, carry) == expected


def test_dashboard_client_expands_carried_then_managed_settings(home, monkeypatch):
    host = FakeHost(home)
    monkeypatch.setattr(host, "gateway_environment", lambda: ({"INSTANCE": "service"}, None))
    (home / ".env").write_text("INSTANCE=dashboard\n", encoding="utf-8")
    carry = {_CLIENT: "agent:${INSTANCE}"}
    assert browser._dashboard_client(host, carry) == "agent:dashboard"

    managed = home / "managed"
    managed.mkdir()
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    (managed / ".env").write_text(f"{_CLIENT}=agent:managed-${{INSTANCE}}\n", encoding="utf-8")
    assert browser._dashboard_client(host, carry) == "agent:managed-dashboard"
