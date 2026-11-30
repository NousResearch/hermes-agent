"""The dry run says what a browser gets at the moved address before anyone confirms the move."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from hermes_cli import gateway_migrate_backends_plan as plan_mod
from tests.hermes_cli.test_gateway_migrate_backends_apply import FakeHost

_NAV = Path(__file__).resolve().parents[3] / "web" / "src" / "App.tsx"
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


def test_the_pages_the_plan_names_are_pages_the_dashboard_navigation_has(home):
    named = re.search(r"the Web Dashboard's pages \((.+) and its other pages\)", _text(FakeHost(home)))
    assert named, "the plan names the dashboard's pages"
    labels = set(re.findall(r'label: "([^"]+)"', _NAV.read_text(encoding="utf-8")))
    pages = named.group(1).split(", ")
    assert len(pages) >= 10 and [page for page in pages if page not in labels] == []


_STOPPED_UNIT = {"UnitFileState": "enabled", "ActiveState": "inactive",
                 "ExecStart": "{ path=/venv/bin/hermes ; argv[]=/venv/bin/hermes dashboard --host 127.0.0.1 "
                              "--port 9119 ; }"}
_WEBAPP_AT = "model:\n  default: fake-model\nwebapp:\n  enabled: true\n  host: 127.0.0.1\n  port: {port}\n"
_UNSET = object()


def _plan_for(home, monkeypatch, *, bind="127.0.0.1", health=_UNSET, stopped=False, keep_port=None, public_url=""):
    if keep_port:
        (home / "config.yaml").write_text(_WEBAPP_AT.format(port=keep_port), encoding="utf-8")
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
    return plan_mod.build_plan(host, keep_webapp=bool(keep_port))


_OPEN = {"ok": True, "auth_required": False, "auth_providers": []}


@pytest.mark.parametrize(("case", "kw", "expected"), [
    ("loopback, old sign-in not required", {"health": _OPEN}, "launch"),
    ("loopback, old sign-in unknown", {"health": None}, "launch"),
    ("loopback, old backend stopped", {"stopped": True, "health": None}, "launch"),
    ("keep-webapp on loopback", {"health": _OPEN, "keep_port": 9120}, "stays"),
    ("wildcard", {"bind": "0.0.0.0"}, "signIn"),
    ("one LAN address", {"bind": "192.168.7.20"}, "signIn"),
    ("copied public URL with a public host", {"public_url": "https://public.example/"}, "signIn"),
])
def test_the_way_in_follows_the_address_the_webapp_will_serve(home, monkeypatch, case, kw, expected):
    """The way in is decided by the gateway's own listener predicates for the address the Webapp takes,
    never by the old backend's sign-in state; a kept Webapp gets no sign-in or launch-link statement."""
    from hermes_cli.web_server_boundary import public_hosts_engage_gate, public_url_hosts, should_require_auth
    plan = _plan_for(home, monkeypatch, **kw)
    text = "\n".join(plan_mod.format_plan(plan, dry_run=True))
    gate_off = not (should_require_auth(plan.new_host)
                    or public_hosts_engage_gate(public_url_hosts(plan.public_url or "")))

    said = "launch" if "one-use link" in text else "signIn" if "signs in once more" in text else "stays"

    assert said == expected, case
    if expected == "stays":
        assert "    • The Webapp opens at its address the way it does today." in text
        assert "sign" not in text.split("After a move, in the browser:")[1].lower()
    else:
        assert (said == "launch") == gate_off, case


def test_a_webapp_kept_on_the_old_backends_own_address_is_not_said_to_stop_answering(home, monkeypatch):
    text = "\n".join(plan_mod.format_plan(_plan_for(home, monkeypatch, health=_OPEN, keep_port=9119), dry_run=True))

    assert "    • The Webapp stays on 127.0.0.1:9119; the Web Dashboard's pages (" in text
    assert "stops answering" not in text and "are not served there." in text


def test_a_webapp_kept_on_another_address_says_the_old_address_stops_answering(home, monkeypatch):
    text = "\n".join(plan_mod.format_plan(_plan_for(home, monkeypatch, health=_OPEN, keep_port=9120), dry_run=True))

    assert ("127.0.0.1:9119 stops answering (the old backend is switched off) and the Webapp stays on "
            "127.0.0.1:9120: the Web Dashboard's pages (") in text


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
