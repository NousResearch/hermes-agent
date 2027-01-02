"""Tests for ``hermes doctor``'s RoomLink readiness rows."""

from pathlib import Path

from hermes_cli import doctor_room_link as room_link

GOOD_KEY = "k" * 32
GOOD_URL = "https://box.tail123.ts.net"


def _evaluate(**overrides):
    values = dict(
        api_key=GOOD_KEY,
        home_writable=True,
        grant_secret_available=True,
        approvals_mode="smart",
        room_link_url=GOOD_URL,
    )
    values.update(overrides)
    return room_link.evaluate_readiness(**values)


def test_not_configured_returns_no_row():
    assert _evaluate(api_key=None, room_link_url=None) is None
    assert _evaluate(api_key="", room_link_url="   ") is None


def test_missing_or_short_api_key_warns_api_server_required():
    for api_key in (None, "short-key", " " * 20):
        row = _evaluate(api_key=api_key)
        assert row is not None and row.kind == "warn"
        assert "api_server_required" in row.text and "API_SERVER_KEY" in row.text
        assert "API_SERVER_KEY" in row.issue and "hermes gateway restart" in row.issue


def test_unwritable_home_warns_durable_run_storage():
    row = _evaluate(home_writable=False)
    assert row is not None and row.kind == "warn"
    assert "durable_run_storage_required" in row.text
    assert "runs_idempotency.db" in row.issue


def test_missing_grant_secret_warns():
    row = _evaluate(grant_secret_available=False)
    assert row is not None and row.kind == "warn"
    assert "gateway_roomlink_secret_unavailable" in row.text


def test_approvals_off_warns_with_fix():
    row = _evaluate(approvals_mode="off")
    assert row is not None and row.kind == "warn"
    assert "execution_policy_unsupported" in row.text
    assert "hermes config set approvals.mode smart" in row.issue


def test_yaml_boolean_false_approvals_mode_is_off():
    """YAML 1.1 parses unquoted ``mode: off`` as False; the gateway normalizes it to 'off'."""
    row = _evaluate(approvals_mode=False)
    assert row is not None and row.kind == "warn"
    assert "execution_policy_unsupported" in row.text
    assert "hermes config set approvals.mode smart" in row.issue
    # True normalizes to "manual" — approvals are not off.
    assert _evaluate(approvals_mode=True).kind == "ok"


def test_api_server_platform_disabled_warns_even_with_key():
    row = _evaluate(api_server_enabled=False)
    assert row is not None and row.kind == "warn"
    assert "api_server platform is disabled" in row.text
    assert "api_server_required" in row.text
    assert "platforms.api_server.enabled" in row.issue


def test_yolo_mode_disables_approvals_for_room_link():
    row = _evaluate(yolo_mode=True)
    assert row is not None and row.kind == "warn"
    assert "HERMES_YOLO_MODE" in row.text and "execution_policy_unsupported" in row.text
    assert "Unset HERMES_YOLO_MODE" in row.issue


def test_missing_endpoint_warns_endpoint_required():
    row = _evaluate(room_link_url=None)
    assert row is not None and row.kind == "warn"
    assert "endpoint_required" in row.text and "gateway.room_link_url is not set" in row.text
    assert "hermes config set gateway.room_link_url" in row.issue


def test_invalid_endpoint_warns():
    row = _evaluate(room_link_url="http://box.tail123.ts.net")
    assert row is not None and row.kind == "warn"
    assert "invalid" in row.text and "endpoint_required" in row.text


def test_ready_and_checks_run_in_room_link_order():
    row = _evaluate()
    assert row is not None and row.kind == "ok"
    assert row.text == f"RoomLink member ready: {GOOD_URL}"
    # The API server key is judged before every later requirement.
    assert _evaluate(api_key=None, approvals_mode="off", home_writable=False).text.count("api_server_required") == 1


def test_room_link_url_inherits_root_endpoint_for_named_profile(monkeypatch):
    monkeypatch.delenv("HERMES_ROOM_LINK_URL", raising=False)
    monkeypatch.setattr(room_link, "_home", lambda: Path("/tmp/root/profiles/coder"))
    monkeypatch.setattr(room_link, "_profile_name", lambda home: "coder")
    monkeypatch.setattr("hermes_constants.get_default_hermes_root", lambda: Path("/tmp/root"))
    monkeypatch.setattr(room_link, "_root_room_link_url", lambda root: "https://root.tail123.ts.net/")

    assert room_link._room_link_url({"gateway": {}}) == "https://root.tail123.ts.net/p/coder"
    assert room_link._room_link_url(
        {"gateway": {"room_link_url": "https://own.tail123.ts.net"}}
    ) == "https://own.tail123.ts.net"

    monkeypatch.setattr(room_link, "_profile_name", lambda home: "default")
    assert room_link._room_link_url({"gateway": {}}) is None


def _patch_check(monkeypatch, *, config, api_key, home, secret=True, writable=True, enabled=True, yolo=False):
    monkeypatch.setattr(room_link, "_config", lambda: config)
    monkeypatch.setattr(room_link, "_home", lambda: home)
    monkeypatch.setattr(room_link, "_room_link_url", lambda cfg: (cfg.get("gateway") or {}).get("room_link_url"))
    monkeypatch.setattr(room_link, "_approvals_mode", lambda cfg: (cfg.get("approvals") or {}).get("mode"))
    monkeypatch.setattr(room_link, "_api_server_enabled", lambda: enabled)
    monkeypatch.setattr(room_link, "_yolo_mode", lambda: yolo)
    if api_key is None:
        monkeypatch.delenv("API_SERVER_KEY", raising=False)
    else:
        monkeypatch.setenv("API_SERVER_KEY", api_key)
    monkeypatch.setattr("gateway.hosted_room_peer.gateway_room_grant_secret_available", lambda home: secret)
    monkeypatch.setattr(room_link.os, "access", lambda path, mode: writable)


def test_check_silent_when_room_link_not_configured(monkeypatch, capsys):
    _patch_check(monkeypatch, config={"gateway": {}}, api_key=None, home="/tmp/home")
    finding = room_link._check_room_link(False)

    assert capsys.readouterr().out == ""
    assert finding.manual_issues == []


def test_check_prints_warning_and_records_issue(monkeypatch, capsys):
    _patch_check(
        monkeypatch,
        config={"gateway": {"room_link_url": GOOD_URL}, "approvals": {"mode": "off"}},
        api_key=GOOD_KEY,
        home="/tmp/home",
    )
    finding = room_link._check_room_link(False)

    out = capsys.readouterr().out
    assert "approvals.mode is off" in out and "execution_policy_unsupported" in out
    assert len(finding.manual_issues) == 1 and "approvals.mode smart" in finding.manual_issues[0]


def test_check_prints_ready_row(monkeypatch, capsys):
    _patch_check(
        monkeypatch,
        config={"gateway": {"room_link_url": GOOD_URL}, "approvals": {"mode": "smart"}},
        api_key=GOOD_KEY,
        home="/tmp/home",
    )
    finding = room_link._check_room_link(False)

    out = capsys.readouterr().out
    assert f"RoomLink member ready: {GOOD_URL}" in out
    assert finding.manual_issues == []
