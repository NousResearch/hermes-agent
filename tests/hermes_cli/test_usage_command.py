"""``hermes usage`` — the non-interactive /usage surface (issue #33094).

Drives the real ``hermes`` argparse entrypoint; only the network fetch is replaced with a snapshot
(``agent.account_usage.fetch_account_usage`` is what ``cmd_usage`` reads at call time).
"""

import json
import sys
from datetime import datetime, timezone, UTC
from unittest.mock import patch

import pytest

from agent.account_usage import AccountUsageSnapshot, AccountUsageWindow
from hermes_cli import main as hermes_main

_SNAPSHOT = AccountUsageSnapshot(
    provider="openai-codex", source="usage_api", fetched_at=datetime(2026, 9, 19, 12, 0, tzinfo=UTC),
    plan="Plus",
    windows=(
        AccountUsageWindow(label="Session", used_percent=37.0, reset_at=datetime(2026, 9, 19, 21, 0, tzinfo=UTC)),
        AccountUsageWindow(label="Weekly", used_percent=12.5, reset_at=None),
    ),
    details=("You have 1 reset banked - use /usage reset to activate",),
)


def _run(argv, fetch):
    with patch.object(hermes_main, "_plugin_cli_discovery_needed", return_value=False), \
         patch("agent.account_usage.fetch_account_usage", fetch), \
         patch.object(sys, "argv", ["hermes", *argv]):
        try:
            hermes_main.main()
        except SystemExit as exc:
            return int(exc.code or 0)
    return 0


def test_hermes_usage_json_is_one_stable_document(capsys):
    calls = []

    def fetch(provider, **kwargs):
        calls.append(provider)
        return _SNAPSHOT

    assert _run(["usage", "--json", "--provider", "openai-codex"], fetch) == 0
    out, err = capsys.readouterr()
    doc = json.loads(out)
    assert calls == ["openai-codex"] and err == ""
    assert doc["provider"] == "openai-codex" and doc["plan"] == "Plus"
    assert doc["fetched_at"] == "2026-09-19T12:00:00+00:00"
    assert doc["windows"] == [
        {"label": "Session", "used_percent": 37.0, "resets_at": "2026-09-19T21:00:00+00:00", "detail": None},
        {"label": "Weekly", "used_percent": 12.5, "resets_at": None, "detail": None},
    ]
    assert doc["details"] == ["You have 1 reset banked - use /usage reset to activate"]
    assert set(doc) == {"provider", "source", "title", "plan", "fetched_at", "windows", "details", "unavailable_reason"}


def test_hermes_usage_without_credential_exits_nonzero_with_one_stderr_line(capsys):
    # fetch_account_usage returns None when no credential resolves (or the fetch fails) — script-friendly failure.
    assert _run(["usage", "--json", "--provider", "openai-codex"], lambda provider, **kw: None) == 1
    out, err = capsys.readouterr()
    assert out == ""
    assert err.count("\n") == 1 and "openai-codex" in err


def test_hermes_usage_names_and_logs_the_http_status_of_a_rejected_fetch(capsys, caplog, monkeypatch):
    # #154150: a 401 is no longer indistinguishable from a missing credential, and it is logged.
    import httpx

    from agent import account_usage

    request = httpx.Request("GET", "https://api.anthropic.com/api/oauth/usage")

    def rejected(_base_url, _api_key, _attempt):
        raise httpx.HTTPStatusError("401", request=request, response=httpx.Response(401, request=request))

    monkeypatch.setitem(account_usage._USAGE_FETCHERS, "anthropic", rejected)
    with patch.object(hermes_main, "_plugin_cli_discovery_needed", return_value=False), \
         patch.object(sys, "argv", ["hermes", "usage", "--json", "--provider", "anthropic"]), \
         caplog.at_level("WARNING", logger="agent.account_usage"):
        try:
            hermes_main.main()
            code = 0
        except SystemExit as exc:
            code = int(exc.code or 0)
    out, err = capsys.readouterr()
    assert code == 1 and out == ""
    assert err.count("\n") == 1 and "the fetch failed: HTTPStatusError: HTTP 401 Unauthorized" in err
    assert any("HTTP 401" in record.getMessage() for record in caplog.records)


_SCOPE_NOTE = "HTTP 403 Forbidden (this token is not allowed to read account usage)"


@pytest.mark.parametrize(("body", "note"), [
    (b'{"error":{"type":"permission_error","message":"secret-ish server text",'
     b'"details":{"error_code":"oauth_scope_insufficient"}}}', True),
    (b'{"error":{"type":"permission_error","message":"oauth_scope_insufficient"}}', False),
    (b'{"error":{"details":{"error_code":"oauth_scope_insufficient_other"}}}', False),
    (b"<html>forbidden</html>", False),
])
def test_hermes_usage_explains_an_oauth_scope_refusal(capsys, caplog, monkeypatch, body, note):
    # Only the exact Anthropic error code adds the fixed note; the server's own text is never echoed.
    import httpx

    from agent import account_usage

    request = httpx.Request("GET", "https://api.anthropic.com/api/oauth/usage")

    def forbidden(_base_url, _api_key, _attempt):
        response = httpx.Response(403, content=body, request=request)
        raise httpx.HTTPStatusError("403", request=request, response=response)

    monkeypatch.setitem(account_usage._USAGE_FETCHERS, "anthropic", forbidden)
    with patch.object(hermes_main, "_plugin_cli_discovery_needed", return_value=False), \
         patch.object(sys, "argv", ["hermes", "usage", "--provider", "anthropic"]), \
         caplog.at_level("WARNING", logger="agent.account_usage"):
        try:
            hermes_main.main()
            code = 0
        except SystemExit as exc:
            code = int(exc.code or 0)
    out, err = capsys.readouterr()
    assert code == 1 and out == ""
    assert err.count("\n") == 1 and "the fetch failed: HTTPStatusError: HTTP 403 Forbidden" in err
    assert (_SCOPE_NOTE in err) is note
    logged = [r.getMessage() for r in caplog.records if "HTTP 403" in r.getMessage()]
    assert logged and all((_SCOPE_NOTE in message) is note for message in logged)
    assert "secret-ish" not in err and not any("secret-ish" in r.getMessage() for r in caplog.records)


def test_hermes_usage_names_an_exhausted_codex_pool_not_a_missing_credential(tmp_path, capsys, caplog, monkeypatch):
    # A configured row in a usage-limit cooldown is "unavailable", never "no credential", and an
    # expected cooldown is not logged as a WARNING on every background refresh.
    import base64
    import time

    def _b64(payload):
        return base64.urlsafe_b64encode(json.dumps(payload).encode()).rstrip(b"=").decode()

    home = tmp_path / "hermes"
    home.mkdir()
    (home / "auth.json").write_text(json.dumps({"version": 1, "credential_pool": {"openai-codex": [{
        "id": "e0", "label": "device_code", "auth_type": "oauth", "source": "device_code", "priority": 0,
        "access_token": f"{_b64({'alg': 'none'})}.{_b64({'exp': int(time.time()) + 86400})}.sig",
        "refresh_token": "r", "last_status": "exhausted", "last_error_code": 429,
        "last_error_reason": "usage_limit_reached", "last_error_reset_at": time.time() + 3 * 86400}]}}))
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "no-codex-cli"))
    with patch.object(hermes_main, "_plugin_cli_discovery_needed", return_value=False), \
         patch.object(sys, "argv", ["hermes", "usage", "--provider", "openai-codex"]):
        try:
            hermes_main.main()
            code = 0
        except SystemExit as exc:
            code = int(exc.code or 0)
    out, err = capsys.readouterr()
    assert code == 1 and out == ""
    assert "no credential is configured" not in err
    assert "every configured credential is cooling down or disabled" in err
    assert not [r for r in caplog.records if r.levelno >= 30 and "Account usage fetch failed" in r.getMessage()]
