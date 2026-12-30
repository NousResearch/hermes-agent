"""Provider sign-in errors reach the dashboard and Desktop without the credentials they quote."""

import subprocess
import sys

import pytest
from fastapi.testclient import TestClient

from hermes_cli.web_routers import oauth, oauth_cli_login, oauth_pkce
from hermes_cli.web_server import _SESSION_TOKEN, app
from hermes_cli.web_server_oauth import _new_oauth_session, _oauth_poller, _oauth_sessions

client = TestClient(app)
HEADERS = {"X-Hermes-Session-Token": _SESSION_TOKEN}
SECRETS = ("tok-TEST-opaque-12345", "ref-TEST-opaque-67890", "dev-TEST-opaque-24680", "url-TEST-opaque-13579")
ERROR = (f"HTTP 400 from the token endpoint: access_token={SECRETS[0]} {{'refresh_token': '{SECRETS[1]}', "
         f"'device_code': '{SECRETS[2]}'}} at https://auth.example.test/callback?code={SECRETS[3]}")


def _fail(*_args, **_kwargs):
    raise RuntimeError(ERROR)


async def _fail_async(*_args, **_kwargs):
    raise RuntimeError(ERROR)


def _assert_clean(text: str) -> None:
    assert "HTTP 400 from the token endpoint" in text  # still says what went wrong
    assert not [secret for secret in SECRETS if secret in text]


@pytest.fixture
def session():
    created = []

    def _new(provider, flow, **fields):
        sid, sess = _new_oauth_session(provider, flow)
        sess.update(fields)
        created.append(sid)
        return sid, sess

    yield _new
    for sid in created:
        _oauth_sessions.pop(sid, None)


def _poll(provider, sid):
    resp = client.get(f"/api/providers/oauth/{provider}/poll/{sid}", headers=HEADERS)
    assert resp.status_code == 200, resp.text
    return resp


def test_failed_status_check(monkeypatch):
    monkeypatch.setattr("hermes_cli.auth.get_nous_auth_status_local", _fail)
    resp = client.get("/api/providers/oauth", headers=HEADERS)
    card = next(p for p in resp.json()["providers"] if p["id"] == "nous")
    assert card["status"]["check_failed"] is True
    _assert_clean(card["status"]["error"])


def test_unreadable_login_store(monkeypatch):
    def _unreadable(*_args):
        raise OSError(ERROR)

    monkeypatch.setattr(oauth, "_resolve_provider_status", _unreadable)
    status, _command = oauth._status_and_command({"id": "nous", "cli_command": "hermes login"})
    assert status["check_failed"] is True
    _assert_clean(status["error"])


def test_failed_start(monkeypatch):
    monkeypatch.setattr(oauth, "_start_device_code_flow", _fail_async)
    resp = client.post("/api/providers/oauth/nous/start", headers=HEADERS)
    assert resp.status_code == 500
    _assert_clean(resp.json()["detail"])


def test_failed_nous_start(monkeypatch):
    """The Nous flow reports a failed code request as a state, not as an exception."""
    from hermes_cli import anon_auth
    monkeypatch.setattr(anon_auth, "run_sign_in", lambda **_kwargs: iter([anon_auth.Failed(detail=ERROR)]))
    resp = client.post("/api/providers/oauth/nous/start", headers=HEADERS)
    assert resp.status_code == 400
    _assert_clean(resp.json()["detail"])


def test_error_a_plugin_returns_in_its_status(monkeypatch):
    answer = {"logged_in": False, "error": ERROR, "source_label": "Example"}
    monkeypatch.setattr(oauth, "_build_oauth_catalog", lambda: [
        {"id": "example", "name": "Example", "flow": "device_code", "cli_command": "hermes login", "docs_url": "",
         "status_fn": lambda: answer}])
    [card] = client.get("/api/providers/oauth", headers=HEADERS).json()["providers"]
    _assert_clean(card["status"].pop("error"))
    assert card["status"] == {"logged_in": False, "source_label": "Example"}
    assert answer["error"] == ERROR  # the plugin's own dict is not written to


@pytest.mark.parametrize("revoke_error", [ERROR, None])
def test_revoke_error_a_plugin_returns_on_disconnect(revoke_error):
    outcome = {"revoked": False, "revoke_error": revoke_error, "removed_subs": ["s"]}
    reply = oauth_pkce.disconnect_account(
        lambda **_kwargs: outcome, "example", "Example", "disconnect", None, http_error=oauth._disconnect_http_error)
    if revoke_error is None:
        assert reply["revoke_error"] is None
    else:
        _assert_clean(reply["revoke_error"])


def test_failed_codex_start(monkeypatch):
    monkeypatch.setattr(oauth, "_codex_client", _fail)
    resp = client.post("/api/providers/oauth/openai-codex/start", headers=HEADERS)
    assert resp.status_code == 500
    _assert_clean(resp.json()["detail"])


def test_failed_device_code_poll(session):
    sid, _sess = session("nous", "device_code")
    _oauth_poller("nous")(_fail)(sid)
    body = _poll("nous", sid).json()
    assert body["status"] == "error"
    _assert_clean(body["error_message"])


def test_pending_poll_has_no_error_message(session):
    sid, _sess = session("nous", "device_code")
    assert _poll("nous", sid).json()["error_message"] is None


@pytest.mark.parametrize("message", [
    "HTTP 400: invalid_grant (code_verifier: mismatch), see https://auth.example.test/device?user_code=ABCD-1234",
    "device_code: authorization_pending",
    "Refused, device_code: Expired. Start again",
    "See https://docs.example.test/help?code=access_denied",
    "See https://docs.example.test/help?code=access_denied#device (device_code: expired!)",
    "Callback URL must include ?code=...&state=... (or an ?error=... from the provider).",
    "[Errno 13] Permission denied: '/home/u/.hermes/auth.json'",
    # ``code`` is also the usual name of an error identifier or a status.
    """HTTP 400: {"error": {"code": "E1001", "message": "bad request"}}""",
    "HTTP 400 body: code=E1001&message=refused",
    """HTTP 400: {'grant_type': 'authorization_code', 'code': 'invalid_grant'}, exit code: 1""",
    """HTTP 400: {"code": 400, "message": "redirect_uri does not match"}""",
    """HTTP 400: {"code": "E1001", "message": "redirect_uri does not match"}""",
    """HTTP 400: {"code": "400", "message": "Unsupported grant_type"}""",
    """HTTP 400: {"code": "E1001", "message": "code_verifier: mismatch"}""",
    r"""HTTP 400: {"error": "{\"device_code\": \"expired\"}"}""",
    "HTTP 400: {'device_code': ['expired'], 'code_verifier': b'mismatch'}",
])
def test_reason_in_the_error_stays_readable(session, message):
    sid, _sess = session("nous", "device_code", status="error", error_message=message)
    assert _poll("nous", sid).json()["error_message"] == message


@pytest.mark.parametrize("message, shown", [
    # The token request, quoted as a dict, JSON, a JavaScript object, parsed form data or a form body.
    ("{'grant_type': 'authorization_code', 'code': 'Ab12-xyz'}", "{'grant_type': 'authorization_code', 'code': '***'}"),
    ('{"code": "Ab12-xyz", "redirect_uri": "x"}', '{"code": "***", "redirect_uri": "x"}'),
    ("{ code: 'Ab12-xyz', grant_type: 'authorization_code' }", "{ code: '***', grant_type: 'authorization_code' }"),
    ("{'code': ['Ab12-xyz'], 'grant_type': ['x']}", "{'code': ['***'], 'grant_type': ['x']}"),
    ("body: code=Ab12xyz&redirect_uri=x", "body: code=***&redirect_uri=x"),
    # JSON inside JSON, parsed form data, bytes.
    (r'''{"error": "{\"device_code\": \"dev-123-XYZ\"}"}''', r'''{"error": "{\"device_code\": \"***\"}"}'''),
    ("{'device_code': ['dev-123-XYZ']}", "{'device_code': ['***']}"),
    ("{'code_verifier': b'Abc123XYZ'}", "{'code_verifier': b'***'}"),
    # An escaped slash is part of the value.
    (r'''{"device_code": "dev\/123-XYZ"}''', '''{"device_code": "***"}'''),
])
def test_quoted_request_is_masked(session, message, shown):
    sid, _sess = session("nous", "device_code", status="error", error_message=f"HTTP 400: {message}")
    assert _poll("nous", sid).json()["error_message"] == f"HTTP 400: {shown}"


def test_failed_pkce_submit(session):
    _sid, sess = session("nous", "pkce")
    outcome = oauth_pkce._settle_failure(sess, "error", ERROR, owner="submit")
    assert outcome["status"] == "error"
    _assert_clean(outcome["message"])


def test_cli_reply_to_a_pasted_code(session):
    with subprocess.Popen([sys.executable, "-c", ""]) as proc:
        proc.wait()
        reply = f"HTTP 400 from the token endpoint: access_token={SECRETS[0]}\n"
        _sid, sess = session("nous", oauth_cli_login.FLOW, _proc=proc, _reply=reply, _output="")
        _assert_clean(oauth_cli_login.poll_fields(sess)["cli_message"])
