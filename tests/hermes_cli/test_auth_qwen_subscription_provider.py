"""Tests for the Qwen Plus subscription provider (hermes_cli/auth_qwen_subscription.py).

Covers: credential file read/validation, CLI-protocol refresh (form fields, write-back,
invalid_grant, 429 cooldown), runtime resolution, status, cached models, and the
device-code login Hermes runs when no Qwen CLI login exists (#156945).
"""

import json
import time
from unittest.mock import patch

import pytest

from hermes_cli.auth import AuthError
from hermes_cli.auth_constants import (
    QWEN_SUBSCRIPTION_AUTH_BASE_URL, QWEN_SUBSCRIPTION_BASE_URL, QWEN_SUBSCRIPTION_CLIENT_ID,
    QWEN_SUBSCRIPTION_SCOPE,
)
from hermes_cli.auth_qwen_subscription import (
    _qwen_subscription_device_code_login, _qwen_subscription_token_is_expiring,
    _read_qwen_subscription_credentials, _refresh_qwen_subscription_tokens,
    get_qwen_subscription_auth_status, qwen_subscription_cached_models,
    resolve_qwen_subscription_runtime_credentials,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_subscription_creds(access_token="test-access-token", refresh_token="test-refresh-token",
                             expires_at=None, expires_in=3600, **extra):
    """A credential file in the exact shape the Qwen Code CLI writes."""
    if expires_at is None:
        expires_at = int((time.time() + expires_in) * 1000)
    data = {
        "revision": "11111111-2222-3333-4444-555555555555",
        "baseUrl": QWEN_SUBSCRIPTION_AUTH_BASE_URL,
        "clientId": QWEN_SUBSCRIPTION_CLIENT_ID,
        "tokens": {
            "access_token": access_token,
            "refresh_token": refresh_token,
            "token_type": "Bearer",
            "scope": QWEN_SUBSCRIPTION_SCOPE,
            "expires_in": expires_in,
            "expiresAt": expires_at,
        },
        "models": ["qwen4-max", "qwen3.8-max"],
        "modelMetadata": [{"id": "qwen4-max", "contextWindowSize": 1000000}],
    }
    data.update(extra)
    return data


def _write_subscription_creds(tmp_path, creds=None):
    qwen_dir = tmp_path / ".qwen"
    qwen_dir.mkdir(parents=True, exist_ok=True)
    creds_path = qwen_dir / "subscription_credentials.json"
    creds_path.write_text(json.dumps(_make_subscription_creds() if creds is None else creds), encoding="utf-8")
    return creds_path


class _Response:
    def __init__(self, status_code=200, payload=None, text="", headers=None):
        self.status_code = status_code
        self._payload = payload
        self.text = text if text else (json.dumps(payload) if payload is not None else "")
        self.headers = headers or {}

    def json(self):
        if self._payload is None:
            raise ValueError("no JSON")
        return self._payload


def _token_payload(access_token="refreshed-at", refresh_token="refreshed-rt", expires_in=3600):
    return {"access_token": access_token, "refresh_token": refresh_token,
            "token_type": "Bearer", "scope": QWEN_SUBSCRIPTION_SCOPE, "expires_in": expires_in}


@pytest.fixture()
def sub_env(tmp_path, monkeypatch):
    """Redirect the subscription credential path to tmp_path/.qwen/subscription_credentials.json."""
    creds_path = tmp_path / ".qwen" / "subscription_credentials.json"
    monkeypatch.setattr("hermes_cli.auth._qwen_subscription_auth_path", lambda: creds_path)
    return tmp_path


# ---------------------------------------------------------------------------
# Read / validation
# ---------------------------------------------------------------------------

def test_read_missing_file_is_actionable(sub_env):
    with pytest.raises(AuthError) as exc:
        _read_qwen_subscription_credentials()
    assert exc.value.code == "qwen_subscription_auth_missing"
    assert exc.value.provider == "qwen-subscription"
    assert "hermes auth add qwen-subscription" in str(exc.value)


def test_read_invalid_json(sub_env):
    path = sub_env / ".qwen" / "subscription_credentials.json"
    path.parent.mkdir(parents=True)
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(AuthError) as exc:
        _read_qwen_subscription_credentials()
    assert exc.value.code == "qwen_subscription_auth_read_failed"


def test_read_non_dict(sub_env):
    _write_subscription_creds(sub_env, creds=[])
    with pytest.raises(AuthError) as exc:
        _read_qwen_subscription_credentials()
    assert exc.value.code == "qwen_subscription_auth_invalid"


@pytest.mark.parametrize("field,value", [
    ("baseUrl", "https://other.example.test"),
    ("clientId", "some-other-client"),
])
def test_read_foreign_deployment_rejected(sub_env, field, value):
    creds = _make_subscription_creds()
    creds[field] = value
    _write_subscription_creds(sub_env, creds)
    with pytest.raises(AuthError) as exc:
        _read_qwen_subscription_credentials()
    assert exc.value.code == "qwen_subscription_auth_mismatch"


def test_read_tokens_missing_means_signed_out(sub_env):
    creds = _make_subscription_creds()
    del creds["tokens"]
    _write_subscription_creds(sub_env, creds)
    with pytest.raises(AuthError) as exc:
        _read_qwen_subscription_credentials()
    assert exc.value.code == "qwen_subscription_signed_out"


def test_read_empty_access_token_invalid(sub_env):
    _write_subscription_creds(sub_env, _make_subscription_creds(access_token=""))
    with pytest.raises(AuthError) as exc:
        _read_qwen_subscription_credentials()
    assert exc.value.code == "qwen_subscription_auth_invalid"


# ---------------------------------------------------------------------------
# Expiry
# ---------------------------------------------------------------------------

def test_expiry_skew_matches_cli_30s():
    now_ms = int(time.time() * 1000)
    assert _qwen_subscription_token_is_expiring(now_ms + 10_000) is True   # inside 30s skew
    assert _qwen_subscription_token_is_expiring(now_ms + 120_000) is False
    assert _qwen_subscription_token_is_expiring(None) is True
    assert _qwen_subscription_token_is_expiring("garbage") is True


# ---------------------------------------------------------------------------
# Refresh — the CLI's protocol
# ---------------------------------------------------------------------------

def test_refresh_posts_cli_form_and_preserves_file_fields(sub_env):
    creds = _make_subscription_creds(access_token="old-at", expires_at=int((time.time() - 10) * 1000))
    _write_subscription_creds(sub_env, creds)
    with patch("hermes_cli.auth_qwen_subscription.httpx.post",
               return_value=_Response(payload=_token_payload())) as post:
        refreshed = _refresh_qwen_subscription_tokens(_read_qwen_subscription_credentials())
    kwargs = post.call_args.kwargs
    assert post.call_args.args[0].endswith("/api/oauth/token")
    assert kwargs["data"] == {"grant_type": "refresh_token", "client_id": QWEN_SUBSCRIPTION_CLIENT_ID,
                              "refresh_token": "test-refresh-token"}
    assert kwargs["headers"]["Content-Type"] == "application/x-www-form-urlencoded"
    assert refreshed["tokens"]["access_token"] == "refreshed-at"
    assert refreshed["tokens"]["expiresAt"] > int(time.time() * 1000)
    # The write-back keeps every field the CLI owns.
    on_disk = json.loads((sub_env / ".qwen" / "subscription_credentials.json").read_text(encoding="utf-8-sig"))
    assert on_disk["revision"] == creds["revision"]
    assert on_disk["models"] == creds["models"]
    assert on_disk["modelMetadata"] == creds["modelMetadata"]
    assert on_disk["tokens"]["access_token"] == "refreshed-at"
    assert on_disk["tokens"]["refresh_token"] == "refreshed-rt"


def test_refresh_missing_refresh_token_is_terminal(sub_env):
    creds = _make_subscription_creds(refresh_token="")
    with pytest.raises(AuthError) as exc:
        _refresh_qwen_subscription_tokens(creds)
    assert exc.value.code == "qwen_subscription_refresh_token_missing"
    assert exc.value.relogin_required is True


@pytest.mark.parametrize("mutate", [
    lambda p: p.pop("refresh_token"),
    lambda p: p.update(token_type="mac"),
    lambda p: p.update(expires_in=0),
    lambda p: p.update(expires_in=True),
    lambda p: p.pop("scope"),
    lambda p: p.update(access_token=""),
])
def test_refresh_validates_token_schema(sub_env, mutate):
    payload = _token_payload()
    mutate(payload)
    with patch("hermes_cli.auth_qwen_subscription.httpx.post", return_value=_Response(payload=payload)):
        with pytest.raises(AuthError) as exc:
            _refresh_qwen_subscription_tokens(_make_subscription_creds())
    assert exc.value.code == "qwen_subscription_refresh_invalid_response"


def test_refresh_invalid_grant_is_terminal_and_cleans_file(sub_env):
    """invalid_grant mirrors the CLI: the dead login file is removed, error is terminal."""
    creds = _make_subscription_creds()
    _write_subscription_creds(sub_env, creds)
    with patch("hermes_cli.auth_qwen_subscription.httpx.post",
               return_value=_Response(400, {"error": "invalid_grant"})):
        with pytest.raises(AuthError) as exc:
            _refresh_qwen_subscription_tokens(_read_qwen_subscription_credentials())
    assert exc.value.code == "qwen_subscription_refresh_invalid_grant"
    assert exc.value.relogin_required is True
    assert not (sub_env / ".qwen" / "subscription_credentials.json").exists()


def test_refresh_429_records_cooldown_and_honors_it(sub_env):
    _write_subscription_creds(sub_env)
    with patch("hermes_cli.auth_qwen_subscription.httpx.post",
               return_value=_Response(429, {"error": "rate_limited"}, headers={"Retry-After": "120"})) as post:
        with pytest.raises(AuthError) as exc:
            _refresh_qwen_subscription_tokens(_read_qwen_subscription_credentials())
        assert exc.value.code == "qwen_subscription_rate_limited"
        assert exc.value.retryable is True
        assert exc.value.retry_after == pytest.approx(120, abs=1)
        assert post.call_count == 1
        # The cooldown landed in the file, and the next attempt refuses without any network call.
        on_disk = json.loads((sub_env / ".qwen" / "subscription_credentials.json").read_text(encoding="utf-8-sig"))
        assert on_disk["retryAfter"]["refresh"] > int(time.time() * 1000)
        with pytest.raises(AuthError) as exc2:
            _refresh_qwen_subscription_tokens(_read_qwen_subscription_credentials())
        assert exc2.value.code == "qwen_subscription_rate_limited"
        assert post.call_count == 1


def test_refresh_http_error_surfaces_body(sub_env):
    with patch("hermes_cli.auth_qwen_subscription.httpx.post",
               return_value=_Response(500, text="upstream exploded")):
        with pytest.raises(AuthError) as exc:
            _refresh_qwen_subscription_tokens(_make_subscription_creds())
    assert exc.value.code == "qwen_subscription_refresh_failed"
    assert "upstream exploded" in str(exc.value)


def test_refresh_network_failure(sub_env):
    with patch("hermes_cli.auth_qwen_subscription.httpx.post", side_effect=RuntimeError("conn reset")):
        with pytest.raises(AuthError) as exc:
            _refresh_qwen_subscription_tokens(_make_subscription_creds())
    assert exc.value.code == "qwen_subscription_refresh_failed"


# ---------------------------------------------------------------------------
# Runtime resolution / status
# ---------------------------------------------------------------------------

def test_resolve_fresh_token(sub_env):
    _write_subscription_creds(sub_env, _make_subscription_creds(access_token="fresh-at"))
    creds = resolve_qwen_subscription_runtime_credentials(refresh_if_expiring=False)
    assert creds["provider"] == "qwen-subscription"
    assert creds["api_key"] == "fresh-at"
    assert creds["base_url"] == QWEN_SUBSCRIPTION_BASE_URL
    assert creds["source"] == "qwen-cli-subscription"
    assert creds["auth_file"].endswith("subscription_credentials.json")
    assert creds["expires_at_ms"] > int(time.time() * 1000)


def test_resolve_expired_token_refreshes(sub_env):
    _write_subscription_creds(sub_env, _make_subscription_creds(
        access_token="old-at", expires_at=int((time.time() - 3600) * 1000)))
    with patch("hermes_cli.auth_qwen_subscription.httpx.post",
               return_value=_Response(payload=_token_payload(access_token="new-at"))):
        creds = resolve_qwen_subscription_runtime_credentials()
    assert creds["api_key"] == "new-at"


def test_resolve_force_refresh(sub_env):
    _write_subscription_creds(sub_env)
    with patch("hermes_cli.auth_qwen_subscription.httpx.post",
               return_value=_Response(payload=_token_payload(access_token="forced-at"))) as post:
        creds = resolve_qwen_subscription_runtime_credentials(force_refresh=True)
    assert post.call_count == 1
    assert creds["api_key"] == "forced-at"


def test_resolve_base_url_env_override(sub_env, monkeypatch):
    _write_subscription_creds(sub_env)
    monkeypatch.setenv("HERMES_QWEN_SUBSCRIPTION_BASE_URL", "https://qwen-sub-proxy.example.test/v1/")
    creds = resolve_qwen_subscription_runtime_credentials(refresh_if_expiring=False)
    assert creds["base_url"] == "https://qwen-sub-proxy.example.test/v1"


def test_status_logged_in(sub_env):
    _write_subscription_creds(sub_env, _make_subscription_creds(access_token="status-at"))
    status = get_qwen_subscription_auth_status()
    assert status["logged_in"] is True
    assert status["api_key"] == "status-at"
    assert status["has_refresh_token"] is True


def test_status_logged_out_carries_error(sub_env):
    status = get_qwen_subscription_auth_status()
    assert status["logged_in"] is False
    assert "hermes auth add qwen-subscription" in status["error"]


def test_cached_models(sub_env):
    _write_subscription_creds(sub_env)
    assert qwen_subscription_cached_models() == ["qwen4-max", "qwen3.8-max"]
    assert qwen_subscription_cached_models() == ["qwen4-max", "qwen3.8-max"]


def test_cached_models_unreadable_is_empty(sub_env):
    assert qwen_subscription_cached_models() == []


# ---------------------------------------------------------------------------
# Device-code login (Hermes' own sign-in)
# ---------------------------------------------------------------------------

_DEVICE_PAYLOAD = {
    "device_code": "dev-code-123", "user_code": "ABCD-1234",
    "verification_uri": "https://chat.qwen.ai/activate",
    "verification_uri_complete": "https://chat.qwen.ai/activate?user_code=ABCD-1234",
    "expires_in": 600, "interval": 5,
}


@pytest.fixture()
def device_env(sub_env, monkeypatch):
    monkeypatch.setattr("hermes_cli.auth._is_remote_session", lambda: False)
    monkeypatch.setattr("hermes_cli.auth._can_open_graphical_browser", lambda: False)
    monkeypatch.setattr("hermes_cli.auth_qwen_subscription.time.sleep", lambda _s: None)
    return sub_env


def test_device_login_writes_cli_compatible_file(device_env):
    responses = [_Response(payload=_DEVICE_PAYLOAD),
                 _Response(400, {"error": "authorization_pending"}),
                 _Response(payload=_token_payload(access_token="device-at"))]
    with patch("hermes_cli.auth_qwen_subscription.httpx.post", side_effect=responses) as post:
        creds = _qwen_subscription_device_code_login(open_browser=False)
    assert creds["api_key"] == "device-at"
    assert creds["source"] == "device_code"
    assert creds["base_url"] == QWEN_SUBSCRIPTION_BASE_URL
    # First call: device authorization with the CLI's client id and scope.
    first = post.call_args_list[0]
    assert first.args[0].endswith("/api/oauth/device/code")
    assert first.kwargs["data"] == {"client_id": QWEN_SUBSCRIPTION_CLIENT_ID, "scope": QWEN_SUBSCRIPTION_SCOPE}
    # Polls use the device-code grant.
    poll = post.call_args_list[1]
    assert poll.kwargs["data"]["grant_type"] == "urn:ietf:params:oauth:grant-type:device_code"
    assert poll.kwargs["data"]["device_code"] == "dev-code-123"
    on_disk = json.loads((device_env / ".qwen" / "subscription_credentials.json").read_text(encoding="utf-8-sig"))
    assert on_disk["baseUrl"] == QWEN_SUBSCRIPTION_AUTH_BASE_URL
    assert on_disk["clientId"] == QWEN_SUBSCRIPTION_CLIENT_ID
    assert on_disk["webOrigin"] == "https://" + "chat.qwen.ai"
    assert on_disk["revision"]
    assert on_disk["tokens"]["access_token"] == "device-at"
    assert on_disk["tokens"]["expiresAt"] > int(time.time() * 1000)
    # The file Hermes wrote is a login the CLI itself accepts.
    assert _read_qwen_subscription_credentials()["tokens"]["access_token"] == "device-at"


def test_device_login_slow_down_raises_interval(device_env):
    sleeps = []
    import hermes_cli.auth_qwen_subscription as mod
    original = mod.time.sleep
    mod.time.sleep = lambda s: sleeps.append(s)
    try:
        responses = [_Response(payload={**_DEVICE_PAYLOAD, "interval": 5}),
                     _Response(400, {"error": "slow_down"}),
                     _Response(400, {"error": "authorization_pending"}),
                     _Response(payload=_token_payload())]
        with patch("hermes_cli.auth_qwen_subscription.httpx.post", side_effect=responses):
            _qwen_subscription_device_code_login(open_browser=False)
    finally:
        mod.time.sleep = original
    # interval 5 -> slow_down adds 5 -> next waits are >= 10s.
    assert sleeps[0] == pytest.approx(5)
    assert sleeps[1] >= 10


def test_device_login_denied(device_env):
    responses = [_Response(payload=_DEVICE_PAYLOAD), _Response(400, {"error": "access_denied"})]
    with patch("hermes_cli.auth_qwen_subscription.httpx.post", side_effect=responses):
        with pytest.raises(AuthError) as exc:
            _qwen_subscription_device_code_login(open_browser=False)
    assert exc.value.code == "qwen_subscription_login_denied"


def test_device_login_expired_token(device_env):
    responses = [_Response(payload=_DEVICE_PAYLOAD), _Response(400, {"error": "expired_token"})]
    with patch("hermes_cli.auth_qwen_subscription.httpx.post", side_effect=responses):
        with pytest.raises(AuthError) as exc:
            _qwen_subscription_device_code_login(open_browser=False)
    assert exc.value.code == "qwen_subscription_login_expired"


def test_device_login_deadline_expires(device_env):
    import hermes_cli.auth_qwen_subscription as mod
    monotonic_values = iter([0.0, 0.0, 10_000.0])
    original = mod.time.monotonic
    mod.time.monotonic = lambda: next(monotonic_values)
    try:
        responses = [_Response(payload={**_DEVICE_PAYLOAD, "expires_in": 5}),
                     _Response(400, {"error": "authorization_pending"})]
        with patch("hermes_cli.auth_qwen_subscription.httpx.post", side_effect=responses):
            with pytest.raises(AuthError) as exc:
                _qwen_subscription_device_code_login(open_browser=False)
        assert exc.value.code == "qwen_subscription_login_expired"
    finally:
        mod.time.monotonic = original


def test_device_authorization_http_error(device_env):
    with patch("hermes_cli.auth_qwen_subscription.httpx.post",
               return_value=_Response(403, text="forbidden")):
        with pytest.raises(AuthError) as exc:
            _qwen_subscription_device_code_login(open_browser=False)
    assert exc.value.code == "qwen_subscription_device_failed"
    assert "forbidden" in str(exc.value)


def test_device_authorization_invalid_payload(device_env):
    with patch("hermes_cli.auth_qwen_subscription.httpx.post",
               return_value=_Response(payload={"device_code": "only-this"})):
        with pytest.raises(AuthError) as exc:
            _qwen_subscription_device_code_login(open_browser=False)
    assert exc.value.code == "qwen_subscription_device_invalid_response"


# ---------------------------------------------------------------------------
# WAF-safe User-Agent (live-verified: Aliyun WAF answers default Python UAs with
# an HTTP 200 HTML challenge; every auth.qwen.ai request must carry an explicit UA)
# ---------------------------------------------------------------------------

def test_refresh_sends_waf_safe_user_agent(sub_env):
    with patch("hermes_cli.auth_qwen_subscription.httpx.post",
               return_value=_Response(payload=_token_payload())) as post:
        _refresh_qwen_subscription_tokens(_make_subscription_creds())
    ua = post.call_args.kwargs["headers"].get("User-Agent", "")
    assert ua, "refresh request must carry an explicit User-Agent"
    assert "python" not in ua.lower()


def test_device_flow_sends_waf_safe_user_agent(device_env):
    responses = [_Response(payload=_DEVICE_PAYLOAD), _Response(payload=_token_payload())]
    with patch("hermes_cli.auth_qwen_subscription.httpx.post", side_effect=responses) as post:
        _qwen_subscription_device_code_login(open_browser=False)
    for call in post.call_args_list:
        ua = call.kwargs["headers"].get("User-Agent", "")
        assert ua, "device/poll request must carry an explicit User-Agent"
        assert "python" not in ua.lower()


# ---------------------------------------------------------------------------
# Round-1 verifier findings: pins for the tightened protocol edges
# ---------------------------------------------------------------------------

def test_refresh_429_http_date_retry_after(sub_env):
    """The CLI parses Retry-After as delta-seconds OR HTTP-date; Hermes must honor both."""
    from email.utils import formatdate
    future = formatdate(time.time() + 90, usegmt=True)
    _write_subscription_creds(sub_env)
    with patch("hermes_cli.auth_qwen_subscription.httpx.post",
               return_value=_Response(429, {"error": "rate_limited"}, headers={"Retry-After": future})):
        with pytest.raises(AuthError) as exc:
            _refresh_qwen_subscription_tokens(_read_qwen_subscription_credentials())
    assert exc.value.code == "qwen_subscription_rate_limited"
    assert exc.value.retry_after == pytest.approx(90, abs=3)
    on_disk = json.loads((sub_env / ".qwen" / "subscription_credentials.json").read_text(encoding="utf-8-sig"))
    assert on_disk["retryAfter"]["refresh"] > int(time.time() * 1000)


@pytest.mark.parametrize("bad", [float("inf"), float("nan")])
def test_refresh_rejects_non_finite_expires_in(sub_env, bad):
    payload = _token_payload()
    payload["expires_in"] = bad
    with patch("hermes_cli.auth_qwen_subscription.httpx.post", return_value=_Response(payload=payload)):
        with pytest.raises(AuthError) as exc:
            _refresh_qwen_subscription_tokens(_make_subscription_creds())
    assert exc.value.code == "qwen_subscription_refresh_invalid_response"


def test_read_requires_revision(sub_env):
    creds = _make_subscription_creds()
    del creds["revision"]
    _write_subscription_creds(sub_env, creds)
    with pytest.raises(AuthError) as exc:
        _read_qwen_subscription_credentials()
    assert exc.value.code == "qwen_subscription_auth_invalid"


def test_read_requires_refresh_token(sub_env):
    _write_subscription_creds(sub_env, _make_subscription_creds(refresh_token=""))
    with pytest.raises(AuthError) as exc:
        _read_qwen_subscription_credentials()
    assert exc.value.code == "qwen_subscription_auth_invalid"


def test_device_requires_interval(device_env):
    payload = {k: v for k, v in _DEVICE_PAYLOAD.items() if k != "interval"}
    with patch("hermes_cli.auth_qwen_subscription.httpx.post", return_value=_Response(payload=payload)):
        with pytest.raises(AuthError) as exc:
            _qwen_subscription_device_code_login(open_browser=False)
    assert exc.value.code == "qwen_subscription_device_invalid_response"


def test_device_requires_url_verification_uris(device_env):
    payload = {**_DEVICE_PAYLOAD, "verification_uri": "not-a-url"}
    with patch("hermes_cli.auth_qwen_subscription.httpx.post", return_value=_Response(payload=payload)):
        with pytest.raises(AuthError) as exc:
            _qwen_subscription_device_code_login(open_browser=False)
    assert exc.value.code == "qwen_subscription_device_invalid_response"


def test_device_login_429_backs_off(device_env):
    import hermes_cli.auth_qwen_subscription as mod
    sleeps = []
    original = mod.time.sleep
    mod.time.sleep = lambda s: sleeps.append(s)
    try:
        responses = [_Response(payload=_DEVICE_PAYLOAD),
                     _Response(429, {"error": "rate_limited"}, headers={"Retry-After": "30"}),
                     _Response(payload=_token_payload())]
        with patch("hermes_cli.auth_qwen_subscription.httpx.post", side_effect=responses) as post:
            creds = _qwen_subscription_device_code_login(open_browser=False)
    finally:
        mod.time.sleep = original
    assert post.call_count == 3
    assert creds["api_key"] == "refreshed-at"
    # The wait after the 429 honors Retry-After (30s), not just interval doubling.
    assert sleeps[1] >= 30
