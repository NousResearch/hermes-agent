"""Tests for the Qwen Plus subscription provider (hermes_cli/auth_qwen_subscription.py).

Covers: credential file read/validation, CLI-protocol refresh (form fields, write-back,
invalid_grant, 429 cooldown), runtime resolution, status, cached models, and the
device-code login Hermes runs when no Qwen CLI login exists (#156945).
"""

import json
import sys
import time
from unittest.mock import patch

import pytest

from hermes_cli.auth import AuthError
from hermes_cli.auth_constants import (
    QWEN_SUBSCRIPTION_AUTH_BASE_URL, QWEN_SUBSCRIPTION_BASE_URL, QWEN_SUBSCRIPTION_CLIENT_ID,
    QWEN_SUBSCRIPTION_SCOPE,
)
from hermes_cli.auth_qwen_subscription import (
    _qwen_subscription_device_code_login, _qwen_subscription_model_id_valid,
    _qwen_subscription_token_is_expiring,
    _read_qwen_subscription_credentials, _refresh_qwen_subscription_tokens,
    _retry_after_seconds, _subscription_token_fields,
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


def test_refresh_invalid_json_terminates(sub_env):
    # A WAF HTML challenge (HTTP 200, non-JSON) must terminate as an AuthError inside the
    # contract, not leak a raw ValueError out of the 401 recovery path (sibling of the
    # device-poll and picker invalid-JSON guards).
    with patch("hermes_cli.auth_qwen_subscription.httpx.post",
               return_value=_Response(200, text="<html>challenge</html>")):
        with pytest.raises(AuthError) as exc:
            _refresh_qwen_subscription_tokens(_make_subscription_creds())
    assert exc.value.code == "qwen_subscription_refresh_invalid_json"


def test_refresh_huge_cooldown_does_not_overflow(sub_env):
    # A finite-but-huge retryAfter.refresh must not raise OverflowError in the cooldown gate;
    # it reads as no active cooldown and the refresh proceeds (mirrors the device gate guard).
    creds = _make_subscription_creds(retryAfter={"refresh": 10**400})
    with patch("hermes_cli.auth_qwen_subscription.httpx.post",
               return_value=_Response(payload=_token_payload())) as post:
        refreshed = _refresh_qwen_subscription_tokens(creds)
    assert post.call_count == 1
    assert refreshed["tokens"]["access_token"] == "refreshed-at"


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
    captured = {}
    calls = []

    def side_effect(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            attempt_file = device_env / ".qwen" / "subscription_credentials.json"
            captured["attempt"] = json.loads(attempt_file.read_text(encoding="utf-8-sig"))["signInAttempt"]
        return responses[len(calls) - 1]

    with patch("hermes_cli.auth_qwen_subscription.httpx.post", side_effect=side_effect) as post:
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
    assert on_disk["webOrigin"] == "https://chat.qwen.ai"
    # The CLI's signIn writes revision = signInAttempt; pin the fidelity.
    assert on_disk["revision"] == captured["attempt"]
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
# Protocol edges: refresh form, invalid_grant cleanup, rate-limit cooldown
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


@pytest.mark.parametrize("interval", [None, True, 0, -5, float("inf"), float("nan")],
                         ids=["missing", "bool", "zero", "negative", "inf", "nan"])
def test_device_requires_interval(device_env, interval):
    payload = dict(_DEVICE_PAYLOAD)
    if interval is None:
        payload.pop("interval", None)
    else:
        payload["interval"] = interval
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


def test_device_login_5xx_backs_off(device_env):
    import hermes_cli.auth_qwen_subscription as mod
    sleeps = []
    original = mod.time.sleep
    mod.time.sleep = lambda s: sleeps.append(s)
    try:
        responses = [_Response(payload=_DEVICE_PAYLOAD),
                     _Response(503, {"error": "server_error"}),
                     _Response(payload=_token_payload())]
        with patch("hermes_cli.auth_qwen_subscription.httpx.post", side_effect=responses) as post:
            creds = _qwen_subscription_device_code_login(open_browser=False)
    finally:
        mod.time.sleep = original
    assert post.call_count == 3
    assert creds["api_key"] == "refreshed-at"
    # A 5xx backs off by interval doubling (5 -> 10) like the CLI, with no Retry-After present.
    # Dropping the >=500 arm leaves the 503 unhandled and this pin fails.
    assert sleeps[1] >= 10


def test_device_authorization_invalid_json_terminates(device_env):
    # A WAF HTML challenge (HTTP 200, non-JSON) on device authorization must terminate as an
    # AuthError inside the contract, not leak a raw ValueError (sibling of the refresh guard).
    with patch("hermes_cli.auth_qwen_subscription.httpx.post",
               return_value=_Response(200, text="<html>challenge</html>")):
        with pytest.raises(AuthError) as exc:
            _qwen_subscription_device_code_login(open_browser=False)
    assert exc.value.code == "qwen_subscription_device_invalid_response"


# ---------------------------------------------------------------------------
# CLI schema boundaries: credentialSchema/deviceSchema, signIn
# attempt lifecycle, device-stage cooldown, poll error dispatch
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mutate", [
    lambda t: t.update(token_type="mac"),
    lambda t: t.pop("scope"),
    lambda t: t.update(scope=5),
    lambda t: t.update(expires_in=float("inf")),
    lambda t: t.pop("expires_in"),
    lambda t: t.update(expires_in=True),
    lambda t: t.update(expiresAt=float("nan")),
    lambda t: t.pop("expiresAt"),
], ids=["token_type_mac", "scope_missing", "scope_non_str", "expires_in_inf",
        "expires_in_missing", "expires_in_bool", "expiresAt_nan", "expiresAt_missing"])
def test_read_gate_tokens_subschema(sub_env, mutate):
    creds = _make_subscription_creds()
    mutate(creds["tokens"])
    _write_subscription_creds(sub_env, creds)
    with pytest.raises(AuthError) as exc:
        _read_qwen_subscription_credentials()
    assert exc.value.code == "qwen_subscription_auth_invalid"


@pytest.mark.parametrize("retry_after", ["garbage", [1], {"refresh": "x"}, {"device": True}],
                         ids=["string", "list", "non_numeric_value", "bool_value"])
def test_read_gate_retryAfter_shape(sub_env, retry_after):
    _write_subscription_creds(sub_env, _make_subscription_creds(retryAfter=retry_after))
    with pytest.raises(AuthError) as exc:
        _read_qwen_subscription_credentials()
    assert exc.value.code == "qwen_subscription_auth_invalid"


def test_read_gate_retryAfter_numeric_ok(sub_env):
    _write_subscription_creds(sub_env, _make_subscription_creds(retryAfter={"refresh": 123.0}))
    assert _read_qwen_subscription_credentials()["retryAfter"] == {"refresh": 123.0}


@pytest.mark.parametrize("attempt", ["", "   ", 5], ids=["empty", "whitespace", "non_str"])
def test_read_gate_signin_attempt_shape(sub_env, attempt):
    _write_subscription_creds(sub_env, _make_subscription_creds(signInAttempt=attempt))
    with pytest.raises(AuthError) as exc:
        _read_qwen_subscription_credentials()
    assert exc.value.code == "qwen_subscription_auth_invalid"


def test_read_gate_signin_attempt_ok(sub_env):
    _write_subscription_creds(sub_env, _make_subscription_creds(signInAttempt="attempt-1"))
    assert _read_qwen_subscription_credentials()["signInAttempt"] == "attempt-1"


def test_refresh_429_non_dict_retryAfter_is_autherror(sub_env):
    creds = _make_subscription_creds(retryAfter="garbage")
    with patch("hermes_cli.auth_qwen_subscription.httpx.post",
               return_value=_Response(429, {"error": "rate_limited"}, headers={"Retry-After": "120"})):
        with pytest.raises(AuthError) as exc:
            _refresh_qwen_subscription_tokens(creds)
    assert exc.value.code == "qwen_subscription_rate_limited"


@pytest.mark.parametrize("expires_in", [float("inf"), float("nan"), True, 0, -1, "600", None],
                         ids=["inf", "nan", "bool", "zero", "negative", "string", "missing"])
def test_device_expires_in_validation(device_env, expires_in):
    payload = dict(_DEVICE_PAYLOAD)
    if expires_in is None:
        payload.pop("expires_in", None)
    else:
        payload["expires_in"] = expires_in
    with patch("hermes_cli.auth_qwen_subscription.httpx.post", return_value=_Response(payload=payload)):
        with pytest.raises(AuthError) as exc:
            _qwen_subscription_device_code_login(open_browser=False)
    assert exc.value.code == "qwen_subscription_device_invalid_response"


def test_device_code_429_records_cooldown(device_env):
    with patch("hermes_cli.auth_qwen_subscription.httpx.post",
               return_value=_Response(429, {"error": "rate_limited"}, headers={"Retry-After": "120"})) as post:
        with pytest.raises(AuthError) as exc:
            _qwen_subscription_device_code_login(open_browser=False)
    assert exc.value.code == "qwen_subscription_rate_limited"
    assert exc.value.retryable is True
    assert 110 <= exc.value.retry_after <= 121
    assert post.call_count == 1
    on_disk = json.loads((device_env / ".qwen" / "subscription_credentials.json").read_text(encoding="utf-8-sig"))
    assert on_disk["signInAttempt"]
    assert on_disk["retryAfter"]["device"] >= time.time() * 1000 + 110_000


def test_device_code_network_failure_wraps_autherror(device_env):
    # A non-HTTPError transport failure on device/code is wrapped as AuthError (refresh parity),
    # not leaked raw to the interactive caller.
    with patch("hermes_cli.auth_qwen_subscription.httpx.post", side_effect=RuntimeError("transport down")):
        with pytest.raises(AuthError) as exc:
            _qwen_subscription_device_code_login(open_browser=False)
    assert exc.value.code == "qwen_subscription_device_failed"


def test_device_poll_transport_failure_backs_off_and_retries(device_env, monkeypatch):
    # A non-HTTPError transport failure during polling backs off and retries to completion (the
    # CLI's resilient poll); the catch-all is a deliberate retry boundary, not a raw leak.
    # Narrowing it to httpx.HTTPError lets the RuntimeError escape and fails this pin.
    naps = []
    monkeypatch.setattr("hermes_cli.auth_qwen_subscription.time.sleep", lambda s: naps.append(s))
    responses = [_Response(payload=_DEVICE_PAYLOAD),
                 RuntimeError("synthetic transport failure during poll"),
                 _Response(payload=_token_payload(access_token="device-at"))]
    with patch("hermes_cli.auth_qwen_subscription.httpx.post", side_effect=responses) as post:
        creds = _qwen_subscription_device_code_login(open_browser=False)
    assert post.call_count == 3  # device/code, failed poll (retried), successful poll
    assert creds["api_key"] == "device-at"
    assert max(naps) >= 10  # interval 5 doubled to a >=10s backoff nap after the transport failure


def test_device_honors_recorded_device_cooldown(device_env):
    creds = _make_subscription_creds(retryAfter={"device": int(time.time() * 1000) + 120_000})
    _write_subscription_creds(device_env, creds)
    with patch("hermes_cli.auth_qwen_subscription.httpx.post",
               side_effect=AssertionError("network must not be called during a recorded cooldown")) as post:
        with pytest.raises(AuthError) as exc:
            _qwen_subscription_device_code_login(open_browser=False)
    assert exc.value.code == "qwen_subscription_rate_limited"
    assert post.call_count == 0


def test_device_attempt_preserves_previous_login(device_env):
    _write_subscription_creds(device_env, _make_subscription_creds(access_token="prev-at"))
    with patch("hermes_cli.auth_qwen_subscription.httpx.post", return_value=_Response(403, text="forbidden")):
        with pytest.raises(AuthError):
            _qwen_subscription_device_code_login(open_browser=False)
    on_disk = json.loads((device_env / ".qwen" / "subscription_credentials.json").read_text(encoding="utf-8-sig"))
    assert on_disk["tokens"]["access_token"] == "prev-at"
    assert on_disk["signInAttempt"]


def test_device_session_changed_guard(device_env):
    path = device_env / ".qwen" / "subscription_credentials.json"
    calls = []

    def side_effect(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            return _Response(payload=_DEVICE_PAYLOAD)
        path.write_text(json.dumps({
            "baseUrl": QWEN_SUBSCRIPTION_AUTH_BASE_URL, "clientId": QWEN_SUBSCRIPTION_CLIENT_ID,
            "revision": "other", "signInAttempt": "other-attempt",
        }), encoding="utf-8")
        return _Response(payload=_token_payload())

    with patch("hermes_cli.auth_qwen_subscription.httpx.post", side_effect=side_effect):
        with pytest.raises(AuthError) as exc:
            _qwen_subscription_device_code_login(open_browser=False)
    assert exc.value.code == "qwen_subscription_session_changed"


def test_device_poll_invalid_json_terminates(device_env):
    responses = [_Response(payload=_DEVICE_PAYLOAD), _Response(200, text="<html>challenge</html>")]
    with patch("hermes_cli.auth_qwen_subscription.httpx.post", side_effect=responses) as post:
        with pytest.raises(AuthError) as exc:
            _qwen_subscription_device_code_login(open_browser=False)
    assert exc.value.code == "qwen_subscription_login_invalid_response"
    assert post.call_count == 2


def test_invalid_grant_signin_attempt_strips_tokens(sub_env):
    creds = _make_subscription_creds(signInAttempt="attempt-1")
    _write_subscription_creds(sub_env, creds)
    with patch("hermes_cli.auth_qwen_subscription.httpx.post",
               return_value=_Response(400, {"error": "invalid_grant"})):
        with pytest.raises(AuthError) as exc:
            _refresh_qwen_subscription_tokens(creds)
    assert exc.value.code == "qwen_subscription_refresh_invalid_grant"
    on_disk = json.loads((sub_env / ".qwen" / "subscription_credentials.json").read_text(encoding="utf-8-sig"))
    assert "tokens" not in on_disk and "models" not in on_disk and "modelMetadata" not in on_disk
    assert on_disk["signInAttempt"] == "attempt-1"


def test_retry_after_hex_not_parsed():
    # RFC 7231 delta-seconds are decimal. The CLI's Number() also accepts hex, which no
    # real server sends; Hermes parses decimal only — a deliberate, documented deviation.
    assert _retry_after_seconds("0x10") == 0.0


def test_retry_after_underscore_literal_is_zero():
    # Python float('1_000') == 1000; JS Number('1_000') == NaN -> 0. Decimal only.
    assert _retry_after_seconds("1_000") == 0.0


@pytest.mark.parametrize("value,expected", [
    ("qwen3.8-max", True),
    ("abc\u0085", False),   # NEL: Python strip removes it, JS trim keeps it -> Cc rejected
    ("\ufeffabc", True),    # BOM: JS trim removes it, Python strip keeps it -> accepted
    ("abc\u001f", False),   # control char kept by both trims -> Cc rejected
])
def test_model_id_js_trim_parity(value, expected):
    assert _qwen_subscription_model_id_valid(value) is expected


@pytest.mark.parametrize("revision", [123, True, ["x"], {"a": 1}, ""])
def test_read_gate_rejects_non_string_revision(sub_env, revision):
    # CLI credentialSchema: revision is string().min(1); int/bool/array/object are invalid.
    _write_subscription_creds(sub_env, _make_subscription_creds(revision=revision))
    with pytest.raises(AuthError) as exc:
        _read_qwen_subscription_credentials()
    assert exc.value.code == "qwen_subscription_auth_invalid"


def test_device_poll_nap_capped_no_overflow(device_env, monkeypatch):
    # A finite-but-huge interval/expires_in/Retry-After passes the schema gates; the poll nap
    # must be capped so time.sleep cannot overflow (the loop re-checks the deadline on wake).
    import hermes_cli.auth_qwen_subscription as mod
    naps = []
    monkeypatch.setattr(mod.time, "sleep", lambda s: naps.append(s))
    device = {**_DEVICE_PAYLOAD, "interval": 1e10, "expires_in": 1e10}
    responses = [_Response(payload=device),
                 _Response(429, {"error": "rate_limited"}, headers={"Retry-After": "1e10"}),
                 _Response(payload=_token_payload())]
    with patch("hermes_cli.auth_qwen_subscription.httpx.post", side_effect=responses):
        creds = mod._qwen_subscription_device_code_login(open_browser=False)
    assert creds["api_key"]
    assert naps and all(n <= mod._MAX_POLL_NAP_SECONDS for n in naps)


def test_whitespace_token_rejected():
    with pytest.raises(AuthError):
        _subscription_token_fields({**_token_payload(), "access_token": "   "}, invalid_code="x")


# ---------------------------------------------------------------------------
# Shared-file safety: symlink refusal, revision-guarded writes, CLI ordering,
# scene-tagged authorize URL
# ---------------------------------------------------------------------------

@pytest.mark.skipif(sys.platform == "win32", reason="Symlinks require elevated privileges on Windows")
def test_read_gate_refuses_symlink(sub_env, tmp_path):
    target = tmp_path / "elsewhere.json"
    target.write_text(json.dumps(_make_subscription_creds(access_token="symlink-at")), encoding="utf-8")
    link = sub_env / ".qwen" / "subscription_credentials.json"
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(target)
    with pytest.raises(AuthError) as exc:
        _read_qwen_subscription_credentials()
    assert exc.value.code == "qwen_subscription_auth_invalid"


def test_refresh_write_skipped_adopts_concurrent_revision(sub_env):
    creds = _make_subscription_creds()
    _write_subscription_creds(sub_env, creds)

    def side_effect(*args, **kwargs):
        # A concurrent client rotates the shared file while this refresh is in flight.
        _write_subscription_creds(sub_env, _make_subscription_creds(revision="winner-rev", access_token="winner-at"))
        return _Response(payload=_token_payload(access_token="loser-at"))

    with patch("hermes_cli.auth_qwen_subscription.httpx.post", side_effect=side_effect):
        result = _refresh_qwen_subscription_tokens(creds)
    on_disk = json.loads((sub_env / ".qwen" / "subscription_credentials.json").read_text(encoding="utf-8-sig"))
    assert on_disk["revision"] == "winner-rev"
    assert on_disk["tokens"]["access_token"] == "winner-at"
    # The local mint ("loser-at") can be the revoked grant under rotation; the resolver
    # adopts the newer concurrent login, mirroring the invalid_grant branch .
    assert result["tokens"]["access_token"] == "winner-at"
    assert result["revision"] == "winner-rev"


def test_invalid_grant_adopts_concurrent_rotation(sub_env):
    creds = _make_subscription_creds()
    _write_subscription_creds(sub_env, creds)

    def side_effect(*args, **kwargs):
        _write_subscription_creds(sub_env, _make_subscription_creds(revision="winner-rev", access_token="winner-at"))
        return _Response(400, {"error": "invalid_grant"})

    with patch("hermes_cli.auth_qwen_subscription.httpx.post", side_effect=side_effect):
        result = _refresh_qwen_subscription_tokens(creds)
    assert result["tokens"]["access_token"] == "winner-at"
    on_disk = json.loads((sub_env / ".qwen" / "subscription_credentials.json").read_text(encoding="utf-8-sig"))
    assert on_disk["revision"] == "winner-rev"
    assert on_disk["tokens"]["access_token"] == "winner-at"


def test_device_cooldown_stamps_attempt_file(device_env):
    cooldown = {"device": int(time.time() * 1000) + 120_000}
    _write_subscription_creds(device_env, _make_subscription_creds(retryAfter=cooldown))
    with patch("hermes_cli.auth_qwen_subscription.httpx.post",
               side_effect=AssertionError("network must not be called during a recorded cooldown")):
        with pytest.raises(AuthError) as exc:
            _qwen_subscription_device_code_login(open_browser=False)
    assert exc.value.code == "qwen_subscription_rate_limited"
    on_disk = json.loads((device_env / ".qwen" / "subscription_credentials.json").read_text(encoding="utf-8-sig"))
    # CLI ordering: the attempt marker is stamped before the cooldown gate.
    assert on_disk["signInAttempt"]
    assert on_disk["retryAfter"] == cooldown


def test_authorization_url_matches_cli():
    from hermes_cli.auth_qwen_subscription import _qwen_subscription_authorization_url
    assert _qwen_subscription_authorization_url("ABCD-EFGH") == (
        "https://chat.qwen.ai/authorize?user_code=ABCD-EFGH&client=cli&entry=qwen_code&paywallScene=cli")


def test_device_display_uses_cli_authorize_url(device_env):
    seen = {}

    def capture(url, code, **kwargs):
        seen["url"] = url

    responses = [_Response(payload=_DEVICE_PAYLOAD), _Response(payload=_token_payload())]
    with patch("hermes_cli.auth._print_device_code_instructions", side_effect=capture), \
         patch("hermes_cli.auth_qwen_subscription.httpx.post", side_effect=responses):
        _qwen_subscription_device_code_login(open_browser=False)
    assert seen["url"] == (
        "https://chat.qwen.ai/authorize?user_code=" + _DEVICE_PAYLOAD["user_code"]
        + "&client=cli&entry=qwen_code&paywallScene=cli")


# ---------------------------------------------------------------------------
# Models sub-schema, retryAfter finiteness, origin patchability
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("models", [[], [123], ["x" * 300], ["a,b"], "garbage", [""], ["   "], ["a\nb"], ["a\u2028b"]],
                         ids=["empty", "non_str", "too_long", "comma", "not_list", "empty_id", "whitespace_id", "control_char", "line_sep"])
def test_read_gate_models_subschema(sub_env, models):
    _write_subscription_creds(sub_env, _make_subscription_creds(models=models))
    with pytest.raises(AuthError) as exc:
        _read_qwen_subscription_credentials()
    assert exc.value.code == "qwen_subscription_auth_invalid"


def test_read_gate_models_valid(sub_env):
    _write_subscription_creds(sub_env, _make_subscription_creds(models=["qwen4-max", "qwen3.8-max"]))
    assert _read_qwen_subscription_credentials()["models"] == ["qwen4-max", "qwen3.8-max"]


@pytest.mark.parametrize("value", [float("nan"), float("inf")], ids=["nan", "inf"])
def test_read_gate_retryAfter_non_finite(sub_env, value):
    _write_subscription_creds(sub_env, _make_subscription_creds(retryAfter={"refresh": value}))
    with pytest.raises(AuthError) as exc:
        _read_qwen_subscription_credentials()
    assert exc.value.code == "qwen_subscription_auth_invalid"


def test_read_gate_retryAfter_unknown_keys_tolerated(sub_env):
    # The gate tolerates (preserves) unknown retryAfter keys; the CLI's zod default would
    # strip them. Either way the keys are inert — a deliberate, documented deviation.
    _write_subscription_creds(sub_env, _make_subscription_creds(retryAfter={"unknown": "garbage"}))
    assert _read_qwen_subscription_credentials()["retryAfter"] == {"unknown": "garbage"}


def test_device_auth_file_follows_origin_patch(device_env):
    responses = [_Response(payload=_DEVICE_PAYLOAD), _Response(payload=_token_payload())]
    with patch("hermes_cli.auth_qwen_subscription.httpx.post", side_effect=responses):
        creds = _qwen_subscription_device_code_login(open_browser=False)
    assert creds["auth_file"] == str(device_env / ".qwen" / "subscription_credentials.json")


# ---------------------------------------------------------------------------
# Finiteness and concurrent-write safety
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("header", ["inf", "Infinity", "1e999", "nan", "-inf"])
def test_retry_after_non_finite_is_zero(header):
    # A non-finite Retry-After must never reach the cooldown write-back (OverflowError).
    assert _retry_after_seconds(header) == 0.0


def test_refresh_429_non_finite_retry_after_no_crash(sub_env):
    _write_subscription_creds(sub_env)
    with patch("hermes_cli.auth_qwen_subscription.httpx.post",
               return_value=_Response(429, {"error": "rate_limited"}, headers={"Retry-After": "inf"})):
        with pytest.raises(AuthError) as exc:
            _refresh_qwen_subscription_tokens(_read_qwen_subscription_credentials())
    assert exc.value.code == "qwen_subscription_rate_limited"
    on_disk = json.loads((sub_env / ".qwen" / "subscription_credentials.json").read_text(encoding="utf-8-sig"))
    assert "retryAfter" not in on_disk  # retry_after == 0 -> no cooldown written


@pytest.mark.parametrize("header", ["1e308", "1e307", "1e306"])
def test_retry_after_finite_but_huge_is_zero(header):
    # Finite seconds whose millisecond conversion overflows; the CLI guards retryAfterMs.
    assert _retry_after_seconds(header) == 0.0


def test_refresh_429_finite_huge_retry_after_no_crash(sub_env):
    _write_subscription_creds(sub_env)
    with patch("hermes_cli.auth_qwen_subscription.httpx.post",
               return_value=_Response(429, {"error": "rate_limited"}, headers={"Retry-After": "1e308"})):
        with pytest.raises(AuthError) as exc:
            _refresh_qwen_subscription_tokens(_read_qwen_subscription_credentials())
    assert exc.value.code == "qwen_subscription_rate_limited"
    on_disk = json.loads((sub_env / ".qwen" / "subscription_credentials.json").read_text(encoding="utf-8-sig"))
    assert "retryAfter" not in on_disk  # ms conversion overflowed -> no cooldown written, no crash


def test_device_code_429_finite_huge_retry_after_no_crash(device_env):
    with patch("hermes_cli.auth_qwen_subscription.httpx.post",
               return_value=_Response(429, {"error": "rate_limited"}, headers={"Retry-After": "1e308"})):
        with pytest.raises(AuthError) as exc:
            _qwen_subscription_device_code_login(open_browser=False)
    assert exc.value.code == "qwen_subscription_rate_limited"
    on_disk = json.loads((device_env / ".qwen" / "subscription_credentials.json").read_text(encoding="utf-8-sig"))
    assert "retryAfter" not in on_disk  # no device cooldown written, no OverflowError


def test_device_429_writeback_preserves_concurrent_rotation(device_env):
    path = device_env / ".qwen" / "subscription_credentials.json"
    newer = {"baseUrl": QWEN_SUBSCRIPTION_AUTH_BASE_URL, "clientId": QWEN_SUBSCRIPTION_CLIENT_ID,
             "revision": "99999999-8888-7777-6666-555555555555", "signInAttempt": "new-attempt"}

    def post_rotates(*a, **k):
        path.write_text(json.dumps(newer), encoding="utf-8")  # another client rotates mid-device/code
        return _Response(429, {"error": "rate_limited"}, headers={"Retry-After": "30"})

    with patch("hermes_cli.auth_qwen_subscription.httpx.post", side_effect=post_rotates):
        with pytest.raises(AuthError):
            _qwen_subscription_device_code_login(open_browser=False)
    on_disk = json.loads(path.read_text(encoding="utf-8-sig"))
    assert on_disk["revision"] == newer["revision"]  # the newer rotation is preserved
    assert "retryAfter" not in on_disk  # the stale device cooldown is not clobbered onto it


@pytest.mark.parametrize("field", ["expires_in", "expiresAt"])
def test_read_gate_rejects_huge_integer(sub_env, field):
    creds = _make_subscription_creds()
    creds["tokens"][field] = 10 ** 400  # JSON arbitrary-precision int; math.isfinite would overflow
    _write_subscription_creds(sub_env, creds)
    with pytest.raises(AuthError) as exc:
        _read_qwen_subscription_credentials()
    assert exc.value.code == "qwen_subscription_auth_invalid"


def test_read_gate_rejects_huge_retry_after(sub_env):
    _write_subscription_creds(sub_env, _make_subscription_creds(retryAfter={"device": 10 ** 400}))
    with pytest.raises(AuthError) as exc:
        _read_qwen_subscription_credentials()
    assert exc.value.code == "qwen_subscription_auth_invalid"


def test_status_huge_integer_does_not_crash(sub_env):
    creds = _make_subscription_creds()
    creds["tokens"]["expiresAt"] = 10 ** 400
    _write_subscription_creds(sub_env, creds)
    assert get_qwen_subscription_auth_status(refresh=False)["logged_in"] is False


def test_refresh_429_writeback_preserves_concurrent_rotation(sub_env):
    _write_subscription_creds(sub_env)
    creds = _read_qwen_subscription_credentials()
    path = sub_env / ".qwen" / "subscription_credentials.json"
    newer = _make_subscription_creds(access_token="***")
    newer["revision"] = "99999999-8888-7777-6666-555555555555"

    def post_rotates(*a, **k):
        path.write_text(json.dumps(newer), encoding="utf-8")  # another client rotates mid-refresh
        return _Response(429, {"error": "rate_limited"}, headers={"Retry-After": "30"})

    with patch("hermes_cli.auth_qwen_subscription.httpx.post", side_effect=post_rotates):
        with pytest.raises(AuthError):
            _refresh_qwen_subscription_tokens(creds)
    on_disk = json.loads(path.read_text(encoding="utf-8-sig"))
    assert on_disk["revision"] == newer["revision"]  # the newer rotation is preserved
    assert "retryAfter" not in on_disk  # the stale cooldown is not clobbered onto the newer file


def test_invalid_grant_preserves_newer_concurrent_signin(sub_env):
    _write_subscription_creds(sub_env)
    creds = _read_qwen_subscription_credentials()
    path = sub_env / ".qwen" / "subscription_credentials.json"
    newer = {"baseUrl": QWEN_SUBSCRIPTION_AUTH_BASE_URL, "clientId": QWEN_SUBSCRIPTION_CLIENT_ID,
             "revision": "99999999-8888-7777-6666-555555555555", "signInAttempt": "new-attempt"}

    def post_rotates(*a, **k):
        path.write_text(json.dumps(newer), encoding="utf-8")
        return _Response(400, {"error": "invalid_grant"})

    with patch("hermes_cli.auth_qwen_subscription.httpx.post", side_effect=post_rotates):
        with pytest.raises(AuthError) as exc:
            _refresh_qwen_subscription_tokens(creds)
    assert exc.value.code == "qwen_subscription_refresh_invalid_grant"
    assert path.exists()  # the newer signIn file is preserved, not deleted
    assert json.loads(path.read_text(encoding="utf-8-sig"))["signInAttempt"] == "new-attempt"


def test_cached_models_are_trimmed(sub_env):
    _write_subscription_creds(sub_env, _make_subscription_creds(models=[" qwen4-max ", "qwen3.8-max"]))
    assert qwen_subscription_cached_models() == ["qwen4-max", "qwen3.8-max"]


def test_device_cooldown_huge_integer_no_crash(sub_env):
    # The device cooldown gate reads the raw previous file; a huge device cooldown must
    # not overflow the rate-limit message (the read gate does not protect this path).
    import hermes_cli.auth_qwen_subscription as mod
    prev = _make_subscription_creds(retryAfter={"device": 10 ** 400})
    _write_subscription_creds(sub_env, prev)
    attempt = mod._start_device_attempt("attempt-id")
    assert attempt["signInAttempt"] == "attempt-id"


def test_device_cooldown_non_finite_is_zero(device_env):
    # A raw previous file (the signIn merge reads without the schema gate) may carry a
    # non-finite device cooldown; the isfinite guard treats it as 0 so sign-in proceeds.
    # float('inf') parses without exception, so the try/except alone does not catch it.
    import hermes_cli.auth_qwen_subscription as mod
    path = device_env / ".qwen" / "subscription_credentials.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    prev = {"baseUrl": QWEN_SUBSCRIPTION_AUTH_BASE_URL, "clientId": QWEN_SUBSCRIPTION_CLIENT_ID,
            "revision": "prev-rev", "retryAfter": {"device": float("inf")}}
    path.write_text(json.dumps(prev), encoding="utf-8")
    attempt = mod._start_device_attempt("new-attempt")  # must not raise OverflowError
    assert attempt["signInAttempt"] == "new-attempt"


def test_cached_models_js_trim_bom(sub_env):
    # JS trim removes U+FEFF (Python str.strip keeps it); the picker fallback must return
    # the CLI's normalized ids, not BOM-prefixed ones that passed the JS-trim read gate.
    _write_subscription_creds(sub_env, _make_subscription_creds(models=["\ufeffqwen4-max", "\ufeffqwen3.8-max"]))
    assert qwen_subscription_cached_models() == ["qwen4-max", "qwen3.8-max"]


@pytest.mark.parametrize("field", ["access_token", "refresh_token"])
@pytest.mark.parametrize("value", [123, True, ["x"], {"a": 1}], ids=["int", "bool", "list", "dict"])
def test_read_gate_rejects_non_string_token(sub_env, field, value):
    # CLI tokenSchema is string().min(1); a non-string token must be rejected, not str()-coerced.
    creds = _make_subscription_creds()
    creds["tokens"][field] = value
    _write_subscription_creds(sub_env, creds)
    with pytest.raises(AuthError) as exc:
        _read_qwen_subscription_credentials()
    assert exc.value.code == "qwen_subscription_auth_invalid"


def test_shared_unchanged_detects_same_revision_token_rotation():
    # The CLI refresh preserves revision, so a concurrent refresh rotates tokens within the
    # SAME revision (advancing expiresAt). The state guard must detect that, or a revision-only
    # guard would clobber the newer rotation on success / destroy it on invalid_grant cleanup.
    from hermes_cli.auth_qwen_subscription import _qwen_subscription_shared_unchanged
    start = {"access_token": "***", "expiresAt": 1000}
    # same revision, advanced expiresAt -> a concurrent refresh changed the state
    rotated = {"revision": "r1", "tokens": {"access_token": "***", "expiresAt": 2000}}
    assert _qwen_subscription_shared_unchanged(rotated, "r1", start) is False
    # identical state -> unchanged
    same = {"revision": "r1", "tokens": {"access_token": "***", "expiresAt": 1000}}
    assert _qwen_subscription_shared_unchanged(same, "r1", start) is True
    # a new signIn changes revision -> changed even with identical tokens
    assert _qwen_subscription_shared_unchanged({"revision": "r2", "tokens": dict(start)}, "r1", start) is False
    # absent file -> nothing newer to preserve
    assert _qwen_subscription_shared_unchanged(None, "r1", start) is True
    # a token-less attempt file matches an empty start (signIn merge carries no tokens)
    assert _qwen_subscription_shared_unchanged({"revision": "r1"}, "r1", {}) is True


@pytest.mark.parametrize("field", ["access_token", "refresh_token"])
@pytest.mark.parametrize("value", [123, True, ["x"], {"a": 1}], ids=["int", "bool", "list", "dict"])
def test_token_response_rejects_non_string_token(field, value):
    # The response gate mirrors the file-read gate and the CLI tokenSchema (string().min(1)):
    # a non-string token is rejected, not str()-coerced into a usable-looking bearer string.
    with pytest.raises(AuthError) as exc:
        _subscription_token_fields({**_token_payload(), field: value}, invalid_code="x")
    assert exc.value.code == "x"


def test_token_response_stored_verbatim_not_stripped():
    # The CLI stores tokens verbatim (tokenSchema string().min(1)); Hermes must not normalize away
    # surrounding whitespace. Length is the signal — stripping would shorten the token.
    from hermes_cli.auth_qwen_subscription import _subscription_token_fields
    raw_access = "  access-token  "
    raw_refresh = "\trefresh-token\n"
    fields = _subscription_token_fields(
        {**_token_payload(), "access_token": raw_access, "refresh_token": raw_refresh},
        invalid_code="x")
    assert len(fields["access_token"]) - len(raw_access) == 0
    assert len(fields["refresh_token"]) - len(raw_refresh) == 0


def test_refresh_sends_stored_refresh_token_verbatim(sub_env):
    # The refresh form carries the stored refresh token verbatim (CLI parity); a padded token is
    # sent as-is, not stripped. Length is the signal.
    padded_rt = "  refresh-token  "
    creds = _make_subscription_creds(refresh_token=padded_rt, expires_at=int((time.time() - 10) * 1000))
    _write_subscription_creds(sub_env, creds)
    with patch("hermes_cli.auth_qwen_subscription.httpx.post",
               return_value=_Response(payload=_token_payload())) as post:
        _refresh_qwen_subscription_tokens(_read_qwen_subscription_credentials())
    sent = post.call_args.kwargs["data"]["refresh_token"]
    assert len(sent) - len(padded_rt) == 0


def test_resolve_returns_stored_access_token_verbatim(sub_env):
    # resolve returns the stored access token verbatim as the inference bearer (CLI parity):
    # a padded token is sent as-is, not stripped. The read gate already rejects whitespace-only
    # tokens, so .strip() is only the emptiness guard, never a mutation of the returned value.
    from hermes_cli.auth_qwen_subscription import resolve_qwen_subscription_runtime_credentials
    padded_at = "  access-token  "
    creds = _make_subscription_creds(access_token=padded_at)  # future expiry: no refresh
    _write_subscription_creds(sub_env, creds)
    resolved = resolve_qwen_subscription_runtime_credentials()
    assert resolved["api_key"] == padded_at
    assert len(resolved["api_key"]) - len(padded_at) == 0


@pytest.mark.parametrize("expires_at", [None, "abc", [1], float("inf")], ids=["null", "string", "list", "infinity"])
def test_shared_unchanged_malformed_state_is_changed(expires_at):
    # The guard is total: a malformed concurrent expiresAt (the raw reader passes null /
    # non-numeric / Infinity through) is treated as changed — fail closed, preserve the file —
    # never raised as a raw TypeError/ValueError/OverflowError outside the AuthError contract.
    from hermes_cli.auth_qwen_subscription import _qwen_subscription_shared_unchanged
    start = {"access_token": "***", "expiresAt": 1000}
    current = {"revision": "r1", "tokens": {"access_token": "***", "expiresAt": expires_at}}
    assert _qwen_subscription_shared_unchanged(current, "r1", start) is False
    # a non-dict tokens block on either side is likewise changed, not a crash
    assert _qwen_subscription_shared_unchanged({"revision": "r1", "tokens": "garbage"}, "r1", start) is False
    assert _qwen_subscription_shared_unchanged({"revision": "r1", "tokens": [1]}, "r1", start) is False
    assert _qwen_subscription_shared_unchanged({"revision": "r1", "tokens": dict(start)}, "r1", "garbage") is False


@pytest.mark.parametrize("expires_at,start_expiry", [("1000", 1000), (True, 1)], ids=["numeric-string", "bool"])
def test_shared_unchanged_coercible_malformed_state_is_changed(expires_at, start_expiry):
    # A numeric-string/bool expiresAt that int() would coerce to the start value is still a
    # malformed shape (the CLI schema requires a finite number); fail closed rather than let it
    # compare equal and clobber the file.
    from hermes_cli.auth_qwen_subscription import _qwen_subscription_shared_unchanged
    start = {"access_token": "***", "expiresAt": start_expiry}
    current = {"revision": "r1", "tokens": {"access_token": "***", "expiresAt": expires_at}}
    assert _qwen_subscription_shared_unchanged(current, "r1", start) is False


def test_start_device_attempt_tolerates_malformed_previous_tokens(sub_env):
    # The signIn merge reads the previous file without the schema gate; a non-dict tokens value
    # must not crash the attempt write (the device flow is the recovery path for broken files).
    from hermes_cli.auth_qwen_subscription import _start_device_attempt
    for bad in ("garbage", [1, 2], None):
        creds = _make_subscription_creds()
        creds["tokens"] = bad
        _write_subscription_creds(sub_env, creds)
        attempt = _start_device_attempt("attempt-x")  # must not raise TypeError/ValueError
        assert attempt["signInAttempt"] == "attempt-x"


def test_start_device_attempt_remerges_concurrent_rotation(sub_env):
    # The shared reader is consumed twice: the previous-read, then the pre-write re-check.
    # side_effect feeds a stale snapshot first and a newer rotation second, so commenting out
    # the re-merge block leaves the attempt on the stale state and fails this pin.
    from hermes_cli.auth_qwen_subscription import _start_device_attempt
    base_expiry = 1_900_000_000_000
    stale = _make_subscription_creds(access_token="***", expires_at=base_expiry)
    stale["revision"] = "r1"
    newer = _make_subscription_creds(access_token="***", expires_at=base_expiry + 5000)
    newer["revision"] = "r2"
    with patch("hermes_cli.auth_qwen_subscription._read_shared_subscription_file", side_effect=[stale, newer]):
        attempt = _start_device_attempt("attempt-x")
    assert attempt["revision"] == "r2"  # re-merged from the newer concurrent state
    # integer expiry difference identifies the newer rotation reliably: a concurrent refresh
    # keeps the revision but advances expiresAt, so compare the integer expiry delta
    assert attempt["tokens"]["expiresAt"] - (base_expiry + 5000) == 0
    assert attempt["signInAttempt"] == "attempt-x"


def test_start_device_attempt_ignores_foreign_concurrent_file(sub_env):
    # A concurrent file from another deployment must not be adopted by the re-merge (the CLI's
    # matches()-gated merge); with no matching previous login the attempt stays fresh-config.
    from hermes_cli.auth_qwen_subscription import _start_device_attempt
    foreign = _make_subscription_creds(access_token="***")
    foreign["revision"] = "r2"
    foreign["baseUrl"] = "https://other.example.com"
    with patch("hermes_cli.auth_qwen_subscription._read_shared_subscription_file", side_effect=[None, foreign]):
        attempt = _start_device_attempt("attempt-x")
    # foreign file not adopted: a fresh config-shaped attempt (revision = the attempt id, no tokens)
    assert attempt["revision"] == "attempt-x"
    assert "tokens" not in attempt
    assert attempt["signInAttempt"] == "attempt-x"
