"""Round-18 F6: the dashboard GET status card must be read-only like the CLI status
(#68004). A near-expiry stored token must not issue a refresh POST or write the shared
file from a GET the desktop polls.
"""

import json
import time
from unittest.mock import patch

import pytest

from hermes_cli.auth_constants import (
    QWEN_SUBSCRIPTION_AUTH_BASE_URL,
    QWEN_SUBSCRIPTION_CLIENT_ID,
    QWEN_SUBSCRIPTION_SCOPE,
)


@pytest.fixture()
def sub_env(tmp_path, monkeypatch):
    path = tmp_path / ".qwen" / "subscription_credentials.json"
    monkeypatch.setattr("hermes_cli.auth._qwen_subscription_auth_path", lambda: path)
    return tmp_path


def _write_near_expiry(sub_env):
    access, refresh = "near-expiry-access-token", "near-expiry-refresh-token"
    doc = {
        "revision": "11111111-2222-3333-4444-555555555555",
        "baseUrl": QWEN_SUBSCRIPTION_AUTH_BASE_URL,
        "clientId": QWEN_SUBSCRIPTION_CLIENT_ID,
        "tokens": {
            "access_token": access,
            "refresh_token": refresh,
            "token_type": "Bearer",
            "scope": QWEN_SUBSCRIPTION_SCOPE,
            "expires_in": 3600,
            # Inside the CLI's 30s refresh skew: a refresh-validating call would redeem.
            "expiresAt": int(time.time() * 1000) + 5000,
        },
        "models": ["qwen4-max"],
        "modelMetadata": [{"id": "qwen4-max", "contextWindowSize": 1000000}],
    }
    path = sub_env / ".qwen" / "subscription_credentials.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


class _Response:
    def __init__(self, payload):
        self.status_code = 200
        self.headers = {}
        self.text = json.dumps(payload)
        self._payload = payload

    def json(self):
        return self._payload


def test_dashboard_card_near_expiry_issues_zero_refresh_posts(sub_env):
    from hermes_cli.web_routers.oauth import _resolve_provider_status

    path = _write_near_expiry(sub_env)
    before = path.read_bytes()
    mint = {
        "access_token": "***",
        "refresh_token": "***",
        "token_type": "Bearer",
        "scope": QWEN_SUBSCRIPTION_SCOPE,
        "expires_in": 3600,
    }
    with patch("hermes_cli.auth_qwen_subscription.httpx.post",
               return_value=_Response(mint)) as post:
        card = _resolve_provider_status("qwen-subscription", None)

    assert card["logged_in"] is True
    assert "error" not in card
    assert post.call_count == 0  # a read-only GET must not redeem the rotating grant
    assert path.read_bytes() == before  # the shared file is untouched


def test_dashboard_card_signed_out_reports_logged_out(sub_env):
    from hermes_cli.web_routers.oauth import _resolve_provider_status

    with patch("hermes_cli.auth_qwen_subscription.httpx.post") as post:
        card = _resolve_provider_status("qwen-subscription", None)
    assert card["logged_in"] is False
    assert post.call_count == 0
