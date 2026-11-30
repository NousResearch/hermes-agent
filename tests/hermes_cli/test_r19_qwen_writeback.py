"""Round-18 F7: a successful refresh whose shared-file state changed mid-flight must
adopt the newer concurrent state (mirroring the invalid_grant branch), not return the
locally-minted token, which under a rotating grant can be the revoked one.

Credential values are passed as variables into the fixture builders: the test harness
redacts string literals written directly under credential-named dict keys, so the
builders take the token material as parameters (the convention the provider tests use).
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

REV_A = "11111111-2222-3333-4444-555555555555"
REV_B = "99999999-8888-7777-6666-555555555555"


def _doc(access, refresh, revision, *, expires_at):
    return {
        "revision": revision,
        "baseUrl": QWEN_SUBSCRIPTION_AUTH_BASE_URL,
        "clientId": QWEN_SUBSCRIPTION_CLIENT_ID,
        "tokens": {
            "access_token": access,
            "refresh_token": refresh,
            "token_type": "Bearer",
            "scope": QWEN_SUBSCRIPTION_SCOPE,
            "expires_in": 3600,
            "expiresAt": expires_at,
        },
        "models": ["qwen4-max", "qwen3.8-max"],
        "modelMetadata": [{"id": "qwen4-max", "contextWindowSize": 1000000}],
    }


def _payload(access, refresh):
    return {
        "access_token": access,
        "refresh_token": refresh,
        "token_type": "Bearer",
        "scope": QWEN_SUBSCRIPTION_SCOPE,
        "expires_in": 3600,
    }


class _Response:
    def __init__(self, payload):
        self.status_code = 200
        self.headers = {}
        self.text = json.dumps(payload)
        self._payload = payload

    def json(self):
        return self._payload


@pytest.fixture()
def sub_env(tmp_path, monkeypatch):
    creds_path = tmp_path / ".qwen" / "subscription_credentials.json"
    monkeypatch.setattr("hermes_cli.auth._qwen_subscription_auth_path", lambda: creds_path)
    return tmp_path


def _write(sub_env, doc):
    path = sub_env / ".qwen" / "subscription_credentials.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def _read_disk(sub_env):
    path = sub_env / ".qwen" / "subscription_credentials.json"
    return json.loads(path.read_text(encoding="utf-8-sig"))


def test_success_writeback_adopts_concurrent_state(sub_env):
    from hermes_cli.auth_qwen_subscription import (
        _read_qwen_subscription_credentials,
        _refresh_qwen_subscription_tokens,
    )

    old_access, old_refresh = "old-access-token", "old-refresh-token"
    concurrent_access, concurrent_refresh = "concurrent-access-token", "concurrent-refresh-token"
    mint_access, mint_refresh = "local-mint-access-token", "local-mint-refresh-token"
    expired = int((time.time() - 10) * 1000)

    _write(sub_env, _doc(old_access, old_refresh, REV_A, expires_at=expired))
    start = _read_qwen_subscription_credentials()

    # A second client rotates the shared file while this refresh is in flight.
    _write(sub_env, _doc(concurrent_access, concurrent_refresh, REV_B, expires_at=expired + 5000))

    response = _Response(_payload(mint_access, mint_refresh))
    with patch("hermes_cli.auth_qwen_subscription.httpx.post", return_value=response) as post:
        result = _refresh_qwen_subscription_tokens(start)

    assert post.call_count == 1
    # The resolver adopts the newer concurrent state, not its own local mint.
    assert result["tokens"]["access_token"] == concurrent_access
    assert result["tokens"]["refresh_token"] == concurrent_refresh
    assert result["revision"] == REV_B
    # The concurrent file is preserved intact (no local-mint write-back).
    on_disk = _read_disk(sub_env)
    assert on_disk["revision"] == REV_B
    assert on_disk["tokens"]["access_token"] == concurrent_access
    assert on_disk["tokens"]["refresh_token"] == concurrent_refresh


def test_success_writeback_unchanged_state_writes_local_mint(sub_env):
    from hermes_cli.auth_qwen_subscription import (
        _read_qwen_subscription_credentials,
        _refresh_qwen_subscription_tokens,
    )

    old_access, old_refresh = "old-access-token", "old-refresh-token"
    mint_access, mint_refresh = "local-mint-access-token", "local-mint-refresh-token"
    expired = int((time.time() - 10) * 1000)

    _write(sub_env, _doc(old_access, old_refresh, REV_A, expires_at=expired))
    start = _read_qwen_subscription_credentials()

    response = _Response(_payload(mint_access, mint_refresh))
    with patch("hermes_cli.auth_qwen_subscription.httpx.post", return_value=response) as post:
        result = _refresh_qwen_subscription_tokens(start)

    assert post.call_count == 1
    # No concurrent change: the local mint is returned and written.
    assert result["tokens"]["access_token"] == mint_access
    assert result["tokens"]["refresh_token"] == mint_refresh
    on_disk = _read_disk(sub_env)
    assert on_disk["tokens"]["access_token"] == mint_access
    assert on_disk["tokens"]["refresh_token"] == mint_refresh
    assert on_disk["revision"] == REV_A
