"""F4: a 401 during an active CLI-parity refresh cooldown is a wait-and-retry, not a terminal
sign-in failure. The recorded cooldown bars redemption (zero refresh POSTs); the recovery path
waits it out through the turn's Retry-After backoff and re-attempts the refresh afterwards.

Token material is authored as variables (never as credential-named dict literals) so the
hermetic test fixtures keep the values intact.
"""

from __future__ import annotations

import json
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agent.client_lifecycle import ClientLifecycleMixin
from agent.retry_utils import provider_retry_after_seconds
from agent.turn_recovery import _refresh_credentials_after_401
from hermes_cli.auth_qwen_subscription import (
    QWEN_SUBSCRIPTION_AUTH_BASE_URL,
    QWEN_SUBSCRIPTION_CLIENT_ID,
)
from providers import get_provider_profile


@pytest.fixture
def sub_env(tmp_path, monkeypatch):
    path = tmp_path / ".qwen" / "subscription_credentials.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr("hermes_cli.auth._qwen_subscription_auth_path", lambda: path)
    return path


def _write(path, *, access, refresh, cooldown_ms):
    now_ms = int(time.time() * 1000)
    path.write_text(
        json.dumps(
            {
                "revision": "11111111-2222-3333-4444-555555555555",
                "baseUrl": QWEN_SUBSCRIPTION_AUTH_BASE_URL,
                "clientId": QWEN_SUBSCRIPTION_CLIENT_ID,
                "tokens": {
                    "access_token": access,
                    "refresh_token": refresh,
                    "token_type": "Bearer",
                    "scope": "model:invoke profile:read",
                    "expires_in": 3600,
                    "expiresAt": now_ms + 3600 * 1000,
                },
                "models": ["qwen4-max"],
                "retryAfter": {"refresh": cooldown_ms},
            }
        ),
        encoding="utf-8",
    )


class _Agent:
    log_prefix = ""
    verbose = True
    api_mode = "chat_completions"
    provider = "qwen-subscription"
    base_url = "https://api.qwen.ai/compatible-mode/v1"
    _fallback_chain = []
    _fallback_index = 0
    _credential_pool = None
    _try_refresh_provider_runtime_credentials = (
        ClientLifecycleMixin._try_refresh_provider_runtime_credentials
    )

    def __init__(self, api_key):
        self.api_key = api_key
        self.lines = []

    def _buffer_vprint(self, msg, **kw):
        self.lines.append(str(msg))

    def _has_pending_fallback(self):
        return False

    def _try_activate_fallback(self, **kw):
        return False

    def _replace_primary_openai_client(self, *, reason):
        return False

    def __getattr__(self, name):
        return lambda *a, **k: None


class _Err(Exception):
    status_code = 401
    response = None
    body = None


def _retry_state():
    return SimpleNamespace(
        provider_auth_refresh_attempted=False,
        codex_auth_retry_attempted=False,
        vertex_auth_retry_attempted=False,
        nous_auth_retry_attempted=False,
        anthropic_auth_retry_attempted=False,
    )


def test_401_during_refresh_cooldown_waits_and_retries_without_posting(sub_env, monkeypatch):
    profile = get_provider_profile("qwen-subscription")
    assert profile is not None
    access = "rejected-access-token"
    refresh = "synthetic-refresh-token"
    cooldown_s = 45.0
    _write(sub_env, access=access, refresh=refresh,
           cooldown_ms=int((time.time() + cooldown_s) * 1000))
    posts = []
    monkeypatch.setattr("httpx.post", lambda *a, **k: posts.append(1))
    agent = _Agent(access)
    err = _Err("invalid api key")
    retry = _retry_state()
    with patch("agent.conversation_loop._credential_refresh_profile", lambda a: profile):
        recovered = _refresh_credentials_after_401(agent, err, retry, 401)
    assert recovered is True  # wait-and-retry, not a terminal sign-in failure
    assert posts == []  # the cooldown bars redemption: zero refresh POSTs
    assert any("rate-limited" in line or "waiting" in line for line in agent.lines)
    wait = provider_retry_after_seconds(err)
    assert wait is not None and wait > 0  # cooldown fed to the turn's Retry-After backoff


def test_companion_hook_reports_recorded_cooldown(sub_env):
    profile = get_provider_profile("qwen-subscription")
    assert profile is not None
    _write(sub_env, access="some-access-token", refresh="synthetic-refresh-token",
           cooldown_ms=int((time.time() + 30) * 1000))
    cooldown = profile.credential_refresh_retry_after(reason="unauthorized")
    assert cooldown is not None and cooldown > 0


def test_companion_hook_none_without_cooldown(sub_env):
    profile = get_provider_profile("qwen-subscription")
    assert profile is not None
    _write(sub_env, access="some-access-token", refresh="synthetic-refresh-token",
           cooldown_ms=0)
    assert profile.credential_refresh_retry_after(reason="unauthorized") is None
