"""The run_agent singleton refresh re-checks Codex usage admission."""

import base64
import json
import time

import pytest

from agent.usage_admission import policy
from tests.agent.test_run_agent_codex_responses import _build_agent


def _codex_jwt(serial: str) -> str:
    claims = {
        "exp": int(time.time()) + 3600,
        "jti": serial,
        "https://api.openai.com/auth": {"chatgpt_account_id": "acct-1", "chatgpt_user_id": "user-1"},
    }
    body = base64.urlsafe_b64encode(json.dumps(claims).encode()).rstrip(b"=").decode()
    return f"e30.{body}.sig"


def test_try_refresh_codex_singleton_rechecks_usage_admission(monkeypatch):
    from datetime import UTC, datetime, timedelta

    from agent import credential_pool
    from agent.account_usage import AccountUsageSnapshot, AccountUsageWindow
    from agent.credential_pool import (
        AUTH_TYPE_OAUTH,
        CredentialPool,
        PooledCredential,
    )

    agent = _build_agent(monkeypatch)
    agent.provider = "openai-codex"
    agent.api_mode = "codex_responses"
    agent._credential_pool = None
    # Upstream only installs a refreshed token of the same Codex principal, so both must carry one.
    old_key = agent.api_key = _codex_jwt("old")
    fresh_key = _codex_jwt("fresh")

    def _fake_resolve(force_refresh=False, refresh_if_expiring=True, **_):
        return {
            "api_key": fresh_key if force_refresh else old_key,
            "base_url": "https://chatgpt.com/backend-api/codex",
        }

    monkeypatch.setattr(
        "hermes_cli.auth.resolve_codex_runtime_credentials",
        _fake_resolve,
    )
    pool = CredentialPool(
        "openai-codex",
        [
            PooledCredential(
                provider="openai-codex",
                id="singleton-entry",
                label="singleton",
                auth_type=AUTH_TYPE_OAUTH,
                priority=0,
                source="device_code",
                access_token=fresh_key,
                refresh_token="refresh-token",
                base_url="https://chatgpt.com/backend-api/codex",
            )
        ],
    )
    monkeypatch.setattr(
        policy,
        "get_pool_usage_limits",
        lambda _provider: {"singleton-entry": 80.0},
    )
    monkeypatch.setattr(credential_pool, "load_pool", lambda _provider: pool)
    probed_tokens = []

    def _usage(_provider, *, api_key, **_kwargs):
        probed_tokens.append(api_key)
        return AccountUsageSnapshot(
            provider="openai-codex",
            source="usage_api",
            fetched_at=datetime.now(UTC),
            windows=(
                AccountUsageWindow(
                    label="Weekly",
                    used_percent=80,
                    limit_window_seconds=604_800,
                    reset_at=datetime.now(UTC) + timedelta(days=7),
                ),
            ),
        )

    monkeypatch.setattr("agent.account_usage.fetch_account_usage", _usage)

    assert agent._try_refresh_codex_client_credentials(force=True) is False
    assert probed_tokens == [fresh_key]
    assert agent.api_key == old_key


def test_try_refresh_codex_singleton_admission_failure_fails_open(monkeypatch):
    agent = _build_agent(monkeypatch)
    agent.provider = "openai-codex"
    agent.api_mode = "codex_responses"
    agent._credential_pool = None
    # Upstream only installs a refreshed token of the same Codex principal, so both must carry one.
    old_key = agent.api_key = _codex_jwt("old")
    fresh_key = _codex_jwt("fresh")

    def _fake_resolve(force_refresh=False, refresh_if_expiring=True, **_):
        return {
            "api_key": fresh_key if force_refresh else old_key,
            "base_url": "https://chatgpt.com/backend-api/codex",
        }

    monkeypatch.setattr(
        "hermes_cli.auth.resolve_codex_runtime_credentials",
        _fake_resolve,
    )
    monkeypatch.setattr(
        "agent.usage_admission.policy.usage_admission_credential_denied",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("probe failed")),
    )
    monkeypatch.setattr(
        agent,
        "_replace_primary_openai_client",
        lambda *, reason: True,
    )

    assert agent._try_refresh_codex_client_credentials(force=True) is True
    assert agent.api_key == fresh_key


@pytest.mark.parametrize("denied", [True, False])
def test_same_account_adoption_rechecks_usage_admission(monkeypatch, denied):
    """A sibling process rotated the grant: adopting its token is an install, so the ceiling applies."""
    agent = _build_agent(monkeypatch)
    agent.provider = "openai-codex"
    agent.api_mode = "codex_responses"
    agent._credential_pool = None
    old_key, rotated = _codex_jwt("old"), _codex_jwt("rotated")
    agent.api_key = old_key
    monkeypatch.setattr(
        "hermes_cli.auth.resolve_codex_runtime_credentials",
        lambda **_: {"api_key": rotated, "base_url": "https://chatgpt.com/backend-api/codex"},
    )
    checked = []

    def _denied(provider, token):
        checked.append((provider, token))
        return denied

    monkeypatch.setattr(policy, "usage_admission_credential_denied", _denied)
    monkeypatch.setattr(agent, "_replace_primary_openai_client", lambda *, reason: True)

    assert agent._try_refresh_codex_client_credentials(force=True) is not denied
    assert checked == [("openai-codex", rotated)]
    assert agent.api_key == (old_key if denied else rotated)
