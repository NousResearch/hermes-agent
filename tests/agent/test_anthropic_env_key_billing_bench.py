"""An env ANTHROPIC_API_KEY benched for billing must not shadow the pool's OAuth row (#140998).

Real ``agent.credential_pool`` against a real temp auth store: an OAuth row (priority 0) and the
env-sourced API-key row (priority 1). Anthropic answers the key with 400 "credit balance is too
low", the pool benches it for billing and rotates to OAuth; the resolver must then stop handing
the env key back on every request.
"""
import json
import time

import pytest

KEY = "sk-ant-api03-synthetic-test-key-0000"
OAUTH = "sk-ant-oat01-synthetic-test-oauth-0000"


@pytest.fixture
def pool(tmp_path, monkeypatch):
    root = tmp_path / "hermes-root"
    root.mkdir()
    (tmp_path / "fakehome").mkdir()
    monkeypatch.setenv("HOME", str(tmp_path / "fakehome"))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "fakehome"))
    for var in ("ANTHROPIC_TOKEN", "ANTHROPIC_API_KEY", "CLAUDE_CODE_OAUTH_TOKEN"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HERMES_HOME", str(root))
    import hermes_constants
    hermes_constants._default_hermes_root_memo = None  # type: ignore[attr-defined]
    far = int(time.time() * 1000) + 86_400_000
    (root / "auth.json").write_text(json.dumps({"credential_pool": {"anthropic": [
        {"id": "oauth", "label": "anthropic-oauth-1", "auth_type": "oauth", "priority": 0,
         "source": "manual:hermes_pkce", "access_token": OAUTH, "refresh_token": "synthetic",
         "expires_at_ms": far},
        {"id": "envkey", "label": "ANTHROPIC_API_KEY", "auth_type": "api_key", "priority": 1,
         "source": "env:ANTHROPIC_API_KEY", "access_token": KEY},
    ]}}))
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    from agent.credential_pool import load_pool
    return load_pool("anthropic")


CREDIT = {"message": "Your credit balance is too low to access the Anthropic API."}


def test_env_key_is_used_while_it_is_not_benched(pool):
    from agent.anthropic_credentials import resolve_anthropic_token

    assert resolve_anthropic_token() == KEY  # explicit env key still wins by default
    assert pool.token_billing_benched(KEY) is False


def test_billing_benched_env_key_falls_through_to_oauth(pool):
    from agent.anthropic_credentials import resolve_anthropic_token
    from agent.credential_pool import load_pool

    pool.mark_exhausted_and_rotate(
        status_code=400, error_context=CREDIT, api_key_hint=KEY, failure_reason="billing",
    )
    fresh = load_pool("anthropic")
    assert fresh.token_billing_benched(KEY) is True
    assert fresh.token_billing_benched(OAUTH) is False
    token = resolve_anthropic_token()
    assert token != KEY  # the benched key is no longer re-sent on every request
    assert token == OAUTH


def test_rate_limit_bench_does_not_count_as_billing(pool):
    pool.mark_exhausted_and_rotate(
        status_code=429, api_key_hint=KEY, failure_reason="rate_limit",
    )
    from agent.credential_pool import load_pool

    assert load_pool("anthropic").token_billing_benched(KEY) is False
