"""A launch request that records the official Codex URL must keep the credential pool.

Real auth store, pool and resolvers in an isolated home; no HTTP calls.
"""
import base64
import json
import logging
import time
from types import SimpleNamespace

import pytest

from hermes_cli import runtime_provider as rp

URL = "https://chatgpt.com/backend-api/codex"
MODEL = "gpt-6.1-sol"


def _jwt(name):
    def part(obj):
        return base64.urlsafe_b64encode(json.dumps(obj).encode()).decode().rstrip("=")
    return f"{part({'alg': 'none'})}.{part({'sub': name, 'exp': int(time.time()) + 900_000})}.sig"


@pytest.fixture
def tokens(tmp_path, monkeypatch):
    home = tmp_path / "hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    monkeypatch.delenv("HERMES_CODEX_BASE_URL", raising=False)
    (home / "config.yaml").write_text(f"model:\n  provider: openai-codex\n  default: {MODEL}\n", encoding="utf-8")
    keys = [_jwt(name) for name in ("a", "b", "c")]
    (home / "auth.json").write_text(json.dumps({"version": 1, "providers": {}, "credential_pool": {"openai-codex": [
        {"id": f"cred-{i}", "label": f"acct-{i}", "auth_type": "oauth", "priority": i, "source": "manual:device_code",
         "access_token": key, "refresh_token": f"rt-{i}", "base_url": URL} for i, key in enumerate(keys)]}}), encoding="utf-8")
    return keys


@pytest.mark.parametrize("url", [URL, URL + "/"])
def test_official_explicit_url_resolves_like_the_ordinary_route(tokens, url):
    ordinary = rp.resolve_runtime_provider(requested="openai-codex", target_model=MODEL)
    explicit = rp.resolve_runtime_provider(requested="openai-codex", target_model=MODEL, explicit_base_url=url)
    assert explicit["api_key"] == ordinary["api_key"] == tokens[0]
    assert explicit["credential_pool"].provider == "openai-codex"
    assert (explicit["base_url"], explicit["api_mode"]) == (URL, "codex_responses")


def test_gateway_session_with_a_recorded_launch_url_rotates_through_every_login(tokens, monkeypatch):
    from agent.agent_runtime_helpers import recover_with_credential_pool
    from agent.error_classifier import FailoverReason
    from gateway.session_worker_construct import route_runtime
    monkeypatch.setattr("agent.agent_runtime_helpers._ra", lambda: SimpleNamespace(logger=logging.getLogger("test")))
    policy = SimpleNamespace(request_json=json.dumps({"base_url": URL}))
    frozen = {"model": {"provider": "openai-codex", "default": MODEL, "base_url": URL}}
    runtime, fallback = route_runtime(policy, frozen, MODEL, None)
    assert fallback is None
    agent = SimpleNamespace(provider="openai-codex", requested_provider="openai-codex", model=MODEL,
                            base_url=runtime["base_url"], api_key=runtime["api_key"],
                            _credential_pool=runtime.get("credential_pool"), _credential_pool_entry_id=None)

    def swap(entry):
        agent.api_key, agent._credential_pool_entry_id = entry.runtime_api_key, entry.id
        return True

    agent._swap_credential = swap
    used = [agent.api_key]
    for _ in tokens:
        recovered, _retried = recover_with_credential_pool(
            agent, status_code=429, has_retried_429=False, classified_reason=FailoverReason.rate_limit,
            error_context={"reason": "usage_limit_reached", "message": "The usage limit has been reached",
                           "reset_at": time.time() + 14_000})
        if not recovered:
            break
        used.append(agent.api_key)
    assert used == tokens


def test_explicit_key_stays_authoritative(tokens):
    runtime = rp.resolve_runtime_provider(requested="openai-codex", target_model=MODEL,
                                          explicit_base_url=URL, explicit_api_key="caller-key")
    assert runtime["api_key"] == "caller-key"
    assert runtime.get("credential_pool") is None


def test_custom_endpoint_does_not_gain_the_pool(tokens):
    url = "https://relay.invalid/codex"
    runtime = rp.resolve_runtime_provider(requested="openai-codex", target_model=MODEL, explicit_base_url=url)
    assert runtime["base_url"] == url
    assert runtime.get("credential_pool") is None


def test_empty_pool_keeps_the_stored_login_fallback(tokens, monkeypatch):
    monkeypatch.setattr(rp, "load_pool", lambda _provider: SimpleNamespace(has_credentials=lambda: False))
    monkeypatch.setattr(rp, "resolve_codex_runtime_credentials", lambda: {"api_key": "stored-login", "base_url": URL})
    runtime = rp.resolve_runtime_provider(requested="openai-codex", target_model=MODEL, explicit_base_url=URL)
    assert runtime["api_key"] == "stored-login"
    assert runtime.get("credential_pool") is None
