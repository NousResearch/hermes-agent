"""A cached Codex agent must adopt a peer's rotation without changing principals."""
import base64
import json
import time

import httpx
import pytest
from openai import AuthenticationError

import run_agent
from hermes_cli import auth
from agent.credential_pool import load_pool
from agent.error_classifier import classify_api_error
from agent.turn_recovery import recover_after_classification
from agent.turn_retry_state import TurnRetryState

BASE = "https://chatgpt.com/backend-api/codex"


def _jwt(account="account", subject="user", *, expires):
    def segment(value):
        return base64.urlsafe_b64encode(json.dumps(value).encode()).rstrip(b"=").decode()
    return ".".join((segment({"alg": "none"}), segment({
        "sub": subject, "exp": int(expires),
        "https://api.openai.com/auth": {"chatgpt_account_id": account},
    }), "test-signature"))


@pytest.mark.parametrize("exp", [None, "invalid", float("nan"), float("inf"), True])
def test_peer_with_unprovable_expiry_is_not_adopted(tmp_path, monkeypatch, exp):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    old = _jwt(expires=time.time() - 60)
    payload = {"sub": "user", "https://api.openai.com/auth": {"chatgpt_account_id": "account"}}
    if exp is not None:
        payload["exp"] = exp
    segment = base64.urlsafe_b64encode(json.dumps(payload).encode()).rstrip(b"=").decode()
    peer = f"e30.{segment}.signature"
    _seed_store(tmp_path, peer)
    agent = _agent(old)
    before = (tmp_path / "auth.json").read_bytes()
    posts = []
    monkeypatch.setattr(auth, "refresh_codex_oauth_pure", lambda *a, **kw: posts.append(a))

    assert agent._try_refresh_codex_client_credentials(force=True) is False
    assert agent.api_key == old
    assert agent.client is None
    assert posts == []
    assert (tmp_path / "auth.json").read_bytes() == before


def _agent(token, base=BASE):
    agent = run_agent.AIAgent.__new__(run_agent.AIAgent)
    agent.provider = "openai-codex"
    agent.api_mode = "codex_responses"
    agent.api_key = token
    agent.base_url = base
    agent.model = "gpt-5-codex"
    agent.log_prefix = ""
    agent._client_kwargs = {"api_key": token, "base_url": base}
    agent.client = None
    agent._credential_pool = None
    agent._credential_pool_entry_id = None
    agent._buffer_vprint = lambda *a, **kw: None
    return agent


def _seed_store(home, token):
    # Seed the singleton's stable pool id before a peer/manual refresh replaces both tokens.
    (home / "auth.json").write_text(json.dumps({
        "version": 1,
        "providers": {"openai-codex": {"tokens": {
            "access_token": token, "refresh_token": "test-refresh"}}},
        "credential_pool": {"openai-codex": [{
            "id": "singleton", "source": "device_code", "auth_type": "oauth",
            "access_token": token, "refresh_token": "test-refresh", "priority": 0,
        }]},
    }))


def test_401_cached_agent_adopts_same_principal_peer_rotation(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    old = _jwt(expires=time.time() - 60)
    fresh = _jwt(expires=time.time() + 3600)
    _seed_store(tmp_path, old)
    agent = _agent(old)
    auth._save_codex_tokens({"access_token": fresh, "refresh_token": "test-rotated"})
    agent._credential_pool = load_pool("openai-codex")
    before = (tmp_path / "auth.json").read_bytes()
    posts = []
    monkeypatch.setattr(auth, "refresh_codex_oauth_pure", lambda *a, **kw: posts.append(a))
    response = httpx.Response(401, request=httpx.Request("POST", BASE + "/responses"))
    error = AuthenticationError("Provided authentication token is expired.", response=response,
                                body={"error": {"code": "token_expired"}})
    classified = classify_api_error(error, provider=agent.provider, model=agent.model)
    retry = TurnRetryState()
    try:
        recovered, _ = recover_after_classification(
            agent, error, classified, retry, status_code=401,
            error_context={"code": "token_expired"}, messages=[], api_messages=[],
        )
        assert recovered is True
        assert agent.api_key == fresh
        assert agent._client_kwargs["api_key"] == fresh
        assert agent.client.api_key == fresh
        assert posts == []  # a peer already redeemed the single-use refresh token
        assert (tmp_path / "auth.json").read_bytes() == before
        # The one-shot guard still bounds a persistent 401 after adoption.
        assert recover_after_classification(
            agent, error, classified, retry, status_code=401,
            error_context={"code": "token_expired"}, messages=[], api_messages=[],
        ) == (False, False)
    finally:
        if agent.client is not None:
            agent.client.close()


@pytest.mark.parametrize("account,subject,base,expired,opaque", [
    ("other-account", "user", BASE, False, False),
    ("account", "other-user", BASE, False, False),
    ("account", "user", "https://relay.example/codex", False, False),
    ("account", "user", BASE, True, False),
    ("account", "user", BASE, False, True),
])
def test_peer_adoption_fails_closed(tmp_path, monkeypatch, account, subject, base, expired, opaque):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    old = "opaque-explicit-token" if opaque else _jwt(expires=time.time() - 60)
    singleton = _jwt(account, subject, expires=time.time() + (-30 if expired else 3600))
    _seed_store(tmp_path, singleton)
    agent = _agent(old, base)
    before = (tmp_path / "auth.json").read_bytes()
    posts = []
    monkeypatch.setattr(auth, "refresh_codex_oauth_pure", lambda *a, **kw: posts.append(a))

    assert agent._try_refresh_codex_client_credentials(force=True) is False
    assert agent.api_key == old
    assert agent.client is None
    assert posts == []
    assert (tmp_path / "auth.json").read_bytes() == before


def test_matching_expired_singleton_still_refreshes_automatically(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    old = _jwt(expires=time.time() - 60)
    fresh = _jwt(expires=time.time() + 3600)
    _seed_store(tmp_path, old)
    agent = _agent(old)
    posts = []

    def mint(access_token, refresh_token, **kwargs):
        posts.append(refresh_token)
        return {"access_token": fresh, "refresh_token": "test-new-refresh"}

    monkeypatch.setattr(auth, "refresh_codex_oauth_pure", mint)
    try:
        assert agent._try_refresh_codex_client_credentials(force=True) is True
        assert posts == ["test-refresh"]
        assert agent.api_key == agent.client.api_key == fresh
        assert json.loads((tmp_path / "auth.json").read_text())["providers"]["openai-codex"]["tokens"]["access_token"] == fresh
    finally:
        if agent.client is not None:
            agent.client.close()
