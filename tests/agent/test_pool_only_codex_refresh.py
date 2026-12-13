"""A cached Codex client and a peer share a manual login but no singleton."""
import base64
import json
import time
from dataclasses import replace

import pytest

from agent.agent_runtime_helpers import recover_with_credential_pool
from agent.credential_pool import (
    AUTH_TYPE_OAUTH, STATUS_DEAD, STATUS_EXHAUSTED, PooledCredential, load_pool,
)
from hermes_cli.auth import read_credential_pool, write_credential_pool

PROVIDER = "openai-codex"
URL = "https://chatgpt.com/backend-api/codex"


def token(version, *, account="acct", sub="user", ttl=3600):
    claims = {"sub": sub, "exp": int(time.time()) + ttl, "jti": version,
              "https://api.openai.com/auth": {"chatgpt_account_id": account}}
    payload = base64.urlsafe_b64encode(json.dumps(claims).encode()).decode().rstrip("=")
    return f"e30.{payload}.sig"


def save(*rows):
    write_credential_pool(PROVIDER, [row.to_dict() for row in rows])


@pytest.fixture
def login(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    row = PooledCredential(provider=PROVIDER, id="a", label="a", auth_type=AUTH_TYPE_OAUTH,
                           priority=0, source="manual:device_code", access_token=token(1),
                           refresh_token="grant-1", base_url=URL)
    save(row)
    pool = load_pool(PROVIDER)
    posts = []
    mint = {"access_token": token(3), "refresh_token": "grant-3"}

    def refresh(access_token, refresh_token, **kwargs):
        posts.append(refresh_token)
        return mint

    monkeypatch.setattr("hermes_cli.auth.refresh_codex_oauth_pure", refresh)
    from run_agent import AIAgent

    monkeypatch.setattr("tools.schemas.get_tool_definitions", lambda *a, **kw: [])
    agent = AIAgent(provider=PROVIDER, api_mode="codex_responses", base_url=URL,
                    model="gpt-5.4", api_key=row.access_token, credential_pool=pool,
                    skip_context_files=True, skip_memory=True, quiet_mode=True)
    assert agent._credential_pool_entry_id == row.id
    return agent, row, posts, mint


def recover(agent):
    return recover_with_credential_pool(agent, status_code=401, has_retried_429=False)[0]


@pytest.mark.parametrize("lane", ["client", "pool", "capped"])
def test_same_owner_rotation_needs_no_post(login, lane):
    agent, row, posts, _ = login
    peer = replace(row, access_token=token(2), refresh_token="grant-2")
    save(peer)
    if lane == "client":
        assert agent._try_refresh_codex_client_credentials(force=True)
    elif lane == "pool":
        assert recover(agent)
    else:
        got = agent._credential_pool.try_refresh_matching(credential_id=row.id, allow_post=False)
        assert got and got.access_token == peer.access_token
        assert not posts
        return
    assert agent.api_key == peer.access_token and not posts


@pytest.mark.parametrize("change", [
    {"id": "b"}, {"access_token": token(2, sub="other")}, {"access_token": token(2, account="other")},
    {"access_token": token(2, sub=None)}, {"access_token": token(2, account=None)},
    {"last_status": STATUS_DEAD}, {"last_status": STATUS_EXHAUSTED, "last_error_reset_at": time.time() + 600},
    {"last_status": STATUS_DEAD, "access_token": token(2)},
    {"last_status": STATUS_EXHAUSTED, "last_error_reset_at": time.time() + 600, "access_token": token(2)},
])
def test_unavailable_or_replaced_login_is_not_recovered(login, change):
    agent, row, posts, _ = login
    if "id" in change:
        write_credential_pool(PROVIDER, [replace(row, **change).to_dict()], removed_ids=[row.id])
        assert [r["id"] for r in read_credential_pool(PROVIDER)] == ["b"]
    else:
        save(replace(row, **change))
    assert not recover(agent)
    assert agent.api_key == row.access_token and not posts


@pytest.mark.parametrize("peer_token", ["", token(2, ttl=-60)])
@pytest.mark.parametrize("claims", [{}, {"sub": "other"}, {"account": "other"}, {"sub": None}])
def test_refresh_checks_owner_before_commit(login, peer_token, claims):
    agent, row, posts, mint = login
    save(replace(row, access_token=peer_token, refresh_token="grant-2"))
    mint["access_token"] = token(3, **claims)
    assert recover(agent) is (not claims)
    saved, = read_credential_pool(PROVIDER)
    if claims:
        assert agent.api_key == row.access_token
        assert saved["last_status"] == STATUS_DEAD
        assert saved.get("access_token") != mint["access_token"]
        assert not load_pool(PROVIDER).try_refresh_matching(credential_id=row.id)
    else:
        assert agent.api_key == saved["access_token"] == mint["access_token"]
    assert posts == ["grant-2"]


def test_elapsed_cooldown_does_not_block_a_peer_rotation(login):
    agent, row, posts, _ = login
    peer = replace(row, access_token=token(2), refresh_token="grant-2",
                   last_status=STATUS_EXHAUSTED, last_error_reset_at=time.time() - 10)
    save(peer)
    assert recover(agent)
    assert agent.api_key == peer.access_token and not posts


def test_removed_while_refreshing_does_not_rebind_the_client(login, monkeypatch):
    agent, row, posts, mint = login
    save(replace(row, access_token="", refresh_token="grant-2"))

    def remove_during_exchange(access_token, refresh_token, **kwargs):
        posts.append(refresh_token)
        write_credential_pool(PROVIDER, [], removed_ids=[row.id])
        return mint

    monkeypatch.setattr("hermes_cli.auth.refresh_codex_oauth_pure", remove_during_exchange)
    assert not recover(agent)
    assert agent.api_key == row.access_token and posts == ["grant-2"]
    assert not read_credential_pool(PROVIDER)
