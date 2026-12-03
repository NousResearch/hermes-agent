"""A prompt-cache keep-alive goes out on the credential a request sent now would carry.

The warmer arms on the agent's client of the moment and fires minutes to an hour later. Credentials
rotate in between (Anthropic OAuth tokens about every 8 h, a pool row renewed by another process, Nous
agent keys hourly), so replaying the armed client sends a revoked token: the keep-alive 401s and
warming stops for the session (#159767). Real agent credential code and the real Anthropic SDK; only
the wire (``httpx.Client.send``) and the OAuth refresh POST are stand-ins.
"""

import json
import os
import time
from pathlib import Path

import httpx
import pytest

from agent import anthropic_adapter, anthropic_credentials
from agent.credential_pool import PooledCredential, load_pool
from agent.prompt_cache_lifecycle.warmer import PromptCacheWarmer, _Budget, _Run
from run_agent import AIAgent

ARMED = "sk-ant-oat01-armed-test-only"
RENEWED = "sk-ant-oat01-renewed-test-only"
_BASE = "https://api.anthropic.com"
_REQUEST = {"model": "claude-test", "max_tokens": 64, "system": [
    {"type": "text", "text": "STABLE PREFIX", "cache_control": {"type": "ephemeral", "ttl": "1h"}}],
    "messages": [{"role": "user", "content": "hi"}]}


@pytest.fixture
def wire(monkeypatch):
    """Anthropic's answer to each bearer: ``accepted`` serves, anything else is a revoked OAuth token."""
    sent, accepted = [], set()

    def send(client, request, **kwargs):
        sent.append(request)
        if request.headers.get("Authorization", "").removeprefix("Bearer ") not in accepted:
            return httpx.Response(401, request=request, json={"type": "error", "error": {
                "type": "authentication_error", "message": "OAuth access token has been revoked."}})
        return httpx.Response(200, request=request, json={
            "id": "msg_warm", "type": "message", "role": "assistant", "model": "claude-test",
            "content": [{"type": "text", "text": "."}], "stop_reason": "max_tokens", "stop_sequence": None,
            "usage": {"input_tokens": 3, "output_tokens": 1, "cache_read_input_tokens": 5000}})

    monkeypatch.setattr(httpx.Client, "send", send)
    return sent, accepted


def _agent(*, pool=None):
    agent = AIAgent.__new__(AIAgent)
    agent.provider, agent.model, agent.api_mode = "anthropic", "claude-test", "anthropic_messages"
    agent.base_url = agent._anthropic_base_url = _BASE
    agent.api_key = agent._anthropic_api_key = ARMED
    agent._credential_pool = pool
    agent._credential_pool_entry_id = "bound" if pool is not None else None
    agent._oauth_1m_beta_disabled = False
    agent._anthropic_client = anthropic_adapter.build_anthropic_client(ARMED, _BASE)
    return agent


def _armed_run(agent) -> _Run:
    return _Run(
        api_kwargs=dict(_REQUEST), client=agent._anthropic_client, model=agent.model, cached_tokens=5000,
        uncached_tokens=3, ttl_s=3600.0, deadline_at=time.time() + 600, is_current=lambda: True,
        api_mode="anthropic_messages", witness=None, budget=_Budget(turn=1), idle_ok=True,
        billing={"session_id": None, "source": "cli", "provider": "anthropic", "base_url": _BASE,
                 "model": agent.model, "api_mode": "anthropic_messages", "api_key": ARMED, "reset_epoch": 0},
    )


@pytest.fixture
def bound_pool(tmp_path, monkeypatch):
    """One OAuth pool row the agent is bound to (the reporter's two-login pool, reduced to its bound row)."""
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    home = Path(os.environ["HERMES_HOME"])
    (home / "config.yaml").write_text("model:\n  provider: anthropic\n", encoding="utf-8")
    row = PooledCredential(
        provider="anthropic", id="bound", label="bound", auth_type="oauth", priority=0, source="manual:hermes_pkce",
        access_token=ARMED, refresh_token="fake-refresh", expires_at_ms=int((time.time() + 8 * 3600) * 1000),
        base_url=_BASE)
    (home / "auth.json").write_text(json.dumps({
        "credential_pool": {"anthropic": [row.to_dict()]}, "suppressed_sources": {"anthropic": ["claude_code"]},
    }), encoding="utf-8")
    monkeypatch.setattr(anthropic_credentials, "refresh_anthropic_oauth_pure",
                        lambda *a, **k: pytest.fail("a fresh row must not be renewed by POST"))
    return home, load_pool("anthropic")


def test_keepalive_after_a_pool_row_renewal_sends_the_renewed_token_and_the_same_bytes(wire, bound_pool):
    """The reporter's case: another process renewed the bound OAuth row while the chat idled, which
    revoked the armed token. The keep-alive must carry the renewed token, change nothing else on the
    wire, and leave the agent on the renewed credential."""
    sent, accepted = wire
    home, pool = bound_pool
    agent = _agent(pool=pool)
    warmer = PromptCacheWarmer(agent)
    run = _armed_run(agent)
    accepted.add(ARMED)
    warmer._send(run)  # the keep-alive while the armed token was live
    store = json.loads((home / "auth.json").read_text(encoding="utf-8-sig"))
    store["credential_pool"]["anthropic"][0].update(access_token=RENEWED, refresh_token="fake-refresh-next")
    (home / "auth.json").write_text(json.dumps(store), encoding="utf-8")
    accepted.clear()
    accepted.add(RENEWED)

    reply = warmer._send(run)

    assert reply.usage.cache_read_input_tokens == 5000
    before, after = sent
    assert after.headers["Authorization"] == f"Bearer {RENEWED}"
    assert after.content == before.content  # byte-identical body: the cache key is untouched
    assert ({k: v for k, v in after.headers.items() if k != "authorization"}
            == {k: v for k, v in before.headers.items() if k != "authorization"})
    assert agent._anthropic_api_key == run.billing["api_key"] == RENEWED and run.client is agent._anthropic_client


@pytest.mark.parametrize("renewed_works", [True, False])
def test_a_401_gets_the_loops_one_refresh_and_exactly_one_resend(wire, monkeypatch, renewed_works):
    """A token revoked before its local expiry: the pre-request step finds nothing newer, the 401 gets the
    turn loop's one forced refresh, and the keep-alive is resent once on the renewed token, never again."""
    sent, accepted = wire
    if renewed_works:
        accepted.add(RENEWED)
    monkeypatch.setattr(anthropic_credentials, "resolve_anthropic_token", lambda **_: ARMED)
    refreshed = []
    monkeypatch.setattr(anthropic_credentials, "refresh_anthropic_token_for_failed_key",
                        lambda failed: refreshed.append(failed) or RENEWED)
    agent = _agent()
    run = _armed_run(agent)

    if renewed_works:
        assert PromptCacheWarmer(agent)._send(run).usage.cache_read_input_tokens == 5000
    else:
        with pytest.raises(Exception, match="revoked"):
            PromptCacheWarmer(agent)._send(run)
    assert [r.headers["Authorization"] for r in sent] == [f"Bearer {ARMED}", f"Bearer {RENEWED}"]
    assert refreshed == [ARMED] and sent[0].content == sent[1].content
    assert agent._anthropic_api_key == RENEWED

