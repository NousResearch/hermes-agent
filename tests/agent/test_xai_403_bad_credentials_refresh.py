"""xAI reports a stale OAuth access token as HTTP 403 ``unauthenticated:bad-credentials``
(not 401), and a long-lived agent often holds a bearer a sibling process has since rotated
for the SAME account. The turn must refresh once onto the store's token and finish
(#82052, #108122); other 403s and a different account's token must not be adopted.
"""
import base64
import json
import time
from types import SimpleNamespace

import pytest

import run_agent

_BAD_CREDENTIALS = (
    'HTTP 403: {"code":"unauthenticated:bad-credentials",'
    '"error":"The OAuth2 access token could not be validated."}'
)


class _Http403(Exception):
    status_code = 403


def _jwt(sub: str, exp_offset: float) -> str:
    def seg(obj):
        return base64.urlsafe_b64encode(json.dumps(obj).encode()).decode().rstrip("=")
    return f"{seg({'alg': 'none'})}.{seg({'sub': sub, 'exp': int(time.time() + exp_offset)})}.sig"


@pytest.fixture(autouse=True)
def _no_backoff(monkeypatch):
    monkeypatch.setattr("agent.retry_utils.jittered_backoff", lambda *a, **k: 0.0)
    monkeypatch.setattr(time, "sleep", lambda *_a, **_k: None)


def _run_turn(monkeypatch, *, first_error: str, singleton_token: str):
    monkeypatch.setattr("tools.schemas.get_tool_definitions", lambda **kwargs: [])
    monkeypatch.setattr("tools.schemas.check_toolset_requirements", dict)
    stale = _jwt("acct-1", -3600)
    agent = run_agent.AIAgent(
        model="grok-4.5", provider="xai-oauth", api_mode="codex_responses",
        base_url="https://api.x.ai/v1", api_key=stale, quiet_mode=True, max_iterations=4,
        skip_context_files=True, skip_memory=True,
    )
    agent._cleanup_task_resources = lambda task_id: None
    agent._persist_session = lambda messages, history=None: None
    agent._save_trajectory = lambda messages, user_message, completed: None
    store = {"api_key": singleton_token, "base_url": "https://api.x.ai/v1"}
    monkeypatch.setattr("hermes_cli.auth.resolve_xai_oauth_runtime_credentials", lambda **kw: dict(store))
    sent = []

    def _api_call(api_kwargs):
        sent.append(agent.api_key)
        if agent.api_key == stale:
            raise _Http403(first_error)
        return SimpleNamespace(
            output=[SimpleNamespace(type="message", content=[SimpleNamespace(type="output_text", text="OK")])],
            usage=SimpleNamespace(input_tokens=5, output_tokens=3, total_tokens=8),
            status="completed", model="grok-4.5",
        )

    monkeypatch.setattr(agent, "_interruptible_api_call", _api_call)
    return agent, stale, sent, agent.run_conversation("Say OK")


def test_stale_403_adopts_same_account_rotated_token_and_finishes(monkeypatch):
    fresh = _jwt("acct-1", 3600)
    _agent, stale, sent, result = _run_turn(monkeypatch, first_error=_BAD_CREDENTIALS, singleton_token=fresh)
    assert sent == [stale, fresh]
    assert result["completed"] is True and result["final_response"] == "OK"


@pytest.mark.parametrize("first_error, singleton_sub", [
    ('HTTP 403: {"error":"forbidden by policy"}', "acct-1"),
    ('HTTP 403: {"code":"personal-team-blocked:spending-limit","error":"spending limit"}', "acct-1"),
    (_BAD_CREDENTIALS, "acct-2"),
])
def test_other_403s_and_other_accounts_keep_the_old_bearer(monkeypatch, first_error, singleton_sub):
    agent, stale, sent, result = _run_turn(
        monkeypatch, first_error=first_error, singleton_token=_jwt(singleton_sub, 3600),
    )
    assert set(sent) == {stale}
    assert agent.api_key == stale
    assert result.get("completed") is not True
