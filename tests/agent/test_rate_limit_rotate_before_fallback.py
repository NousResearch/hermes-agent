"""A 429 rotates the credential pool before ``fallback_providers`` when an entry can serve the model (#120216).

Anthropic records a 429 as a cooldown on the requested model only, so an entry often carries a cooldown
for some OTHER Claude model while it stays healthy for this one. The eager-fallback hinge asked the pool
"anything available?" without naming the model, counted every such entry as unavailable and switched the
turn to the fallback provider while a pooled credential sat idle.

Real ``AIAgent.run_conversation``, a real ``CredentialPool`` and real ``anthropic`` 429 errors; only the
wire call is replaced.
"""
from __future__ import annotations

import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import anthropic
import httpx
import pytest

from agent.credential_pool import CredentialPool, PooledCredential
from run_agent import AIAgent

_MODEL = "claude-opus-5-5"
_MSG = "This request would exceed your account's rate limit. Please try again later."


def _entry(entry_id: str, priority: int, cooldowns: dict) -> PooledCredential:
    entry = PooledCredential.from_dict("anthropic", {
        "id": entry_id, "label": entry_id, "auth_type": "oauth", "priority": priority,
        "access_token": f"sk-ant-oat01-{entry_id}", "refresh_token": f"rt-{entry_id}",
        "base_url": "https://api.anthropic.com", "source": "manual",
        "expires_at_ms": int((time.time() + 30 * 86400) * 1000),
    })
    entry.model_cooldowns = dict(cooldowns)
    return entry


def _429() -> anthropic.RateLimitError:
    body = {"type": "error", "error": {"type": "rate_limit_error", "message": _MSG}}
    response = httpx.Response(429, request=httpx.Request("POST", "https://api.anthropic.com/v1/messages"), json=body)
    return anthropic.RateLimitError(f"Error code: 429 - {body}", response=response, body=body)


def _run(sibling_cooldowns: dict) -> list:
    """Three Anthropic OAuth entries; the first answers 429, the rest would answer. Returns the calls."""
    bench = time.time() + 3600
    pool = CredentialPool(provider="anthropic", entries=[
        _entry("main", 0, {"claude-haiku-4-5": bench}),
        _entry("second", 1, {m: bench for m in sibling_cooldowns}),
        _entry("third", 2, {m: bench for m in sibling_cooldowns}),
    ])
    first = pool.select(model=_MODEL)
    with patch("model_tools.get_tool_definitions", return_value=[]), \
            patch("model_tools.check_toolset_requirements", return_value={}):
        agent = AIAgent(
            api_key=first.runtime_api_key, base_url="https://api.anthropic.com", provider="anthropic",
            api_mode="anthropic_messages", model=_MODEL, quiet_mode=True, skip_context_files=True,
            skip_memory=True, credential_pool=pool,
            fallback_model=[{"provider": "openrouter", "model": "z-ai/glm-5.3-flash",
                             "base_url": "https://openrouter.ai/api/v1", "api_mode": "chat_completions"}],
        )
    calls = []

    def fake_call(api_kwargs):
        calls.append((agent.provider, agent.api_key if agent.provider == "anthropic" else None))
        if agent.provider == "anthropic" and agent.api_key == "sk-ant-oat01-main":
            raise _429()
        if agent.provider == "anthropic":
            return SimpleNamespace(
                id="msg_1", type="message", role="assistant", model=_MODEL, stop_reason="end_turn",
                content=[SimpleNamespace(type="text", text="pool")],
                usage=SimpleNamespace(input_tokens=1, output_tokens=1, cache_read_input_tokens=0,
                                      cache_creation_input_tokens=0))
        message = SimpleNamespace(content="fallback", tool_calls=None, reasoning=None, reasoning_content=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")],
                               model="z-ai/glm-5.3-flash", usage=None)

    fallback_client = MagicMock(api_key="or-key", base_url="https://openrouter.ai/api/v1",
                                _custom_headers=None, default_headers=None)
    with patch.object(agent, "_interruptible_api_call", side_effect=fake_call), \
            patch.object(agent, "_interruptible_streaming_api_call", side_effect=lambda kw, **_: fake_call(kw)), \
            patch.object(agent, "_persist_session"), patch.object(agent, "_save_trajectory"), \
            patch.object(agent, "_cleanup_task_resources"), patch("time.sleep"), \
            patch("agent.auxiliary_client.resolve_provider_client", return_value=(fallback_client, "z-ai/glm-5.3-flash")), \
            patch("hermes_cli.model_normalize.normalize_model_for_provider", side_effect=lambda m, p: m), \
            patch("agent.model_metadata.get_model_context_length", return_value=200000):
        agent.run_conversation("hello")
    return calls


@pytest.mark.parametrize("sibling_cooldowns, served_by", [
    # Cooling only for another model: the next entry serves this one, no fallback.
    (["claude-haiku-4-5"], ("anthropic", "sk-ant-oat01-second")),
    # Every sibling cooling for THIS model: nothing to rotate to, the fallback still takes over.
    ([_MODEL], ("openrouter", None)),
])
def test_429_rotates_to_an_entry_that_can_serve_the_model_before_falling_back(sibling_cooldowns, served_by):
    calls = _run(sibling_cooldowns)

    assert calls[0] == ("anthropic", "sk-ant-oat01-main")
    assert calls[-1] == served_by
