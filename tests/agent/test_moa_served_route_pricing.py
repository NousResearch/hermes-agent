"""A MoA aggregator reply is priced on the route that really served it: a paid OpenRouter fallback behind a
subscription Codex slot is charged, the reverse is not, and a request with no route resolved of its own never
reuses the previous request's served route."""

from __future__ import annotations

import time
import uuid
from types import SimpleNamespace

import pytest

from agent import auxiliary_client as aux
from agent import model_metadata, moa_loop

_CODEX = {"provider": "openai-codex", "model": "gpt-5.4", "base_url": "https://chatgpt.com/backend-api/codex",
          "api_mode": "codex_responses"}
_OPENROUTER = {"provider": "openrouter", "model": "openai/gpt-5.4", "base_url": "https://openrouter.ai/api/v1",
               "api_mode": "chat_completions"}
# 1M prompt at $2/M + 100k completion at $10/M.
_PAID = 3.0


class _Down(RuntimeError):
    pass


def _usage():
    return SimpleNamespace(prompt_tokens=1_000_000, completion_tokens=100_000, total_tokens=1_100_000,
                           prompt_tokens_details=None, completion_tokens_details=None)


def _configured_fails_then(configured, served):
    """``call_llm`` double whose attempts run through the real relay funnel: the configured route refuses,
    the fallback answers."""
    def call_llm(*, task, messages, **_kw):
        with aux._relay_aux_call_scope((task,), {}):
            try:
                def refuse(_request):
                    raise _Down("429")
                aux._relay_sync_completion(SimpleNamespace(base_url=configured["base_url"]),
                                           {"model": configured["model"], "messages": messages},
                                           provider=configured["provider"], api_mode=configured["api_mode"],
                                           create=refuse)
            except _Down:
                pass
            return aux._relay_sync_completion(
                SimpleNamespace(base_url=served["base_url"]), {"model": served["model"], "messages": messages},
                provider=served["provider"], api_mode=served["api_mode"],
                create=lambda _request: SimpleNamespace(model=served["model"], usage=_usage(), choices=[
                    SimpleNamespace(message=SimpleNamespace(content="done", role="assistant"), finish_reason="stop")]))
    return call_llm


@pytest.fixture
def moa_agent(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(model_metadata, "_model_metadata_cache",
                        {"openai/gpt-5.4": {"pricing": {"prompt": "0.000002", "completion": "0.00001"}}})
    monkeypatch.setattr(model_metadata, "_model_metadata_cache_time", time.time())
    from run_agent import AIAgent

    agent = AIAgent(api_key="k", base_url="https://inference-api.nousresearch.com/v1", provider="nous",
                    api_mode="chat_completions", model="x", session_id=f"moa-served-{uuid.uuid4().hex}",
                    platform="cli", quiet_mode=True, skip_context_files=True, skip_memory=True,
                    save_trajectories=False, enabled_toolsets=["file"])
    agent.model, agent.provider, agent.api_mode, agent.base_url = "default", "moa", "chat_completions", "moa://local"
    agent.client = moa_loop.MoAClient("default", agent=agent)
    agent.client.chat.completions._pending_trace = None
    return agent


def _turn(agent, *, send: bool):
    from agent.turn_usage import record_response_usage
    from agent.where_ran import begin_dispatch

    facade = agent.client.chat.completions
    begin_dispatch(agent)
    response = facade._call_prepared_aggregator(
        {"guidance": None, "aggregator": dict(facade.last_aggregator_slot), "aggregator_temperature": None,
         "messages": [{"role": "user", "content": "q"}]}, {"tools": None},
    ) if send else SimpleNamespace(usage=_usage())
    before = agent.session_estimated_cost_usd
    record_response_usage(agent, response, messages=[{"role": "user", "content": "q"}], api_call_count=1,
                          api_duration=0.1, compression_attempts=0, max_compression_attempts=3)
    return agent.session_cost_status, round(agent.session_estimated_cost_usd - before, 6)


@pytest.mark.parametrize(("configured", "served", "served_bill", "slot_bill"), [
    (_CODEX, _OPENROUTER, ("estimated", _PAID), ("included", 0.0)),
    (_OPENROUTER, _CODEX, ("included", 0.0), ("estimated", _PAID)),
], ids=["codex-slot-served-by-openrouter", "openrouter-slot-served-by-codex"])
def test_aggregator_reply_is_priced_on_the_served_route_of_its_own_dispatch(
        moa_agent, monkeypatch, configured, served, served_bill, slot_bill):
    monkeypatch.setattr(moa_loop, "call_llm", _configured_fails_then(configured, served))
    monkeypatch.setattr(moa_loop, "_slot_runtime", lambda slot: dict(configured))
    moa_agent.client.chat.completions.last_aggregator_slot = {k: configured[k] for k in ("provider", "model")}

    assert _turn(moa_agent, send=True) == served_bill
    assert moa_agent.session_input_tokens == 1_000_000  # the facade's chat-shaped usage, on either route
    # The next request resolved no route of its own: the configured slot prices it, never the old fallback.
    assert _turn(moa_agent, send=False) == slot_bill
