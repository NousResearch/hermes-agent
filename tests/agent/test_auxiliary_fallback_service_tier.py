"""Per-rung tier policy through the auxiliary task and main fallback walkers."""

from copy import deepcopy
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

from agent import auxiliary_client as aux


@pytest.mark.parametrize("task_chain", [True, False])
@pytest.mark.parametrize("async_mode", [True, False])
@pytest.mark.parametrize("policy", [" NORMAL ", None])
def test_fallback_plan_and_refresh_filter_only_the_selected_destination(
    tmp_path, monkeypatch, task_chain, async_mode, policy,
):
    import json

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    endpoint = "https://backup.example.test/v1"
    entry = {"provider": "custom", "model": "backup", "api_mode": "chat_completions",
             "base_url": endpoint, "service_tier_override": policy}
    config: dict = {"custom_providers": [{"name": "fixture", "model": "backup", "base_url": endpoint,
                                    "extra_body": {"service_tier": "priority", "marker": "from-provider"}}]}
    if task_chain:
        config["auxiliary"] = {"title": {"fallback_chain": [entry]}}
    else:
        config["fallback_providers"] = [entry]
    (tmp_path / "config.yaml").write_text(json.dumps(config), encoding="utf-8")
    client = SimpleNamespace(base_url=endpoint, api_key="fixture-key")
    body = {"speed": "fast", "store": False}
    before = deepcopy(body)
    with patch.object(aux, "resolve_provider_client", return_value=(client, "backup")):
        if task_chain:
            chosen, model, label = aux._try_configured_fallback_chain("title", "openai")
        else:
            chosen, model, label = aux._try_main_fallback_chain("title", "openai", reason="quota")
    assert chosen is client
    _, wire, rebuild = aux._plan_fallback_candidate(
        client, model, label, task="title", effective_timeout=30, apply_fast_lane=not async_mode,
        messages=[{"role": "user", "content": "fixture"}], temperature=None, max_tokens=None,
        tools=None, effective_extra_body=body, reasoning_config=None)
    _, retry = rebuild("custom", SimpleNamespace(base_url=endpoint), model)
    for request in (wire, retry):
        extra = request["extra_body"]
        assert extra["marker"] == "from-provider" and extra["store"] is False
        assert (extra.get("speed"), extra.get("service_tier")) == (
            (None, None) if policy else ("fast", "priority"))
    assert body == before


@pytest.mark.parametrize("async_mode", [True, False])
@pytest.mark.parametrize("policy", ["normal", None])
def test_aux_first_call_and_same_provider_refresh_use_only_the_resolved_policy(async_mode, policy):
    body = {"service_tier": "priority", "speed": "fast", "marker": "keep"}
    endpoint = "https://backup.example.test/v1"
    entry = {"provider": "custom", "model": "backup", "api_mode": "chat_completions",
             "base_url": endpoint, "service_tier_override": policy}
    sync_client = SimpleNamespace(base_url=endpoint, api_key="fixture-key")
    other = SimpleNamespace(base_url=endpoint, api_key="fixture-key")
    request: dict[str, Any] = dict(
        task="title", main_runtime={}, messages=[{"role": "user", "content": "fixture"}],
        temperature=None, max_tokens=None, tools=None, reasoning_config=None, async_mode=async_mode)
    with (patch.object(aux, "_get_cached_client", return_value=(None, None)),
          patch.object(aux, "_get_auxiliary_task_config", return_value={"fallback_chain": [entry]}),
          patch.object(aux, "resolve_provider_client", return_value=(sync_client, "backup")),
          patch.object(aux, "_to_async_client", return_value=(other, "backup"))):
        planned = aux._prepare_aux_request(**request, provider="anthropic", model="primary", base_url=None,
                                           api_key=None, timeout=30, extra_body=body, extra_headers=None,
                                           api_mode=None, route_info=None)
    step = aux._LadderStep("retry_same_provider", (planned.resolved_provider, "backup", ()))
    _, _, retry_args = aux._ladder_step_call(step, planned, request, {})
    fresh = SimpleNamespace(base_url=endpoint, api_key="refreshed-fixture-key")
    with patch.object(aux, "_get_cached_client", return_value=(fresh, "backup")):
        _, retry, _ = aux._prepare_same_provider_retry(
            **retry_args, resolved_base_url=endpoint, resolved_api_key=None, resolved_api_mode="chat_completions",
            final_model="backup", effective_timeout=30, effective_extra_body=body)
    assert not hasattr(fresh, "_hermes_fallback_destination")
    for wire in (planned.kwargs, retry):
        assert wire["extra_body"] == ({"marker": "keep"} if policy else body)
    assert body["service_tier"] == "priority" and body["speed"] == "fast"


@pytest.mark.asyncio
@pytest.mark.parametrize("policy", ["normal", None])
async def test_async_auto_quota_recovery_keeps_main_fallback_policy(policy):
    """The main walker returns a plain provider label. Exercise the real async SDK rebuild."""
    import json

    import httpx
    from openai import AsyncOpenAI

    entry = {"provider": "custom", "model": "backup", "base_url": "https://backup.test/v1",
             "api_mode": "chat_completions", "service_tier_override": policy}
    body = {"speed": "fast", "service_tier": "priority", "marker": "keep"}
    sent = []

    def respond(request):
        sent.append((request.url.host, request.headers["authorization"], json.loads(request.content)))
        if request.url.host == "primary.test":
            return httpx.Response(429, json={"error": {"message": "Weekly usage limit reached",
                                                       "type": "usage_limit_reached", "code": "rate_limit_exceeded"}})
        return httpx.Response(200, json={"model": "backup", "choices": [
            {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        primary = AsyncOpenAI(base_url="https://primary.test/v1", api_key="fixture-primary", http_client=http, max_retries=0)
        backup = SimpleNamespace(base_url=entry["base_url"], api_key="fixture-backup")
        with (patch("hermes_cli.config.load_config_readonly", return_value={"fallback_providers": [entry]}),
              patch.object(aux, "_aux_unhealthy_until", {}),
              patch.object(aux, "_get_cached_client", return_value=(primary, "first")),
              patch.object(aux, "resolve_provider_client", return_value=(backup, "backup")),
              patch.object(aux, "_openai_http_client_kwargs", return_value={"http_client": http})):
            await aux.async_call_llm(task="title_generation", provider="auto", extra_body=body,
                                     messages=[{"role": "user", "content": "fixture"}])
    assert [(host, key, wire["model"]) for host, key, wire in sent] == [
        ("primary.test", "Bearer fixture-primary", "first"), ("backup.test", "Bearer fixture-backup", "backup")]
    assert sent[0][2]["service_tier"] == "priority" and sent[0][2]["speed"] == "fast"
    assert sent[1][2]["marker"] == "keep"
    assert {k: sent[1][2][k] for k in ("service_tier", "speed") if k in sent[1][2]} == (
        {} if policy else {"service_tier": "priority", "speed": "fast"})
