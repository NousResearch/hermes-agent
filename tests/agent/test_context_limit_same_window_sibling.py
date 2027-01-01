"""``model.context_length`` holds for a sibling model the provider gives the same window (#174910).

The limit belongs to the configured default model. A chat on another model of the same provider used to
lose it even when both models have one window. It must still never reach a model with another window, a
model with a limit of its own, or another route. The idle meter, the running agent (whose compressor
decides when to compact) and the gateway's own resolver must all answer with one number.
"""

import json
from types import SimpleNamespace

import httpx
import pytest
import requests

XAI = "https://api.x.ai/v1"
PROXY = "http://127.0.0.1:9/v1"


def _xai(default, pin, **extra):
    return {"model": {"default": default, "provider": "xai", "base_url": XAI, "context_length": pin}, **extra}


CASES = {
    "default-model": (_xai("grok-4.6", 128_000), "grok-4.6", "xai", XAI, 128_000),
    "sibling-same-window": (_xai("grok-4.6", 128_000), "grok-4.7", "xai", XAI, 128_000),
    "sibling-larger-window": (_xai("grok-4.6", 128_000), "grok-4.20", "xai", XAI, 1_000_000),
    "small-model-after-large-limit": (_xai("grok-4.20", 900_000), "grok-3", "xai", XAI, 131_072),
    "limit-above-the-shared-window": (_xai("grok-4.6", 900_000), "grok-4.7", "xai", XAI, 500_000),
    "sibling-with-its-own-limit": (
        _xai("grok-4.6", 128_000, model_overrides={"xai": {"grok-4.7": {"context_window": 300_000}}}),
        "grok-4.7", "xai", XAI, 300_000),
    "other-provider": (_xai("grok-4.6", 128_000), "x-ai/grok-4.7", "openrouter", "https://openrouter.ai/api/v1", 500_000),
    "custom-provider-sibling-limit": (
        {"model": {"default": "grok-4.6", "provider": "custom:box", "base_url": PROXY, "context_length": 128_000},
         "custom_providers": [{"name": "box", "base_url": PROXY, "models": {
             "grok-4.6": {"context_length": 500_000}, "grok-4.7": {"context_length": 500_000}}}]},
        "grok-4.7", "custom:box", PROXY, 500_000),
}


@pytest.fixture
def no_network(monkeypatch, tmp_path):
    def refuse(*_args, **_kwargs):
        raise httpx.ConnectError("no network in this test")
    monkeypatch.setattr(httpx.Client, "send", refuse)
    monkeypatch.setattr(requests.Session, "request", lambda *_a, **_k: (_ for _ in ()).throw(requests.ConnectionError()))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr("gateway.run._hermes_home", tmp_path)
    return tmp_path


@pytest.mark.parametrize("config, model, provider, base_url, expected", CASES.values(), ids=CASES)
def test_the_meter_and_compaction_use_one_limit(no_network, config, model, provider, base_url, expected):
    from agent.agent_init import config_context_length_for_runtime
    from agent.compaction.context_compressor import ContextCompressor
    from gateway.run import _resolve_gateway_model_context
    from gateway.session_tui_reads import _idle_lookup
    from hermes_cli.config import load_config
    from hermes_cli.model_switch import resolve_display_context_length
    from persistence.workers.vocabulary import CONTEXT_ROUTE_MODEL_CONFIG_KEY
    from run_agent import AIAgent

    (no_network / "config.yaml").write_text(json.dumps(config), encoding="utf-8")
    agent = AIAgent(model=model, provider=provider, base_url=base_url, api_key="x", quiet_mode=True,
                    skip_context_files=True, skip_memory=True)
    compressor = agent.context_compressor
    assert isinstance(compressor, ContextCompressor)
    assert compressor.context_length == expected
    assert compressor.threshold_tokens <= expected

    # The same chat once its agent is gone: the meter reads the saved route.
    saved = load_config()
    saved["model"]["provider"] = provider
    ran = {"model": model, "provider": provider, "base_url": base_url}
    row = SimpleNamespace(model_config={CONTEXT_ROUTE_MODEL_CONFIG_KEY: ran})
    if provider == config["model"]["provider"]:
        assert _idle_lookup(saved, model, row) == expected

    route = {"provider": provider, "base_url": base_url, "api_key": "x"}
    assert _resolve_gateway_model_context(model, route).context_length == expected
    wanted = config["model"]
    assert resolve_display_context_length(
        model, provider, base_url=base_url, api_key="x", config_context_length=wanted["context_length"],
        configured_model=wanted["default"], configured_provider=wanted["provider"],
        configured_base_url=wanted["base_url"]) == expected

    # A config save in an open chat re-reads the limit by the same rule.
    limited = config_context_length_for_runtime(agent)
    assert limited is None or limited == expected


def test_a_live_switch_keeps_the_limit_only_while_the_window_is_the_same(no_network):
    from run_agent import AIAgent

    (no_network / "config.yaml").write_text(json.dumps(_xai("grok-4.6", 128_000)), encoding="utf-8")
    agent = AIAgent(model="grok-4.6", provider="xai", base_url=XAI, api_key="x", quiet_mode=True,
                    skip_context_files=True, skip_memory=True)
    seen = []
    for model in ("grok-4.7", "grok-4.20", "grok-4.6"):
        agent.switch_model(model, "xai", api_key="x", base_url=XAI)
        seen.append((agent.context_compressor.context_length, agent._config_context_length))
    assert seen == [(128_000, 128_000), (1_000_000, None), (128_000, 128_000)]
