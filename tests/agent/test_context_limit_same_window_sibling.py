"""``model.context_length`` holds for a sibling model the provider gives the same window (#174910).

The limit belongs to the configured default model. A chat on another model of the same provider used to
lose it even when both models have one window. It must still never reach a model with another window, a
model with a limit of its own, another route, or anything else the user configured. The idle meter, the
running agent (whose compressor decides when to compact), the gateway's own compaction and ``@`` references
must all answer with one number, also after a switch inside the chat.
"""

import asyncio
from dataclasses import asdict
import json
import os
import threading
from types import SimpleNamespace

import httpx
import pytest
import requests

XAI = "https://api.x.ai/v1"
PROXY = "http://127.0.0.1:9/v1"
CODEX = "https://chatgpt.com/backend-api/codex"


WORK = {"custom_providers": [{"name": "work", "base_url": XAI, "api_key": "x", "models": {"grok-4.6": {}, "grok-4.7": {}}}]}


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
    "built-in-provider-without-an-address": (
        {"model": {"default": "grok-4.6", "provider": "xai", "context_length": 128_000}}, "grok-4.7", "xai", XAI, 128_000),
    "named-provider-at-a-known-address": (
        {"model": {"default": "grok-4.6", "provider": "custom:work", "context_length": 128_000}, **WORK},
        "grok-4.7", "custom", XAI, 500_000),
    "custom-entry-at-the-built-in-address": (_xai("grok-4.6", 128_000, **WORK), "grok-4.7", "custom", XAI, 500_000),
    "default-with-its-own-window": (
        _xai("grok-4.6", 128_000, model_overrides={"xai": {"grok-4.6": {"context_window": 1_000_000}}}),
        "grok-4.20", "xai", XAI, 1_000_000),
    "only-the-family-is-known": (_xai("grok-3", 64_000), "grok-9-preview", "xai", XAI, 131_072),
    "chatgpt-sign-in": (
        {"model": {"default": "gpt-5.6-sol", "provider": "openai-codex", "base_url": CODEX, "context_length": 128_000}},
        "gpt-5.5", "openai-codex", CODEX, 272_000),
    "no-provider-configured": (
        {"model": {"default": "grok-4.6", "context_length": 128_000}},
        "x-ai/grok-4.7", "openrouter", "https://openrouter.ai/api/v1", 500_000),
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


def _gateway_turn(model, route):
    """A messaging chat whose ``/model`` picked *model*: its ``@`` budget, checked against its own compaction."""
    from agent.model_metadata import get_model_context_length
    from gateway.run import GatewayRunner

    runner = object.__new__(GatewayRunner)
    runner.config = SimpleNamespace(multiplex_profiles=False)
    runner._session_state("s").conversation.model_override = {"model": model, "api_mode": "chat_completions", **route}
    turn = asyncio.run(runner._hmwa_hygiene_settings(None, "s"))
    references = asyncio.run(runner._inbound_model_context_length(None, "s"))
    assert (turn.model, get_model_context_length(
        turn.model, base_url=turn.base_url, provider=turn.provider, api_key="x",
        config_context_length=turn.config_context_length)) == (model, references)
    return references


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
    ran = {"model": model, "provider": provider, "base_url": base_url}
    row = SimpleNamespace(model_config={CONTEXT_ROUTE_MODEL_CONFIG_KEY: ran})
    if "openrouter" not in base_url:
        assert _idle_lookup(load_config(), model, row) == expected

    route = {"provider": provider, "base_url": base_url, "api_key": "x"}
    assert _resolve_gateway_model_context(model, route).context_length == expected
    assert _gateway_turn(model, route) == expected
    wanted = {"provider": None, "base_url": None, **config["model"]}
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


def test_a_saved_nous_window_read_offline_does_not_count_as_known(no_network):
    from agent.agent_init import config_context_length_for_runtime
    from agent.model_metadata import save_context_length

    nous = "https://inference-api.nousresearch.com/v1"
    for model in ("anthropic/claude-opus-4-6", "qwen/qwen3.6-plus"):
        save_context_length(model, nous, 1_000_000)
    config = {"model": {"default": "claude-opus-4-6", "provider": "nous", "base_url": nous, "context_length": 500_000}}
    picked = SimpleNamespace(model="claude-opus-4-6", provider="nous", base_url=nous)
    assert config_context_length_for_runtime(picked, config) == 500_000
    picked.model = "qwen3.6-plus"
    assert config_context_length_for_runtime(picked, config) is None


@pytest.mark.parametrize("message", ["confirmation", "gateway", "tui", "cli"])
def test_every_model_message_quotes_the_limit_the_agent_gets(no_network, message):
    """The default is an alias, and the chat leaves a model the limit does not reach."""
    from gateway.run import GatewayRunner
    from hermes_cli import cli_model_switch_mixin, context_switch_guard
    from hermes_cli.model_switch import ModelSwitchResult
    from run_agent import AIAgent
    from tui_gateway import model_switch as tui

    config = {"model": {"default": "daily", "provider": "xai", "context_length": 128_000},
              "model_aliases": {"daily": {"model": "grok-4.6", "provider": "xai"}}}
    (no_network / "config.yaml").write_text(json.dumps(config), encoding="utf-8")
    agent = AIAgent(model="grok-4.20", provider="xai", base_url=XAI, api_key="x", quiet_mode=True,
                    skip_context_files=True, skip_memory=True)
    history = [{"role": ("user", "assistant")[i % 2], "content": "word " * 3_000} for i in range(30)]  # ~112,000 tokens
    result = ModelSwitchResult(success=True, new_model="grok-4.7", target_provider="xai", base_url=XAI, api_key="x")
    if message == "confirmation":
        ctx = SimpleNamespace(current_base_url=XAI, current_api_key="x", custom_provs=None, persist_global=False)
        text = asyncio.run(object.__new__(GatewayRunner)._model_switch_confirmation(
            result, ctx, one_turn=False, picker=False))
    elif message == "gateway":
        rows = [SimpleNamespace(as_openai_message=lambda row=row: row) for row in history]
        runner = SimpleNamespace(
            _agent_cache_lock=threading.Lock(), _agent_cache={"s": (agent,)},
            _session_db=SimpleNamespace(messages=SimpleNamespace(read_conversation=lambda _sid: rows)),
            session_store=SimpleNamespace(get_or_create_session=lambda _source: SimpleNamespace(session_id="sid")))
        context_switch_guard.enrich_model_switch_warnings_for_gateway(
            result, runner, session_key="s", source=None, load_gateway_config=lambda: config)
        text = result.warning_message
    elif message == "tui":
        tui._merge_preflight_warning(result, agent, {"history": history}, config, None)
        text = result.warning_message
    else:
        cli_model_switch_mixin._merge_preflight_warning(
            SimpleNamespace(agent=agent, conversation_history=history), result, None)
        text = result.warning_message
    agent.switch_model("grok-4.7", "xai", api_key="x", base_url=XAI)
    assert agent.context_compressor.context_length == 128_000
    assert "128,000" in text and "500,000" not in text


@pytest.mark.parametrize("source, kept, same_size", [
    ("gui", {}, 128_000), ("cli", {}, 128_000),
    ("gui", {"model_overrides": {"xai": {"grok-4.7": {"context_window": 300_000}}}}, 300_000),
], ids=["desktop", "terminal", "the-chat-kept-its-own-window"])
def test_a_switch_in_the_chat_keeps_the_limit_and_the_default_gets_it_back(no_network, monkeypatch, source, kept, same_size):
    """Desktop's picker and the terminal's ``/model`` both commit this mutation, for this chat only. *kept* is
    what the chat froze at its start and the profile no longer has."""
    from agent import safe_worker_policy
    from gateway.session_mutation_model import prepare_model
    from gateway.session_policy import build_policy, policy_scope, restore_policy
    from gateway.session_tui_reads import _idle_lookup
    from hermes_cli import model_switch
    from persistence_assembly import open_persistence, profile_scope
    from run_agent import AIAgent

    config = _xai("grok-4.6", 128_000)
    path = no_network / "config.yaml"
    path.write_text(json.dumps(config), encoding="utf-8")
    monkeypatch.setattr(model_switch, "switch_model", lambda **kw: model_switch.ModelSwitchResult(
        success=True, new_model=kw["raw_input"], target_provider="xai", base_url=XAI, api_key="x"))
    policy = build_policy({"source": source, "cwd": str(no_network), "toolsets": []}, {**config, **kept})
    seen = {}
    with open_persistence(profile_scope(home=no_network)) as handle:
        authority = SimpleNamespace(
            instance_id="i", epoch=1, profile_id=no_network, persistence=handle, runner=SimpleNamespace(
                _resolve_session_agent_runtime=lambda **_k: (policy.model, {"provider": "xai", "base_url": XAI, "api_key": "x"})))
        for model in ("grok-4.7", "grok-4.20", "grok-4.7", "grok-4.6"):
            receipt = {"snapshot": {"receipt": {"session_id": "sid", "policy": asdict(policy)}}}
            done = asyncio.run(prepare_model(authority, SimpleNamespace(source=None, route="s"),
                                             {"model": model, "provider": "xai", "confirm": "x"}, receipt))
            policy = restore_policy(json.loads(json.dumps(done["policy"])))  # as a new process reads it
            saved, runs = policy.effective(authority, secrets=False)
            if kept:  # the process that runs such a chat has only the chat's own settings (bind_worker_policy)
                monkeypatch.setattr(safe_worker_policy, "_policy", safe_worker_policy._SafeWorkerPolicy(
                    os.getpid(), False, False, policy.config_json))
            with policy_scope(policy, authority=authority):
                agent = AIAgent(model=runs, provider="xai", base_url=XAI, api_key="x", quiet_mode=True,
                                skip_context_files=True, skip_memory=True)
                engine = agent.context_compressor
                numbers = {_idle_lookup(saved, runs), engine.context_length}
                if not kept:
                    numbers.add(_gateway_turn(runs, {"provider": "xai", "base_url": XAI, "api_key": "x"}))
            monkeypatch.setattr(safe_worker_policy, "_policy", None)
            assert runs == model
            assert engine.should_compress(110_000) is (128_000 in numbers)
            seen.setdefault(model, []).append(numbers)
    assert seen == {"grok-4.7": [{same_size}, {same_size}], "grok-4.20": [{1_000_000}], "grok-4.6": [{128_000}]}
    assert json.loads(path.read_text(encoding="utf-8")) == config  # the saved settings are not the chat's
