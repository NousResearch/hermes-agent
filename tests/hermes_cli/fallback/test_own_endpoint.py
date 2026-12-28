"""A fallback entry without a key of its own keeps its provider's stored key on that provider's endpoint.

Changing an entry's provider used to keep the old ``base_url``, so saved chains pair one provider with
another one's endpoint. Placeholder keys, no request is sent: each test reads the key and the endpoint
the real resolvers pair.
"""
from __future__ import annotations

import contextlib
import io
import json
import logging
from argparse import Namespace
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

import hermes_yaml as yaml
from hermes_cli.fallback_config import fallback_entry_runtime_kwargs, get_fallback_chain

OPENROUTER, CODEX = "https://openrouter.ai/api/v1", "https://chatgpt.com/backend-api/codex"
DEEPSEEK, XAI = "https://api.deepseek.com/v1", "https://api.x.ai/v1"
RELAY = "https://relay.example.test/v1"
KEYS = {
    "OPENROUTER_API_KEY": "tok-TEST-openrouter", "DEEPSEEK_API_KEY": "tok-TEST-deepseek", "XAI_API_KEY": "tok-TEST-xai",
    "MINIMAX_CN_API_KEY": "tok-TEST-minimax-cn", "KIMI_API_KEY": "tok-TEST-kimi", "DASHSCOPE_API_KEY": "tok-TEST-dashscope",
    "GLM_API_KEY": "tok-TEST-glm", "OPENCODE_ZEN_API_KEY": "tok-TEST-zen", "ENTRY_KEY": "tok-TEST-entry",
}
# (provider, another provider's URL, the provider's key, the provider's own endpoint)
LEFTOVER = [
    ("openrouter", CODEX, "tok-TEST-openrouter", OPENROUTER),
    ("openrouter", DEEPSEEK, "tok-TEST-openrouter", OPENROUTER),
    ("deepseek", OPENROUTER, "tok-TEST-deepseek", DEEPSEEK),
    ("xai", "https://eu.openrouter.ai/api/v1", "tok-TEST-xai", XAI),
    ("relay", OPENROUTER, "tok-TEST-relay", RELAY),
    ("custom:relay", OPENROUTER, "tok-TEST-relay", RELAY),
    ("custom:team-gateway", OPENROUTER, "tok-TEST-relay", RELAY),  # the slug of the entry's display name
    ("or", DEEPSEEK, "tok-TEST-openrouter", OPENROUTER),
    ("glm", OPENROUTER, "tok-TEST-glm", "https://api.z.ai/api/paas/v4"),
]
# Endpoints the entry's provider may be used on: its own regions and plans, a proxy, a local server.
KEPT = [
    ("openrouter", "https://eu.openrouter.ai/api/v1"),
    ("alibaba", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
    ("alibaba", "https://coding-intl.dashscope.aliyuncs.com/v1"),
    ("minimax-cn", "https://api.minimax.io/anthropic"),
    ("minimax-cn", "https://api.minimax.chat/v1"),
    ("vertex", "https://generativelanguage.googleapis.com/v1beta/openai"),
    ("kimi-coding", "https://api.moonshot.cn/v1"),
    ("zai", "https://open.bigmodel.cn/api/paas/v4"),
    ("opencode-zen", "https://opencode.ai/zen/go/v1"),
    ("deepseek", "https://llm-proxy.example.test/v1"),
    ("deepseek", "http://127.0.0.1:4000/v1"),
    ("relay", "https://llm-proxy.example.test/v1"),
    ("work-kimi", "https://api.moonshot.cn/v1"),
    ("or", "https://eu.openrouter.ai/api/v1"),
    ("mini-max", "https://api.minimaxi.com/anthropic"),
    ("custom", OPENROUTER),
    ("openai", DEEPSEEK),
]


@pytest.fixture(autouse=True)
def _home(monkeypatch):
    from hermes_cli.fallback import endpoint
    from hermes_constants import get_hermes_home
    for name, value in KEYS.items():
        monkeypatch.setenv(name, value)
    endpoint._warn_ignored.cache_clear()
    home = get_hermes_home()

    def write(chain=()):
        (home / "config.yaml").write_text(yaml.safe_dump({
            "providers": {"relay": {"base_url": RELAY, "api_key": "tok-TEST-relay", "name": "Team Gateway"},
                          "work-kimi": {"base_url": "https://api.moonshot.ai/v1", "api_key": "tok-TEST-work-kimi"}},
            "fallback_providers": list(chain)}), encoding="utf-8")
        return home / "config.yaml"
    write()
    return write


def _entry(provider, url, **extra):
    return {"provider": provider, "model": "vendor/model-1", "base_url": url, **extra}


def _session_start(entry):
    from hermes_cli.runtime_provider import resolve_runtime_provider
    runtime = resolve_runtime_provider(**fallback_entry_runtime_kwargs(entry))
    return runtime["api_key"], runtime["base_url"].rstrip("/")


def _mid_turn(*chain):
    """What ``try_activate_fallback`` binds: a primary failed and the chain is walked."""
    from agent.chat_completion_helpers import try_activate_fallback
    agent = MagicMock(provider="nvidia", model="primary", base_url="https://integrate.api.nvidia.com/v1",
                      api_mode="chat_completions", api_key="tok-TEST-primary", _fallback_activated=False, _fallback_index=0,
                      _fallback_chain=list(chain), _unavailable_fallback_keys=None, _rate_limited_until=0, _transport_cache={},
                      _credential_pool=None, _config_context_length=None, context_compressor=None, request_overrides={},
                      _entitlement_rejected_routes=None, _cached_system_prompt="")
    agent._anthropic_prompt_cache_policy.return_value = (False, False)
    bound = []
    with patch("agent.client_lifecycle._swap_fallback_clients", side_effect=lambda _agent, client, *_: bound.append(client)):
        assert try_activate_fallback(agent) is True
    return bound[0].api_key, str(bound[0].base_url).rstrip("/")


def _agent_init(entry):
    from agent.agent_init_fallback import walk_init_fallback_chain
    agent = SimpleNamespace(provider="nvidia", model="primary", api_mode="chat_completions")
    client = walk_init_fallback_chain(agent, [entry]).client
    return client.api_key, str(client.base_url).rstrip("/")


def _auxiliary(write, *chain):
    from agent.auxiliary_client import _try_main_fallback_chain
    write(chain)
    client, _model, _label = _try_main_fallback_chain("title_generation", "nvidia")
    client = getattr(client, "_real_client", client)
    return client.api_key, str(client.base_url).rstrip("/")


@pytest.mark.parametrize("provider,url,key,own", LEFTOVER)
def test_keyless_entry_runs_on_its_providers_own_endpoint(provider, url, key, own, _home):
    entry = _entry(provider, url)
    assert _session_start(entry) == (key, own)
    assert _mid_turn(entry) == (key, own)
    assert _agent_init(entry) == (key, own)
    assert _auxiliary(_home, entry) == (key, own)


def test_the_wire_saved_for_the_other_endpoint_goes_with_it():
    from hermes_cli.fallback import own_endpoint_entry
    entry = _entry("openrouter", CODEX, api_mode="codex_responses", reasoning_echo=True)
    assert own_endpoint_entry(entry) == {"provider": "openrouter", "model": "vendor/model-1", "reasoning_echo": True}
    assert entry["base_url"] == CODEX  # the saved chain is not edited


@pytest.mark.parametrize("key", [{"api_key": "tok-TEST-entry"}, {"key_env": "ENTRY_KEY"}])
def test_an_entry_with_its_own_key_keeps_its_endpoint(key):
    entry = _entry("deepseek", OPENROUTER, **key)
    assert _session_start(entry) == ("tok-TEST-entry", OPENROUTER)
    assert _mid_turn(entry) == ("tok-TEST-entry", OPENROUTER)


def test_an_entry_whose_key_env_is_unset_counts_as_keyless():
    entry = _entry("deepseek", OPENROUTER, key_env="NOT_SET_KEY")
    assert _session_start(entry) == ("tok-TEST-deepseek", DEEPSEEK)


@pytest.mark.parametrize("provider,url", KEPT)
def test_the_providers_own_endpoints_and_proxies_are_kept(provider, url):
    assert fallback_entry_runtime_kwargs(_entry(provider, url))["explicit_base_url"] == url


def test_every_registered_provider_keeps_its_stock_endpoint_under_every_alias():
    """Providers share hosts (plans, regions, wires): none may lose its own URL to a sibling's claim."""
    from hermes_cli.auth import PROVIDER_REGISTRY, _plugin_aliases
    stock = {name: pc.inference_base_url for name, pc in PROVIDER_REGISTRY.items() if pc.inference_base_url}
    stock |= {alias: stock[name] for alias, name in _plugin_aliases().items() if name in stock}
    used = {name: fallback_entry_runtime_kwargs(_entry(name, url)).get("explicit_base_url") for name, url in stock.items()}
    assert stock and used == stock


def test_an_unusable_entry_is_passed_over_not_the_chain(_home, capsys):
    """A malformed URL, or a ``key_env`` that cannot be read here, fails that entry alone."""
    from hermes_cli.fallback_check import run_checks
    good, malformed = _entry("deepseek", DEEPSEEK), _entry("deepseek", "http://[::1:8080/v1")
    assert _mid_turn(malformed, good) == ("tok-TEST-deepseek", DEEPSEEK)
    assert _auxiliary(_home, malformed, good) == ("tok-TEST-deepseek", DEEPSEEK)
    assert [result.status for result in run_checks([malformed, good], live=False)] == ["config", "ready (static)"]

    from agent import secret_scope
    named = _entry("xai", OPENROUTER, key_env="ENTRY_KEY")
    real = secret_scope.get_secret

    def unscoped(name, *args, **kwargs):
        if name == "ENTRY_KEY":
            raise secret_scope.UnscopedSecretError(name)
        return real(name, *args, **kwargs)
    with patch.object(secret_scope, "get_secret", unscoped):
        assert _mid_turn(named, good) == ("tok-TEST-deepseek", DEEPSEEK)


def test_warned_once_per_entry_endpoint_without_the_url(caplog):
    entry = _entry("deepseek", "https://openrouter.ai/api/v1/private-path")
    with caplog.at_level(logging.WARNING, logger="hermes_cli.fallback.endpoint"):
        for _ in range(3):
            fallback_entry_runtime_kwargs(entry)
    [record] = [r for r in caplog.records if r.name == "hermes_cli.fallback.endpoint"]
    message = record.getMessage()
    assert "openrouter.ai" in message and "deepseek" in message and "private-path" not in message


def test_fallback_check_and_doctor_name_the_entry(_home, capsys, monkeypatch):
    from hermes_cli import doctor_config
    from hermes_cli.fallback_check import cmd_fallback_check
    config_path = _home([_entry("deepseek", DEEPSEEK), _entry("deepseek", OPENROUTER, api_mode="codex_responses")])
    cmd_fallback_check(Namespace(live=False, json=True))  # still ready: no SystemExit
    first, second = json.loads(capsys.readouterr().out)["results"]
    assert first["warning"] == "" and "openrouter.ai" in second["warning"]
    assert (second["ready"], second["base_url"], second["api_mode"]) == (True, DEEPSEEK, "chat_completions")
    cmd_fallback_check(Namespace(live=False, json=False))
    assert second["warning"] in capsys.readouterr().out

    monkeypatch.setattr("hermes_cli.doctor.HERMES_HOME", config_path.parent)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        finding = doctor_config._check_config_drift(False)
    [issue] = [i for i in finding.manual_issues if "Fallback entry" in i]
    assert "Fallback entry 2 (deepseek / vendor/model-1)" in issue and "openrouter.ai" in issue
    assert "Fallback entry 2" in out.getvalue() and "Fallback entry 1" not in out.getvalue()
    assert get_fallback_chain(yaml.safe_load(config_path.read_text()))[1]["base_url"] == OPENROUTER


def test_live_check_probes_the_endpoint_the_switch_uses(monkeypatch):
    from hermes_cli import fallback_check
    probed = []

    def route(entry, provider, model, raw_codex=True):
        probed.append(entry)
        return SimpleNamespace(client=None, model=model)
    monkeypatch.setattr("agent.route_binding.resolve_route_entry_client", route)
    fallback_check.run_checks([_entry("deepseek", OPENROUTER)], live=True)
    assert [entry.get("base_url") for entry in probed] == [None]
