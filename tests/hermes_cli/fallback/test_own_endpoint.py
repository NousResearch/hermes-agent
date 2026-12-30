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
    "GLM_API_KEY": "tok-TEST-glm", "OPENAI_API_KEY": "tok-TEST-openai", "OLLAMA_API_KEY": "tok-TEST-ollama",
    "OPENCODE_ZEN_API_KEY": "tok-TEST-zen", "ENTRY_KEY": "tok-TEST-entry",
}
NAMED = {
    "relay": {"base_url": RELAY, "api_key": "tok-TEST-relay", "name": "Team Gateway"},
    "work-kimi": {"base_url": "https://api.moonshot.ai/v1", "api_key": "tok-TEST-work-kimi"},
    "work-qwen": {"base_url": "https://dashscope-us.aliyuncs.com/compatible-mode/v1", "api_key": "tok-TEST-work-qwen"},
    "ollama": {"base_url": "http://127.0.0.1:11434/v1"},
    "local": {"base_url": "http://127.0.0.1:11434/v1"},
    "zai": {"base_url": RELAY, "api_key": "tok-TEST-zai-relay"},
    "broken": {"base_url": 8080, "api_key": "tok-TEST-broken"},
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
    ("openai-api", OPENROUTER, "tok-TEST-openai", "https://api.openai.com/v1"),
    ("zai", "https://api.z.ai/api/paas/v4", "tok-TEST-zai-relay", RELAY),  # a ``providers:`` entry that replaces the built-in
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
    ("stepfun", "https://api.stepfun.com/step_plan/v1"),
    ("opencode-zen", "https://opencode.ai/zen/go/v1"),
    ("deepseek", "https://llm-proxy.example.test/v1"),
    ("deepseek", "http://127.0.0.1:4000/v1"),
    ("relay", "https://llm-proxy.example.test/v1"),
    ("work-kimi", "https://api.moonshot.cn/v1"),
    ("or", "https://eu.openrouter.ai/api/v1"),
    ("mini-max", "https://api.minimaxi.com/anthropic"),
    ("custom", OPENROUTER),
    ("openai", DEEPSEEK),
    ("custom:vllm", OPENROUTER),
    ("custom:local", OPENROUTER),
    ("work-qwen", "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"),
    ("ollama", "https://ollama.com/v1"),  # the entry of that name in the test config has no key to send
]


@pytest.fixture(autouse=True)
def _home(monkeypatch):
    from hermes_cli.fallback import endpoint
    from hermes_constants import get_hermes_home
    for name, value in KEYS.items():
        monkeypatch.setenv(name, value)
    endpoint._warn_ignored.cache_clear()
    home = get_hermes_home()

    def write(chain=(), providers=NAMED, **extra):
        (home / "config.yaml").write_text(yaml.safe_dump({
            "providers": providers, **extra,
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


def _auxiliary(write, *chain, **config):
    from agent.auxiliary_client import _try_main_fallback_chain
    write(chain, **config)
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


@pytest.mark.parametrize("name,key,own", [
    ("custom:deepseek", "tok-TEST-deepseek", DEEPSEEK), ("custom: deepseek", "tok-TEST-deepseek", DEEPSEEK),
    ("custom: relay", "tok-TEST-relay", RELAY)])
def test_a_name_with_the_custom_prefix_is_judged_as_the_client_resolver_reads_it(name, key, own, _home):
    entry = _entry(name, OPENROUTER)  # session start refuses these spellings, the client resolver takes them
    assert _mid_turn(entry) == (key, own)
    assert _auxiliary(_home, entry) == (key, own)


@pytest.mark.parametrize("name", ["main", "custom:main", "custom: main"])
@pytest.mark.parametrize("active,key,own", [
    ("deepseek", "tok-TEST-deepseek", DEEPSEEK), ("custom:relay", "tok-TEST-relay", RELAY)])
def test_an_entry_named_main_is_judged_as_the_active_main_provider(name, active, key, own, _home):
    entry, model = _entry(name, OPENROUTER), {"provider": active, "default": "vendor/model-1"}
    _home(model=model)  # session start refuses this name, the client resolver takes it
    assert _mid_turn(entry) == (key, own)
    assert _agent_init(entry) == (key, own)
    assert _auxiliary(_home, entry, model=model) == (key, own)


def test_a_named_entry_called_main_wins_over_the_active_main_provider(_home):
    _home(providers={"main": NAMED["relay"]}, model={"provider": "deepseek", "default": "vendor/model-1"})
    entry = _entry("main", DEEPSEEK)
    assert _session_start(entry) == _mid_turn(entry) == ("tok-TEST-relay", RELAY)


@pytest.mark.parametrize("name,active", [("custom: kimi", "deepseek"), ("main", "kimi"), ("custom:glm", "deepseek")])
def test_an_alias_is_followed_to_the_provider_the_client_resolver_ends_on(name, active, _home):
    """It looks an entry up by the canonical name there: not ``providers.kimi``, but ``providers.zai`` for ``glm``."""
    config = {"providers": {"kimi": {"base_url": OPENROUTER, "api_key": "tok-TEST-named"}, "zai": NAMED["zai"]},
              "model": {"provider": active, "default": "vendor/model-1"}}
    _home(**config)
    url = "https://api.z.ai/api/paas/v4" if name == "custom:glm" else OPENROUTER
    key, bound = _mid_turn(_entry(name, url))
    assert bound != url and key == ("tok-TEST-zai-relay" if name == "custom:glm" else "tok-TEST-kimi")


KEYED = {"base_url": RELAY, "api_key": "tok-TEST-named"}


@pytest.mark.parametrize("prefix", ["", "custom:"])
@pytest.mark.parametrize("name,entry_name", [
    ("ollama", "ollama"), ("vllm", "vllm"), ("llamacpp", "llamacpp"), ("vllm", "custom"), ("glm", "zai")])
def test_an_entry_reached_through_a_local_server_name_or_an_alias_keeps_its_key(prefix, name, entry_name, _home):
    config = {"providers": {entry_name: KEYED}}
    _home(**config)
    entry = _entry(prefix + name, "https://api.z.ai/api/paas/v4" if name == "glm" else OPENROUTER)
    assert _mid_turn(entry) == _agent_init(entry) == ("tok-TEST-named", RELAY)
    assert _auxiliary(_home, entry, **config) == ("tok-TEST-named", RELAY)


@pytest.mark.parametrize("credential", [{"key_env": "ENTRY_KEY"}, {"key_cmd": "printf tok"}, {"extra_headers": {"X-Key": "tok-TEST"}}])
def test_every_kind_of_credential_of_a_named_entry_counts(credential, _home):
    _home(providers={"ollama": {"base_url": RELAY, **credential}})
    assert "explicit_base_url" not in fallback_entry_runtime_kwargs(_entry("ollama", OPENROUTER))


@pytest.mark.parametrize("own", [RELAY, "http://127.0.0.1:4000/v1"])
@pytest.mark.parametrize("display", ["box", "Ollama"])
@pytest.mark.parametrize("name", ["box", "custom:box"])
def test_an_entry_of_any_other_name_counts_without_a_credential_in_the_config(name, display, own, _home):
    """Its key can be in the credential pool, and a keyless server is still where the entry says it runs."""
    _home(providers={"box": {"base_url": own, "name": display}})
    entry = _entry(name, OPENROUTER)
    assert _session_start(entry) == _mid_turn(entry) == ("no-key-required", own)


@pytest.mark.parametrize("name,providers", [
    ("ollama", {"ollama": {"base_url": "http://127.0.0.1:11434/v1", "api_key": "ollama"}}),
    ("ollama", {"ollama": {"base_url": RELAY}, "custom": KEYED}), ("custom", {"custom": KEYED}), ("vllm", {}), ("custom:ollama", {}),
    ("custom:local", {"local": KEYED})])  # without the URL, a switch during a turn would not find that entry
def test_a_name_that_only_stands_for_its_url_follows_it(name, providers, _home):
    _home(providers=providers)
    url = "https://ollama.com/v1"
    assert fallback_entry_runtime_kwargs(_entry(name, url))["explicit_base_url"] == url


EU = "https://eu.openrouter.ai/api/v1"


@pytest.mark.parametrize("url,own", [(EU, EU), (DEEPSEEK, OPENROUTER)])
def test_an_entry_no_resolver_picks_does_not_cost_main_or_moa_its_region(url, own, _home):
    """``main`` and a MoA preset end on the built-in OpenRouter, whatever ``providers.openrouter`` or ``.moa`` is."""
    model = {"provider": "openrouter", "default": "vendor/model-1"}
    _home(providers={"openrouter": KEYED}, model=model)
    assert _mid_turn(_entry("main", url)) == ("tok-TEST-openrouter", own)
    preset = {"reference_models": [{"provider": "openrouter", "model": "m"}], "aggregator": {"provider": "openrouter", "model": "m"}}
    config = {"providers": {"openrouter": KEYED, "moa": KEYED}, "model": model, "moa": {"presets": {"team": preset}}}
    assert _auxiliary(_home, _entry("moa", url, model="team"), **config) == ("tok-TEST-openrouter", own)


@pytest.mark.parametrize("url,own", [(EU, EU), ("https://api.z.ai/api/paas/v4", OPENROUTER)])
def test_an_alias_only_the_client_resolver_takes_is_judged_as_the_entry_it_ends_on(url, own, _home):
    preset = {"reference_models": [{"provider": "deepseek", "model": "m"}], "aggregator": {"provider": "glm", "model": "m"}}
    config = {"providers": {"zai": {**KEYED, "base_url": OPENROUTER}}, "moa": {"presets": {"team": preset}}}
    for entry in (_entry("moa", url, model="team"), _entry("custom:glm", url)):
        assert _auxiliary(_home, entry, **config) == ("tok-TEST-named", own)


@pytest.mark.parametrize("broken", [8080, "http://[::1:8080/v1"])
@pytest.mark.parametrize("name", ["openrouter", "custom:openrouter", "main"])
def test_a_broken_entry_named_like_a_built_in_does_not_turn_the_rule_off(name, broken, _home):
    """The client resolver never reads it for a built-in with a branch of its own."""
    from agent.auxiliary_client import resolve_provider_client
    from hermes_cli.fallback import own_endpoint_entry
    config = {"providers": {"openrouter": {**KEYED, "base_url": broken}}, "model": {"provider": "openrouter", "default": "m"}}
    _home(**config)
    client, _model = resolve_provider_client(name, model="m", explicit_base_url=own_endpoint_entry(_entry(name, DEEPSEEK)).get("base_url"))
    assert (client.api_key, str(client.base_url).rstrip("/")) == ("tok-TEST-openrouter", OPENROUTER)
    if name == "main":  # under the built-in's own name, a base_url that is a number fails the entry before its client is built
        assert _auxiliary(_home, _entry(name, DEEPSEEK), **config) == ("tok-TEST-openrouter", OPENROUTER)


@pytest.mark.parametrize("name", ["4090", "custom:4090"])
def test_an_entry_whose_key_yaml_reads_as_a_number_is_judged(name, _home):
    _home(providers={4090: KEYED})
    entry = _entry(name, OPENROUTER)
    assert _session_start(entry) == _mid_turn(entry) == ("tok-TEST-named", RELAY)


def test_a_preset_that_does_not_resolve_is_judged_as_the_entry_called_moa(_home):
    _home(providers={"moa": KEYED})
    assert "explicit_base_url" not in fallback_entry_runtime_kwargs(_entry("moa", OPENROUTER, model="unknown"))


def test_a_named_entry_with_an_unreadable_url_does_not_lend_its_key_to_another_host(_home):
    _home(providers={"relay": {**KEYED, "base_url": "http://[::1:8080/v1"}})
    assert "explicit_base_url" not in fallback_entry_runtime_kwargs(_entry("relay", OPENROUTER))
    assert _mid_turn(_entry("relay", OPENROUTER), _entry("deepseek", DEEPSEEK)) == ("tok-TEST-deepseek", DEEPSEEK)


def test_custom_main_with_a_space_does_not_find_the_entry_called_main(_home):
    _home(providers={"main": NAMED["work-kimi"]}, model={"provider": "deepseek", "default": "vendor/model-1"})
    assert _mid_turn(_entry("custom: main", "https://api.moonshot.cn/v1")) == ("tok-TEST-deepseek", DEEPSEEK)


@pytest.mark.parametrize("name", ["main", "custom:openrouter"])
@pytest.mark.parametrize("url", [DEEPSEEK, OPENROUTER])
def test_a_named_entry_the_client_resolver_passes_over_leaves_both_keys_at_home(name, url, _home):
    """Session start runs on the ``providers:`` entry, a switch during a turn on the built-in of that name."""
    own = {"base_url": DEEPSEEK, "api_key": "tok-TEST-named"}
    config = {"providers": {"main": own, "openrouter": own}, "model": {"provider": "openrouter", "default": "vendor/model-1"}}
    _home(**config)
    entry = _entry(name, url)
    assert _session_start(entry) == ("tok-TEST-named", DEEPSEEK)
    assert _mid_turn(entry) == ("tok-TEST-openrouter", OPENROUTER)
    assert _auxiliary(_home, entry, **config) == ("tok-TEST-openrouter", OPENROUTER)


def test_a_named_entry_called_main_keeps_its_vendors_endpoints(_home):
    _home(providers={"main": NAMED["work-kimi"]}, model={"provider": "deepseek", "default": "vendor/model-1"})
    entry = _entry("main", "https://api.moonshot.cn/v1")
    assert _session_start(entry) == _mid_turn(entry) == ("tok-TEST-work-kimi", "https://api.moonshot.cn/v1")


@pytest.mark.parametrize("name", ["moa", "custom:moa", "custom: moa"])
def test_a_moa_entry_is_judged_as_its_aggregator(name, _home):
    """An auxiliary call runs a MoA entry on the preset's aggregator, with that provider's key."""
    preset = {"reference_models": [{"provider": "openrouter", "model": "vendor/model-1"}],
              "aggregator": {"provider": "deepseek", "model": "deepseek-chat"}}
    entry = _entry(name, OPENROUTER, model="team")
    assert _auxiliary(_home, entry, moa={"presets": {"team": preset}}) == ("tok-TEST-deepseek", DEEPSEEK)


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


def test_every_registered_provider_keeps_its_stock_endpoint_under_every_alias(_home):
    """Providers share hosts (plans, regions, wires): none may lose its own URL to a sibling's claim."""
    from hermes_cli.auth import PROVIDER_REGISTRY, _plugin_aliases
    _home(providers={})
    stock = {name: pc.inference_base_url for name, pc in PROVIDER_REGISTRY.items() if pc.inference_base_url}
    stock |= {alias: stock[name] for alias, name in _plugin_aliases().items() if name in stock}
    used = {name: fallback_entry_runtime_kwargs(_entry(name, url)).get("explicit_base_url") for name, url in stock.items()}
    assert stock and used == stock


def test_an_unusable_entry_is_passed_over_not_the_chain(_home, capsys):
    """A malformed URL, or a ``key_env`` that cannot be read here, fails that entry alone."""
    from hermes_cli.fallback_check import run_checks
    good, malformed = _entry("deepseek", DEEPSEEK), _entry("deepseek", "http://[::1:8080/v1")
    assert _auxiliary(_home, malformed, good) == ("tok-TEST-deepseek", DEEPSEEK)
    for bad in (malformed, _entry("broken", OPENROUTER)):  # "broken": a named entry whose own base_url is a number
        assert _mid_turn(bad, good) == ("tok-TEST-deepseek", DEEPSEEK)
        assert [result.status for result in run_checks([bad, good], live=False)] == ["config", "ready (static)"]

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
