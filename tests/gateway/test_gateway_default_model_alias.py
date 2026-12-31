"""``model.default: <alias>`` runs the alias's own model, endpoint and key on every surface (#154786), and only
when nobody chose a route: a launch pick or a ``/model`` is never re-read as an alias. A cron job stores the
name it was given, so its own model is one (#126655)."""
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

ALIAS = {"model": "vendor/real-model", "provider": "custom", "base_url": "http://127.0.0.1:9999/v1"}
CONFIG = {"model": {"default": "myalias", "provider": "openrouter"},
          "model_aliases": {"MyAlias": {**ALIAS, "key_env": "DEMO_API_KEY"}}}
ROUTE = ("vendor/real-model", ALIAS["base_url"], "sk-alias-host")


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    for name in ("HERMES_MODEL", "HERMES_INFERENCE_MODEL", "HERMES_TUI_PROVIDER", "HERMES_INFERENCE_PROVIDER"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr("gateway.run._hermes_home", tmp_path)
    monkeypatch.setattr("tui_gateway.server._hermes_home", tmp_path)
    monkeypatch.setenv("DEMO_API_KEY", "sk-alias-host")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-default")
    (tmp_path / "config.yaml").write_text(json.dumps(CONFIG), encoding="utf-8")
    return tmp_path


def _gateway(target=None):
    from gateway.run import _resolve_runtime_agent_kwargs
    runtime = _resolve_runtime_agent_kwargs(target)
    return runtime.get("model") or target, runtime


def _cron(target=None):
    from cron.scheduler import _load_cron_job_config, _resolve_job_runtime
    job = {"model": target} if target else {}
    runtime, model = _resolve_job_runtime(job, "job", _load_cron_job_config(job, "job", "job"))
    return model, runtime


def _tui(target=None):
    from tui_gateway import server
    return server._resolve_agent_model_runtime(target, None)


@pytest.mark.parametrize("surface", [_gateway, _cron, _tui])
def test_a_surface_running_the_default_expands_it_and_a_chosen_model_stays(surface):
    model, runtime = surface()
    assert (model, runtime["base_url"], runtime["api_key"]) == ROUTE
    model, runtime = surface("myalias")
    if surface is _cron:
        assert (model, runtime["base_url"], runtime["api_key"]) == ROUTE
        return
    assert model == "myalias" and runtime["api_key"] == "sk-or-default"


def _chat(home, config, stored="myalias", **launch):
    """A local chat's stored policy, restored from the receipt an older build wrote (the bare default name)."""
    from dataclasses import asdict
    from gateway.session_policy import build_policy, restore_policy
    policy = build_policy({"cwd": str(home), "toolsets": [], **launch}, config, private_secrets={}, profile_terminal=False)
    return restore_policy(json.loads(json.dumps(asdict(replace(policy, model=stored)))))


def _turn(policy, monkeypatch):
    from gateway.run_turn_prepare import _resolve_policy_agent_runtime
    monkeypatch.setattr("gateway.session_authorities.active_authority", lambda _r: SimpleNamespace(runner=None))
    model, runtime = _resolve_policy_agent_runtime(None, policy)
    return model, runtime["base_url"], runtime["api_key"]


@pytest.mark.parametrize("name", ["myalias", "vendor/real-model"], ids=["alias", "same-name-alias"])
def test_a_stored_chat_on_the_default_alias_runs_its_route_in_process_and_in_a_worker(home, monkeypatch, name):
    from gateway.session_policy import turn_model
    from gateway.session_worker_construct import worker_route
    config = {"model": {**CONFIG["model"], "default": name}, "model_aliases": {name: CONFIG["model_aliases"]["MyAlias"]}}
    policy = _chat(home, config, name)
    assert _turn(policy, monkeypatch) == ROUTE and turn_model(policy, None) == ROUTE[0]
    worker = replace(policy, model=policy.current_model(None), config_json=json.dumps(policy.config()))
    route = worker_route(worker, {"api_key": None})
    assert (worker.effective()[1], route["base_url"], route["api_key"]) == ROUTE


@pytest.mark.parametrize("launch, pins", [({"provider": "openrouter"}, {}), ({"model": "myalias"}, {}),
                                          ({}, {"model": True})], ids=["provider", "model", "committed-/model"])
def test_a_chosen_route_is_never_replaced_by_the_default_alias(home, monkeypatch, launch, pins):
    from gateway.session_policy import SESSION_PINS
    policy = _chat(home, {**CONFIG, SESSION_PINS: pins}, **launch)
    model, base_url, key = _turn(policy, monkeypatch)
    assert (model, key) == ("myalias", "sk-or-default") and "openrouter.ai" in base_url


SECOND = {"model": {"default": "second", "provider": "openrouter", "context_length": 32000},
          "model_aliases": {"second": {"model": "vendor/real-model", "provider": "openrouter", "key_env": "DEMO_API_KEY"}}}


@pytest.mark.parametrize("surface", [_gateway, _cron, _tui, "chat", "worker"])
def test_an_alias_for_a_second_account_on_the_default_provider_uses_its_own_key(home, monkeypatch, surface):
    (home / "config.yaml").write_text(json.dumps(SECOND), encoding="utf-8")
    if callable(surface):
        model, runtime = surface()
        base_url, key = runtime["base_url"], runtime["api_key"]
    else:
        policy = _chat(home, SECOND, "second")
        if surface == "worker":
            policy = replace(policy, model=policy.current_model(None), config_json=json.dumps(policy.config()))
        model, base_url, key = _turn(policy, monkeypatch)
    assert (model, key) == ("vendor/real-model", "sk-alias-host") and "openrouter.ai" in base_url


def test_the_default_aliass_context_length_pin_still_applies(home):
    from agent.agent_init import config_context_length_for_runtime
    from gateway.run import _resolve_gateway_model_context
    (home / "config.yaml").write_text(json.dumps(SECOND), encoding="utf-8")
    context = _resolve_gateway_model_context()
    assert (context.model, context.context_length) == ("vendor/real-model", 32000)
    agent = SimpleNamespace(model="vendor/real-model", provider="openrouter", base_url="https://openrouter.ai/api/v1")
    assert config_context_length_for_runtime(agent) == 32000
    agent.model = "vendor/another"
    assert config_context_length_for_runtime(agent) is None


@pytest.mark.parametrize("saved, stored", [({"gateway_runtime": {"provider": "custom"}}, None), ({"browser_model_lock": {"model": ROUTE[0]}}, ROUTE[0])],
                         ids=["usage-stamp", "picked"])
def test_an_api_session_stays_on_the_default_alias_after_usage_accounting_names_its_model(saved, stored):
    from gateway.platforms.api_server import APIServerAdapter
    adapter = APIServerAdapter.__new__(APIServerAdapter)
    adapter._model_name = "hermes-agent"
    assert adapter._stored_session_model({"model": ROUTE[0], "model_config": saved}) == stored
