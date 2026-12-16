"""``/model`` between a ``custom_providers`` entry and a ``model_aliases`` endpoint (#161848).

The CLI and TUI resolve ``/model`` locally and commit it through ``GatewayAgent.switch_model``, which
sends the resolved ``{model, provider}`` (``provider: custom`` for an alias), not the typed alias. Every
turn after each switch must run on the switched-to route's own endpoint, and the entry's key must never
reach the alias endpoint (a key-less ``custom`` alias at another host gets no key)."""
import json
from dataclasses import asdict
from types import SimpleNamespace

import pytest

from persistence_assembly import open_persistence, profile_scope

A_URL, B_URL = "https://gateway-a.example/v1/", "https://gateway-b.example/v1"
ALIAS = "gw-b-model-b-1"


def _config(pin):
    key = {"api_key": "${ENTRY_A_SECRET}"} if pin == "api_key" else {"key_env": "ENTRY_A_SECRET"}
    return {
        "model": {"default": "model-a-1", "provider": "custom", "base_url": A_URL,
                  **key, "api_mode": "chat_completions"},
        "custom_providers": [{"name": "GatewayA", "base_url": A_URL, "key_env": "ENTRY_A_SECRET",
                              "model": "model-a-1", "api_mode": "chat_completions",
                              "models": {"model-a-1": {}, "model-a-2": {}}}],
        "model_aliases": {ALIAS: {"model": "model-b-1", "provider": "custom", "base_url": B_URL}},
    }


class _OwnerConnection:
    """``GatewayAgent``'s connection: ``session.mutate model`` runs the owner's real ``prepare_model``."""
    epoch = 1

    def __init__(self, authority, state, info):
        from hermes_cli.gateway_connection import SessionState
        self.authority, self.policy_state = authority, state
        self._state = SessionState("sid")
        self._state.info = info

    def state(self, session_id):
        return self._state

    def call(self, method, *, timeout=None, **params):
        import asyncio
        from gateway.session_mutation_model import prepare_model
        from gateway.session_policy import restore_policy
        if method == "session.resume":
            return {"revision": 1, "execution_generation": 1, "info": dict(self._state.info), "messages": [],
                    "stored_session_id": "sid", "session_id": "sid", "prompts": [], "pending": []}
        if method != "session.mutate":
            return {}  # ``config.set`` of the agent's session settings
        prepared = {"snapshot": {"receipt": {"session_id": "sid", "policy": asdict(self.policy_state["policy"])},
                                 "target": "sid", "target_revision": 1}}
        out = asyncio.run(prepare_model(self.authority, SimpleNamespace(source=None, route="r"),
                                        params["payload"], prepared))
        assert "policy" in out, out
        self.policy_state["policy"] = restore_policy(out["policy"])
        return {}


@pytest.mark.parametrize("follow", [False, True])
@pytest.mark.parametrize("pin", ["api_key", "key_env"])
@pytest.mark.parametrize("launch", ["model-a-1", ALIAS])
def test_cli_model_round_trip_between_an_entry_and_an_alias_runs_each_route_with_its_own_key(
        tmp_path, monkeypatch, launch, pin, follow):
    from gateway.run_turn_prepare import _resolve_policy_agent_runtime
    from gateway.session_local import load_profile_config
    from gateway.session_local_route import resolve_launch_route
    from gateway.session_policy import bind_launch_key, build_policy
    from hermes_cli.config import get_compatible_custom_providers, load_config
    from hermes_cli.gateway_agent import GatewayAgent
    from hermes_cli.model_switch import switch_model

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("ENTRY_A_SECRET", "sk-key-a")
    (tmp_path / "config.yaml").write_text(json.dumps(_config(pin)), encoding="utf-8")
    monkeypatch.setattr("gateway.run._hermes_home", tmp_path, raising=False)
    with open_persistence(profile_scope(home=tmp_path)) as handle:
        authority = SimpleNamespace(instance_id="i", epoch=1, profile_id="p", persistence=handle)
        state = {}
        runner = SimpleNamespace(session_authority=authority, _resolve_session_agent_runtime=lambda **k:
                                 _resolve_policy_agent_runtime(runner, state["policy"], fallback=False))
        authority.runner = runner
        config = load_profile_config()
        params = resolve_launch_route({"cwd": str(tmp_path), "model": launch, "source": "cli", "follow_profile_config": follow}, config)
        private = {}
        policy = build_policy(params, config, private_secrets=private, workspace_posture=True)
        state["policy"] = bind_launch_key(authority, "sid", policy, params.get("api_key"),
                                          config_secrets=private, owner_key=True)
        info = {"model": params.get("model"), "provider": params.get("provider") or "custom"}
        agent = GatewayAgent(connection=_OwnerConnection(authority, state, info), session_id="sid",
                             model=info["model"], provider=info["provider"])
        for typed, url in ((ALIAS, B_URL), ("model-a-1", A_URL), (ALIAS, B_URL)):
            # The CLI's own /model resolution (cli_model_switch_mixin._stage_and_swap_model's input).
            cfg = load_config()
            model, rt = _resolve_policy_agent_runtime(runner, state["policy"], fallback=False)
            result = switch_model(typed, rt.get("provider") or "", model, current_base_url=rt.get("base_url") or "",
                                  current_api_key=rt.get("api_key") or "", user_providers=cfg.get("providers") or {},
                                  custom_providers=get_compatible_custom_providers(cfg))
            assert result.success, result.error_message
            agent.switch_model(new_model=result.new_model, new_provider=result.target_provider,
                               api_key=result.api_key, base_url=result.base_url, api_mode=result.api_mode)
            _, turn = _resolve_policy_agent_runtime(runner, state["policy"], fallback=False)
            assert turn["base_url"].rstrip("/") == url.rstrip("/"), f"/model {typed}: turn ran on another endpoint"
            assert (turn["api_key"] == "sk-key-a") == (url == A_URL), f"/model {typed}: entry key at the wrong host"


@pytest.mark.parametrize("current", ["openrouter", "another"])
def test_mutate_qualified_slug_agrees_with_launch_even_on_same_provider(tmp_path, monkeypatch, current):
    from gateway.session_local_route import resolve_launch_route
    from gateway.session_policy import build_policy
    from hermes_cli import model_switch

    slug = "vendor/my-model:free"
    pick = {"model": f"openrouter:{slug}"}
    config = {"model": {"provider": current, "default": "old"},
              "providers": {"router-a": {"name": "Pretty Name", "base_url": A_URL}}}
    launched = resolve_launch_route(pick, config)
    assert (launched["provider"], launched["model"]) == ("openrouter", slug)
    calls = []

    def switch(**kwargs):
        calls.append((kwargs["explicit_provider"], kwargs["raw_input"]))
        return model_switch.ModelSwitchResult(success=True, target_provider="openrouter", new_model=slug)

    monkeypatch.setattr(model_switch, "switch_model", switch)
    with open_persistence(profile_scope(home=tmp_path)) as handle:
        authority = SimpleNamespace(instance_id="i", epoch=1, profile_id="p", persistence=handle)
        authority.runner = SimpleNamespace(_resolve_session_agent_runtime=lambda **kw: ("old", {"provider": current}))
        policy = build_policy({"cwd": str(tmp_path), "source": "cli", "model": "old"}, config,
                              private_secrets={}, workspace_posture=True)
        for payload, expected in ((pick, ("openrouter", slug)), ({"model": slug}, ("", slug)),
                                  ({"model": "anthropic:claude"}, ("", "anthropic:claude")),
                                  ({"model": f"custom:router-a:{slug}"}, ("custom:router-a", slug)),
                                  ({"model": f"unknown:{slug}"}, ("", f"unknown:{slug}")),
                                  ({**pick, "provider": "other"}, ("other", pick["model"]))):
            connection = _OwnerConnection(authority, {"policy": policy}, {})
            connection.call("session.mutate", payload=payload)
            assert calls[-1] == expected


def test_launch_at_another_endpoint_drops_the_profiles_wire_and_window_pins():
    from gateway.session_policy import _drop_replaced_route_pins
    config = {"model": {"provider": "custom", "base_url": A_URL, "api_mode": "anthropic_messages",
                        "context_length": 200000, "key_env": "ENTRY_A_SECRET"}}
    _drop_replaced_route_pins({"provider": "custom", "base_url": B_URL}, config)
    assert not {"api_mode", "context_length", "key_env"} & set(config["model"])
    same = {"model": {"provider": "custom", "base_url": A_URL, "api_mode": "anthropic_messages"}}
    _drop_replaced_route_pins({"provider": "custom", "base_url": A_URL}, same)
    assert same["model"]["api_mode"] == "anthropic_messages"


@pytest.mark.parametrize("model", [
    {"provider": "custom:a"},  # the entry's URL, model.base_url unset
    {"base_url": A_URL},  # an explicit model.base_url with no provider
])
def test_launch_restating_the_profiles_own_endpoint_keeps_its_pins(model):
    from gateway.session_policy import _drop_replaced_route_pins
    config = {"model": {**model, "api_mode": "anthropic_messages", "context_length": 200000},
              "providers": {"a": {"api": A_URL, "api_key": "sk-key-a"}}}
    _drop_replaced_route_pins({**({"provider": model["provider"]} if "provider" in model else {}), "base_url": A_URL},
                              config)
    assert config["model"]["api_mode"] == "anthropic_messages"
    assert config["model"]["context_length"] == 200000
