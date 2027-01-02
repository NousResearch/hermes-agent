"""A subagent on a model alias's own key sends that key, and no other, for its whole life.

Real plugin backend, resolver, parent and child agents, and turn loop against a loopback provider; only the Nous
login and a profile's credential refresh are stand-ins. All keys are synthetic.
"""

import dataclasses
import json
from pathlib import Path
from typing import Any

import pytest

import hermes_yaml as yaml
from agent.credential_pool import load_pool
from agent.subagents import registry
from agent.subagents.spawn import delegate_task
from hermes_cli import auth, plugins, runtime_provider
from persistence_assembly import open_persistence, profile_scope
from providers import get_provider_profile
from run_agent import AIAgent
from tests.fakes import fake_llm_provider as chat
from tests.fakes.providers import anthropic_messages as messages
from tests.fixtures.storage_seed import seed_session
from tests.hermes_cli.plugin_host_support import _home_with_plugins

_ROUTER = '''
from hermes_sdk import Plugin
from hermes_sdk.providers import DelegationProvider


class Routes(DelegationProvider):
    name = "routes"

    def task_parameters(self, config):
        return {"route": {"type": "object"}}

    def route_task(self, task, config):
        return task["route"]


plugin = Plugin()
plugin.provider(Routes())
'''

_ALIAS, _SHARED = "sk-ant-api03-alias-own-key-0001", "sk-ant-api03-shared-account-0002"
_MODELS = {"deepseek": "deepseek-chat", "anthropic": "claude-opus-5-5", "nous": "hermes-5"}


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    path = _home_with_plugins(tmp_path, monkeypatch, {"router": _ROUTER}, isolation="in_process")
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "claude"))
    for name in ("DEEPSEEK_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.setenv(name, _SHARED)
    plugins.discover_plugins(force=True)
    try:
        yield path
    finally:
        plugins.get_plugin_manager().unload()


def _sent(server: Any) -> list[str]:
    """The key of every model request, in order."""
    found = []
    for request in server.requests:
        headers = {name.lower(): value for name, value in request["headers"].items()}
        found.append(headers.get("x-api-key") or headers.get("authorization", "").removeprefix("Bearer "))
    return found


def _serve(home: Path, monkeypatch: pytest.MonkeyPatch, provider: str, server: Any, **delegation: Any) -> AIAgent:
    """Make *server* the provider's own default endpoint, and return a parent on the shared account."""
    config = yaml.safe_load((home / "config.yaml").read_text())
    config["model"] = {"provider": provider, "default": _MODELS[provider]}
    if provider == "anthropic":
        config["model"]["base_url"] = server.base_url
    elif provider == "nous":
        monkeypatch.setenv("NOUS_INFERENCE_BASE_URL", server.base_url)
    else:
        entry = dataclasses.replace(auth.PROVIDER_REGISTRY[provider], inference_base_url=server.base_url)
        monkeypatch.setitem(auth.PROVIDER_REGISTRY, provider, entry)
    base = {"model": _MODELS[provider], "provider": provider}
    config["model_aliases"] = {"own": {**base, "api_key": _ALIAS}, "shared": base}
    config["delegation"] = {"backend": "routes", **delegation}
    (home / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    parent = AIAgent(provider=provider, model=_MODELS[provider], base_url=server.base_url, api_key=_SHARED,
                     quiet_mode=True, enabled_toolsets=["file"], skip_context_files=True, skip_memory=True,
                     persistence=open_persistence(profile_scope()))
    seed_session(parent.persistence, parent.session_id, "cli")
    return parent


def _run(parent: AIAgent, alias: str, **route: Any) -> dict[str, Any]:
    out = json.loads(delegate_task(tasks=[{"goal": "say ok", "route": {"model_alias": alias, **route}}],
                                   parent_agent=parent))
    assert "results" in out, out
    return out["results"][0]


def _server(provider: str, *script: Any) -> Any:
    return messages.AnthropicMessagesServer(list(script)) if provider == "anthropic" else chat.FakeLLMServer(list(script))


@pytest.mark.parametrize("provider", ["deepseek", "anthropic"])
def test_an_alias_key_survives_the_childs_requests_a_retry_and_a_rebuild(
    home: Path, monkeypatch: pytest.MonkeyPatch, provider: str,
) -> None:
    error = messages.ApiError(500, "api_error") if provider == "anthropic" else chat.Error(500)
    with _server(provider, error) as server:
        parent = _serve(home, monkeypatch, provider, server)
        first = _run(parent, "own")
        assert first["status"] == "completed", first
        assert len(_sent(server)) >= 2 and set(_sent(server)) == {_ALIAS}

        registry._recent_subagents.clear()  # as after a restart: the saved record is re-resolved and rebuilt
        before = len(_sent(server))
        again = json.loads(delegate_task(action="continue", subagent_id=first["subagent_id"], message="again",
                                         parent_agent=parent))
        assert again["results"][0]["status"] == "completed", again
        assert set(_sent(server)[before:]) == {_ALIAS}


def _built(parent: AIAgent, alias: str, **creds: Any) -> AIAgent:
    """The child a route builds, before it runs; *creds* replace what the route resolved."""
    from agent.subagents import spawn
    from agent.subagents.config import _load_config
    from agent.subagents.routes import resolve_task_routes

    (route,), error = resolve_task_routes([{"goal": "g", "route": {"model_alias": alias}}], _load_config(), parent)
    assert error is None and route.error is None, route.error
    route = dataclasses.replace(route, creds={**route.creds, **creds})
    children, error = spawn._build_children([{"goal": "g"}], [None], [route], top_role="leaf", max_iterations=5,
                                            parent_agent=parent, live_deleg_id=None, live_writers=[])
    assert error is None
    return children[0][2]


@pytest.mark.parametrize("provider", ["deepseek", "anthropic"])
def test_a_child_without_its_own_key_still_follows_the_account(
    home: Path, monkeypatch: pytest.MonkeyPatch, provider: str,
) -> None:
    rotated = "sk-ant-api03-rotated-account-0003"
    with _server(provider) as server:
        child = _built(_serve(home, monkeypatch, provider, server), "shared", api_key=_SHARED)
        monkeypatch.setenv(f"{provider.upper()}_API_KEY", rotated)
        assert child.run_conversation("say ok")["completed"]
        assert set(_sent(server)) == {rotated}


def _shared_login(monkeypatch: pytest.MonkeyPatch, provider: str, server: Any) -> None:
    """What a rejected key's refresh answers with: the account signed in for everyone."""
    if provider == "nous":
        for module in (auth, runtime_provider):
            monkeypatch.setattr(module, "resolve_nous_runtime_credentials",
                                lambda **_: {"api_key": _SHARED, "base_url": server.base_url})
    else:
        monkeypatch.setattr(type(get_provider_profile(provider)), "refresh_runtime_credentials",
                            lambda self, *, reason: (_SHARED, None))


@pytest.mark.parametrize("provider", ["nous", "deepseek"])
@pytest.mark.parametrize("alias", ["own", "shared"])
def test_a_rejected_alias_key_is_not_replaced_by_the_shared_login(
    home: Path, monkeypatch: pytest.MonkeyPatch, provider: str, alias: str,
) -> None:
    with _server(provider, chat.Error(401, "invalid api key")) as server:
        parent = _serve(home, monkeypatch, provider, server)
        _shared_login(monkeypatch, provider, server)
        if alias == "own":
            child = _built(parent, alias)
        else:  # an inherited launch key is renewed as before
            parent._launch_api_key = "sk-stale-login"
            child = _built(parent, alias, api_key="sk-stale-login")
            child._credential_pool = None  # a pool renews its own rows
        child.run_conversation("say ok")
        assert child.api_key == (_ALIAS if alias == "own" else _SHARED)
        assert (_SHARED in _sent(server)) is (alias == "shared")


def test_an_alias_key_returns_after_a_fallback_on_the_shared_account(
    home: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _server("deepseek", chat.Error(401, "invalid api key")) as server:
        parent = _serve(home, monkeypatch, "deepseek", server,
                        fallback_providers=[{"provider": "deepseek", "model": "deepseek-reasoner"}])
        child = _built(parent, "own")
        assert child.run_conversation("say ok")["completed"]
        assert _sent(server)[-1] == _SHARED and child._fallback_activated  # the backup runs on its own credentials
        child._rate_limited_until = 0
        before = len(_sent(server))
        assert child.run_conversation("again")["completed"]
        assert not child._fallback_activated and set(_sent(server)[before:]) == {_ALIAS}


def test_schema_retry_ignores_a_different_accounts_pool_cooldown(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with _server("deepseek", chat.Error(401, "invalid api key"), chat.Text("{}"), chat.Text('{"ok":true}')) as server:
        monkeypatch.setenv("OPENROUTER_API_KEY", "fixture-backup-00000000")
        monkeypatch.setenv("OPENROUTER_BASE_URL", server.base_url)
        backup = {"provider": "openrouter", "model": "backup", "base_url": server.base_url}
        parent = _serve(home, monkeypatch, "deepseek", server, fallback_providers=[backup])
        pool = load_pool("deepseek")
        pool.mark_exhausted_and_rotate(status_code=429, api_key_hint=_SHARED)
        assert pool.next_available_at(endpoint_url=server.base_url) is not None
        schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}
        task = {"goal": "say ok", "route": {"model_alias": "own"}, "output_schema": schema}
        result = json.loads(delegate_task(tasks=[task], parent_agent=parent))["results"][0]
        assert result["schema_retries"] == 1 and result["schema_valid"]
        assert [key == _ALIAS for key in _sent(server)] == [True, False, True]


def test_an_alias_waits_out_its_own_rate_limit_on_the_backup(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with _server("deepseek", chat.Error(429, "rate limited")) as server:
        parent = _serve(home, monkeypatch, "deepseek", server,
                        fallback_providers=[{"provider": "deepseek", "model": "deepseek-reasoner"}])
        child = _built(parent, "own")
        assert child.run_conversation("say ok")["completed"] and child._fallback_activated
        before = len(_sent(server))
        assert child.run_conversation("again")["completed"]
        assert child._fallback_activated and _ALIAS not in _sent(server)[before:]

        child._rate_limited_until = 0  # its own timer was all that held it: the shared account is not limited
        before = len(_sent(server))
        assert child.run_conversation("once more")["completed"]
        assert not child._fallback_activated and set(_sent(server)[before:]) == {_ALIAS}
