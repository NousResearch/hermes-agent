"""Delegation routes that name a model alias, through both SDK loaders, the real resolver and a real child build."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

import hermes_yaml as yaml
from agent.credential_pool import load_pool
from agent.subagents import spawn
from agent.subagents.routes import TaskRoute, resolve_task_routes
from hermes_cli import plugins
from tests.hermes_cli.plugin_host_support import _home_with_plugins
from tools.calls import handle_function_call

_ROUTER = '''
from dataclasses import asdict
from hermes_sdk import Plugin, ToolCall
from hermes_sdk.providers import DelegationProvider


class Routes(DelegationProvider):
    name = "routes"

    def task_parameters(self, config):
        return {"route": {"type": "object"}}

    def route_task(self, task, config):
        return task["route"]


plugin = Plugin()
plugin.provider(Routes())


def _facts(models, names):
    found = [models.alias(name) for name in names]
    return [None if route is None else asdict(route) for route in found]


@plugin.tool
def alias_facts(ctx: ToolCall, names: list[str]):
    inside = []
    # A preset is checked while its settings edit is open.
    ctx.services.backends.update_config("routes", lambda block: inside.extend(_facts(ctx.services.models, names)))
    return {"now": _facts(ctx.services.models, names), "inside": inside[:len(names)]}
'''

_LAB = "https://user:url-secret@lab.example/v1?key=query-secret"


@pytest.fixture(params=["in_process", "host"])
def home(request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    path = _home_with_plugins(tmp_path, monkeypatch, {"router": _ROUTER}, isolation=request.param)
    config = yaml.safe_load((path / "config.yaml").read_text())
    config["model_aliases"] = {
        "Lab": {"model": "lab-model", "provider": "openrouter", "base_url": _LAB, "api_key": "${LAB_KEY}"},
        "metered": {"model": "vendor/m", "provider": "openrouter", "key_env": "METERED_KEY"},
        "plain": {"model": "vendor/p", "provider": "openrouter"},
    }
    (path / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    for name, value in (("LAB_KEY", "lab-secret"), ("METERED_KEY", "metered-secret"),
                        ("OPENROUTER_API_KEY", "shared-secret")):
        monkeypatch.setenv(name, value)
    plugins.discover_plugins(force=True)
    manager = plugins.get_plugin_manager()
    try:
        assert not manager.failed_loads()
        yield path
    finally:
        manager.unload()
        if host := manager._running_plugin_host():
            host.shutdown()


def _parent() -> SimpleNamespace:
    return SimpleNamespace(session_id="root", model="parent-model", provider="openrouter",
                           base_url="https://openrouter.ai/api/v1", api_key="shared-secret", request_overrides={},
                           enabled_toolsets=["file"], disabled_toolsets=[], tool_progress_callback=None,
                           _delegate_spinner=None, _credential_pool=load_pool("openrouter"),
                           _safe_print=lambda line: None)


def _route(route: dict[str, Any]) -> TaskRoute:
    routes, error = resolve_task_routes([{"goal": "g", "route": route}], {"backend": "routes"}, _parent())
    assert error is None
    return routes[0]


def test_a_plugin_reads_what_an_alias_runs_on_without_its_credentials(home: Path) -> None:
    text = handle_function_call("alias_facts", {"names": ["LAB", "metered", "missing", "sonnet"]})
    facts = json.loads(text)
    assert facts["now"] == facts["inside"] == [
        {"provider": "custom", "model": "lab-model", "base_url": "https://lab.example/v1"},
        {"provider": "openrouter", "model": "vendor/m", "base_url": ""}, None, None]
    assert "secret" not in text


def test_core_fills_an_alias_route_at_spawn_and_follows_a_later_edit(home: Path) -> None:
    lab = _route({"model_alias": "lab", "reasoning_effort": "high", "label": "coder"})
    assert (lab.error, lab.label, lab.reasoning_effort) == (None, "coder", "high")
    assert (lab.creds["model"], lab.creds["base_url"], lab.creds["api_key"]) == ("lab-model", _LAB, "lab-secret")
    plain = _route({"model_alias": "plain"}).creds
    assert (plain["model"], plain["provider"], plain["api_key"]) == ("vendor/p", "openrouter", "shared-secret")

    config = yaml.safe_load((home / "config.yaml").read_text())
    config["model_aliases"]["Lab"]["model"] = "newer-model"
    (home / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    assert _route({"model_alias": "lab"}).creds["model"] == "newer-model"

    # Only the opt-in key follows an alias: the same word as a plain model stays the parent's provider's model.
    bare = _route({"model": "lab"})
    assert (bare.error, bare.creds["model"], bare.creds["provider"]) == (None, "lab", None)


@pytest.mark.parametrize(("route", "reason"), [
    ({"model_alias": "missing"}, "'missing' is not configured"),
    ({"model_alias": "sonnet"}, "'sonnet' is not configured"),  # a built-in /model shortcut, not an entry
    ({"model_alias": ["lab"]}, "must be a string"),
    ({"model_alias": "lab", "model": "x", "api_key": "k"}, "also sets model, api_key"),
])
def test_an_alias_route_core_cannot_resolve_is_refused(home: Path, route: dict[str, Any], reason: str) -> None:
    refused = _route(route)
    assert refused.creds == {} and reason in (refused.error or "")


def _aliases(home: Path, **entries: dict[str, str]) -> None:
    config = yaml.safe_load((home / "config.yaml").read_text())
    config["model_aliases"].update(entries)
    (home / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")


@pytest.mark.parametrize("url", [{}, {"base_url": "https://openrouter.ai/api/v1"}, {"base_url": "https://lab.example/v1"}])
def test_an_alias_whose_own_key_is_not_set_is_refused(home: Path, url: dict[str, str]) -> None:
    base = {"model": "m", "provider": "openrouter", **url}
    _aliases(home, env={**base, "key_env": "UNSET_KEY"}, ref={**base, "api_key": "${UNSET_KEY}"},
             empty={**base, "api_key": "${}"}, keyless=base)
    for name in ("env", "ref"):
        error = _route({"model_alias": name}).error or ""
        assert "reads UNSET_KEY, which is not set" in error and "config set UNSET_KEY" in error
    assert "names no variable" in (_route({"model_alias": "empty"}).error or "")
    assert _route({"model_alias": "keyless"}).error is None


def test_an_alias_ref_that_expands_to_blank_does_not_select_the_shared_account(
    home: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TEAM_KEY", "")
    base = {"model": "m", "provider": "openrouter"}
    _aliases(home, team={**base, "api_key": "${TEAM_KEY}"}, joined={**base, "api_key": "${env:TEAM_KEY}${TEAM_KEY}"},
             shared=base)
    assert _route({"model_alias": "shared"}).error is None
    for name in ("team", "joined"):
        route = _route({"model_alias": name})
        assert "reads TEAM_KEY, which is not set" in (route.error or "")
        assert route.creds.get("api_key") != "shared-secret"


def test_named_local_alias_accepts_a_placeholder(home: Path) -> None:
    config = yaml.safe_load((home / "config.yaml").read_text())
    url = "http://127.0.0.1:9/v1"
    config["providers"] = {"mylocal": {"name": "mylocal", "base_url": url}}
    (home / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    _aliases(home, local={"model": "m", "provider": "mylocal", "api_key": "dummy"})
    route = _route({"model_alias": "local"})
    assert route.error is None
    assert (route.creds["base_url"], route.creds["api_key"]) == (url, "no-key-required")


def test_an_alias_with_its_own_key_refuses_the_app_server_login(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "default-key")
    config = yaml.safe_load((home / "config.yaml").read_text())
    config["model"] = {"provider": "openai", "default": "gpt-5.5", "openai_runtime": "codex_app_server"}
    (home / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    base = {"model": "gpt-5.5", "provider": "openai"}
    _aliases(home, team={**base, "api_key": "team-key"}, login=base)
    assert _route({"model_alias": "login"}).creds["api_mode"] == "codex_app_server"
    route = _route({"model_alias": "team"})
    assert (route.error is not None, route.creds.get("api_mode")) == (True, None)


def test_an_alias_key_its_provider_cannot_use_is_refused(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from hermes_cli import runtime_provider
    from hermes_cli.auth import AuthError

    def login() -> dict[str, str]:
        return {"api_key": "saved-login", "base_url": "https://api.x.ai/v1"}

    monkeypatch.setattr(runtime_provider, "resolve_xai_oauth_runtime_credentials", login)
    _aliases(home, own={"model": "grok", "provider": "xai-oauth", "api_key": "alias-secret"},
             login={"model": "grok", "provider": "xai-oauth"})
    error = _route({"model_alias": "own"}).error or ""
    assert "does not take a key of its own" in error and "secret" not in error and "saved-login" not in error
    assert _route({"model_alias": "login"}).creds["api_key"] == "saved-login"

    # A configured fallback runs on its own credentials.
    def signed_out() -> dict[str, str]:
        raise AuthError("signed out", provider="xai-oauth")

    monkeypatch.setattr(runtime_provider, "resolve_xai_oauth_runtime_credentials", signed_out)
    backup = _route({"model_alias": "own", "fallback_providers": [{"provider": "openrouter", "model": "backup"}]})
    assert (backup.error, backup.creds["model"], backup.creds["api_key"]) == (None, "backup", "shared-secret")


@pytest.mark.parametrize("quoted", [
    "HTTPS://user:pw-secret@LAB.example:443/v1/", "HTTPS://user:pw-secret@LAB.example:443/v1",
    "https://user:pw-secret@lab.example/v1", "https://user:pw-secret@lab.example/v1/",
])
def test_an_alias_error_hides_its_urls_credentials_in_every_spelling(
    home: Path, monkeypatch: pytest.MonkeyPatch, quoted: str,
) -> None:
    from agent.subagents import route_alias

    def refuse(*args: Any, **kwargs: Any) -> dict[str, Any]:
        raise ValueError(f"bad endpoint {quoted} here")

    _aliases(home, trail={"model": "m", "base_url": "HTTPS://user:pw-secret@LAB.example:443/v1/", "api_key": "k"})
    monkeypatch.setattr(route_alias, "_resolve_delegation_credentials", refuse)
    error = _route({"model_alias": "trail"}).error or ""
    assert "bad endpoint https://LAB.example:443/v1" in error and "secret" not in error


def test_a_child_keeps_its_alias_key_when_the_provider_has_a_pool(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The parent's pool serves the same provider and endpoint; leasing from it would bill the wrong key."""
    built: dict[str, Any] = {}

    def agent(**kwargs: Any) -> MagicMock:
        built.update(kwargs)
        return MagicMock(session_id="child", _credential_pool=None)

    monkeypatch.setattr("run_agent.AIAgent", agent)

    def pool_of(alias: str) -> Any:
        route = _route({"model_alias": alias})
        child = spawn._build_child_agent(
            task_index=0, goal="g", context=None, toolsets=None, model=route.creds["model"], max_iterations=5,
            task_count=1, parent_agent=_parent(), **spawn._route_overrides(route))
        return child._credential_pool

    assert pool_of("metered") is None and built["api_key"] == "metered-secret"
    assert pool_of("plain") is not None
