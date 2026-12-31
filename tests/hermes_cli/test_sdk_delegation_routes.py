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
