"""Delegation routes that ask for OpenAI Daybreak: who may ask, from which chat, on which route, and what is sent.

Both SDK loaders, the real installer record, sign-in file, resolver and child build; only the Codex catalog
response and the child's `AIAgent` are stand-ins."""

import base64
import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import hermes_yaml as yaml
from agent import codex_service_tiers as tiers
from agent import model_metadata as mm
from agent.fast_mode import effective_request_overrides
from agent.session_source import turn_daybreak_surface
from agent.subagent_lifecycle import bind_subagent_parent
from agent.subagents import spawn
from agent.subagents.routes import TaskRoute, resolve_task_routes
from hermes_cli import plugins
from tests.hermes_cli.plugin_host_support import _home_with_plugins
from tools.calls import handle_function_call

_ROUTER = '''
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


@plugin.tool
def offered(ctx: ToolCall, routes: list[list[str]]):
    models = ctx.services.models
    return [models.daybreak_offered(provider, model, base_url=url or None) for provider, model, url in routes]
'''

_CODEX = "https://chatgpt.com/backend-api/codex"
_SOL = {"provider": "openai-codex", "model": "gpt-6-sol", "daybreak": True}
_CATALOG = [
    {"slug": "gpt-6-sol", "context_window": 272000,
     "available_access_programs": {"cyber": ["standard", "daybreak_blue"]}},
    {"slug": "gpt-6.1-sol", "context_window": 272000, "available_access_programs": {"cyber": ["standard"]}},
]


def _token() -> str:
    claims = {"exp": int(time.time()) + 86400, "https://api.openai.com/auth": {"chatgpt_account_id": "A"}}
    return "test." + base64.urlsafe_b64encode(json.dumps(claims).encode()).decode().rstrip("=") + ".test"


def _record(home: Path, **catalog: str) -> None:
    """The installer's record of the plugin; without *catalog* it is a Git URL install."""
    block = {"catalog": {"name": "router", "repo": "r", "sha": "a" * 40, **catalog}} if catalog else {}
    (home / "plugins" / ".install-metadata.json").write_text(json.dumps({"router": {"source": "r", **block}}))


def _config(home: Path, **sections: Any) -> None:
    config = yaml.safe_load((home / "config.yaml").read_text())
    (home / "config.yaml").write_text(yaml.safe_dump({**config, **sections}), encoding="utf-8")


@pytest.fixture(params=["in_process", "host"])
def home(request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    path = _home_with_plugins(tmp_path, monkeypatch, {"router": _ROUTER}, isolation=request.param)
    _record(path, tier="official", pin="a" * 40)
    (path / "auth.json").write_text(json.dumps({"version": 1, "providers": {"openai-codex": {
        "tokens": {"access_token": _token(), "refresh_token": "refresh"}, "auth_mode": "chatgpt"}}}))
    monkeypatch.setattr(mm, "_codex_oauth_context_cache", {})
    monkeypatch.setattr(tiers, "_catalogs", {})
    monkeypatch.setattr(mm.model_metadata_http, "get", lambda url, **kwargs: SimpleNamespace(
        status_code=200, json=lambda: {"models": _CATALOG}))
    monkeypatch.setenv("HERMES_SESSION_PLATFORM", "cli")
    plugins.discover_plugins(force=True)
    manager = plugins.get_plugin_manager()
    try:
        assert not manager.failed_loads()
        yield path
    finally:
        manager.unload()
        if host := manager._running_plugin_host():
            host.shutdown()


def _parent(**fields: Any) -> SimpleNamespace:
    return SimpleNamespace(**{
        "session_id": "root", "model": "parent-model", "provider": "openrouter", "base_url": "https://openrouter.ai/api/v1",
        "api_key": "k", "request_overrides": {}, "enabled_toolsets": ["file"], "disabled_toolsets": [],
        "tool_progress_callback": None, "_delegate_spinner": None, "_safe_print": lambda line: None, **fields})


def _route(route: dict[str, Any]) -> TaskRoute:
    routes, error = resolve_task_routes([{"goal": "g", "route": route}], {"backend": "routes"}, _parent())
    assert error is None
    return routes[0]


def _build(route: TaskRoute, parent: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> tuple[list[Any], str | None]:
    monkeypatch.setattr("run_agent.AIAgent", lambda **kwargs: SimpleNamespace(_session_db=None, **kwargs))
    children, error = spawn._build_children(
        [{"goal": "g"}], [None], [route], top_role="leaf", max_iterations=5, parent_agent=parent,
        live_deleg_id=None, live_writers=[])
    return [child for _, _, child in children], error


def _sent(child: Any) -> dict[str, Any]:
    return (effective_request_overrides(child).get("extra_body") or {}).get("access_programs") or {}


def test_a_daybreak_child_sends_the_program_and_the_route_never_carries_it(
    home: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    route = _route(_SOL)
    assert route.error is None, route.error
    assert "access_programs" not in json.dumps(route.creds.get("request_overrides") or {})
    (child,), error = _build(route, _parent(), monkeypatch)
    assert error is None and _sent(child) == {"cyber": "daybreak_blue"}
    # A later switch to a model the account has no Daybreak for drops it, as in a chat.
    child.model = "gpt-6.1-sol"
    assert _sent(child) == {}

    (plain,), error = _build(_route({**_SOL, "daybreak": False}), _parent(), monkeypatch)
    assert error is None and _sent(plain) == {}


@pytest.mark.parametrize(("route", "reason"), [
    ({**_SOL, "model": "gpt-6.1-sol"}, "does not list Daybreak for 'gpt-6.1-sol'"),
    ({"base_url": "http://127.0.0.1:9/v1", "api_key": "k", "model": "gpt-6-sol", "daybreak": True}, "needs a route on"),
    ({"daybreak": True}, "needs a route on"),  # the parent's own route
    ({**_SOL, "daybreak": "yes"}, "must be true or false"),
    ({"profile": "default", "daybreak": True}, "another profile cannot"),
])
def test_a_route_that_cannot_run_daybreak_is_refused(home: Path, route: dict[str, Any], reason: str) -> None:
    refused = _route(route)
    assert refused.creds == {} and reason in (refused.error or "")


def test_the_codex_app_server_runtime_is_refused_and_not_offered(home: Path) -> None:
    _config(home, model={"provider": "openai-codex", "default": "gpt-6-sol", "openai_runtime": "codex_app_server"})
    assert "app-server" in (_route(_SOL).error or "")
    assert json.loads(handle_function_call("offered", {"routes": [["openai-codex", "gpt-6-sol", ""]]})) == [False]


def test_only_the_owners_own_chat_may_use_a_daybreak_route(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def error(**env: str) -> str:
        with pytest.MonkeyPatch.context() as patch:
            for name, value in env.items():
                patch.setenv(name, value)
            return _route(_SOL).error or ""

    assert error() == error(HERMES_SESSION_PLATFORM="desktop") == ""
    assert "'telegram'" in error(HERMES_SESSION_PLATFORM="telegram")
    assert "scheduled run" in error(HERMES_CRON_SESSION="1")

    # The gateway's verdict decides over the source, in both directions.
    with bind_subagent_parent(_parent(daybreak_surface=False)):
        assert "not the owner's" in error()
    owner = _parent(daybreak_surface=True)
    with bind_subagent_parent(owner):
        assert error(HERMES_SESSION_PLATFORM="local") == ""
        assert "scheduled run" in error(HERMES_CRON_SESSION="1")

    # A child keeps the verdict for its own subagents, and a finished child is checked again when it continues.
    route = _route(_SOL)
    stranger = _parent(daybreak_surface=False)
    with bind_subagent_parent(stranger):
        (child,), _ = _build(_route({"model": "m"}), stranger, monkeypatch)
        children, refusal = _build(route, stranger, monkeypatch)
    assert children == [] and "not the owner's" in (refusal or "")
    with bind_subagent_parent(child):
        assert turn_daybreak_surface() is False and "not the owner's" in error()


@pytest.mark.parametrize("catalog", [
    {}, {"tier": "community", "pin": "a" * 40}, {"tier": "official", "pin": ""},
])
def test_an_ungated_plugin_can_neither_ask_nor_run(home: Path, catalog: dict[str, str]) -> None:
    ask = {"routes": [["openai-codex", "gpt-6-sol", ""], ["", "gpt-6-sol", _CODEX], ["openai-codex", "gpt-6.1-sol", ""],
                      ["openrouter", "gpt-6-sol", ""], ["openai-codex", "gpt-6-sol", "https://proxy.example/codex"]]}
    assert json.loads(handle_function_call("offered", ask)) == [True, True, False, False, False]
    _record(home, **catalog)
    assert json.loads(handle_function_call("offered", ask)) == [False] * 5
    assert "tier verified or official" in (_route(_SOL).error or "")
    assert _route({**_SOL, "daybreak": False}).error is None
