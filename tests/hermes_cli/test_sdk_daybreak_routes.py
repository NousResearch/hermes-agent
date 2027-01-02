"""Delegation routes that ask for OpenAI Daybreak: from which chat, on which route and account, and what is sent.

Any plugin may ask, so the plugin here is a community install unless a test says otherwise.

Both SDK loaders, the real installer record, sign-in file, resolver and child build; only the Codex catalog
response and the child's `AIAgent` are stand-ins."""

import asyncio
import base64
import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

import hermes_yaml as yaml
from agent import codex_service_tiers as tiers
from agent import model_metadata as mm
from agent.fast_mode import effective_request_overrides
from agent.session_source import turn_daybreak_surface
from agent.subagent_lifecycle import bind_subagent_parent, get_active_subagent_parent
from agent.subagents import spawn
from agent.subagents.routes import TaskRoute, resolve_task_routes, route_context
from hermes_cli import plugins
from hermes_cli.plugin_sdk.facts import HostModels
from tests.hermes_cli.plugin_host_support import _home_with_plugins
from tools.calls import handle_function_call

_ROUTER = '''
from hermes_sdk import Plugin, ToolCall
from hermes_sdk.providers import DelegationProvider


class Routes(DelegationProvider):
    name = "routes"

    def task_parameters(self, config):
        return {"route": {"type": "object"}}

    def route_task(self, task, config, *, context=None):
        route = dict(task["route"])
        if route.pop("echo_owner", None):  # what the backend was told about the chat
            route["label"] = f"owner_chat={context.owner_chat}"
        return route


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


def _token(account: str = "A") -> str:
    claims = {"exp": int(time.time()) + 86400, "https://api.openai.com/auth": {"chatgpt_account_id": account}}
    return "test." + base64.urlsafe_b64encode(json.dumps(claims).encode()).decode().rstrip("=") + ".test"


def _sign_in(home: Path, account: str = "A") -> None:
    (home / "auth.json").write_text(json.dumps({"version": 1, "providers": {"openai-codex": {
        "tokens": {"access_token": _token(account), "refresh_token": "refresh"}, "auth_mode": "chatgpt"}}}))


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
    _record(path, tier="community", pin="a" * 40)
    _sign_in(path)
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


def _route(route: dict[str, Any], parent: SimpleNamespace | None = None) -> TaskRoute:
    routes, error = resolve_task_routes([{"goal": "g", "route": route}], {"backend": "routes"}, parent or _parent())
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


@pytest.mark.parametrize("route", [{"daybreak": True}, {"model": "gpt-6-sol", "daybreak": True}])
def test_a_route_that_inherits_the_parents_connection_is_judged_on_it(
    home: Path, monkeypatch: pytest.MonkeyPatch, route: dict[str, Any],
) -> None:
    codex = {"provider": "openai-codex", "base_url": _CODEX, "api_key": _token(), "api_mode": "codex_responses",
             "model": "gpt-6-sol" if "model" not in route else "gpt-6.1-sol"}
    parent = _parent(**codex)
    allowed = _route(route, parent)
    assert allowed.error is None, allowed.error
    (child,), error = _build(allowed, parent, monkeypatch)
    assert error is None and _sent(child) == {"cyber": "daybreak_blue"}

    for other, reason in (({"api_mode": "codex_app_server"}, "needs a route on"),
                          ({"base_url": "https://proxy.example/codex"}, "does not list Daybreak"),
                          ({"provider": "openrouter", "api_mode": "chat_completions"}, "needs a route on")):
        assert reason in (_route(route, _parent(**{**codex, **other})).error or "")
    if "model" not in route:
        assert "does not list" in (_route(route, _parent(**{**codex, "model": "gpt-6.1-sol"})).error or "")


def test_the_codex_app_server_runtime_is_refused_and_not_offered(home: Path) -> None:
    _config(home, model={"provider": "openai-codex", "default": "gpt-6-sol", "openai_runtime": "codex_app_server"})
    assert "app-server" in (_route(_SOL).error or "")
    assert json.loads(handle_function_call("offered", {"routes": [["openai-codex", "gpt-6-sol", ""]]})) == [False]


def test_only_the_owners_own_chat_may_use_a_daybreak_route(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def error(parent: SimpleNamespace | None = None, **env: str) -> str:
        with pytest.MonkeyPatch.context() as patch:
            for name, value in env.items():
                patch.setenv(name, value)
            return _route(_SOL, parent).error or ""

    assert error() == error(HERMES_SESSION_PLATFORM="desktop") == ""
    assert "'telegram'" in error(HERMES_SESSION_PLATFORM="telegram")
    assert "scheduled run" in error(HERMES_CRON_SESSION="1")

    # The gateway's verdict decides over the source, in both directions.
    owner = _parent(daybreak_surface=True)
    assert "not the owner's" in error(_parent(daybreak_surface=False))
    assert error(owner, HERMES_SESSION_PLATFORM="local") == ""
    assert "scheduled run" in error(owner, HERMES_CRON_SESSION="1")

    # Code with no agent in hand still reads the turn's.
    with bind_subagent_parent(_parent(daybreak_surface=False)):
        assert turn_daybreak_surface() is route_context().owner_chat is False


def test_a_subagent_started_outside_a_turn_keeps_its_chats_verdict(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The gateway runs /review between turns: no agent is bound and the session source reads `cli` again."""
    stranger, owner = _parent(daybreak_surface=False), _parent(daybreak_surface=True)
    assert get_active_subagent_parent() is None and route_context().source == "cli"

    assert "not the owner's" in (_route(_SOL, stranger).error or "")
    assert _route({"model": "m", "echo_owner": True}, stranger).label == "owner_chat=False"
    # A route checked for the owner is judged again on the child it builds (a continued child reuses its first one).
    checked = _route(_SOL, owner)
    children, refusal = _build(checked, stranger, monkeypatch)
    assert children == [] and "not the owner's" in (refusal or "")

    (child,), _ = _build(_route({"model": "m"}, stranger), stranger, monkeypatch)
    nested = _parent(daybreak_surface=child.daybreak_surface)
    assert "not the owner's" in (_route(_SOL, nested).error or "")
    (allowed,), error = _build(checked, owner, monkeypatch)
    assert error is None and allowed.daybreak is allowed.daybreak_surface is True


@pytest.mark.parametrize("install", [
    pytest.param({"tier": "community", "pin": "a" * 40}, id="community"),
    pytest.param({"tier": "official", "pin": ""}, id="unreviewed-commit"),
    pytest.param({"tier": "official", "pin": "a" * 40}, id="official"),
    pytest.param({}, id="git-url"),
    pytest.param(None, id="local"),
])
def test_any_installed_plugin_can_ask_for_daybreak_and_query_it(
    home: Path, monkeypatch: pytest.MonkeyPatch, install: dict[str, str] | None,
) -> None:
    if install is None:
        (home / "plugins" / ".install-metadata.json").unlink()
    else:
        _record(home, **install)
    ask = {"routes": [["openai-codex", "gpt-6-sol", ""], ["", "gpt-6-sol", _CODEX], ["openai-codex", "gpt-6.1-sol", ""],
                      ["openrouter", "gpt-6-sol", ""], ["openai-codex", "gpt-6-sol", "https://proxy.example/codex"]]}
    assert json.loads(handle_function_call("offered", ask)) == [True, True, False, False, False]
    route = _route(_SOL)
    assert route.error is None, route.error
    (child,), error = _build(route, _parent(), monkeypatch)
    assert error is None and _sent(child) == {"cyber": "daybreak_blue"}


@pytest.mark.parametrize(("launch", "served"), [("A", "B"), ("B", "A")])
def test_the_lookup_answers_for_the_served_profiles_own_account(
    home: Path, monkeypatch: pytest.MonkeyPatch, launch: str, served: str,
) -> None:
    """Only account A has Daybreak. The answer is a bare bool, so it names no account."""
    asked = []

    def catalog(url: str, **kwargs: Any) -> SimpleNamespace:
        asked.append(kwargs["headers"]["ChatGPT-Account-ID"])
        return SimpleNamespace(status_code=200, json=lambda: {"models": _CATALOG if asked[-1] == "A" else _CATALOG[1:]})

    monkeypatch.setattr(mm.model_metadata_http, "get", catalog)
    profile = home / "profiles" / "work"
    profile.mkdir(parents=True)
    (profile / "config.yaml").write_text("{}", encoding="utf-8")
    _sign_in(home, launch)
    _sign_in(profile, served)
    assert HostModels(lambda: profile).daybreak_offered("openai-codex", "gpt-6-sol") is (served == "A")
    assert asked == [served]


@pytest.mark.asyncio
@pytest.mark.parametrize("surface", ["cli", "tui", "gui", "tool", "telegram"])
async def test_a_limited_daybreak_child_resumes_only_for_the_owners_own_chat(
    home: Path, monkeypatch: pytest.MonkeyPatch, surface: str,
) -> None:
    """The scheduler's tick after a provider limit, on a real gateway and its session's own launch policy: a
    CLI, TUI or Desktop chat's transport is `local` with no source, so only the gateway's verdict tells whose chat it is."""
    from agent.subagents.auto_resume import tick
    from gateway.run_auto_resume import _start_continue
    from gateway.runtime_ownership import process_ownership
    from gateway.session_context import clear_session_vars, set_session_vars
    from gateway.session_local import create_local_session
    from persistence_assembly import close_stores_under
    from run_agent import AIAgent
    from tests.gateway.test_session_end_delegations import _local
    from tests.tools.test_delegate_auto_resume import _AlwaysLimited, _settled
    from tests.tools.test_delegate_continue import _parent as chat_parent
    from tests.tools.test_delegate_resumable import _db_rows

    _config(home, delegation={"backend": "routes", "auto_resume": True})
    process_ownership.reserve([home])  # the process whose scheduler may promise a resume
    runner, authority, _ref, actor = await _local(home, monkeypatch)
    endpoint = {"model": "parent-model", "provider": "custom", "base_url": "http://127.0.0.1:9/v1", "api_key": "k"}
    if surface == "telegram":
        platform, chat, key, session_id = surface, "42", "agent:main:telegram:dm:42", "messaging-chat"
        runner._session_model_overrides[key] = {**endpoint, "api_mode": "chat_completions"}
    else:
        ref = create_local_session(authority, actor, {"request_id": "chat", "source": surface, "toolsets": [], **endpoint})
        platform, chat, key = "local", ref.session_id, authority.sessions[ref.session_id].route
        session_id = runner.session_store.lookup_by_session_key(key).session_id
    parent = chat_parent(session_id)
    parent.daybreak_surface = True
    model, children = _AlwaysLimited(), []

    def agent(**kwargs: Any) -> Any:
        if kwargs.get("platform") == "gateway":
            return AIAgent(**kwargs)  # the scheduler's stand-in for the chat
        children.append(model(**kwargs))
        return children[-1]

    def start_child() -> str:
        tokens = set_session_vars(platform=platform, chat_id=chat, session_key=key, session_id=session_id)
        try:
            out = json.loads(spawn.delegate_task(tasks=[{"goal": "g", "route": _SOL}], background=True,
                                                 parent_agent=parent))
            _settled(out["delegation_id"])
            return out["subagent_ids"][0]
        finally:
            clear_session_vars(tokens)

    try:
        with patch("run_agent.AIAgent", side_effect=agent):
            sid = await asyncio.to_thread(start_child)
            resumed = await asyncio.to_thread(tick, lambda *args: _start_continue(runner, *args), capacity=3)
        record = _db_rows(parent)[sid][2]
        if surface in ("tool", "telegram"):  # another program's session and a messaging chat are not the owner's
            assert resumed == [] and len(model.turns) == 1
            assert "this chat is not the owner's" in record["auto_off"]
        else:
            assert resumed == [sid], record.get("auto_note")
            assert children[-1].daybreak is children[-1].daybreak_surface is True
    finally:
        close_stores_under(home)
