"""Delegation backends through `Services.backends`, and the turn's `RouteContext` in `route_task`."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import hermes_yaml as yaml
import pytest

from agent import delegation_backends
from agent.subagent_lifecycle import bind_subagent_parent
from agent.subagents.routes import resolve_task_routes
from hermes_cli import plugins
from tests.hermes_cli.plugin_host_support import _home_with_plugins
from tools.calls import handle_function_call

_ROUTER = """
import os
from hermes_sdk import CommandContext, Plugin, ToolCall
from hermes_sdk.providers import DelegationProvider, RouteContext

class Routes(DelegationProvider):
    name = "routes"
    summary = "Pick a named route"

    def route_task(self, task, config, context: RouteContext | None = None):
        assert isinstance(context, RouteContext)
        facts = (type(context).__name__, context.source, context.owner_chat, context.cron, os.getpid())
        return {"model": "m", "label": ":".join(map(str, facts))}

plugin = Plugin()
plugin.provider(Routes())

@plugin.tool
def edit_routes(ctx: ToolCall, family: str, session_key: str):
    backends = ctx.services.backends
    refused = 0
    for attempt in (lambda: backends.list(family), lambda: backends.config("rival"),
                    lambda: backends.update_config("rival", dict.clear),
                    lambda: backends.select("delegation", "routes", now=CommandContext("s", "", "cli", "cli"))):
        try:
            attempt()
        except ValueError:
            refused += 1
    backends.select("delegation", "routes", now=CommandContext("s", session_key, "cli", "cli"))
    seen = []

    def change(block):
        seen.append(dict(block))
        if len(seen) == 1:
            backends.update_config("routes", lambda inner: inner.update(other="writer"))
        block.setdefault("options", []).append({"name": "fast"})

    backends.update_config("routes", change)
    return {"rows": [[r.name, r.summary, r.available] for r in backends.list("delegation")],
            "selected": backends.selected("delegation"), "section": backends.section("delegation"),
            "config": backends.config("routes"), "seen": seen, "refused": refused}

@plugin.tool
def clear_routes(ctx: ToolCall):
    try:
        ctx.services.backends.update_config("routes", dict.clear)
    except PermissionError:
        return "refused"
    return "saved"
"""

_RIVAL = """
from hermes_sdk import Plugin
from hermes_sdk.providers import DelegationProvider

class Rival(DelegationProvider):
    name = "rival"

    def route_task(self, task, config, **kwargs):
        assert not kwargs
        return {"model": "r"}

plugin = Plugin()
plugin.provider(Rival())
"""

_LEGACY = """
from agent.delegation_provider import DelegationProvider

class Legacy(DelegationProvider):
    @property
    def name(self):
        return "legacy"

    def route_task(self, task, context):
        return {"label": context["backend"]}

def register(ctx):
    ctx.register_delegation_provider(Legacy())
"""


@pytest.fixture(params=["in_process", "host"])
def home(request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    mode = request.param
    home = _home_with_plugins(tmp_path, monkeypatch, {"router": _ROUTER, "rival": _RIVAL, "legacy": _LEGACY}, isolation=mode)
    with (home / "config.yaml").open("a") as config:
        config.write("delegation:\n  backends:\n    routes: {keep: 1}\n    rival: {secret: x}\n")
    plugins.discover_plugins(force=True)
    manager = plugins.get_plugin_manager()
    try:
        assert not manager.failed_loads()
        yield home, mode
    finally:
        manager.unload()
        if mode == "host":
            manager._plugin_host().shutdown()


def test_plugin_selects_a_backend_and_edits_only_its_own_settings(
    home: tuple[Path, str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    path, mode = home
    monkeypatch.setattr(delegation_backends, "_rebuild_requests", set())
    result = json.loads(handle_function_call("edit_routes", {"family": "terminal", "session_key": f"sk-{mode}"}))
    assert result["refused"] == 4, result
    assert result["rows"][0][0] == "default"
    assert ["routes", "Pick a named route", True] in result["rows"] and ["rival", "", True] in result["rows"]
    assert result["selected"] == "routes"
    assert result["seen"] == [{"keep": 1}, {"keep": 1, "other": "writer"}]
    saved = {"keep": 1, "other": "writer", "options": [{"name": "fast"}]}
    assert result["config"] == saved
    assert result["section"] == {"backend": "routes", "backends": {"routes": saved}}
    stored = yaml.safe_load((path / "config.yaml").read_text())["delegation"]
    assert stored == {"backend": "routes", "backends": {"routes": saved, "rival": {"secret": "x"}}}
    assert f"sk-{mode}" in delegation_backends._rebuild_requests
    monkeypatch.setattr("hermes_cli.config.is_managed", lambda: True)
    assert handle_function_call("clear_routes", {}) == "refused"
    assert yaml.safe_load((path / "config.yaml").read_text())["delegation"]["backends"]["routes"] == saved


def test_route_task_receives_the_turn_it_routes(home: tuple[Path, str], monkeypatch: pytest.MonkeyPatch) -> None:
    _, mode = home
    pid = os.getpid()
    config = {"backend": "routes"}
    monkeypatch.setenv("HERMES_CRON_SESSION", "1")
    routes, error = resolve_task_routes([{"goal": "nightly"}], config, None)
    assert error is None
    kind, source, owner, cron, where = (routes[0].label or "").split(":")
    assert (kind, source, owner, cron) == ("RouteContext", "cron", "None", "True")
    assert (int(where) == pid) == (mode == "in_process")
    monkeypatch.delenv("HERMES_CRON_SESSION")
    monkeypatch.setenv("HERMES_SESSION_PLATFORM", "telegram")
    with bind_subagent_parent(SimpleNamespace(daybreak_surface=False)):
        routes, error = resolve_task_routes([{"goal": "chat"}], config, None)
    assert error is None and (routes[0].label or "").split(":")[:4] == ["RouteContext", "telegram", "False", "False"]
    routes, error = resolve_task_routes([{"goal": "unchanged"}], {"backend": "rival"}, None)
    assert error is None and routes[0].error is None


def test_a_backend_that_named_its_config_parameter_context_still_routes(home: tuple[Path, str]) -> None:
    routes, error = resolve_task_routes([{"goal": "g"}], {"backend": "legacy"}, None)
    assert error is None and (routes[0].error, routes[0].label) == (None, "legacy")


@pytest.mark.parametrize(("route_task", "takes"), [
    (lambda task, config, context=None: {}, True),
    (lambda task, config, *, context: {}, True),
    (lambda *args, context=None: {}, True),
    (lambda task, config, **kwargs: {}, False),
    (lambda task, context: {}, False),
    (lambda task, *, context: {}, False),
])
def test_the_turn_context_goes_only_to_a_context_parameter_of_its_own(route_task, takes: bool) -> None:
    from agent.subagents.routes import _takes_context

    assert _takes_context(SimpleNamespace(route_task=route_task)) is takes
