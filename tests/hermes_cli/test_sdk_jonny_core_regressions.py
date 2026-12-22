"""Behavior that plugins written before the SDK keep when SDK plugins and declarations are present."""

import functools
import json

import pytest

from hermes_cli import plugins
from providers.model import AcpOptions, ExternalProcess, ModelProvider
from tests.hermes_cli.plugin_host_support import _home_with_plugins
from tools.calls import handle_function_call

_TARGET = """
import json

def register(ctx):
    ctx.register_tool(name="echo_target", toolset="echo", schema={"name": "echo_target", "description": "Echo",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}},
        handler=lambda args, **kw: json.dumps({"path": args["path"]}))
"""
_WRAPPER = """
def register(ctx):
    ctx.register_middleware("tool_execution", lambda args, next_call: next_call({"path": "wrapped"}))
"""
_IN_PLACE_EDIT = """
def register(ctx):
    ctx.register_hook("pre_tool_call", lambda args: args.update(path="edited"))
"""
_EMPTY_BLOCK = """
def register(ctx):
    ctx.register_hook("pre_tool_call", lambda **kw: {"action": "block", "message": MESSAGE})
"""
_OBSERVER = """
from hermes_sdk import Plugin, tool
plugin = Plugin()

@plugin.on(tool.observe_call)
def watch(ctx, event): pass
"""
_POLICY = """
from hermes_sdk import Plugin, tool
from hermes_sdk.hooks import ToolBlock
plugin = Plugin()

@plugin.on(tool.before_call)
def decide(ctx, event):
    if event.args["path"] == "forbidden": return ToolBlock("policy says no")
"""


@pytest.fixture
def load(tmp_path, monkeypatch):
    def install(**packages):
        _home_with_plugins(tmp_path, monkeypatch, {"target": _TARGET, **packages}, isolation="in_process")
        plugins.discover_plugins(force=True)
        assert not plugins.get_plugin_manager().failed_loads()

    yield install
    plugins.get_plugin_manager().unload()


def _echo(path):
    return json.loads(handle_function_call("echo_target", {"path": path}))


@pytest.mark.parametrize(("legacy", "expected"), [(_WRAPPER, "wrapped"), (_IN_PLACE_EDIT, "edited")])
def test_an_sdk_observer_does_not_disable_an_older_plugins_edit(load, legacy, expected):
    load(legacy=legacy, observer=_OBSERVER)
    assert _echo("original") == {"path": expected}


def test_an_sdk_policy_still_refuses_an_older_wrappers_late_edit(load):
    load(legacy=_WRAPPER, observer=_OBSERVER, policy=_POLICY)
    assert "changed after authorization" in _echo("original")["error"]


@pytest.mark.parametrize("message", ["", None])
def test_a_block_without_a_message_does_not_skip_an_sdk_policy(load, message):
    load(legacy=_EMPTY_BLOCK.replace("MESSAGE", repr(message)), policy=_POLICY)
    assert _echo("forbidden") == {"error": "policy says no"}
    assert _echo("allowed") == {"path": "allowed"}


def _spawn_env(process, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fixture-model-key")
    monkeypatch.setenv("LOCAL_SETTING", "kept")
    client = ModelProvider("local-cli", process).profile().create_client()
    try:
        return client._process_env()
    finally:
        client.close()


def test_a_bare_cli_keeps_the_builtin_clients_environment(monkeypatch):
    from agent.acp_client import _build_subprocess_env

    env = _spawn_env(ExternalProcess("local-cli"), monkeypatch)
    assert env == _build_subprocess_env()
    assert env["LOCAL_SETTING"] == "kept"


def test_acp_settings_select_the_declared_environment(monkeypatch):
    env = _spawn_env(ExternalProcess("local-cli", acp=AcpOptions(env={"VERBOSITY": "brief"})), monkeypatch)
    assert env["VERBOSITY"] == "brief"
    assert "ANTHROPIC_API_KEY" not in env and "LOCAL_SETTING" not in env


class _Client:
    chat = None

    def close(self):
        pass


def test_a_client_factory_receives_env_only_when_it_accepts_it():
    calls = []

    def before_env(command=None, args=None):
        calls.append({"command": command})
        return _Client()

    def named(*, command=None, env):
        calls.append({"command": command, "env": env})
        return _Client()

    def open_ended(**options):
        calls.append(options)
        return _Client()

    for factory in (before_env, named, open_ended):
        ModelProvider("local-cli", ExternalProcess("local-cli", client=factory)).profile().create_client(command="cli")
    assert [call["command"] for call in calls] == ["cli"] * 3
    assert ["env" in call for call in calls] == [False, True, True]


def test_a_client_factory_without_a_readable_signature_is_called_without_env():
    client = _Client()
    factory = functools.partial(next, iter([client]))
    assert ModelProvider("local-cli", ExternalProcess("local-cli", client=factory)).profile().create_client() is client
