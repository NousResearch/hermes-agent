"""Agent and bridge lookups must agree across a plugin reload."""

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor, wait
from threading import Event
from types import SimpleNamespace

import pytest

from agent.tool_executor import _tool_search_scoped_names, _unwrap_tool_search_call
from run_agent import AIAgent
from tests.tools.plugin_sweep import NAME, TOOLSET, installed_probe, paused_reload
from tools import deferral
from tools.calls import handle_function_call
from tools.registry import registry

CALL = {"calls": [{"name": NAME, "arguments": {"n": 1}}]}


def unwrap(toolset=TOOLSET, call=CALL):
    return _unwrap_tool_search_call(SimpleNamespace(enabled_toolsets=[toolset]), "tool_call", call)


@pytest.mark.parametrize("scoped_names", [False, True])
def test_wait_for_plugin_registration(tmp_path, monkeypatch, scoped_names):
    with installed_probe(tmp_path, monkeypatch) as manager, ThreadPoolExecutor(max_workers=1) as pool:
        assert unwrap() == (NAME, {"n": 1}, None)
        started = Event()

        def resolve():
            started.set()
            if scoped_names:
                return NAME in _tool_search_scoped_names(SimpleNamespace(enabled_toolsets=[TOOLSET]))
            return unwrap()

        with paused_reload(manager, monkeypatch):
            read = pool.submit(resolve)
            assert started.wait(5)
            wait([read], timeout=1)
        assert read.result(timeout=5) == (True if scoped_names else (NAME, {"n": 1}, None))
        assert unwrap("file")[2] is not None


def test_reload_during_validation_does_not_return_a_stale_target(tmp_path, monkeypatch):
    with installed_probe(tmp_path, monkeypatch) as manager:
        validate = deferral.validate_deferred_call_args
        seen = []

        def replace(name, args):
            seen.append(name)
            result = validate(name, args)
            manager.discover_and_load(force=True)
            return result

        monkeypatch.setattr(deferral, "validate_deferred_call_args", replace)
        name, _, error = unwrap()
        assert name == "tool_call" and "reload" in error.lower()
        assert seen == [NAME]


def test_busy_loop_returns_a_temporary_failure(tmp_path, monkeypatch):
    async def resolve():
        return unwrap()

    with installed_probe(tmp_path, monkeypatch) as manager, paused_reload(manager, monkeypatch):
        name, _, error = asyncio.run(resolve())
        assert name == "tool_call" and error and "in progress" in error


def test_agent_and_bridge_agree_on_scope_and_schema(tmp_path, monkeypatch):
    with installed_probe(tmp_path, monkeypatch):
        assert unwrap("file")[2] == json.loads(handle_function_call("tool_call", CALL, enabled_toolsets=["file"]))["error"]
        bad = {"calls": [{"name": NAME, "arguments": {"n": []}}]}
        refusal = json.loads(handle_function_call("tool_call", bad, enabled_toolsets=[TOOLSET]))
        assert "parameters" in refusal
        assert json.loads(unwrap(call=bad)[2]) == refusal


@pytest.mark.parametrize("mode", ["sequential", "concurrent"])
def test_agent_executes_only_the_resolved_target_once(tmp_path, monkeypatch, mode):
    with installed_probe(tmp_path, monkeypatch) as manager:
        entry = registry.get_entry(NAME)
        original = entry.handler
        calls = []

        def tracked(args):
            calls.append(args)
            return original(args)

        monkeypatch.setattr(entry, "handler", tracked)
        hooks = []
        manager._hooks["pre_tool_call"] = [lambda **kw: hooks.append(kw["tool_name"])]
        agent = AIAgent(api_key="fixture", base_url="https://example.invalid/v1", model="fixture/model",
                        enabled_toolsets=[TOOLSET], quiet_mode=True, skip_context_files=True, skip_memory=True)
        try:
            tool = SimpleNamespace(id="call-probe", type="function",
                                   function=SimpleNamespace(name="tool_call", arguments=json.dumps(CALL)))
            response = SimpleNamespace(content="", tool_calls=[tool])
            execute = getattr(agent, f"_execute_tool_calls_{mode}")
            messages = []
            execute(response, messages, "task")
            assert json.loads(messages[-1]["content"]) == {"ok": True}
            assert messages[-1]["tool_call_id"] == "call-probe"
            agent.enabled_toolsets = ["file"]
            execute(response, messages, "task")
            assert "not available" in json.loads(messages[-1]["content"])["error"]
            assert hooks == [NAME]
            assert calls == [{"n": 1}]
        finally:
            agent.close()


def test_both_paths_use_the_reloaded_schema(tmp_path, monkeypatch):
    with installed_probe(tmp_path, monkeypatch) as manager:
        assert unwrap() == (NAME, {"n": 1}, None)
        plugin = tmp_path / "plugins" / "probe" / "__init__.py"
        plugin.write_text(plugin.read_text().replace('"type": "integer"', '"type": "object"'))
        manager.discover_and_load(force=True)
        name, _, error = unwrap()
        assert name == "tool_call"
        refusal = json.loads(error)
        assert refusal["parameters"]["properties"]["n"]["type"] == "object"
        assert json.loads(handle_function_call("tool_call", CALL, enabled_toolsets=[TOOLSET])) == refusal
