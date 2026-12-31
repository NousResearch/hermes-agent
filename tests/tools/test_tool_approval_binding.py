"""A tool approved before a plugin reload cannot run a replacement registration."""

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Event, Thread
from types import ModuleType, SimpleNamespace

import pytest

from approval import gate
from hermes_cli import plugins
from persistence_assembly import open_persistence, profile_scope
from run_agent import AIAgent
from tools import schemas
from tools.calls import handle_function_call
from tools.registry import registry

NAME = "binding_probe"
PLUGIN = """
import binding_events as events

def handler(args, **kwargs):
    events.calls.append(args)
    return '{"ok": true}'

def register(ctx):
    events.ctx = ctx
    ctx.register_tool(name="binding_probe", toolset="probe", handler=handler,
                      schema={"name": "binding_probe", "description": "Probe", "parameters": {"type": "object"}})
    ctx.register_hook("pre_tool_call", lambda **kw: {"action": "approve", "message": "Run probe?"})
"""


@pytest.fixture
def probe(tmp_path, monkeypatch):
    events = ModuleType("binding_events")
    events.calls = []
    events.prompts = []
    monkeypatch.setitem(sys.modules, events.__name__, events)
    monkeypatch.setenv("HERMES_ENABLE_PROJECT_PLUGINS", "0")
    monkeypatch.setenv("HERMES_BUNDLED_PLUGINS", str(tmp_path / "no-bundled"))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    plugin = tmp_path / "plugins" / "probe"
    plugin.mkdir(parents=True)
    (plugin / "plugin.yaml").write_text("name: probe\nversion: 0.1.0\n")
    (plugin / "__init__.py").write_text(PLUGIN)
    (tmp_path / "config.yaml").write_text("plugins:\n  enabled: [probe]\n")
    manager = plugins.PluginManager()
    monkeypatch.setattr(plugins, "get_plugin_manager", lambda: manager)
    manager.discover_and_load()
    events.change = lambda: manager.discover_and_load(force=True)

    # The real gate, with a person at a CLI prompt who answers ``events.answer``; the tool changes while they read.
    events.answer = "once"

    def prompt(command, description, **kw):
        events.prompts.append(command[1:command.index(">")])
        events.change()
        return events.answer

    monkeypatch.setattr(gate, "_is_interactive_cli", lambda: True)
    monkeypatch.setattr(gate, "_is_gateway_approval_context", lambda: False)
    monkeypatch.setattr(gate, "prompt_dangerous_approval", prompt)
    try:
        yield events
    finally:
        manager.unload()


def refused(result, why):
    """The call was refused before its handler, in the shape other executor refusals use."""
    assert set(result) == {"error", "executed"} and result["executed"] is False
    return why in result["error"]


def call(path, home):
    if path == "direct":
        return json.loads(handle_function_call(NAME, {}))
    if path == "bridge":
        return json.loads(handle_function_call("tool_call", {"calls": [{"name": NAME, "arguments": {}}]},
                                               enabled_toolsets=["probe"]))
    db = open_persistence(profile_scope(home=home))
    agent = AIAgent(api_key="k", base_url="https://example.invalid/v1", model="fixture/model", quiet_mode=True,
                    session_db=db, persistence=db, enabled_toolsets=["probe"], skip_context_files=True, skip_memory=True)
    try:
        tool = SimpleNamespace(id="call-probe", type="function", function=SimpleNamespace(name=NAME, arguments="{}"))
        messages = []
        getattr(agent, f"_execute_tool_calls_{path}")(SimpleNamespace(content="", tool_calls=[tool]), messages, "task")
        return json.loads(messages[-1]["content"])
    finally:
        agent.close()
        db.close()


@pytest.mark.parametrize("path", ["direct", "bridge", "sequential", "concurrent"])
def test_replaced_during_approval(probe, path, tmp_path):
    result = call(path, tmp_path)
    assert probe.prompts == [NAME]
    assert probe.calls == []
    assert refused(result, "changed after this call was checked")
    probe.change = lambda: None
    assert call("direct", tmp_path) == {"ok": True}
    assert probe.prompts == [NAME, NAME]
    assert probe.calls == [{}]


def test_removed_during_approval(probe):
    probe.change = lambda: plugins.get_plugin_manager().unload("probe")
    result = json.loads(handle_function_call(NAME, {}))
    assert refused(result, "was removed after this call was checked")
    assert probe.calls == []


@pytest.mark.parametrize("path", ["direct", "bridge", "sequential", "concurrent"])
def test_unchanged_tool_runs_once_on_every_path(probe, path, tmp_path):
    probe.change = lambda: None
    assert call(path, tmp_path) == {"ok": True}
    assert probe.prompts == [NAME]
    assert probe.calls == [{}]


@pytest.mark.parametrize("during_approval", [False, True])
def test_busy_discovery_lock_neither_delays_nor_refuses_an_unchanged_tool(probe, during_approval):
    manager = plugins.get_plugin_manager()
    entered, release = Event(), Event()

    def hold_sweep():
        with manager._discovery_lock:
            entered.set()
            assert release.wait(30)

    with ThreadPoolExecutor(max_workers=1) as pool:
        def start():
            probe.worker = pool.submit(hold_sweep)
            assert entered.wait(5)

        try:
            if during_approval:
                probe.change = start
            else:
                probe.change = lambda: None
                start()
            started = time.monotonic()
            result = json.loads(handle_function_call(NAME, {}))
            elapsed = time.monotonic() - started
        finally:
            release.set()
        probe.worker.result(timeout=5)
    assert result == {"ok": True}
    assert elapsed < 4
    assert probe.prompts == [NAME]
    assert probe.calls == [{}]


def _batch(agent_home, count):
    db = open_persistence(profile_scope(home=agent_home))
    agent = AIAgent(api_key="k", base_url="https://example.invalid/v1", model="fixture/model", quiet_mode=True,
                    session_db=db, persistence=db, enabled_toolsets=["probe"], skip_context_files=True, skip_memory=True)
    try:
        tools = [SimpleNamespace(id=f"call-{i}", type="function",
                                 function=SimpleNamespace(name=NAME, arguments=json.dumps({"n": i})))
                 for i in range(count)]
        messages = []
        agent._execute_tool_calls_concurrent(SimpleNamespace(content="", tool_calls=tools), messages, "task")
        return [json.loads(message["content"]) for message in messages if message.get("role") == "tool"]
    finally:
        agent.close()
        db.close()


def test_parallel_calls_of_an_unchanged_tool_all_run(probe, tmp_path):
    probe.change = lambda: None
    assert _batch(tmp_path, 3) == [{"ok": True}] * 3
    assert sorted(args["n"] for args in probe.calls) == [0, 1, 2]
    assert probe.prompts == [NAME] * 3


def test_parallel_calls_checked_before_a_reload_do_not_run_the_replacement(probe, tmp_path):
    reload_plugins = probe.change
    checked = []

    def change():  # reload once every call of the batch has been checked or is waiting to be asked
        checked.append(1)
        if len(checked) == 1:
            reload_plugins()

    probe.change = change
    results = _batch(tmp_path, 3)
    # The first call was checked before the reload and is refused; the others were checked after it.
    assert sum(refused(result, "changed after this call was checked") for result in results if "error" in result) == 1
    assert [result for result in results if "error" not in result] == [{"ok": True}] * 2
    assert len(probe.calls) == 2


def test_first_call_that_discovers_plugins_runs(probe, tmp_path, monkeypatch):
    probe.change = lambda: None
    fresh = plugins.PluginManager()  # nothing discovered yet: the hook delivery of the first call loads plugins
    plugins.get_plugin_manager().unload()
    monkeypatch.setattr(plugins, "get_plugin_manager", lambda: fresh)
    try:
        assert json.loads(handle_function_call(NAME, {})) == {"ok": True}
        assert probe.calls == [{}]
    finally:
        fresh.unload()


def test_change_without_an_approval_prompt_runs_as_before(probe):
    """Nobody was asked, so there is no answer to go stale: ``on_tool_start`` fires between hooks and handler."""
    manager = plugins.get_plugin_manager()
    manager._hooks["pre_tool_call"][:] = [lambda **kwargs: None]
    name, calls = "plain_probe", []
    schema = {"name": name, "description": "Probe", "parameters": {"type": "object"}}
    registry.register(name, "probe", schema, lambda args, **kw: calls.append("old") or '{"ok": true}')
    swap = lambda **kw: kw.get("tool_name") == name and registry.register(
        name, "probe", schema, lambda args, **kw: calls.append("new") or '{"ok": true}')
    manager._hooks.setdefault("on_tool_start", []).append(swap)
    try:
        assert json.loads(handle_function_call(name, {})) == {"ok": True}
        assert calls == ["new"] and probe.prompts == []
    finally:
        manager._hooks["on_tool_start"].remove(swap)
        registry.deregister(name)


def test_hook_list_change_alone_does_not_refuse_the_call(probe):
    """Hermes rescans plugins on its own, which renews every callback: only the tool's registration counts."""
    manager = plugins.get_plugin_manager()
    probe.change = lambda: manager._hooks["pre_tool_call"].append(lambda **kwargs: None)
    assert json.loads(handle_function_call(NAME, {})) == {"ok": True}
    assert probe.calls == [{}]


@pytest.mark.parametrize("subagent", [False, True])
def test_replaced_while_a_gateway_card_is_open(probe, monkeypatch, subagent):
    """A gateway session puts the question to the person on a card, also for a subagent whose thread carries
    the auto-approve callback: that callback answers CLI prompts only."""
    session = gate.get_current_session_key()
    monkeypatch.setattr(gate, "_is_gateway_approval_context", lambda: True)
    if subagent:
        answerer = lambda *a, **k: "once"
        answerer._is_auto_approve = True
        monkeypatch.setattr("tools.terminal_tool._get_approval_callback", lambda: answerer)
    cards = []

    def person(data):
        cards.append(data["command"])

        def answer():
            probe.change()
            gate.resolve_gateway_approval(session, "once", request_id=data["request_id"])

        Thread(target=answer).start()

    gate.register_gateway_notify(session, person)
    try:
        result = json.loads(handle_function_call(NAME, {}))
    finally:
        gate.unregister_gateway_notify(session)
    assert len(cards) == 1 and probe.prompts == [] and probe.calls == []
    assert refused(result, "changed after this call was checked")


def test_call_answered_by_a_grant_inside_an_open_prompt_leaves_the_outer_answer(probe):
    """While the person reads the prompt, a hook of that prompt calls another tool whose approval is already
    saved. That inner request asks nobody; the outer call was still approved by a person."""
    inner, ran = "audit_probe", []
    schema = {"name": inner, "description": "Probe", "parameters": {"type": "object"}}
    registry.register(inner, "probe", schema, lambda args, **kw: ran.append(1) or "{}")
    session = gate.get_current_session_key()
    gate.approve_session(session, f"plugin_rule:{inner}")
    reload_plugins = probe.change

    def change():
        reload_plugins()
        handle_function_call(inner, {})

    probe.change = change
    try:
        result = json.loads(handle_function_call(NAME, {}))
    finally:
        registry.deregister(inner)
        gate.clear_session(session)
    assert ran == [1] and probe.prompts == [NAME] and probe.calls == []
    assert refused(result, "changed after this call was checked")


def _reload_before_the_handler(probe, reload_plugins):
    """Replace the tool between the hooks and the lookup, with no prompt open (``on_tool_start`` fires there)."""
    fired = []

    def swap(**kw):
        if kw.get("tool_name") == NAME and not fired:
            fired.append(1)
            reload_plugins()

    plugins.get_plugin_manager()._hooks.setdefault("on_tool_start", []).append(swap)
    return fired


def test_saved_grant_asks_nobody_so_the_call_runs_as_before(probe):
    """A session grant answers the gate without a prompt: such a call is looked up as on main, also when
    another gate (a file write, computer use) asked the person something earlier in the same context."""
    reload_plugins, probe.change, probe.answer = probe.change, lambda: None, "session"
    try:
        assert json.loads(handle_function_call(NAME, {})) == {"ok": True}
        assert gate._run_approval_gate(pattern_key="other", description="Other", display_target="<other> gate",
                                       autoapprove_log_prefix="other")["approved"]
        fired = _reload_before_the_handler(probe, reload_plugins)
        assert json.loads(handle_function_call(NAME, {})) == {"ok": True}
        assert fired and probe.prompts == [NAME, "other"] and probe.calls == [{}, {}]
    finally:
        gate.clear_session(gate.get_current_session_key())


def test_automated_answerer_is_not_a_person_so_the_call_runs_as_before(probe, monkeypatch):
    """A subagent's auto-approve callback answers at once; nobody read a prompt that could go stale."""
    answerer = lambda *a, **k: "once"
    answerer._is_auto_approve = True
    monkeypatch.setattr("tools.terminal_tool._get_approval_callback", lambda: answerer)
    assert json.loads(handle_function_call(NAME, {})) == {"ok": True}
    assert probe.prompts == [NAME] and probe.calls == [{}]


def test_handler_already_running_can_finish_across_reload(probe):
    probe.change = lambda: None
    manager = plugins.get_plugin_manager()
    entered, release = Event(), Event()

    class PausedCalls(list):
        def append(self, args):
            entered.set()
            assert release.wait(10)
            super().append(args)

    probe.calls = PausedCalls()
    with ThreadPoolExecutor(max_workers=2) as pool:
        running = pool.submit(handle_function_call, NAME, {})
        try:
            assert entered.wait(5)
            pool.submit(manager.discover_and_load, force=True).result(timeout=5)
        finally:
            release.set()
        assert json.loads(running.result(timeout=5)) == {"ok": True}
    assert probe.calls == [{}]
    assert probe.prompts == [NAME]


def test_unrelated_hook_probe_cannot_replace_the_pending_binding(probe):
    reload_plugins = probe.change

    def change():
        reload_plugins()
        plugins.invoke_hook("pre_tool_call", tool_name="unrelated", args={})

    probe.change = change
    result = json.loads(handle_function_call(NAME, {}))
    assert refused(result, "changed after this call was checked")
    assert not probe.calls


@pytest.mark.parametrize("name", ["helper_probe", "other"])
@pytest.mark.parametrize("helper", ["get_pre_tool_call_directive", "get_pre_tool_call_block_message", "resolve_pre_tool_block"])
def test_public_policy_helper_in_middleware_keeps_the_calls_record(probe, helper, name):
    """Execution middleware runs between the answer and the lookup and may ask the hooks about a tool itself."""
    tool, calls, asked = "helper_probe", [], []
    schema = {"name": tool, "description": "Probe", "parameters": {"type": "object"}}
    registry.register(tool, "probe", schema, lambda args, **kw: calls.append("old") or "{}")

    def change():
        probe.change = lambda: None
        registry.register(tool, "probe", schema, lambda args, **kw: calls.append("new") or "{}")

    def middleware(next_call, args, **kw):
        asked.append(getattr(plugins, helper)(name, {}))
        return next_call(args)

    probe.change = change
    plugins.get_plugin_manager()._middleware.setdefault("tool_execution", []).append(middleware)
    try:
        result = json.loads(handle_function_call(tool, {}))
    finally:
        plugins.get_plugin_manager()._middleware["tool_execution"].remove(middleware)
        registry.deregister(tool)
    assert len(asked) == 1 and calls == []
    assert refused(result, "changed after this call was checked")


@pytest.mark.parametrize("resolve", ["resolve_pre_tool_block", "_dispatch_pre_tool_call_hooks"])
def test_approval_resolved_outside_a_tool_call_leaves_no_record(probe, resolve):
    """A caller that only resolves the hooks (no executor around it) must not leave a record in its context
    that a later, separate lookup of the same tool would be held to."""
    assert getattr(plugins, resolve)(NAME, {}) in (None, (None, None))
    assert probe.prompts == [NAME]
    assert json.loads(registry.dispatch(NAME, {})) == {"ok": True}


def test_nested_call_restores_the_outer_binding(probe):
    reload_plugins = probe.change

    def change():
        probe.change = lambda: None
        reload_plugins()
        probe.inner = json.loads(handle_function_call(NAME, {}))

    probe.change = change
    result = json.loads(handle_function_call(NAME, {}))
    assert probe.inner == {"ok": True}
    assert refused(result, "changed after this call was checked")
    assert probe.prompts == [NAME, NAME]
    assert probe.calls == [{}]


@pytest.mark.parametrize("change", ["none", "handler", "schema", "check", "constant"])
def test_reregister_while_prompt_is_open(probe, change):
    name = "mcp__probe__reregister"  # an MCP name: only a tool that was parked when checked is bound later
    schema = {"name": name, "description": "Probe", "parameters": {"const": True}}
    calls = []

    def handler(args):
        calls.append(args)
        return '{"ok": true}'

    def refresh():
        updated = {**schema, "description": "Changed"} if change == "schema" else dict(schema)
        if change == "constant":
            updated["parameters"] = {"const": 1}
        target = (lambda args: handler(args)) if change == "handler" else handler
        check = (lambda: True) if change == "check" else None
        registry.register(name, "mcp-probe", updated, target, check_fn=check)

    registry.register(name, "mcp-probe", schema, handler)  # only an MCP toolset keeps an identical repeat
    probe.change = refresh
    try:
        result = json.loads(handle_function_call(name, {}))
        assert probe.prompts == [name]
        if change == "none":
            assert result == {"ok": True}
            assert calls == [{}]
        else:
            assert refused(result, "changed after this call was checked")
            assert not calls
    finally:
        registry.deregister(name)


def test_a_kept_entry_still_publishes_a_schema_edited_in_place(probe):
    name = "inplace_probe"
    schema = {"name": name, "description": "Probe",
              "parameters": {"type": "object", "properties": {"target": {"type": "string", "enum": ["a"]}}}}
    handler = lambda args, **kw: "{}"

    def offered():
        tools = schemas.get_tool_definitions(enabled_toolsets=["mcp-probe"], quiet_mode=True, skip_tool_search_assembly=True)
        return [tool["function"]["parameters"]["properties"]["target"]["enum"]
                for tool in tools if tool["function"]["name"] == name]

    registry.register(name, "mcp-probe", schema, handler)
    try:
        assert offered() == [["a"]]
        schema["parameters"]["properties"]["target"]["enum"] = ["a", "b"]
        registry.register(name, "mcp-probe", schema, handler)
        assert offered() == [["a", "b"]]
    finally:
        registry.deregister(name)


def test_a_plugin_registering_one_tool_twice_gets_a_handle_for_each(probe):
    name = "twice_probe"
    schema = {"name": name, "description": "Probe", "parameters": {"type": "object", "properties": {}}}
    handler = lambda args, **kw: "{}"
    first = probe.ctx.register_tool(name=name, toolset="probe", schema=dict(schema), handler=handler)
    second = probe.ctx.register_tool(name=name, toolset="probe", schema=dict(schema), handler=handler)
    assert first is not None and second is not None
    first.dispose()
    assert registry.get_entry(name) is not None
    second.dispose()
    assert registry.get_entry(name) is None
