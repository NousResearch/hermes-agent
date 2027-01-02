"""Memory tools a provider registers through its own ``register(ctx)`` stay its own when another
instance of the same plugin registers the same tool name in between.

The registry holds one entry per tool name, so a second agent's load of the same provider plugin
replaces the first instance's registration. That newer entry must not reserve the name against the
first instance, which also advertised the tool and owns its handler: the first agent would lose the
tool (plugin tools are deferred behind tool search, so injection is its only way onto the surface)
and a call through the registry would reach the other instance.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from agent.inline_tool_executors import InlineToolContext, ToolRoute, resolve_tool_executor
from agent.memory_manager import MemoryManager
from agent.memory_manager_tools import inject_memory_provider_tools
from agent.tool_snapshot import refresh_agent_mcp_tools

_TOOL = "selfmem_recall"

_MODULE = '''
import itertools
import json
from functools import partial

from agent.memory_provider import MemoryProvider

_serial = itertools.count(1)


class SelfMem(MemoryProvider):
    def __init__(self):
        self.tag = f"instance-{next(_serial)}"

    @property
    def name(self):
        return "selfmem"

    def is_available(self):
        return True

    def initialize(self, session_id, **kwargs):
        self.session = session_id

    def get_tool_schemas(self):
        return [{"name": "selfmem_recall", "description": f"recall from {self.tag}",
                 "parameters": {"type": "object", "properties": {}}}]

    def handle_tool_call(self, tool_name, args, **kwargs):
        return json.dumps({"served_by": self.tag})


def register(ctx):
    provider = SelfMem()
    ctx.register_memory_provider(provider)
    for schema in provider.get_tool_schemas():
        ctx.register_tool(name=schema["name"], toolset="memory", schema=schema,
                          handler=partial(provider.handle_tool_call, schema["name"]))
'''


@pytest.fixture
def home(tmp_path, monkeypatch):
    root = tmp_path / ".hermes"
    plugin_dir = root / "plugins" / "selfmem"
    plugin_dir.mkdir(parents=True)
    (plugin_dir / "plugin.yaml").write_text("name: selfmem\nkind: exclusive\n", encoding="utf-8")
    (plugin_dir / "__init__.py").write_text("# MemoryProvider\n" + _MODULE, encoding="utf-8")
    (root / "config.yaml").write_text("memory:\n  provider: selfmem\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(root))
    from hermes_cli.plugins import _reset_plugin_managers_for_tests
    _reset_plugin_managers_for_tests()
    yield root
    _reset_plugin_managers_for_tests()


def _manager(home, provider, session):
    manager = MemoryManager()
    manager.add_provider(provider)
    manager.initialize_all(session_id=session, platform="cli", hermes_home=str(home))
    return manager


def _load(home, session):
    """One agent's provider load through real discovery: ``register(ctx)`` builds a fresh instance and
    registers its tool in the process-wide registry, replacing any earlier instance's entry."""
    from plugins.memory import load_memory_provider
    provider = load_memory_provider("selfmem")
    return provider, _manager(home, provider, session)


def _agent(manager):
    return SimpleNamespace(
        tools=[], valid_tool_names=set(), enabled_toolsets=["memory"], disabled_toolsets=None,
        _memory_manager=manager, _context_engine_tool_names=set(), _gateway_session_key="",
        _tool_snapshot_generation=0, _tool_snapshot_selection=None, _session_db=None, session_id=None,
    )


def _advertised(agent):
    return [t["function"]["description"] for t in agent.tools if t["function"]["name"] == _TOOL]


def _call(agent):
    route, executor = resolve_tool_executor(agent, _TOOL)
    if executor is None:
        return route, None
    return route, json.loads(executor(agent, {}, InlineToolContext(effective_task_id="t")))


def _assert_serves_itself(agent, provider):
    assert _advertised(agent) == [f"recall from {provider.tag}"]
    assert _call(agent) == (ToolRoute.MEMORY_PROVIDER, {"served_by": provider.tag})


def test_interleaved_loads_keep_each_instance_its_own_tool_on_injection_and_rebuild(home):
    a_provider, a_manager = _load(home, "a")
    b_provider, b_manager = _load(home, "b")  # lands between A's load and A's injection
    assert a_provider is not b_provider
    a_agent, b_agent = _agent(a_manager), _agent(b_manager)

    inject_memory_provider_tools(a_agent)
    inject_memory_provider_tools(b_agent)
    _assert_serves_itself(a_agent, a_provider)
    _assert_serves_itself(b_agent, b_provider)

    for agent in (a_agent, b_agent):
        refresh_agent_mcp_tools(agent, preserve_prefix=False)
    _assert_serves_itself(a_agent, a_provider)
    _assert_serves_itself(b_agent, b_provider)


def test_same_plugin_instance_that_never_registered_the_tool_does_not_claim_it(home):
    """Same plugin, same class, same advertised name, but no registration of its own: the newer
    entry stays a reservation against it, on injection and on rebuild."""
    b_provider, _ = _load(home, "b")
    stray = type(b_provider)()
    stray_agent = _agent(_manager(home, stray, "stray"))

    inject_memory_provider_tools(stray_agent)
    assert _advertised(stray_agent) == []
    assert _call(stray_agent) == (ToolRoute.REGISTRY, None)

    refresh_agent_mcp_tools(stray_agent, preserve_prefix=False)
    assert _advertised(stray_agent) == []
    assert _call(stray_agent) == (ToolRoute.REGISTRY, None)


def test_another_plugins_registration_of_the_same_name_still_reserves_it(home):
    """An instance's own earlier registration vouches only against a newer entry from its own plugin."""
    from plugins.memory import _ProviderCollector

    _, a_manager = _load(home, "a")
    _ProviderCollector("othermem").register_tool(
        _TOOL, "memory", {"name": _TOOL, "description": "other plugin",
                          "parameters": {"type": "object", "properties": {}}},
        lambda args, **kw: json.dumps({"served_by": "othermem"}))
    a_agent = _agent(a_manager)

    inject_memory_provider_tools(a_agent)
    assert _advertised(a_agent) == []
    assert _call(a_agent) == (ToolRoute.REGISTRY, None)
