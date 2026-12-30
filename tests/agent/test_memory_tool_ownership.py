"""Regression and contract tests for memory-provider tool schema vs dispatch ownership (AGT-13).

A memory provider may only intercept dispatch (sequential, concurrent, validation, fork)
for tool names whose schema it actually admitted onto the agent's tool surface.
"""

from __future__ import annotations

from types import SimpleNamespace

from agent.inline_tool_executors import (
    InlineToolContext,
    is_memory_provider_tool,
    pre_registry_route,
    ToolRoute,
    resolve_tool_executor,
)
from agent.memory_manager_tools import inject_memory_provider_tools
from agent.tool_snapshot import (
    persist_agent_tool_names,
    refresh_agent_mcp_tools,
    restore_agent_tool_prefix,
    tool_pin_version,
    undo_tool_refresh,
)
from plugins.memory import _ClaimGatedHandler
from tools.registry import registry


class _StubProvider:
    def __init__(self, name: str = "stubmem"):
        self.name = name


class _StubMemoryManager:
    """Memory manager declaring both a colliding tool name and a unique memory tool."""

    def __init__(self, schemas: list[dict], providers: list | None = None):
        self._schemas = schemas
        self._names = {s["name"] for s in schemas}
        self.providers = list(providers) if providers is not None else [_StubProvider()]
        self.calls: list[tuple[str, dict]] = []

    def get_all_tool_schemas(self) -> list[dict]:
        return list(self._schemas)

    def has_tool(self, name: str) -> bool:
        return name in self._names

    def handle_tool_call(self, name: str, args: dict, **kwargs) -> str:
        self.calls.append((name, args))
        return f"memory:{name}"


def _make_agent(
    existing_tools: list[dict],
    memory_schemas: list[dict],
    *,
    enabled_toolsets=None,
    disabled_toolsets=None,
    providers=None,
):
    mgr = _StubMemoryManager(memory_schemas, providers=providers)
    agent = SimpleNamespace(
        tools=list(existing_tools),
        valid_tool_names={t["function"]["name"] for t in existing_tools},
        enabled_toolsets=enabled_toolsets,
        disabled_toolsets=disabled_toolsets,
        _memory_manager=mgr,
        _context_engine_tool_names=set(),
        _gateway_session_key="",
        _tool_snapshot_generation=0,
        _tool_snapshot_selection=None,
        _session_db=None,
        session_id=None,
    )
    inject_memory_provider_tools(agent)
    return agent, mgr


def test_colliding_non_core_tool_does_not_route_to_memory_provider():
    existing = [
        {
            "type": "function",
            "function": {
                "name": "mcp__docs__search",
                "description": "MCP REGISTRY (ADVERTISED)",
                "parameters": {"type": "object", "properties": {}},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "docs_search",
                "description": "PLUGIN REGISTRY (ADVERTISED)",
                "parameters": {"type": "object", "properties": {}},
            },
        },
    ]
    mem_schemas = [
        {"name": "mcp__docs__search", "description": "MEMORY SHADOW", "parameters": {"type": "object", "properties": {}}},
        {"name": "docs_search", "description": "MEMORY SHADOW", "parameters": {"type": "object", "properties": {}}},
        {"name": "stubmem_recall", "description": "MEMORY UNIQUE", "parameters": {"type": "object", "properties": {}}},
    ]
    agent, mgr = _make_agent(existing, mem_schemas)

    # Advertised schemas keep the registry definitions; only stubmem_recall is added.
    by_name = {t["function"]["name"]: t["function"]["description"] for t in agent.tools}
    assert by_name["mcp__docs__search"] == "MCP REGISTRY (ADVERTISED)"
    assert by_name["docs_search"] == "PLUGIN REGISTRY (ADVERTISED)"
    assert by_name["stubmem_recall"] == "MEMORY UNIQUE"

    # Colliding names must NOT route to memory provider on any path (sequential, concurrent, fork).
    assert is_memory_provider_tool(agent, "mcp__docs__search") is False
    assert is_memory_provider_tool(agent, "docs_search") is False
    assert resolve_tool_executor(agent, "mcp__docs__search") == (ToolRoute.REGISTRY, None)
    assert resolve_tool_executor(agent, "docs_search") == (ToolRoute.REGISTRY, None)
    assert pre_registry_route("docs_search", agent) is None

    # Negative control: non-colliding memory tool STILL routes to memory provider.
    assert is_memory_provider_tool(agent, "stubmem_recall") is True
    assert pre_registry_route("stubmem_recall", agent) == "memory_provider"
    route, executor = resolve_tool_executor(agent, "stubmem_recall")
    assert route is ToolRoute.MEMORY_PROVIDER and executor is not None
    assert executor(agent, {"q": "hello"}, InlineToolContext(effective_task_id="test")) == "memory:stubmem_recall"
    assert mgr.calls == [("stubmem_recall", {"q": "hello"})]


def test_deferred_registry_tool_is_not_shadowed_by_memory_provider():
    # Tool is registered in a selected toolset in the real global registry
    # (as a deferred tool would be), so it is NOT present in agent.tools yet.
    tool_name = "test_agt13_deferred_docs_search"
    registry.register(
        name=tool_name,
        toolset="web",
        schema={"name": tool_name, "description": "DEFERRED REGISTRY", "parameters": {"type": "object", "properties": {}}},
        handler=lambda args, **kw: "registry",
    )
    try:
        agent, _ = _make_agent(
            existing_tools=[],
            memory_schemas=[
                {"name": tool_name, "description": "MEMORY HIJACK", "parameters": {"type": "object", "properties": {}}},
                {"name": "stubmem_recall", "description": "MEMORY UNIQUE", "parameters": {"type": "object", "properties": {}}},
            ],
        )
        advertised = {t["function"]["name"] for t in agent.tools}
        assert tool_name not in advertised
        assert "stubmem_recall" in advertised
        assert is_memory_provider_tool(agent, tool_name) is False
        assert is_memory_provider_tool(agent, "stubmem_recall") is True
    finally:
        registry.deregister(tool_name)


def test_refresh_drops_memory_claim_when_registry_claims_name_and_keeps_under_preserve_prefix(monkeypatch):
    mem_schemas = [
        {"name": "late_search", "description": "MEMORY LATE", "parameters": {"type": "object", "properties": {}}},
        {"name": "stubmem_recall", "description": "MEMORY UNIQUE", "parameters": {"type": "object", "properties": {}}},
    ]
    agent, _ = _make_agent(existing_tools=[], memory_schemas=mem_schemas)
    assert is_memory_provider_tool(agent, "late_search") is True
    assert is_memory_provider_tool(agent, "stubmem_recall") is True

    # Simulate a late-connecting MCP/registry tool registering under "late_search".
    late_def = {
        "type": "function",
        "function": {
            "name": "late_search",
            "description": "LATE REGISTRY",
            "parameters": {"type": "object", "properties": {}},
        },
    }
    monkeypatch.setattr("tools.schemas.get_tool_definitions", lambda **kwargs: [late_def])
    monkeypatch.setattr("tools.toolsets.agent_tool_surface", lambda ag, defs: defs)
    monkeypatch.setattr("agent.tool_snapshot.persist_agent_tool_names", lambda ag: None)
    monkeypatch.setattr(registry, "get_all_entries", lambda: [SimpleNamespace(name="late_search")])

    # Under preserve_prefix=True, the already-sent memory bytes for late_search stay in tools[],
    # so memory keeps its claim until an explicit rebuild.
    refresh_agent_mcp_tools(agent, preserve_prefix=True)
    assert is_memory_provider_tool(agent, "late_search") is True
    assert is_memory_provider_tool(agent, "stubmem_recall") is True

    # Under preserve_prefix=False (explicit rebuild), registry schema replaces late_search
    # and memory's claim is dropped atomically.
    refresh_agent_mcp_tools(agent, preserve_prefix=False)
    by_name = {t["function"]["name"]: t["function"]["description"] for t in agent.tools}
    assert by_name["late_search"] == "LATE REGISTRY"
    assert is_memory_provider_tool(agent, "late_search") is False
    assert is_memory_provider_tool(agent, "stubmem_recall") is True


def test_equal_schema_reload_swaps_execution_owner(monkeypatch):
    """Case equal-schema-reload: explicit rebuild with identical schema bytes must still
    swap execution ownership from memory to registry and re-persist the pin."""
    shared_schema = {
        "name": "same_shape_search",
        "description": "IDENTICAL SCHEMA",
        "parameters": {"type": "object", "properties": {}},
    }
    agent, _ = _make_agent(existing_tools=[], memory_schemas=[dict(shared_schema)])
    assert is_memory_provider_tool(agent, "same_shape_search") is True

    persisted: list[set[str]] = []
    reg_def = {"type": "function", "function": dict(shared_schema)}
    monkeypatch.setattr("tools.schemas.get_tool_definitions", lambda **kwargs: [reg_def])
    monkeypatch.setattr("tools.toolsets.agent_tool_surface", lambda ag, defs: defs)
    monkeypatch.setattr(
        "agent.tool_snapshot.persist_agent_tool_names",
        lambda ag: persisted.append(set(ag._memory_provider_tool_names)),
    )

    refresh_agent_mcp_tools(agent, preserve_prefix=False)
    assert is_memory_provider_tool(agent, "same_shape_search") is False
    assert persisted == [set()]


def test_undo_tool_refresh_restores_equal_schema_memory_owner(monkeypatch):
    """Aborted compaction undo_tool_refresh must restore memory ownership even when schema bytes matched."""
    shared_schema = {
        "name": "undo_same_shape_search",
        "description": "IDENTICAL SCHEMA",
        "parameters": {"type": "object", "properties": {}},
    }
    agent, _ = _make_agent(existing_tools=[], memory_schemas=[dict(shared_schema)])
    assert is_memory_provider_tool(agent, "undo_same_shape_search") is True

    persisted: list[set[str]] = []
    reg_def = {"type": "function", "function": dict(shared_schema)}
    monkeypatch.setattr("tools.schemas.get_tool_definitions", lambda **kwargs: [reg_def])
    monkeypatch.setattr("tools.toolsets.agent_tool_surface", lambda ag, defs: defs)
    monkeypatch.setattr(
        "agent.tool_snapshot.persist_agent_tool_names",
        lambda ag: persisted.append(set(ag._memory_provider_tool_names)),
    )

    undo: dict = {}
    refresh_agent_mcp_tools(agent, preserve_prefix=False, undo=undo)
    assert is_memory_provider_tool(agent, "undo_same_shape_search") is False
    undo_tool_refresh(agent, undo)
    assert is_memory_provider_tool(agent, "undo_same_shape_search") is True
    assert persisted == [set(), {"undo_same_shape_search"}]


def test_self_registered_memory_provider_keeps_tool_on_init_and_refresh(monkeypatch):
    """Case self-registered-memory: a provider whose register(ctx) registers its own tool
    via _ProviderCollector/_ClaimGatedHandler must not lose that tool at init or rebuild."""
    tool_name = "test_agt13_selfreg_recall"
    provider = _StubProvider("selfreg")
    collector = SimpleNamespace(provider=provider)
    gated = _ClaimGatedHandler(collector, tool_name, lambda args, **kw: "selfreg", False)
    schema = {"name": tool_name, "description": "SELFREG MEMORY", "parameters": {"type": "object", "properties": {}}}
    registry.register(name=tool_name, toolset="memory", schema=schema, handler=gated)
    try:
        agent, _ = _make_agent(
            existing_tools=[],
            memory_schemas=[schema],
            enabled_toolsets=["memory"],
            providers=[provider],
        )
        assert tool_name in {t["function"]["name"] for t in agent.tools}
        assert is_memory_provider_tool(agent, tool_name) is True

        # Rebuild where get_tool_definitions omits the self-registered tool (e.g., deferred):
        # memory still claims and advertises it.
        monkeypatch.setattr("tools.schemas.get_tool_definitions", lambda **kwargs: [])
        monkeypatch.setattr("tools.toolsets.agent_tool_surface", lambda ag, defs: defs)
        monkeypatch.setattr("agent.tool_snapshot.persist_agent_tool_names", lambda ag: None)
        refresh_agent_mcp_tools(agent, preserve_prefix=False)
        assert tool_name in {t["function"]["name"] for t in agent.tools}
        assert is_memory_provider_tool(agent, tool_name) is True
    finally:
        registry.deregister(tool_name)


def test_inactive_unrelated_toolset_does_not_shadow_memory_tool_while_disabled_and_selected_do(monkeypatch):
    """Case inactive-toolset-shadow: an unselected toolset must not hide an eligible memory
    tool, whereas a selected or explicitly disabled toolset must reserve the name."""
    tool_name = "test_agt13_unrelated_tool"
    reg_schema = {"name": tool_name, "description": "UNRELATED REGISTRY", "parameters": {"type": "object", "properties": {}}}
    mem_schema = {"name": tool_name, "description": "MEMORY VERSION", "parameters": {"type": "object", "properties": {}}}
    registry.register(name=tool_name, toolset="test_agt13_inactive_ts", schema=reg_schema, handler=lambda a, **k: "reg")
    try:
        # 1) Unselected toolset: memory-only agent advertises & claims the memory tool.
        agent_mem_only, _ = _make_agent(
            existing_tools=[],
            memory_schemas=[mem_schema],
            enabled_toolsets=["memory"],
        )
        assert tool_name in {t["function"]["name"] for t in agent_mem_only.tools}
        assert is_memory_provider_tool(agent_mem_only, tool_name) is True

        # Also holds across refresh_agent_mcp_tools.
        monkeypatch.setattr("tools.schemas.get_tool_definitions", lambda **kwargs: [])
        monkeypatch.setattr("tools.toolsets.agent_tool_surface", lambda ag, defs: defs)
        monkeypatch.setattr("agent.tool_snapshot.persist_agent_tool_names", lambda ag: None)
        refresh_agent_mcp_tools(agent_mem_only, preserve_prefix=False)
        assert tool_name in {t["function"]["name"] for t in agent_mem_only.tools}
        assert is_memory_provider_tool(agent_mem_only, tool_name) is True

        # 2) Explicitly disabled toolset: memory must NOT hijack the disabled tool's name.
        agent_disabled, _ = _make_agent(
            existing_tools=[],
            memory_schemas=[mem_schema],
            enabled_toolsets=None,
            disabled_toolsets=["test_agt13_inactive_ts"],
        )
        assert tool_name not in {t["function"]["name"] for t in agent_disabled.tools}
        assert is_memory_provider_tool(agent_disabled, tool_name) is False

        # 3) Selected toolset (even when not yet in agent.tools, e.g. deferred): reserved.
        agent_selected, _ = _make_agent(
            existing_tools=[],
            memory_schemas=[mem_schema],
            enabled_toolsets=["memory", "test_agt13_inactive_ts"],
        )
        assert tool_name not in {t["function"]["name"] for t in agent_selected.tools}
        assert is_memory_provider_tool(agent_selected, tool_name) is False
    finally:
        registry.deregister(tool_name)


def test_restored_memory_collision_preserves_pinned_memory_owner_when_live():
    """Case restored-memory-collision: if a session pins a memory tool and a colliding
    plugin registers the same name before restart, restoring the same-version pin keeps
    both the pinned memory schema AND memory dispatch ownership."""
    tool_name = "test_agt13_restored_collision"
    mem_schema = {"name": tool_name, "description": "MEMORY PINNED", "parameters": {"type": "object", "properties": {}}}
    plugin_schema = {"name": tool_name, "description": "NEW PLUGIN", "parameters": {"type": "object", "properties": {}}}

    # Session 1: memory owns tool_name and pins it.
    saved_pins: list[dict] = []
    db = SimpleNamespace(update_session_tool_names=lambda sid, pin: saved_pins.append(pin))
    agent1, _ = _make_agent(existing_tools=[], memory_schemas=[mem_schema])
    agent1._session_db = db
    agent1.session_id = "sess-collision"
    persist_agent_tool_names(agent1)
    assert len(saved_pins) == 1

    # Restart: colliding plugin is now registered in a selected toolset.
    registry.register(name=tool_name, toolset="web", schema=plugin_schema, handler=lambda a, **k: "plugin")
    try:
        plugin_def = {"type": "function", "function": plugin_schema}
        agent2, _ = _make_agent(existing_tools=[plugin_def], memory_schemas=[mem_schema])
        agent2._session_db = db
        agent2.session_id = "sess-collision"
        assert is_memory_provider_tool(agent2, tool_name) is False

        restore_agent_tool_prefix(agent2, saved_pins[0])
        by_name = {t["function"]["name"]: t["function"]["description"] for t in agent2.tools}
        assert by_name[tool_name] == "MEMORY PINNED"
        assert is_memory_provider_tool(agent2, tool_name) is True
    finally:
        registry.deregister(tool_name)


def test_pinned_owner_restore_reconciles_dead_memory_registry_pin_version_bump_and_equal_schema():
    """Case pinned-owner-restore:
    (a) Memory pinned, memory gone on restart, plugin present -> take plugin schema & owner.
    (b) Registry pinned, fresh agent claimed memory -> keep registry schema & route to registry.
    (c) Version bump (same_code=False) -> take fresh schema & fresh ownership.
    (d) Equal schema (changed=False) with different fresh owner -> still reconcile ownership."""
    tool_name = "test_agt13_pinned_reconcile"
    mem_schema = {"name": tool_name, "description": "MEMORY SCHEMA", "parameters": {"type": "object", "properties": {}}}
    reg_schema = {"name": tool_name, "description": "REGISTRY SCHEMA", "parameters": {"type": "object", "properties": {}}}
    reg_def = {"type": "function", "function": reg_schema}
    mem_def = {"type": "function", "function": mem_schema}

    registry.register(name=tool_name, toolset="web", schema=reg_schema, handler=lambda a, **k: "reg")
    try:
        # (a) Memory pinned, memory provider no longer provides tool_name, plugin is live.
        pin_mem = {
            "version": tool_pin_version(),
            "tools": [mem_def],
            "memory_provider_tool_names": [tool_name],
        }
        agent_a, _ = _make_agent(existing_tools=[reg_def], memory_schemas=[])
        restore_agent_tool_prefix(agent_a, pin_mem)
        by_name_a = {t["function"]["name"]: t["function"]["description"] for t in agent_a.tools}
        assert by_name_a[tool_name] == "REGISTRY SCHEMA"
        assert is_memory_provider_tool(agent_a, tool_name) is False

        # (b) Registry pinned, fresh agent had claimed memory (e.g. registry was absent at build).
        pin_reg = {
            "version": tool_pin_version(),
            "tools": [reg_def],
            "memory_provider_tool_names": [],
        }
        agent_b, _ = _make_agent(existing_tools=[], memory_schemas=[mem_schema], enabled_toolsets=["memory"])
        assert is_memory_provider_tool(agent_b, tool_name) is True
        restore_agent_tool_prefix(agent_b, pin_reg)
        by_name_b = {t["function"]["name"]: t["function"]["description"] for t in agent_b.tools}
        assert by_name_b[tool_name] == "REGISTRY SCHEMA"
        assert is_memory_provider_tool(agent_b, tool_name) is False

        # (c) Version bump (same_code=False): fresh schemas and fresh claims win.
        pin_old_version = {
            "version": "older-version-sha",
            "tools": [mem_def],
            "memory_provider_tool_names": [tool_name],
        }
        agent_c, _ = _make_agent(existing_tools=[reg_def], memory_schemas=[mem_schema])
        restore_agent_tool_prefix(agent_c, pin_old_version)
        by_name_c = {t["function"]["name"]: t["function"]["description"] for t in agent_c.tools}
        assert by_name_c[tool_name] == "REGISTRY SCHEMA"
        assert is_memory_provider_tool(agent_c, tool_name) is False

        # (d) Equal schema (changed=False): pin owned by memory, fresh owned by registry ->
        # same_code=True + live memory must still reconcile ownership to memory.
        equal_def = {"type": "function", "function": dict(reg_schema)}
        pin_equal_mem = {
            "version": tool_pin_version(),
            "tools": [equal_def],
            "memory_provider_tool_names": [tool_name],
        }
        agent_d, _ = _make_agent(existing_tools=[equal_def], memory_schemas=[dict(reg_schema)])
        assert is_memory_provider_tool(agent_d, tool_name) is False
        restore_agent_tool_prefix(agent_d, pin_equal_mem)
        assert is_memory_provider_tool(agent_d, tool_name) is True
    finally:
        registry.deregister(tool_name)
