"""Memory-provider tool injection must honor the tool_search defer list.

``inject_memory_provider_tools`` appends provider schemas outright, after
``assemble_tool_defs`` has classified the registry defs, so a provider tool
named in ``tools.tool_search.defer`` used to ride in every full payload
anyway and the deferral bridge never saw it. The injection now skips the
outright append for a defer-listed name that is present in the tool
registry: the bridge serves it like any other deferred tool. A defer-listed
name with no registry entry keeps the outright append, so a provider whose
registry registration did not land loses nothing.
"""

from types import SimpleNamespace

import pytest

from agent.memory_manager_tools import inject_memory_provider_tools
from tools.deferral import ToolSearchConfig
from tools.registry import registry


def _schema(name):
    return {"name": name, "description": f"{name} description", "parameters": {"type": "object"}}


class _Manager:
    def __init__(self, schemas):
        self._schemas = schemas

    def get_all_tool_schemas(self):
        return list(self._schemas)


def _agent(schemas):
    return SimpleNamespace(
        tools=[{"type": "function", "function": {"name": "memory"}}],
        valid_tool_names=set(),
        enabled_toolsets=None,
        disabled_toolsets=None,
        _memory_manager=_Manager(schemas),
    )


def _config(defer_names):
    return ToolSearchConfig(
        enabled="on",
        threshold_pct=5.0,
        search_default_limit=5,
        max_search_limit=25,
        defer_tools=frozenset(defer_names),
    )


@pytest.fixture
def defer_config(monkeypatch):
    def _set(names):
        monkeypatch.setattr(
            "tools.deferral.load_config_readonly", lambda: _config(names)
        )

    return _set


@pytest.fixture
def registry_entries(monkeypatch):
    def _set(present):
        monkeypatch.setattr(
            registry,
            "get_entry",
            lambda name, **_kw: object() if name in present else None,
        )

    return _set


def _tool_names(agent):
    return [t["function"]["name"] for t in agent.tools]


def test_defer_listed_registered_provider_tool_is_not_appended(defer_config, registry_entries):
    defer_config({"deferred_provider_tool", "unregistered_deferred_tool"})
    registry_entries({"deferred_provider_tool"})
    agent = _agent([
        _schema("deferred_provider_tool"),
        _schema("unregistered_deferred_tool"),
        _schema("eager_provider_tool"),
    ])

    added = inject_memory_provider_tools(agent)

    # Only the eager tool and the defer-listed-but-unregistered tool are appended.
    assert added == 2
    assert _tool_names(agent) == ["memory", "unregistered_deferred_tool", "eager_provider_tool"]
    # The skipped tool is still a valid name: the session reaches it through the bridge.
    assert agent.valid_tool_names == {
        "deferred_provider_tool",
        "unregistered_deferred_tool",
        "eager_provider_tool",
    }


def test_no_defer_list_appends_everything(defer_config, registry_entries):
    defer_config(set())
    registry_entries({"deferred_provider_tool"})
    agent = _agent([_schema("deferred_provider_tool"), _schema("eager_provider_tool")])

    added = inject_memory_provider_tools(agent)

    assert added == 2
    assert _tool_names(agent) == ["memory", "deferred_provider_tool", "eager_provider_tool"]
