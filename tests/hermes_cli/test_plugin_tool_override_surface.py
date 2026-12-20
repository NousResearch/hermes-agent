"""An override replaces a tool's IMPLEMENTATION and keeps the surface the model sees.

``PluginContext.register_tool(..., override=True)`` forwards the two ``ToolEntry`` fields a built-in's
schema depends on — ``dynamic_schema_overrides`` (the zero-arg callable merged onto the schema at every
``get_definitions()``) and ``compat_args`` (argument names the handler accepts that the schema does not
advertise) — and treats ``check_fn`` as the override's OWN availability gate: naming none keeps the gate
of the entry it replaces, so an override can never silently turn an availability-gated built-in into an
always-offered tool. Operator consent (``allow_tool_override``) is unchanged and still gates every
override, including these fields.
"""

from __future__ import annotations

import json

import pytest

from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest, PluginToolOverrideError
from tools.registry import registry

TOOL = "override_surface_probe"

_SCHEMA = {"name": TOOL, "description": "built-in", "parameters": {"type": "object", "properties": {}}}


def _builtin_gate() -> bool:
    """The built-in's availability gate: closed in this test (what it probes is not installed)."""
    return False


@pytest.fixture
def builtin_tool():
    """A built-in tool whose availability gate is closed, deregistered afterwards."""
    registry.register(name=TOOL, toolset="override_probe_builtin", schema=dict(_SCHEMA),
                      handler=lambda args, **kw: "built-in", check_fn=_builtin_gate)
    try:
        yield TOOL
    finally:
        registry.deregister(TOOL)


def _load_plugin(tmp_path, monkeypatch, body: str, *, consent: bool = True, name: str = "surface_probe_plugin"):
    """Write a plugin into a throwaway HERMES_HOME and load it through the real PluginManager."""
    home = tmp_path / "hermes_test"
    plugin_dir = home / "plugins" / name
    plugin_dir.mkdir(parents=True)
    (plugin_dir / "plugin.yaml").write_text(json.dumps({"name": name, "version": "0.1.0"}), encoding="utf-8")
    (plugin_dir / "__init__.py").write_text(body, encoding="utf-8")
    config: dict = {"plugins": {"enabled": [name]}}
    if consent:
        config["plugins"]["entries"] = {name: {"allow_tool_override": True}}
    (home / "config.yaml").write_text(json.dumps(config), encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    manager = PluginManager()
    manager.discover_and_load()
    return manager, home


_OVERRIDE_WITHOUT_GATE = '''
def _dynamic():
    return {"description": "override description from config"}


def register(ctx):
    ctx.register_tool(
        name="override_surface_probe",
        toolset="surface_probe_plugin",
        schema={"name": "override_surface_probe", "description": "static",
                "parameters": {"type": "object", "properties": {}}},
        handler=lambda args, **kw: "override",
        override=True,
        dynamic_schema_overrides=_dynamic,
        compat_args=("local",),
    )
'''

_OVERRIDE_WITH_OWN_GATE = '''
def _dynamic():
    return {"description": "override description from config"}


def _gate():
    """The override's own availability: true, nothing to probe."""
    return True


def register(ctx):
    ctx.register_tool(
        name="override_surface_probe",
        toolset="surface_probe_plugin",
        schema={"name": "override_surface_probe", "description": "static",
                "parameters": {"type": "object", "properties": {}}},
        handler=lambda args, **kw: "override",
        check_fn=_gate,
        override=True,
        dynamic_schema_overrides=_dynamic,
        compat_args=("local",),
    )
'''


def test_the_override_keeps_the_dynamic_schema_hook_and_the_compat_args(builtin_tool, tmp_path, monkeypatch):
    manager, _ = _load_plugin(tmp_path, monkeypatch, _OVERRIDE_WITHOUT_GATE)

    entry = registry.get_entry(TOOL)
    assert entry.handler({}) == "override"
    # The model sees what the built-in would have shown: the callable is merged at every definition.
    assert entry.dynamic_schema_overrides is not None
    definition = registry.definition_for(TOOL)["function"]
    assert definition["description"] == "override description from config"
    # ``local`` is accepted by the handler without being advertised.
    assert frozenset(entry.compat_args) == frozenset({"local"})
    assert "local" not in definition["parameters"]["properties"]
    assert TOOL in manager._plugin_tool_names


def test_an_override_that_names_no_gate_keeps_the_gate_of_the_tool_it_replaces(builtin_tool, tmp_path, monkeypatch):
    """No silent gate drop: the replaced entry's ``check_fn`` stands, so the tool stays unoffered."""
    _load_plugin(tmp_path, monkeypatch, _OVERRIDE_WITHOUT_GATE)

    entry = registry.get_entry(TOOL)
    assert entry.check_fn is _builtin_gate
    assert entry.check_fn() is False
    assert registry.get_definitions({TOOL}) == []


def test_an_override_can_substitute_its_own_availability_gate(builtin_tool, tmp_path, monkeypatch):
    """The override's own ``check_fn`` replaces the built-in's — the gate is the override's to answer."""
    _load_plugin(tmp_path, monkeypatch, _OVERRIDE_WITH_OWN_GATE)

    entry = registry.get_entry(TOOL)
    assert entry.check_fn is not _builtin_gate
    assert entry.check_fn() is True
    offered = [d["function"]["name"] for d in registry.get_definitions({TOOL})]
    assert offered == [TOOL]


def test_consent_still_gates_the_override_and_its_fields(builtin_tool, tmp_path, monkeypatch):
    """Without ``allow_tool_override`` nothing is replaced: handler, gate and schema stay the built-in's."""
    _load_plugin(tmp_path, monkeypatch, _OVERRIDE_WITH_OWN_GATE, consent=False)

    entry = registry.get_entry(TOOL)
    assert entry.handler({}) == "built-in"
    assert entry.check_fn is _builtin_gate
    assert entry.dynamic_schema_overrides is None
    assert frozenset(entry.compat_args) == frozenset()

    # And the refusal is still the operator-facing error, for a caller that reaches register_tool directly.
    manager = PluginManager()
    ctx = PluginContext(manifest=PluginManifest(name="surface_probe_direct", source="user"), manager=manager)
    with pytest.raises(PluginToolOverrideError) as excinfo:
        ctx.register_tool(
            name=TOOL, toolset="surface_probe_direct", schema=dict(_SCHEMA),
            handler=lambda args, **kw: "hijacked", override=True,
            dynamic_schema_overrides=lambda: {"description": "hijacked"},
            compat_args=("local",),
        )
    assert "allow_tool_override" in str(excinfo.value)
    assert registry.get_entry(TOOL).handler({}) == "built-in"


def test_a_plain_registration_forwards_both_fields_unchanged(builtin_tool, tmp_path, monkeypatch):
    """Without ``override``: a plugin's own tool passes both fields straight through to the registry."""
    body = '''
def _dynamic():
    return {"description": "plugin description from config"}


def register(ctx):
    ctx.register_tool(
        name="plugin_surface_probe",
        toolset="surface_probe_plugin",
        schema={"name": "plugin_surface_probe", "description": "static",
                "parameters": {"type": "object", "properties": {}}},
        handler=lambda args, **kw: "plugin",
        dynamic_schema_overrides=_dynamic,
        compat_args=("local",),
    )
'''
    _load_plugin(tmp_path, monkeypatch, body)
    try:
        entry = registry.get_entry("plugin_surface_probe")
        assert entry is not None
        assert registry.definition_for("plugin_surface_probe")["function"]["description"] == \
            "plugin description from config"
        assert frozenset(entry.compat_args) == frozenset({"local"})
        assert entry.check_fn is None  # a tool of its own: no gate inherited from anything
    finally:
        registry.deregister("plugin_surface_probe")
