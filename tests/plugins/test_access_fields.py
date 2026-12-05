"""Fields plugins add to access groups: ``ctx.register_access_fields`` and the process-wide registry
in ``hermes_cli.access_fields`` (schema checks, values passed on only when valid, a provider that
loads twice registering once, unloading taking the fields back), and the ``access_group_fields``
hook, bounded, staying out of ``hooks.outbound`` webhooks and shell hooks. Discovery runs in its own
process with its own ``HERMES_HOME``: the registry, ``VALID_HOOKS`` and the plugin manager are bound
at import."""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from hermes_cli import access_fields
from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest

_ROOT = Path(__file__).resolve().parents[2]
SCHEMA = {"tenant": {"type": "str", "description": "expected tenant"}, "key": {"type": "env_name"},
          "read": {"type": "list"}, "recall": {"type": "bool"}, "budget": {"type": "int", "default": 4000},
          "ratio": {"type": "float"}}


@pytest.fixture(autouse=True)
def _registry(monkeypatch):
    monkeypatch.setattr(access_fields, "_schemas", {})
    monkeypatch.setattr(access_fields, "_holders", {})


@pytest.mark.parametrize("schema, problem", [
    ({}, "expected a mapping"),
    ({f"f{i}": {"type": "str"} for i in range(17)}, "more than 16 fields"),
    ({"Key": {"type": "str"}}, "names are lowercase"),
    ({"a.b": {"type": "str"}}, "names are lowercase"),
    ({"key": {"type": "secret"}}, "type one of"),
    ({"key": {"type": "str", "required": True}}, "type one of"),
    ({"key": "str"}, "type one of"),
    ({"key": {"type": "env_name", "default": "lower"}}, "default is not a valid env_name"),
    ({"key": {"type": "str", "description": 3}}, "description must be text"),
])
def test_an_invalid_schema_is_refused_and_registers_nothing(schema, problem):
    with pytest.raises(ValueError, match=problem):
        access_fields.register("kb", schema)
    assert access_fields.schema_for("kb") is None


def test_values_pass_only_against_a_registered_schema():
    assert access_fields.validate("kb", {"tenant": "acme"}) == ("kb: no field schema is registered",)
    access_fields.register("kb", SCHEMA)
    assert access_fields.validate("kb", {"tenant": "acme", "key": "KB_KEY_1", "read": ["a:k"], "recall": False,
                                         "budget": 0, "ratio": 2}) == ()
    problems = access_fields.validate("kb", {
        "tenant": "x" * 513, "key": "kb_key", "read": ["a"] * 65, "recall": "yes", "budget": True,
        "ratio": float("nan"), "other": 1})
    assert problems == (
        "kb.tenant: longer than 512 characters",
        "kb.key: expected the name of a .env variable (A-Z, 0-9, _; up to 64 characters)",
        "kb.read: more than 64 items", "kb.recall: expected true or false", "kb.budget: expected a whole number",
        "kb.ratio: expected a number", "kb.other: not a registered field")
    assert access_fields.validate("kb", {"read": ["x" * 257]}) == (
        "kb.read: every item must be text of up to 256 characters",)
    assert access_fields.validate("kb", {"key": "A" * 65}) != ()
    assert "secret" not in " ".join(access_fields.validate("kb", {"tenant": ["secret"]}))  # names fields, not values


def test_valid_namespaces_pass_on_copies_of_set_values_only():
    access_fields.register("kb", SCHEMA)
    group_fields = {"kb": {"read": ["a:k"]}, "broken": {"x": 1}, "kb2": {"tenant": "t"}}
    access_fields.register("kb2", {"tenant": {"type": "int"}})
    passed = access_fields.valid_namespaces(group_fields)
    assert passed == {"kb": {"read": ["a:k"]}}  # no schema defaults filled in; invalid kb2 left out
    passed["kb"]["read"].append("b:k")
    assert group_fields["kb"]["read"] == ["a:k"]
    assert access_fields.valid_namespaces(None) == {}


def test_the_same_registration_again_changes_nothing_and_says_nothing(caplog):
    access_fields.register("kb", SCHEMA, holder="a")
    generation = access_fields.generation()
    with caplog.at_level(logging.DEBUG, logger="hermes_cli.access_fields"):
        access_fields.register("kb", SCHEMA, holder="a")
        access_fields.register("kb", {"tenant": {"type": "str"}}, holder="b")  # a subset: nothing new
    assert access_fields.generation() == generation
    assert [r for r in caplog.records if r.name == "hermes_cli.access_fields"] == []
    assert dict(access_fields.schema_for("kb")) == {
        name: access_fields.FieldSpec(spec["type"]) for name, spec in SCHEMA.items()}


def test_a_different_registration_merges_when_types_agree_else_the_first_stays(caplog):
    access_fields.register("kb", {"tenant": {"type": "str"}})
    access_fields.register("kb", {"tenant": {"type": "str"}, "base_rev": {"type": "int"}})
    assert set(access_fields.schema_for("kb")) == {"tenant", "base_rev"}
    with caplog.at_level(logging.WARNING, logger="hermes_cli.access_fields"):
        access_fields.register("kb", {"tenant": {"type": "list"}, "new": {"type": "bool"}})
    assert set(access_fields.schema_for("kb")) == {"tenant", "base_rev"}
    assert access_fields.schema_for("kb")["tenant"].type == "str"
    assert "changes the type of tenant" in caplog.text


def test_a_schema_stays_while_one_holder_still_has_it():
    access_fields.register("kb", SCHEMA, holder="home-a")
    access_fields.register("kb", SCHEMA, holder="home-b")
    access_fields.unregister("kb", holder="home-a")
    assert access_fields.schema_for("kb") is not None
    generation = access_fields.generation()
    access_fields.unregister("kb", holder="home-b")
    assert access_fields.schema_for("kb") is None and access_fields.generation() != generation


def test_a_profile_sees_only_the_schema_its_own_plugin_registered(tmp_path, caplog):
    """R7 and the values a profile's plugins get follow the plugin that profile loads: a newer version
    in another profile neither lends it fields nor keeps them once it unloads."""
    from hermes_constants import hermes_home_key
    a, b, c = (tmp_path / name for name in ("a", "b", "c"))
    access_fields.register("kb", {"read": {"type": "str"}}, holder=hermes_home_key(a))
    with caplog.at_level(logging.WARNING, logger="hermes_cli.access_fields"):
        access_fields.register("kb", {"read": {"type": "list"}}, holder=hermes_home_key(b))  # clashes: A's stays shared
    assert "changes the type of read" in caplog.text
    assert access_fields.schema_for("kb", home=c) is None
    assert access_fields.validate("kb", {"read": "x"}, home=c) == ("kb: no field schema is registered",)
    assert access_fields.valid_namespaces({"kb": {"read": ["x"]}}, home=b) == {"kb": {"read": ["x"]}}
    assert access_fields.valid_namespaces({"kb": {"read": ["x"]}}, home=a) == {}
    access_fields.unregister("kb", holder=hermes_home_key(a))
    assert access_fields.schema_for("kb")["read"].type == "list"  # rebuilt from the holder left


def test_plugin_context_registers_once_per_profile_and_unload_takes_it_back():
    manager = PluginManager()
    manifest = PluginManifest(name="kb", key="kb", source="user")
    first = PluginContext(manifest, manager).register_access_fields(SCHEMA)
    again = PluginContext(manifest, manager).register_access_fields(SCHEMA)  # a provider's second load
    assert again is first
    assert [r.kind for r in manager._ownership_ledger["kb"]] == ["access_fields"]
    with pytest.raises(ValueError):
        PluginContext(PluginManifest(name="bad", key="bad", source="user"), manager).register_access_fields(
            {"x": {"type": "dict"}})
    assert "bad" not in manager._ownership_ledger
    manager.unload("kb")
    assert access_fields.schema_for("kb") is None


def test_outbound_webhooks_refuse_the_access_group_fields_hook(caplog):
    from agent.outbound_webhooks import iter_configured_targets
    cfg = {"hooks": {"outbound": [
        {"url": "https://example.invalid/a", "events": ["access_group_fields"]},
        {"url": "https://example.invalid/b", "events": ["access_group_fields", "on_session_start"]},
    ]}}
    with caplog.at_level(logging.WARNING, logger="agent.outbound_webhooks"):
        targets = iter_configured_targets(cfg)
    assert [t.events for t in targets] == [["on_session_start"]]
    assert "'access_group_fields' is not sent to webhooks" in caplog.text


def test_access_group_fields_is_a_bounded_python_only_hook(caplog):
    """A shell hook's response parser has no channel for the prompt the hook returns."""
    from agent.shell_hooks import _parse_hooks
    from hermes_cli.plugins import VALID_HOOKS
    from hermes_cli.plugins_dispatch import _HOOK_TIMEOUT_BOUNDED_HOOKS

    assert "access_group_fields" in VALID_HOOKS and "access_group_fields" in _HOOK_TIMEOUT_BOUNDED_HOOKS
    specs, complete = _parse_hooks({"access_group_fields": [{"command": "/bin/true"}]})
    assert specs == [] and complete is True
    assert "Python-plugin-only" in caplog.text


_GENERAL = '''\
def register(ctx):
    ctx.register_access_fields({"tenant": {"type": "str"}})
    ctx.register_hook("access_group_fields", lambda **kw: {"prompt": "general"})
'''

_PROVIDER = '''\
from agent.memory_provider import MemoryProvider

class Provider(MemoryProvider):
    name = "{name}"
    def is_available(self): return True
    def initialize(self, session_id, **kwargs): pass
    def get_tool_schemas(self): return []

def register(ctx):
    ctx.register_memory_provider(Provider())
    ctx.register_access_fields({{"tenant": {{"type": "str"}}, "key": {{"type": "env_name"}}}})
    ctx.register_hook("access_group_fields", lambda **kw: {{"prompt": "{name}"}})
'''

_PROBE = textwrap.dedent('''\
    import json, sys
    import hermes_cli.plugins as plugins
    from hermes_cli import access_fields
    from plugins.memory import load_memory_provider
    report = {"v8b": hasattr(plugins.PluginContext, "register_access_fields"),
              "hook": "access_group_fields" in plugins.VALID_HOOKS}
    plugins.discover_plugins()
    report["after_discovery"] = sorted(n for n in ("general", "chosen", "other") if access_fields.schema_for(n))
    load_memory_provider("chosen"); load_memory_provider("chosen")
    load_memory_provider("other")
    report["after_provider_loads"] = sorted(n for n in ("general", "chosen", "other") if access_fields.schema_for(n))
    manager = plugins.get_plugin_manager()
    report["ledger"] = sorted(k for k, owned in manager._ownership_ledger.items()
                              for r in owned if r.kind == "access_fields")
    manager.unload("general")
    report["after_unload"] = sorted(n for n in ("general", "chosen", "other") if access_fields.schema_for(n))
    print(json.dumps(report))
''')


def _discover_in_own_process(tmp_path: Path) -> dict:
    home = tmp_path / "home"
    for name in ("general", "chosen", "other"):
        plugin = home / "plugins" / name
        plugin.mkdir(parents=True)
        (plugin / "plugin.yaml").write_text(f"name: {name}\nversion: 1.0.0\n", encoding="utf-8")
        source = _GENERAL if name == "general" else _PROVIDER.format(name=name)
        (plugin / "__init__.py").write_text(source, encoding="utf-8")
    (home / "config.yaml").write_text("plugins:\n  enabled: [general]\nmemory:\n  provider: chosen\n", encoding="utf-8")
    (tmp_path / "bundled").mkdir()
    env = {**os.environ, "HERMES_HOME": str(home), "HERMES_BUNDLED_PLUGINS": str(tmp_path / "bundled"),
           "HOME": str(tmp_path / "os-home"), "PYTHONPATH": str(_ROOT)}
    env.pop("HERMES_ENABLE_PROJECT_PLUGINS", None)
    proc = subprocess.run([sys.executable, "-c", _PROBE], cwd=tmp_path, env=env, capture_output=True, text=True,
                          timeout=120, check=False)
    assert proc.returncode == 0, (proc.stdout[-2000:], proc.stderr[-3000:])
    return json.loads(proc.stdout.strip().splitlines()[-1])


def test_discovered_plugins_register_fields_and_unloading_takes_them_back(tmp_path):
    report = _discover_in_own_process(tmp_path)
    assert report["v8b"] is True and report["hook"] is True
    assert "general" in report["after_discovery"]
    assert report["ledger"].count("general") == 1 and report["ledger"].count("chosen") == 1
    assert "general" not in report["after_unload"] and "chosen" in report["after_unload"]


def test_a_provider_memory_provider_does_not_select_registers_no_fields(tmp_path):
    """The memory provider collector lets only a load of the selected provider register
    access-group fields."""
    report = _discover_in_own_process(tmp_path)
    assert "chosen" in report["after_provider_loads"]
    assert "other" not in report["after_provider_loads"]
