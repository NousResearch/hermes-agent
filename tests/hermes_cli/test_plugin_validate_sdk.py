"""SDK admission is strict for new Python plugins, advisory everywhere else."""

import json

import pytest

from hermes_cli.agent_plugins import MCP_SCHEMA_V1, PLUGIN_SCHEMA_V1
from hermes_cli.plugin_validate import ValidationReport, validate_plugin_dir
from hermes_cli.plugin_validate_sdk import scan_plugin


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _check(path, source):
    from hermes_cli.plugin_validate_sdk import check_sdk_compliance

    _write(path / "main.py", source)
    report = ValidationReport()
    check_sdk_compliance(report, path, require_sdk=True)
    return report


def test_legacy_registration_warns_unless_required(tmp_path):
    _write(tmp_path / "plugin.yaml", "name: example\nversion: 1.0.0\ndescription: demo\n")
    _write(tmp_path / "__init__.py", "def register(ctx):\n    pass\n")
    report = validate_plugin_dir(tmp_path)
    assert report.ok, report.failures
    assert any("hermes_sdk" in warning for warning in report.warnings)
    strict = validate_plugin_dir(tmp_path, require_sdk=True)
    assert strict.exit_code == 1
    assert any("__init__.py:1" in error and "hermes_sdk" in error for error in strict.failures)


def test_legacy_hooks_only_warn_by_default(tmp_path):
    _write(tmp_path / "plugin.yaml", "name: demo\nversion: 1.0.0\ndescription: demo\n"
           "provides_hooks: [kanban_task_claimed, on_stream_delta]\n")
    _write(tmp_path / "HOOK.yaml", "name: legacy")
    _write(tmp_path / "__init__.py", 'def register(ctx):\n    ctx.register_hook("kanban_task_claimed", print)\n')
    report = validate_plugin_dir(tmp_path)
    assert report.ok and report.exit_code == 0, report.failures
    warnings = " ".join(report.warnings)
    assert "HOOK.yaml:1 legacy HOOK.yaml" in warnings
    assert "plugin.yaml:1 deprecated hook 'on_stream_delta'" in warnings
    assert "__init__.py:2 deprecated hook 'kanban_task_claimed'" in warnings


@pytest.mark.parametrize("statement, hook", [
    ("from hermes_sdk.hooks import on_kanban_worker_exited as exited", "on_kanban_worker_exited"),
    ("from hermes_sdk import hooks\n@plugin.on(hooks.kanban_task_claimed)\ndef fn(): pass", "kanban_task_claimed"),
    ("from hermes_sdk import hooks as events\nevents.kanban_task_completed", "kanban_task_completed"),
    ("import hermes_sdk.hooks as h\nh.on_stream_delta", "on_stream_delta"),
    ("import hermes_sdk.hooks\nhermes_sdk.hooks.kanban_task_blocked", "kanban_task_blocked"),
    ("import hermes_sdk as sdk\nsdk.hooks.on_kanban_dispatch_tick", "on_kanban_dispatch_tick"),
    ('ctx.register_hook("on_stream_end", fn)', "on_stream_end"),
    ('plugin.on("on_stream_start")', "on_stream_start"),
    ('ctx.register_hook(hook_name="on_kanban_task_updated", callback=fn)', "on_kanban_task_updated"),
    ('plugin.on(event="on_kanban_worker_spawned")', "on_kanban_worker_spawned"),
    ('ctx.register_hook(event="on_kanban_worker_stale_claim")', "on_kanban_worker_stale_claim"),
])
def test_strict_deprecated_hook_references(tmp_path, statement, hook):
    report = _check(tmp_path, "import hermes_sdk\n" + statement)
    assert report.exit_code == 1
    assert any(f"deprecated hook '{hook}' cannot be used by new plugins" in msg for msg in report.failures)


def test_strict_hook_manifests_and_exclusions(tmp_path):
    _write(tmp_path / "plugin.yml", "{kind: platform, provides_hooks: [null, {}, kanban_task_claimed]}")
    _write(tmp_path / "legacy" / "HOOK.yml", "")
    for skip in ("test", "tests", ".hidden", ".git"):
        _write(tmp_path / skip / "fixture" / "HOOK.yaml", "")
    assert scan_plugin(tmp_path).violations == [
        "plugin.yml:1 deprecated hook 'kanban_task_claimed' cannot be used by new plugins",
        "legacy/HOOK.yml:1 legacy HOOK.yaml is retired for new plugins; use @plugin.on(hooks.*) instead",
    ]


def test_gateway_hooks_never_get_public_api_exception(tmp_path, monkeypatch):
    monkeypatch.setattr("hermes_cli.plugin_validate_sdk.is_public_import", lambda *args: True)
    _write(tmp_path / "plugin.yaml", "kind: platform")
    report = _check(tmp_path, "from gateway import hooks\nfrom gateway.hooks import Handler")
    assert any("main.py:1 Hermes core import: gateway.hooks" in msg for msg in report.failures)
    assert any("main.py:2 Hermes core import: gateway.hooks.Handler" in msg for msg in report.failures)


def test_hook_checks_ignore_unrelated_names_and_nonliteral_events(tmp_path):
    report = _check(tmp_path, """
from hermes_sdk import hooks
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from hermes_sdk.hooks import on_stream_delta
plugin.on(hooks.pre_command)
plugin.on(hooks.on_tool_start)
ctx.register_hook(event_name, fn, label="on_stream_end")
other.on_stream_delta()
""")
    assert report.ok and not report.warnings


@pytest.mark.parametrize("hook_file", [False, True])
def test_strict_dispatch_returns_json_failure(tmp_path, capsys, hook_file):
    from argparse import Namespace

    from hermes_cli.plugins_cmd import plugins_command

    _write(tmp_path / "plugin.yaml", "name: example\nversion: 1.0.0\ndescription: demo\n")
    source = "def register(ctx): pass"
    if hook_file:
        _write(tmp_path / "HOOK.yaml", "name: legacy")
        source = "import hermes_sdk\n" + source
    _write(tmp_path / "__init__.py", source)
    with pytest.raises(SystemExit) as exit_info:
        plugins_command(Namespace(plugins_action="validate", path=str(tmp_path), require_sdk=True, json=True))
    assert exit_info.value.code == 1
    result = json.loads(capsys.readouterr().out)
    issue = "HOOK.yaml:1 legacy HOOK.yaml" if hook_file else "no runtime import of hermes_sdk"
    assert any(not c["ok"] and issue in c["detail"] for c in result["checks"])


def test_runtime_only_and_own_imports(tmp_path):
    plugin = tmp_path / "plugins" / "platforms" / "example"
    for skip in ("tests", "vendor", "_vendor", ".ci", "venv", "node_modules"):
        _write(plugin / skip / "foo.py", "import agent")
    _write(plugin / "lib" / "helper.py", "from hermes_sdk import Plugin as P")
    report = _check(plugin, """
import typing, requests
from . import tools
from plugins.platforms import example
import plugins.platforms.example.util
if typing.TYPE_CHECKING:
    import hermes_cli
    ctx._manager
""")
    assert report.ok, report.failures


def test_type_only_sdk_does_not_count_and_else_is_checked(tmp_path):
    report = _check(tmp_path, "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    import hermes_sdk\n"
                    "else:\n    import agent\n")
    detail = " ".join(report.failures)
    assert "main.py:1" in detail and "main.py:5" in detail and "agent" in detail


@pytest.mark.parametrize(("statement", "target"), [
    ("import os, tools.registry as r", "tools.registry"),
    ("from agent.memory_provider import MemoryProvider as Base", "agent.memory_provider"),
    ("from plugins import other", "plugins.other"),
    ("from hermes_sdk import Plugin, _runner as run", "hermes_sdk._runner"),
    ("from hermes_sdk._hook_codec import decode", "hermes_sdk._hook_codec"),
    ("import hermes_sdk._runner", "hermes_sdk._runner"),
    ("__import__('hermes_state')", "hermes_state"),
    ("import importlib as il; il.import_module('providers')", "providers"),
    ("from importlib import import_module as load; load(name='gateway.run')", "gateway.run"),
    ("importlib.import_module('hermes_cli.config')", "hermes_cli.config"),
    ("importlib.import_module('._runner', package='hermes_sdk')", "hermes_sdk._runner"),
    ("__import__('hermes_sdk', fromlist=['_runner'])", "hermes_sdk._runner"),
    ("ctx._manager.register()", "ctx._manager"),
    ("ctx._staged = []", "ctx._staged"),
])
def test_violations_despite_public_sdk_import(tmp_path, statement, target):
    report = _check(tmp_path, "import hermes_sdk as sdk\n" + statement)
    assert any("main.py:2" in error and target in error and "hermes_sdk" in error for error in report.failures)


def test_all_core_packages_are_out_of_bounds(tmp_path):
    core = ("hermes_cli agent gateway tools providers persistence cron tui_gateway hermes_state "
            "run_agent model_tools pm utils speech browser approval bots terminal_backends "
            "session_rules acp_adapter cli plugins.other").split()
    report = _check(tmp_path, "import hermes_sdk, " + ", ".join(core))
    for name in core:
        assert any(f"core import: {name}." in failure for failure in report.failures), name


def test_non_python_plugins(tmp_path):
    _write(tmp_path / "plugin.yaml", "name: example\nversion: 1.0.0\ndescription: demo\nprovides_locales: [pl]\n")
    _write(tmp_path / "locales" / "pl.yaml", "approval:\n  denied: Denied\n")
    report = validate_plugin_dir(tmp_path, require_sdk=True)
    assert report.ok, report.failures
    (tmp_path / "plugin.yaml").unlink()
    _write(tmp_path / "plugin.json", json.dumps({"name": "example", "$schema": PLUGIN_SCHEMA_V1}))
    _write(tmp_path / "mcp.json", json.dumps({"$schema": MCP_SCHEMA_V1, "mcpServers": {}}))
    _write(tmp_path / "desktop" / "plugin.js", "export default {}")
    report = validate_plugin_dir(tmp_path, require_sdk=True)
    assert report.ok, report.failures


def test_fixed_name_sdk_plugin_validates_with_no_private_import_warnings(tmp_path):
    _write(
        tmp_path / "plugin.yaml",
        "name: fixed-sdk-demo\nversion: 1.0.0\ndescription: SDK plugin\n"
        "provides_tools: [greet]\nprovides_hooks: [on_tool_start, pre_command]\n",
    )
    _write(
        tmp_path / "__init__.py",
        "from hermes_sdk import Plugin, hooks\n\n"
        "plugin = Plugin('fixed-sdk-demo')\n\n"
        "@plugin.tool\n"
        "def greet(name: str) -> str:\n"
        "    return f'hi {name}'\n\n"
        "@plugin.on(hooks.on_tool_start)\n"
        "def observe(event: hooks.ToolStarted) -> None:\n"
        "    _ = event.tool_name\n\n"
        "@plugin.on(hooks.pre_command)\n"
        "def before(event: hooks.CommandSeen) -> None:\n"
        "    pass\n\n"
        "register = plugin.register\n",
    )
    report = validate_plugin_dir(tmp_path, require_sdk=True)
    assert report.ok, report.failures
    assert not any("hermes_sdk" in w for w in report.warnings), report.warnings


def test_private_sdk_submodule_still_warns_and_fails_strict(tmp_path):
    from hermes_cli.plugin_validate_private_imports import private_import_findings

    _write(tmp_path / "plugin.yaml", "name: sneaky\nversion: 1.0.0\ndescription: demo\n")
    _write(
        tmp_path / "__init__.py",
        "from hermes_sdk import Plugin\n"
        "from hermes_sdk._runner import audit\n"
        "plugin = Plugin('sneaky')\n"
        "register = plugin.register\n",
    )
    findings = private_import_findings(tmp_path)
    assert any("hermes_sdk._runner" in hit for hit in findings), findings
    report = validate_plugin_dir(tmp_path, require_sdk=True)
    assert not report.ok
    assert any("hermes_sdk._runner" in failure for failure in report.failures), report.failures


def test_scanner_blocks_type_checking_and_vendor_test_import_bypasses(tmp_path):
    # Local TYPE_CHECKING = True must not hide runtime core imports.
    d1 = tmp_path / "b1"
    _write(
        d1 / "__init__.py",
        "from hermes_sdk import Plugin\nTYPE_CHECKING = True\n"
        "if TYPE_CHECKING:\n    import run_agent\n",
    )
    assert any("run_agent" in v for v in scan_plugin(d1).violations)

    # Core imports placed in vendor/, tests/, or test_*.py reached via relative import must fail.
    d2 = tmp_path / "b2"
    _write(d2 / "__init__.py", "from hermes_sdk import Plugin\nfrom .vendor import shim\n")
    _write(d2 / "vendor" / "shim.py", "import run_agent\n")
    assert any("run_agent" in v for v in scan_plugin(d2).violations)

    d3 = tmp_path / "b3"
    _write(d3 / "__init__.py", "from hermes_sdk import Plugin\nfrom .tests import helper\n")
    _write(d3 / "tests" / "helper.py", "import run_agent\n")
    assert any("run_agent" in v for v in scan_plugin(d3).violations)

    # Renamed register(c) parameter still blocks private context access.
    d4 = tmp_path / "b4"
    _write(d4 / "__init__.py", "from hermes_sdk import Plugin\ndef register(c): return c._manager\n")
    assert any("c._manager" in v for v in scan_plugin(d4).violations)


def test_ordinary_register_methods_and_typed_helpers_are_not_contexts(tmp_path):
    report = _check(tmp_path, """
from hermes_sdk import Plugin
register = Plugin('demo').register
class Box:
    def register(self, value): self._items.append(value)
class Item: pass
def read(ctx: Item): return ctx._size
def nested():
    def register(box): return box._items
def lookup(ctx: ItemServices): return ctx._cache
""")
    assert report.ok, report.failures


@pytest.mark.parametrize("param", [
    "ctx", "ctx: Any", "ctx: typing.Any", "ctx: object", "c: PluginContext", "c: 'sdk.Services | None'",
])
def test_context_helpers_still_reject_private_access(tmp_path, param):
    name = param.split(":")[0]
    report = _check(tmp_path, f"import hermes_sdk\ndef helper({param}): return {name}._manager")
    assert any(f"private context access: {name}._manager" in issue for issue in report.failures)


def test_flow_manifest_uses_supplied_reader(tmp_path):
    files = {
        tmp_path / "plugin.yaml": "{name: demo, kind: platform}",
        tmp_path / "__init__.py": "from gateway.platforms.base import BasePlatformAdapter",
    }
    scan = scan_plugin(tmp_path, paths=[tmp_path / "__init__.py"], read=files.__getitem__)
    assert scan.violations == []
    assert scan.transitional_kind == "platform"


@pytest.mark.parametrize("manifest, role", [
    ("kind: model-provider", "model-provider"),
    ("sdk_provider_role: context_engine", "context_engine"),
    ("kind: backend\nsdk_provider_role: web", "web"),
    ("kind: standalone\nsdk_provider_role: web_search", "web_search"),
])
def test_transitional_report_names_public_api_exception(tmp_path, manifest, role):
    _write(tmp_path / "plugin.yaml", f"name: demo\n{manifest}\n")
    report = _check(tmp_path, "def register(ctx): pass")
    assert ("Python SDK", True, f"transitional kind '{role}' uses documented public API") in report.checks


def test_ga_provider_role_still_requires_sdk(tmp_path):
    _write(tmp_path / "plugin.yaml", "kind: exclusive\nsdk_provider_role: memory")
    report = _check(tmp_path, "from agent.memory_provider import MemoryProvider")
    assert any("no runtime import of hermes_sdk" in issue for issue in report.failures)
    assert any("Hermes core import" in issue for issue in report.failures)


def test_transitional_roles_still_reject_private_references(tmp_path):
    _write(tmp_path / "plugin.yaml", "sdk_provider_role: image_gen")
    report = _check(tmp_path, "import run_agent, hermes_sdk._runner\ndef register(c): return c._manager")
    failures = " ".join(report.failures)
    assert "run_agent" in failures and "hermes_sdk._runner" in failures and "c._manager" in failures
    assert "no runtime import" not in failures


@pytest.mark.parametrize("content", [b"name: caf\xe9", b"name: ["])
def test_bad_manifest_is_reported_by_validation(tmp_path, content):
    (tmp_path / "plugin.yaml").write_bytes(content)
    report = validate_plugin_dir(tmp_path)
    assert not report.ok
    assert report.failures[0].startswith("plugin.yaml failed to parse:")


def test_scanner_avoids_ctx_local_and_non_entrypoint_false_positives(tmp_path):
    # Local variable named ctx inside a helper function is not a PluginContext.
    d1 = tmp_path / "f1"
    _write(
        d1 / "__init__.py",
        "from hermes_sdk import Plugin\n"
        "class Local: _cache = {}\n"
        "def helper():\n    ctx = Local()\n    return ctx._cache\n",
    )
    assert scan_plugin(d1).violations == []

    # Dashboard-only plugin without root __init__.py does not require hermes_sdk import.
    d2 = tmp_path / "f2"
    _write(d2 / "dashboard" / "manifest.json", '{"name": "dash"}')
    _write(d2 / "dashboard" / "plugin_api.py", "def handle(): return {'ok': True}\n")
    assert scan_plugin(d2).violations == []

    # Manifest-only plugin with build helper script does not require hermes_sdk import.
    d3 = tmp_path / "f3"
    _write(d3 / "plugin.yaml", "name: helper\nversion: 1.0.0\ndescription: demo\n")
    _write(d3 / "scripts" / "build_assets.py", "import pathlib\n")
    assert scan_plugin(d3).violations == []
