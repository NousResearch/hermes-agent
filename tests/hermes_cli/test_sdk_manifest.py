"""Exercise author export, read-only validation and the installed-plugin notice."""

import argparse
import shutil
from pathlib import Path

import pytest

import hermes_yaml
from hermes_cli import plugins
from hermes_cli.plugins_cmd import plugins_command
from hermes_cli.plugins_manifest import parse_manifest_file
from hermes_cli.subcommands.plugins import build_plugins_parser


_PACKAGE = """
from hermes_sdk import Plugin, middleware, turn
plugin = Plugin()

@plugin.setup
def connect(ctx):
    raise AssertionError('inspection started setup')

@plugin.tool(available=lambda services: False)
def speak(text: str):
    return text

@plugin.tool
def announce():
    return 'ready'

@plugin.on(turn.end)
def remember(ctx, event): pass

@plugin.middleware(middleware.llm_request)
def select(ctx, event): pass
"""


def _cli(*args):
    parser = argparse.ArgumentParser()
    build_plugins_parser(parser.add_subparsers(), cmd_plugins=plugins_command)
    parsed = parser.parse_args(["plugins", *args])
    parsed.func(parsed)


def test_author_updates_manifest_and_check_never_repairs_drift(tmp_path, capsys):
    root = str(tmp_path)
    manifest = tmp_path / "plugin.yaml"
    manifest.write_text(
        "# audio settings\nname: voice\nversion: '1.0.0'\ndescription: Example voice\nprovides_tools: [old]\n"
    )
    (tmp_path / "__init__.py").write_text(_PACKAGE)
    original = manifest.read_bytes()
    with pytest.raises(SystemExit, match="1"):
        _cli("manifest", root, "--check")
    assert "provides_tools" in capsys.readouterr().err
    assert manifest.read_bytes() == original
    _cli("manifest", root)
    current = manifest.read_bytes()
    assert b"# audio settings" in current
    assert hermes_yaml.safe_load(current.decode()) == {
        "name": "voice",
        "version": "1.0.0",
        "description": "Example voice",
        "provides_tools": ["announce", "speak"],
        "provides_hooks": ["on_session_end"],
        "provides_middleware": ["llm_request"],
    }
    parsed = parse_manifest_file(manifest, tmp_path, "user", "")
    assert parsed and parsed.provides_middleware == ["llm_request"]
    stamp = manifest.stat().st_mtime_ns
    _cli("manifest", root, "--check")
    _cli("manifest", root)
    assert manifest.stat().st_mtime_ns == stamp
    assert not (tmp_path / "__pycache__").exists()
    (tmp_path / "__init__.py").write_text("def register(ctx): pass")
    with pytest.raises(SystemExit, match="1"):
        _cli("manifest", root)
    assert manifest.read_bytes() == current


def test_only_strict_validation_rejects_undocumented_core_and_allows_plugin_api_bridge(tmp_path, capsys):
    (tmp_path / "plugin.yaml").write_text(
        "name: voice\nversion: 1.0.0\ndescription: Voice\n", encoding="utf-8"
    )
    entry = tmp_path / "__init__.py"
    entry.write_text(
        "from hermes_sdk import Plugin\nfrom . import helper\nplugin = Plugin()\n",
        encoding="utf-8",
    )
    helper = tmp_path / "helper.py"
    # Documented plugin_api.json imports pass both default and --require-sdk alongside Plugin().
    helper.write_text(
        "from tools.registry import tool_error\nimport agent.secret_scope as scope\n",
        encoding="utf-8",
    )
    with pytest.raises(SystemExit) as normal:
        _cli("validate", "--json", str(tmp_path))
    default_report = capsys.readouterr().out
    assert normal.value.code == 0, default_report
    assert "private core imports" not in default_report
    with pytest.raises(SystemExit) as strict_bridge:
        _cli("validate", "--json", "--require-sdk", str(tmp_path))
    bridge_report = capsys.readouterr().out
    assert strict_bridge.value.code == 0, bridge_report

    # Undocumented core imports and gateway.hooks still pass default (with warning) and fail --require-sdk.
    helper.write_text(
        "from hermes_cli.plugins_loader import _plugin_home_scope\n"
        "import gateway.hooks\n",
        encoding="utf-8",
    )
    with pytest.raises(SystemExit) as strict:
        _cli("validate", "--json", "--require-sdk", str(tmp_path))
    report = capsys.readouterr().out
    assert strict.value.code == 1, report
    assert "helper.py:1 hermes_cli.plugins_loader._plugin_home_scope" in report
    assert "helper.py:2 gateway.hooks" in report


def test_default_validation_preserves_legacy_plugins_and_strict_scans_companion_providers(tmp_path, capsys):
    # Legacy plugin with HOOK.yaml and deprecated hook stays green without --require-sdk.
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    (legacy / "plugin.yaml").write_text(
        "name: legacy-demo\nversion: 1.0.0\ndescription: Legacy\nprovides_hooks: [kanban_task_claimed]\n",
        encoding="utf-8",
    )
    (legacy / "HOOK.yaml").write_text("name: legacy-hook\n", encoding="utf-8")
    (legacy / "__init__.py").write_text(
        "def register(ctx):\n    ctx.register_hook('kanban_task_claimed', print)\n",
        encoding="utf-8",
    )
    with pytest.raises(SystemExit) as default_exit:
        _cli("validate", "--json", str(legacy))
    default_out = capsys.readouterr().out
    assert default_exit.value.code == 0, default_out
    assert "HOOK.yaml" not in default_out and "deprecated hook" not in default_out

    with pytest.raises(SystemExit) as strict_exit:
        _cli("validate", "--json", "--require-sdk", str(legacy))
    strict_out = capsys.readouterr().out
    assert strict_exit.value.code == 1, strict_out
    assert "HOOK.yaml" in strict_out and "kanban_task_claimed" in strict_out

    # Companion provides_model_providers without root __init__.py is still scanned under --require-sdk.
    comp = tmp_path / "companion"
    (comp / "desktop").mkdir(parents=True)
    (comp / "desktop" / "plugin.js").write_text("export default {};\n", encoding="utf-8")
    (comp / "route").mkdir()
    (comp / "plugin.yaml").write_text(
        "name: comp-demo\nversion: 1.0.0\ndescription: Companion\nprovides_model_providers: [route]\n",
        encoding="utf-8",
    )
    (comp / "route" / "plugin.yaml").write_text(
        "name: route\nversion: 1.0.0\ndescription: Route\nkind: model-provider\n",
        encoding="utf-8",
    )
    (comp / "route" / "__init__.py").write_text("import hermes_cli.plugins_loader\n", encoding="utf-8")
    with pytest.raises(SystemExit) as comp_fail:
        _cli("validate", "--json", "--require-sdk", str(comp))
    comp_fail_out = capsys.readouterr().out
    assert comp_fail.value.code == 1, comp_fail_out
    assert "route/" in comp_fail_out and "hermes_cli.plugins_loader" in comp_fail_out

    (comp / "route" / "__init__.py").write_text(
        "from hermes_sdk import Plugin\nplugin = Plugin()\n", encoding="utf-8"
    )
    with pytest.raises(SystemExit) as comp_ok:
        _cli("validate", "--json", "--require-sdk", str(comp))
    assert comp_ok.value.code == 0, capsys.readouterr().out


def test_manifest_module_docstring_warns_about_local_unsandboxed_import():
    from hermes_cli.plugin_sdk import manifest

    doc = (manifest.__doc__ or "").lower()
    assert "imports" in doc and "trusted" in doc and "not sandboxed" in doc


def test_strict_validation_requires_the_selected_entry_and_exact_lists(
    tmp_path, capsys
):
    root = str(tmp_path)
    manifest = tmp_path / "plugin.yml"
    entry = tmp_path / "__init__.py"
    manifest.write_text("name: voice\nversion: 1.0.0\ndescription: Example voice\n")
    entry.write_text(_PACKAGE)
    _cli("manifest", root)
    with pytest.raises(SystemExit) as valid:
        _cli("validate", "--json", "--require-sdk", root)
    valid_report = capsys.readouterr().out
    assert valid.value.code == 0, valid_report
    manifest.write_text(manifest.read_text().replace("- speak", "- speak\n  - stale"))
    drift = manifest.read_bytes()
    with pytest.raises(SystemExit, match="1"):
        _cli("validate", "--json", "--require-sdk", root)
    assert "Stale provides_tools" in capsys.readouterr().out
    assert manifest.read_bytes() == drift
    entry.write_text(
        "from hermes_sdk import Plugin\nplugin = Plugin()\ndef register(ctx): pass\n"
    )
    with pytest.raises(SystemExit, match="1"):
        _cli("validate", "--json", "--require-sdk", root)
    assert "register(ctx)" in capsys.readouterr().out


@pytest.mark.parametrize("mode", ["in_process", "host"])
def test_migration_notice_survives_reload_without_repetition(
    tmp_path: Path, monkeypatch, caplog, mode
):
    name = "old-" + mode.replace("_", "-")
    folder = tmp_path / "plugins" / name
    folder.mkdir(parents=True)
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_BUNDLED_PLUGINS", str(empty))
    (tmp_path / "config.yaml").write_text(
        f"plugins:\n  enabled: [{name}]\n  isolation: {mode}\n"
    )
    (folder / "plugin.yaml").write_text(
        f"name: {name}\nversion: 1.0.0\ndescription: Demo\n"
    )
    (folder / "__init__.py").write_text(
        "def register(ctx): ctx.register_command('old-voice', lambda text: 'legacy:' + text)"
    )
    try:
        for text in ("one", "two"):
            plugins.discover_plugins(force=True)
            handler = plugins.get_plugin_command_handler("old-voice")
            assert handler and handler(text) == "legacy:" + text
        first = plugins.get_plugin_manager()
        first.unload()
        other = tmp_path / "second"
        shutil.copytree(folder, other / "plugins" / name)
        shutil.copyfile(tmp_path / "config.yaml", other / "config.yaml")
        monkeypatch.setenv("HERMES_HOME", str(other))
        plugins.discover_plugins(force=True)
        assert plugins.get_plugin_manager() is not first
        handler = plugins.get_plugin_command_handler("old-voice")
        assert handler and handler("three") == "legacy:three"
        notices = [s for s in caplog.messages if name in s and "hermes_sdk.Plugin" in s]
        assert len(notices) == 1 and "No removal is scheduled" in notices[0]
    finally:
        plugins.get_plugin_manager().unload()
