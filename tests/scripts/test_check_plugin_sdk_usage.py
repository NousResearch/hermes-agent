"""An SDK removal and a new native package both reach the diff guard."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import check_plugin_sdk_usage as guard


def test_windows_sdk_sources_and_build_requirements(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from hermes_cli.plugin_sdk import admission
    from scripts.ci import check_plugin_sdk_package as packaging

    package = tmp_path / "hermes_sdk"
    package.mkdir()
    (package / "__init__.py").write_bytes(b'\xef\xbb\xbf__all__ = ["Plugin"]\n')
    (tmp_path / "pyproject.toml").write_bytes(b'\xef\xbb\xbf[build-system]\nrequires = ["setuptools"]\n')
    monkeypatch.setattr(packaging, "find_spec", lambda name: None)
    assert "setuptools" in packaging.build_python(tmp_path)
    monkeypatch.setattr(admission, "project_root_str", lambda: str(tmp_path))
    monkeypatch.setattr(admission, "_public_api", lambda: {"hermes_sdk"})
    plugin = tmp_path / "package"
    plugin.mkdir()
    (plugin / "plugin.yaml").write_text("name: package", encoding="utf-8")
    entry = plugin / "__init__.py"
    source = "from hermes_sdk import Plugin\nplugin = Plugin()\n"
    admission._sdk_surface.cache_clear()
    try:
        entry.write_text(source, encoding="utf-8")
        assert admission.sdk_issues(plugin) == []
        entry.write_text(source + "from hermes_sdk import Internal\n", encoding="utf-8")
        assert any("Internal" in issue for issue in admission.sdk_issues(plugin))
    finally:
        admission._sdk_surface.cache_clear()


def test_sdk_contract_and_new_packages_are_checked_against_git(tmp_path, monkeypatch):
    monkeypatch.setattr(guard, "ROOT", tmp_path)

    def git(*args):
        subprocess.run(
            [
                "git",
                "-c",
                "user.email=test@example.invalid",
                "-c",
                "user.name=Test",
                *args,
            ],
            cwd=tmp_path,
            check=True,
            capture_output=True,
        )

    git("init", "-q")
    api = tmp_path / "hermes_cli/data/plugin_api.json"
    api.parent.mkdir(parents=True)
    api.write_text(json.dumps({"groups": [{"entries": ["hermes_sdk"]}]}))
    sdk = tmp_path / "hermes_sdk"
    sdk.mkdir()
    (sdk / "__init__.py").write_text("__all__ = ['Plugin', 'ToolCall']")
    (sdk / "plugin.py").write_text("class Plugin:\n    def tool(self): pass")
    old = tmp_path / "plugins/old"
    old.mkdir(parents=True)
    (old / "plugin.yaml").write_text("name: old")
    (old / "__init__.py").write_text("def register(ctx): pass")
    migrated = tmp_path / "plugins/migrated"
    migrated.mkdir()
    (migrated / "plugin.yaml").write_text("name: migrated")
    (migrated / "__init__.py").write_text(
        "from hermes_sdk import Plugin\nplugin = Plugin()\n"
    )
    git("add", ".")
    git("commit", "-qm", "base")
    assert not guard.check("HEAD")
    (sdk / "__init__.py").write_text("__all__ = ['Plugin']")
    (sdk / "plugin.py").write_text("class Plugin: pass")
    (migrated / "jobs.py").write_text("from agent.secret_scope import get_secret\n")
    new = tmp_path / "plugins/new"
    new.mkdir()
    (new / "plugin.yaml").write_text("name: new")
    (new / "__init__.py").write_text("def register(ctx): pass")
    (new / "helper.py").write_text("import tools.registry\n")
    git("add", ".")
    failures = guard.check("HEAD")
    assert any("hermes_sdk.ToolCall" in message for message in failures)
    assert any("Plugin.tool" in message for message in failures)
    assert any(
        "plugins/new" in message and "register(ctx)" in message for message in failures
    )
    assert any("helper.py:1 tools.registry" in message for message in failures)
    assert any(
        "plugins/migrated: jobs.py:1 agent.secret_scope" in message
        for message in failures
    )
    assert all("plugins/old" not in message for message in failures)


def test_external_plugin_inspection_needs_neither_git_nor_an_import(tmp_path):
    command = [sys.executable, "-IB", guard.__file__, "--plugin-dir", str(tmp_path)]

    def inspect_plugin():
        return subprocess.run(
            command, cwd=tmp_path, capture_output=True, text=True, check=False
        )

    assert inspect_plugin().returncode == 2
    (tmp_path / "plugin.yaml").write_text("name: example")
    source = tmp_path / "__init__.py"
    declaration = "from hermes_sdk import Plugin\nplugin = Plugin()\n"
    dashboard = tmp_path / "dashboard"
    dashboard.mkdir()
    (dashboard / "plugin_api.py").write_text(
        "from hermes_cli.plugins_state import PluginState\n"
    )
    source.write_text(
        declaration + "from hermes_sdk.hooks import Notice\nfrom . import helper\n"
        "raise RuntimeError('do not import')\n"
    )
    helper = tmp_path / "helper.py"
    helper.write_text(
        "import httpx\nfrom hermes_sdk import middleware, services\n"
        "from hermes_sdk.providers import BrowserPageBackend\n"
        "from hermes_sdk.context import TurnSnapshot\nfrom hermes_sdk.memory import MemoryStore\n"
        "from hermes_sdk.models import ApiEndpoint\nfrom hermes_sdk.terminal import HostSandbox\n"
    )
    clean = inspect_plugin()
    assert clean.returncode == 0 and not clean.stdout and not clean.stderr
    helper.write_text(
        "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    import hermes_cli.plugins_loader\n"
        "from .dashboard import plugin_api\nimport hermes_sdk.plugin\n"
        "from hermes_sdk import projection\nfrom hermes_sdk.providers import Provider, identity\n"
        "from hermes_sdk.hooks import E, R, descriptor, lower\n"
        "import importlib as libs\nlibs.import_module('tools.registry')\n"
        "TARGET = 'hermes_constants'\nlibs.import_module(name=TARGET)\n"
        "__import__('gateway.config')\n"
        "try:\n    from agent.secret_scope import get_secret\nexcept ImportError:\n    pass\n"
    )
    failure = inspect_plugin()
    assert failure.returncode == 1
    for target in (
        "hermes_cli.plugins_loader",
        "dashboard/plugin_api.py:1 hermes_cli.plugins_state.PluginState",
        "hermes_sdk.plugin",
        "hermes_sdk.projection",
        "hermes_sdk.providers.Provider",
        "hermes_sdk.providers.identity",
        "hermes_sdk.hooks.E",
        "hermes_sdk.hooks.R",
        "hermes_sdk.hooks.descriptor",
        "hermes_sdk.hooks.lower",
        "tools.registry",
        "hermes_constants",
        "gateway.config",
        "agent.secret_scope.get_secret",
    ):
        assert target in failure.stdout, failure.stdout
