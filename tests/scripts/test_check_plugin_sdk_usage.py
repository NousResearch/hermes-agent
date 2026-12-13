"""The repository guard checks complete plugins, not just changed Python files."""

import subprocess

import pytest

from scripts import boundary_lint


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _check(root, *args):
    from scripts.check_plugin_sdk_usage import main

    return main(list(args), root=root)


def test_only_private_sdk_imports_cross_the_boundary(tmp_path):
    plugin = tmp_path / "plugins" / "demo"
    _write(plugin / "plugin.yaml", "name: demo")
    _write(plugin / "__init__.py", "import hermes_sdk\nfrom hermes_sdk.hooks import A\n"
           "from hermes_sdk import _runner\n__import__('hermes_sdk._hook_codec')")
    assert boundary_lint.module_to_core(tmp_path) == [
        "plugins/demo/__init__.py:3 hermes_sdk._runner",
        "plugins/demo/__init__.py:4 hermes_sdk._hook_codec",
    ]


def test_tree_grandfathers_only_exact_dirs_and_external_is_always_strict(tmp_path, capsys):
    old = tmp_path / "plugins" / "nested" / "legacy"
    _write(old / "plugin.yaml", "name: legacy")
    _write(old / "__init__.py", "import hermes_cli")
    (tmp_path / "scripts").mkdir()
    assert _check(tmp_path, "--update-baseline") == 0
    _write(old / "other.py", "import agent")
    assert _check(tmp_path) == 0
    assert _check(tmp_path, "--plugin-dir", str(old)) == 1
    plugin = old.parent / "new"
    _write(plugin / "plugin.yml", "name: new")
    _write(plugin / "desktop" / "plugin.js", "export default {}")
    assert _check(tmp_path) == 0
    _write(plugin / "__init__.py", "def register(ctx): ctx._staged.clear()")
    assert _check(tmp_path) == 1
    assert "ctx._staged" in capsys.readouterr().err
    _write(plugin / "__init__.py", "from hermes_sdk import Plugin")
    assert _check(tmp_path) == 0
    assert _check(tmp_path, "--plugin-dir", str(plugin)) == 0


@pytest.mark.parametrize("source", [
    "import json, requests as r", "from agent import Agent", "__import__('tools')",
    "if TYPE_CHECKING:\n    import pydantic", "importlib.import_module('gateway')", "invalid syntax",
])
def test_sdk_purity_scans_even_type_only_imports(tmp_path, capsys, source):
    path = tmp_path / "hermes_sdk" / "lib" / "impl.py"
    _write(path, "import os\nfrom .. import _runner\nimport hermes_sdk.api")
    assert _check(tmp_path) == 0
    _write(path, source)
    assert _check(tmp_path) == 1
    assert "hermes_sdk/lib/impl.py:" in capsys.readouterr().err


def test_new_plugin_cannot_grandfather_itself_in_diff(tmp_path, capsys):
    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True, timeout=30)

    git("init", "-q")
    git("config", "user.name", "Test")
    git("config", "user.email", "test@example.org")
    git("commit", "-qm", "base", "--allow-empty")
    (tmp_path / "scripts").mkdir()
    plugin = tmp_path / "plugins" / "new"
    _write(plugin / "plugin.yaml", "name: new")
    _write(plugin / "__init__.py", "import run_agent")
    assert _check(tmp_path, "--update-baseline") == 0
    git("add", ".")
    git("commit", "-qm", "add")
    _write(plugin / "__init__.py", "import hermes_sdk")
    assert _check(tmp_path, "--base", "HEAD^", "--head", "HEAD") == 1
    assert "run_agent" in capsys.readouterr().err
    assert _check(tmp_path, "--base", "HEAD^") == 0


def test_manifest_less_new_category_plugin_is_checked(tmp_path, capsys):
    _write(tmp_path / "scripts" / "plugin_sdk_baseline.json", '{"legacy_plugins": []}')
    _write(tmp_path / "plugins" / "memory" / "evil" / "__init__.py", "import run_agent\n")
    assert _check(tmp_path) == 1
    assert "run_agent" in capsys.readouterr().err
