"""The published plugin API names its stable exports and keeps narrowed or retired surfaces as deprecated.

``gateway.platforms._shared`` and ``hermes_cli.config`` were whole-module entries, so every name in them
(``os``, ``json`` and private-in-spirit helpers too) read as public. They now list named stable exports;
the whole-module entries stay as deprecated until their removal release, so an outside plugin gets a
deprecation warning from ``hermes plugins validate`` (never a failure) instead of silently turning private.
"""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import hermes_yaml as yaml

from hermes_cli.plugin_validate import validate_plugin_dir
from hermes_cli.plugin_validate_private_imports import (
    deprecated_import,
    deprecated_import_findings,
    deprecations,
    is_public_import,
    private_import_findings,
)

_ROOT = Path(__file__).resolve().parents[2]
_NARROWED = ("gateway.platforms._shared", "hermes_cli.config")


def _groups() -> list[dict]:
    return json.loads((_ROOT / "hermes_cli" / "data" / "plugin_api.json").read_text(encoding="utf-8-sig"))["groups"]


def _plugin(root: Path, text: str) -> Path:
    root.mkdir(parents=True)
    (root / "plugin.yaml").write_text(yaml.safe_dump({"name": root.name, "version": "1.0.0", "description": "x"}),
                                      encoding="utf-8")
    (root / "__init__.py").write_text("def register(ctx):\n    pass\n", encoding="utf-8")
    (root / "uses.py").write_text(text, encoding="utf-8")
    return root


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, _ROOT / "scripts" / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_narrowed_modules_are_stable_only_by_name():
    stable = {e for g in _groups() if g.get("stability", "stable") == "stable" for e in g["entries"]}
    for module in _NARROWED:
        assert module not in stable
        assert any(e.startswith(f"{module}:") for e in stable), module
    assert deprecated_import("hermes_cli.config", "load_config") is None
    assert deprecated_import("gateway.platforms._shared", "get_scoped_secret") is None


def test_validate_tells_stable_deprecated_and_private_imports_apart(tmp_path):
    plugin = _plugin(tmp_path / "mixed", (
        "from hermes_cli.config import load_config, save_env_value\n"  # stable names
        "from gateway.platforms._shared import get_scoped_secret\n"
        "from hermes_cli.config import DEFAULT_SOUL_MD\n"  # only the deprecated whole-module entry covers it
        "import hermes_cli.config\n"
        "from hermes_cli import config\n"
        "from gateway.platforms._shared import os\n"
        "from hermes_state import SessionDB\n"  # a deprecated named entry
        "from hermes_cli.config import _private_helper\n"  # underscore: private, never deprecated
        "from gateway.run import GatewayRunner\n"  # unlisted: private
    ))

    report = validate_plugin_dir(plugin)

    assert report.ok, report.failures
    assert private_import_findings(plugin) == ["uses.py:8 hermes_cli.config._private_helper",
                                               "uses.py:9 gateway.run.GatewayRunner"]
    sites = deprecated_import_findings(plugin)
    assert [s.split(" (", 1)[0] for s in sites] == [
        "uses.py:3 hermes_cli.config.DEFAULT_SOUL_MD", "uses.py:4 hermes_cli.config", "uses.py:5 hermes_cli.config",
        "uses.py:6 gateway.platforms._shared.os", "uses.py:7 hermes_state.SessionDB"]
    assert "(removal v0.27.0; use a name this page lists for the module)" in sites[0]
    assert "(removal v0.27.0; use persistence_assembly.open_persistence(profile_scope())" in sites[4]
    [warning] = [w for w in report.warnings if w.startswith("deprecated plugin API imports")]
    assert "uses.py:7 hermes_state.SessionDB" in warning and "uses.py:1 " not in warning
    [private] = [w for w in report.warnings if w.startswith("private core imports")]
    assert "DEFAULT_SOUL_MD" not in private and "hermes_state" not in private


def test_deprecated_entries_stay_on_the_api_until_removal():
    # catalog_core_imports and boundary_lint read every entry as public until the removal release drops it.
    assert is_public_import("hermes_cli.config", "DEFAULT_SOUL_MD")
    assert is_public_import("hermes_state", "SessionDB")
    assert not is_public_import("hermes_cli.config", "_private_helper")


def test_every_deprecated_entry_names_a_removal_release_and_a_replacement():
    found = deprecations(_groups())
    assert set(_NARROWED) <= found.keys()
    for entry, dep in found.items():
        assert re.fullmatch(r"v\d+\.\d+\.0", dep.removal), entry
        assert dep.replacement, entry


def test_hermes_state_entries_carry_the_stand_ins_replacements_and_removal_release():
    import hermes_state

    found = deprecations(_groups())
    names = {e.partition(":")[2]: dep for e, dep in found.items() if e.startswith("hermes_state:")}
    assert set(names) == set(hermes_state.__all__)
    assert {n: d.replacement for n, d in names.items()} == hermes_state._REPLACEMENTS
    assert {d.removal for e, d in found.items() if e.startswith("hermes_state")} == {hermes_state._REMOVAL_RELEASE}


def test_bundled_plugins_import_no_deprecated_entry():
    lint = _load_script("boundary_lint")
    hits = [f"{d.relative_to(_ROOT).as_posix()}/{hit}" for d in lint.module_dirs() for hit in deprecated_import_findings(d)]
    assert hits == [], "bundled plugins must use the stable names; list the name as stable or move off it"


def test_docs_page_marks_each_row_stable_or_deprecated():
    page = _load_script("gen_plugin_api_docs").render()
    assert "| `hermes_cli.config` | `load_config` | stable |" in page
    assert "| `hermes_cli.config` | whole module | deprecated; removal v0.27.0; use a name this page lists" in page
    assert "| `hermes_state` | `SessionDB` | deprecated; removal v0.27.0; use persistence_assembly" in page
