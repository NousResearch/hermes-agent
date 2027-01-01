"""Nested directory plugins versus same-name entry points (pip installs)."""
from __future__ import annotations

import sys
from collections import Counter
from importlib.metadata import EntryPoint
from pathlib import Path
from types import SimpleNamespace

import pytest

from hermes_cli.plugins import ENTRY_POINTS_GROUP, PluginManager, _reset_plugin_managers_for_tests
from hermes_cli.plugins_manifest import PluginManifest


_EP_TEST_MODULES = frozenset({"demo_pkg", "other_pkg", "demo_alias", "other_alias"})


@pytest.fixture(autouse=True)
def _reset_managers():
    _reset_plugin_managers_for_tests()
    for name in list(sys.modules):
        if name in _EP_TEST_MODULES or name.startswith("demo_pkg_"):
            del sys.modules[name]
    yield
    _reset_plugin_managers_for_tests()
    for name in list(sys.modules):
        if name in _EP_TEST_MODULES or name.startswith("demo_pkg_"):
            del sys.modules[name]


def _register_source(kind: str, log_file: Path) -> str:
    return (
        "from pathlib import Path\n"
        f"_LOG = Path({str(log_file)!r})\n"
        "def register(ctx):\n"
        f"    _LOG.open('a').write({kind!r} + '\\n')\n"
        "    return None\n"
    )


def _write_plugin(
    directory: Path,
    log_file: Path,
    *,
    name: str = "demo",
    kind: str = "folder",
    manifest_extra: str = "",
) -> None:
    directory.mkdir(parents=True)
    (directory / "plugin.yaml").write_text(
        f"name: {name}\nversion: '0.0.1'\ndescription: test\n{manifest_extra}",
        encoding="utf-8",
    )
    (directory / "__init__.py").write_text(_register_source(kind, log_file), encoding="utf-8")


def _assert_log(log_file: Path, expected: list[str]) -> None:
    text = log_file.read_text(encoding="utf-8") if log_file.is_file() else ""
    assert Counter(text.splitlines()) == Counter(expected)


def _load(
    monkeypatch,
    tmp_path: Path,
    entry_specs: list[tuple[str, str]],
    *,
    enabled: list[str],
    disabled: list[str] | None = None,
    nested: bool = True,
    bundled: bool = False,
    project_overlay: tuple[str, str] | None = None,
    nested_manifest_extra: str = "",
):
    home = tmp_path / "hermes"
    home.mkdir(parents=True, exist_ok=True)
    log_file = home / "register.log"
    bundled_root = tmp_path / "bundled"
    bundled_root.mkdir(exist_ok=True)
    if bundled:
        _write_plugin(bundled_root / "tools" / "demo", log_file, name="demo", kind="folder")
    monkeypatch.setenv("HERMES_BUNDLED_PLUGINS", str(bundled_root))
    monkeypatch.delenv("HERMES_ENABLE_PROJECT_PLUGINS", raising=False)
    if nested:
        _write_plugin(
            home / "plugins" / "demo" / "demo_pkg", log_file, manifest_extra=nested_manifest_extra)
    if project_overlay is not None:
        rel, pname = project_overlay
        proj = tmp_path / "cwd" / ".hermes" / "plugins" / rel
        _write_plugin(proj, log_file, name=pname, kind="project")
        monkeypatch.chdir(tmp_path / "cwd")
        monkeypatch.setenv("HERMES_ENABLE_PROJECT_PLUGINS", "1")
    disabled = disabled or []
    enabled_lines = "".join(f"    - {name}\n" for name in enabled)
    disabled_lines = "".join(f"    - {name}\n" for name in disabled)
    disabled_block = f"  disabled:\n{disabled_lines}" if disabled else ""
    (home / "config.yaml").write_text(
        f"plugins:\n  enabled:\n{enabled_lines}{disabled_block}  load_timeout_seconds: 0\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("HERMES_HOME", str(home))
    ep_dir = tmp_path / "eps"
    ep_dir.mkdir(exist_ok=True)
    points = []
    for name, value in entry_specs:
        module = value.split(":")[0]
        (ep_dir / f"{module}.py").write_text(_register_source("pip", log_file), encoding="utf-8")
        points.append(EntryPoint(name=name, value=value, group=ENTRY_POINTS_GROUP))
    monkeypatch.syspath_prepend(str(ep_dir))
    monkeypatch.setattr(
        "hermes_cli.plugins_discovery.importlib.metadata.entry_points",
        lambda: SimpleNamespace(select=lambda group: points if group == ENTRY_POINTS_GROUP else []),
    )
    manager = PluginManager(str(home))
    manager.discover_and_load(force=True)
    return manager, log_file


def test_enabled_demo_only_same_impl_loads_pip_once(monkeypatch, tmp_path):
    manager, log = _load(monkeypatch, tmp_path, [("demo", "demo_pkg:register")], enabled=["demo"])
    nested = next(row for row in manager.list_plugins() if row["key"] == "demo/demo_pkg")
    assert nested["enabled"] is False
    _assert_log(log, ["pip"])


def test_enabled_nested_key_only_loads_folder_once(monkeypatch, tmp_path):
    manager, log = _load(
        monkeypatch, tmp_path, [("demo", "demo_pkg:register")], enabled=["demo/demo_pkg"])
    entry = next(row for row in manager.list_plugins() if row["key"] == "demo")
    assert entry["source"] == "entrypoint"
    assert entry["enabled"] is False
    _assert_log(log, ["folder"])


def test_enabled_both_keys_same_impl_stub_entrypoint(monkeypatch, tmp_path):
    manager, log = _load(
        monkeypatch, tmp_path, [("demo", "demo_pkg:register")], enabled=["demo", "demo/demo_pkg"])
    entry = next(row for row in manager.list_plugins() if row["key"] == "demo")
    assert entry["source"] == "entrypoint"
    assert entry["enabled"] is False
    assert entry["error"] == "same package as the enabled plugin 'demo/demo_pkg', which loads instead"
    _assert_log(log, ["folder"])


def test_different_implementation_loads_both(monkeypatch, tmp_path):
    _manager, log = _load(
        monkeypatch, tmp_path, [("demo", "other_pkg:register")], enabled=["demo", "demo/demo_pkg"])
    _assert_log(log, ["folder", "pip"])


def test_disable_entry_key_keeps_nested_without_both_lists(monkeypatch, tmp_path):
    from hermes_cli.plugins_discovery import IN_BOTH_LISTS, plugins_in_both_lists

    manager, log = _load(
        monkeypatch, tmp_path, [("demo", "demo_pkg:register")],
        enabled=["demo", "demo/demo_pkg"], disabled=["demo"])
    entry = next(row for row in manager.list_plugins() if row["key"] == "demo")
    assert entry["error"] == IN_BOTH_LISTS
    nested = next(row for row in manager.list_plugins() if row["key"] == "demo/demo_pkg")
    assert nested["enabled"] and not nested["error"]
    assert plugins_in_both_lists() == ["demo"]
    _assert_log(log, ["folder"])


def test_nested_enabled_disable_bare_demo_no_both_lists(monkeypatch, tmp_path):
    from hermes_cli.plugins_discovery import plugins_in_both_lists

    _manager, log = _load(
        monkeypatch, tmp_path, [("demo", "demo_pkg:register")],
        enabled=["demo/demo_pkg"], disabled=["demo"])
    assert plugins_in_both_lists() == []
    _assert_log(log, ["folder"])


def test_disable_nested_key_loads_entrypoint(monkeypatch, tmp_path):
    manager, log = _load(
        monkeypatch, tmp_path, [("demo", "demo_pkg:register")],
        enabled=["demo", "demo/demo_pkg"], disabled=["demo/demo_pkg"])
    entry = next(row for row in manager.list_plugins() if row["key"] == "demo")
    assert entry["source"] == "entrypoint" and entry["enabled"] and not entry["error"]
    _assert_log(log, ["pip"])


def test_project_winner_does_not_drop_entrypoint(monkeypatch, tmp_path):
    manager, log = _load(
        monkeypatch, tmp_path, [("demo", "demo_pkg:register")],
        enabled=["demo", "demo/demo_pkg"], project_overlay=("demo/demo_pkg", "other"))
    assert any(row["key"] == "demo" and row["source"] == "entrypoint" for row in manager.list_plugins())
    _assert_log(log, ["pip", "project"])


def test_nested_requires_hermes_mismatch_loads_pip(monkeypatch, tmp_path):
    from hermes_cli.plugins_manifest import manifest_key, requires_hermes_error as real_requires

    def blocked(manifest):
        return "needs newer hermes" if manifest_key(manifest) == "demo/demo_pkg" else real_requires(manifest)

    monkeypatch.setattr("hermes_cli.plugins_manifest.requires_hermes_error", blocked)
    _manager, log = _load(
        monkeypatch, tmp_path, [("demo", "demo_pkg:register")],
        enabled=["demo", "demo/demo_pkg"], nested_manifest_extra='requires_hermes: ">=99.0.0"\n')
    _assert_log(log, ["pip"])


def test_nested_hermes_agent_requirement_mismatch_loads_pip(monkeypatch, tmp_path):
    monkeypatch.setattr("hermes_cli.plugins_manifest.running_hermes_version", lambda: "1.0.0")
    nested = tmp_path / "hermes" / "plugins" / "demo" / "demo_pkg"
    _write_plugin(nested, tmp_path / "hermes" / "register.log")
    (nested / "pyproject.toml").write_text(
        '[project]\nname = "demo"\nversion = "0.0.1"\ndependencies = ["hermes-agent>=99"]\n', encoding="utf-8")
    _manager, log = _load(
        monkeypatch, tmp_path, [("demo", "demo_pkg:register")],
        enabled=["demo", "demo/demo_pkg"], nested=False)
    _assert_log(log, ["pip"])


@pytest.mark.parametrize("name", ["123", "null"])
def test_manifest_name_that_is_not_text_does_not_stop_discovery(monkeypatch, tmp_path, name):
    _write_plugin(tmp_path / "hermes" / "plugins" / "num", tmp_path / "hermes" / "register.log", name=name)
    _manager, log = _load(
        monkeypatch, tmp_path, [("demo", "demo_pkg:register")], enabled=["demo", "demo/demo_pkg"])
    _assert_log(log, ["folder"])


def test_different_name_entrypoint_stays_loaded(monkeypatch, tmp_path):
    manager, log = _load(monkeypatch, tmp_path, [("other", "other_pkg:register")], enabled=["other"])
    other = next(row for row in manager.list_plugins() if row["name"] == "other")
    assert other["source"] == "entrypoint" and other["enabled"] and not other["error"]
    _assert_log(log, ["pip"])


def test_bundled_tools_demo_and_entrypoint_demo_both_register(monkeypatch, tmp_path):
    manager, log = _load(
        monkeypatch, tmp_path, [("demo", "demo_alias:register")], enabled=["demo", "tools/demo"],
        nested=False, bundled=True)
    bundled_row = next(row for row in manager.list_plugins() if row["key"] == "tools/demo")
    entry = next(row for row in manager.list_plugins() if row["key"] == "demo")
    assert bundled_row["source"] == "bundled" and bundled_row["enabled"] and not bundled_row["error"]
    assert entry["source"] == "entrypoint" and entry["enabled"] and not entry["error"]
    _assert_log(log, ["folder", "pip"])


def test_disable_entry_key_names_entrypoint_not_nested(monkeypatch, tmp_path):
    from hermes_cli.plugins_discovery import IN_BOTH_LISTS, plugins_in_both_lists

    manager, _log = _load(
        monkeypatch, tmp_path, [("demo", "demo_pkg:register")], enabled=["demo"], disabled=["demo"])
    entry = next(row for row in manager.list_plugins() if row["key"] == "demo")
    nested = next(row for row in manager.list_plugins() if row["key"] == "demo/demo_pkg")
    assert entry["error"] == IN_BOTH_LISTS
    assert nested["enabled"] is False
    assert nested["error"] == (
        "not enabled in config (run `hermes plugins enable demo/demo_pkg` to activate)"
    )
    assert plugins_in_both_lists() == ["demo"]


@pytest.mark.parametrize("module", ["demo_pkg", "other_pkg"])
@pytest.mark.parametrize("disabled", [[], ["demo"], ["demo/demo_pkg"]])
@pytest.mark.parametrize("enabled", [["demo"], ["demo/demo_pkg"], ["demo", "demo/demo_pkg"]])
def test_active_manifests_match_the_loader(monkeypatch, tmp_path, module, disabled, enabled):
    from hermes_cli.config_runtime_keys import _active_manifests
    from hermes_cli.plugins_manifest import manifest_key

    manager, log = _load(
        monkeypatch, tmp_path, [("demo", f"{module}:register")], enabled=enabled, disabled=disabled)
    rows = manager.list_plugins()
    assert {row["key"] for row in rows} == {"demo", "demo/demo_pkg"}
    loaded = {row["key"] for row in rows if row["enabled"] and not row["error"]}
    assert loaded == {manifest_key(m) for m in _active_manifests()}
    _assert_log(log, [{"demo": "pip", "demo/demo_pkg": "folder"}[key] for key in loaded])


def test_gate_uses_one_entrypoint_scan_even_when_later_reads_differ(monkeypatch, tmp_path):
    demo = PluginManifest(
        name="demo", version="0.0.1", description="entry", source="entrypoint",
        path="demo_pkg:register", key="demo",
    )
    manager, state = _load_with_varying_entry_scans(monkeypatch, tmp_path, [[demo], []])
    assert len(state["scans"]) == 1, state
    assert state["scans"][0] == ["demo"], state
    nested = next(row for row in manager.list_plugins() if row["key"] == "demo/demo_pkg")
    assert nested["enabled"] is True, (nested, state)
    assert not nested["error"], (nested, state)


def test_disabled_entrypoint_with_stable_reads_keeps_nested_enabled(monkeypatch, tmp_path):
    demo = PluginManifest(
        name="demo", version="0.0.1", description="entry", source="entrypoint",
        path="demo_pkg:register", key="demo",
    )
    manager, state = _load_with_varying_entry_scans(monkeypatch, tmp_path, [[demo]])
    nested = next(row for row in manager.list_plugins() if row["key"] == "demo/demo_pkg")
    assert all(scan == ["demo"] for scan in state["scans"]), state
    assert nested["enabled"] is True
    assert not nested["error"]


def _load_with_varying_entry_scans(monkeypatch, tmp_path, per_scan: list[list[PluginManifest]]):
    bundled = tmp_path / "bundled"
    bundled.mkdir()
    monkeypatch.setenv("HERMES_BUNDLED_PLUGINS", str(bundled))
    monkeypatch.delenv("HERMES_ENABLE_PROJECT_PLUGINS", raising=False)
    home = tmp_path / "hermes"
    home.mkdir(parents=True, exist_ok=True)
    log_file = home / "register.log"
    _write_plugin(home / "plugins" / "demo" / "demo_pkg", log_file)
    (home / "config.yaml").write_text(
        "plugins:\n  enabled:\n    - demo\n    - demo/demo_pkg\n"
        "  disabled:\n    - demo\n  load_timeout_seconds: 0\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("HERMES_HOME", str(home))
    state = {"n": 0, "scans": []}

    def scan(self):
        idx = min(state["n"], len(per_scan) - 1)
        state["n"] += 1
        found = list(per_scan[idx])
        state["scans"].append([m.key or m.name for m in found])
        return found

    monkeypatch.setattr(PluginManager, "_scan_entry_points", scan)
    manager = PluginManager(str(home))
    manager.discover_and_load(force=True)
    return manager, state
