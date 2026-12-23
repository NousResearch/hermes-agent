"""A nested directory plugin and a same-name entry point are one registry row."""
from __future__ import annotations

from importlib.metadata import EntryPoint
from types import SimpleNamespace

import pytest

from hermes_cli.plugins import ENTRY_POINTS_GROUP, PluginManager, _reset_plugin_managers_for_tests


@pytest.fixture(autouse=True)
def _reset_managers():
    _reset_plugin_managers_for_tests()
    yield
    _reset_plugin_managers_for_tests()


def _write_plugin(directory, description: str) -> None:
    directory.mkdir(parents=True)
    (directory / "plugin.yaml").write_text(
        f"name: demo\nversion: '0.0.1'\ndescription: {description}\n", encoding="utf-8")
    (directory / "__init__.py").write_text("def register(ctx):\n    return None\n", encoding="utf-8")


def _load(monkeypatch, tmp_path, entry_names: list[str], *, nested: bool = True, bundled: bool = False,
          disabled: tuple[str, ...] = (), extra_enabled: tuple[str, ...] = ()):
    bundled_root = tmp_path / "bundled"
    bundled_root.mkdir()
    if bundled:
        _write_plugin(bundled_root / "tools" / "demo", "bundled")
    monkeypatch.setenv("HERMES_BUNDLED_PLUGINS", str(bundled_root))
    monkeypatch.delenv("HERMES_ENABLE_PROJECT_PLUGINS", raising=False)
    home = tmp_path / "hermes"
    home.mkdir(parents=True, exist_ok=True)
    if nested:
        _write_plugin(home / "plugins" / "demo" / "demo_pkg", "nested")
    # Since exact-key selection, ``demo`` names only the plugin keyed ``demo``;
    # the bundled copy is enabled by its own key.
    listed = ("demo", *(("tools/demo",) if bundled else ()), *entry_names, *extra_enabled)
    enabled = "".join(f"    - {name}\n" for name in listed)
    disabled_lines = "".join(f"    - {name}\n" for name in disabled)
    disabled_block = f"  disabled:\n{disabled_lines}" if disabled else ""
    (home / "config.yaml").write_text(
        f"plugins:\n  enabled:\n{enabled}{disabled_block}  load_timeout_seconds: 0\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    ep_dir = tmp_path / "eps"
    ep_dir.mkdir()
    points = []
    for name in entry_names:
        (ep_dir / f"{name}_alias.py").write_text(
            "def register(ctx):\n    return None\n", encoding="utf-8")
        points.append(EntryPoint(name=name, value=f"{name}_alias:register", group=ENTRY_POINTS_GROUP))
    monkeypatch.syspath_prepend(str(ep_dir))
    monkeypatch.setattr(
        "hermes_cli.plugins_discovery.importlib.metadata.entry_points",
        lambda: SimpleNamespace(select=lambda group: points if group == ENTRY_POINTS_GROUP else []))
    manager = PluginManager(str(home))
    manager.discover_and_load(force=True)
    return manager


def test_nested_same_name_entrypoint_is_one_registry_row(monkeypatch, tmp_path):
    rows = _load(monkeypatch, tmp_path, ["demo"]).list_plugins()
    assert [row["key"] for row in rows if row["name"] == "demo"] == ["demo/demo_pkg"]


def test_different_name_entrypoint_stays_loaded(monkeypatch, tmp_path):
    rows = _load(monkeypatch, tmp_path, ["other"]).list_plugins()
    other = next(row for row in rows if row["name"] == "other")
    assert other["source"] == "entrypoint" and other["enabled"] and not other["error"]


def test_bundled_tools_demo_and_entrypoint_demo_both_register(monkeypatch, tmp_path):
    rows = _load(monkeypatch, tmp_path, ["demo"], nested=False, bundled=True).list_plugins()
    bundled_row = next(row for row in rows if row["key"] == "tools/demo")
    entry = next(row for row in rows if row["key"] == "demo")
    assert bundled_row["source"] == "bundled" and bundled_row["enabled"] and not bundled_row["error"]
    assert entry["source"] == "entrypoint" and entry["enabled"] and not entry["error"]


def test_nested_disable_matches_gate_manifest(monkeypatch):
    from hermes_cli.plugins_discovery import IN_BOTH_LISTS, directory_entrypoint_precedence, gate_manifest
    from hermes_cli.plugins_manifest import PluginManifest

    manifest = PluginManifest(name="langfuse", source="user", key="tools/langfuse", path=".")
    enabled = {"langfuse", "tools/langfuse"}
    cases = (set(), {"langfuse"}, {"tools/langfuse"}, {"observability/langfuse"}, {"other"})
    for disabled in cases:
        monkeypatch.setattr(
            "hermes_cli.plugins_discovery._get_disabled_plugins",
            lambda disabled=disabled: set(disabled))
        _keys, names = directory_entrypoint_precedence([manifest])
        verdict = gate_manifest(manifest, set(disabled), enabled)
        gate_disabled = verdict.error in {"disabled via config", IN_BOTH_LISTS}
        assert ("langfuse" not in names) is gate_disabled


def test_bare_disable_that_is_the_entrypoint_key_keeps_one_row(monkeypatch, tmp_path):
    # ``demo`` is the entry point's exact key, so it names the entry point, not the nested copy.
    # The remaining row is not enabled. A disabled row would say "disabled via config" or that
    # both lists name it; an enabled row would have enabled set and no error.
    rows = _load(monkeypatch, tmp_path, ["demo"], disabled=("demo",)).list_plugins()
    demo_rows = [row for row in rows if row["name"] == "demo"]
    assert [row["key"] for row in demo_rows] == ["demo/demo_pkg"]
    assert demo_rows[0]["enabled"] is False
    assert demo_rows[0]["error"] == (
        "not enabled in config (run `hermes plugins enable demo/demo_pkg` to activate)"
    )


def test_nested_disabled_by_key_lets_the_entrypoint_load(monkeypatch, tmp_path):
    rows = _load(monkeypatch, tmp_path, ["demo"], disabled=("demo/demo_pkg",)).list_plugins()
    entry = next(row for row in rows if row["key"] == "demo")
    assert entry["source"] == "entrypoint" and entry["enabled"] and not entry["error"]


def test_disabling_the_entrypoint_alias_keeps_the_enabled_nested_plugin(monkeypatch, tmp_path):
    # What ``plugins enable demo/demo_pkg`` then ``plugins disable demo`` writes.
    from hermes_cli.config_runtime_keys import _active_manifests
    from hermes_cli.plugins_manifest import manifest_key

    rows = _load(monkeypatch, tmp_path, ["demo"], disabled=("demo",),
                 extra_enabled=("demo/demo_pkg",)).list_plugins()
    nested = next(row for row in rows if row["key"] == "demo/demo_pkg")
    assert nested["enabled"] and not nested["error"]
    assert "demo/demo_pkg" in {manifest_key(m) for m in _active_manifests()}


def test_config_keys_merge_matches_the_loader(monkeypatch, tmp_path):
    from hermes_cli.config_runtime_keys import _active_manifests
    from hermes_cli.plugins_manifest import manifest_key

    rows = _load(monkeypatch, tmp_path, ["demo"]).list_plugins()
    loaded = {row["key"] for row in rows if row["enabled"] and not row["error"]}
    assert "demo" not in {manifest_key(m) for m in _active_manifests()}
    assert "demo" not in loaded


def test_disabled_entrypoint_with_stable_reads_keeps_nested_enabled(monkeypatch, tmp_path):
    from hermes_cli.plugins_manifest import PluginManifest

    demo = PluginManifest(
        name="demo", version="0.0.1", description="entry", source="entrypoint",
        path="demo_alias:register", key="demo",
    )
    manager, state = _load_with_varying_entry_scans(monkeypatch, tmp_path, [[demo]])
    nested = next(row for row in manager.list_plugins() if row["key"] == "demo/demo_pkg")
    assert all(scan == ["demo"] for scan in state["scans"]), state
    assert nested["enabled"] is True
    assert not nested["error"]


def test_gate_uses_one_entrypoint_scan_even_when_later_reads_differ(monkeypatch, tmp_path):
    from hermes_cli.plugins_manifest import PluginManifest

    demo = PluginManifest(
        name="demo", version="0.0.1", description="entry", source="entrypoint",
        path="demo_alias:register", key="demo",
    )
    manager, state = _load_with_varying_entry_scans(monkeypatch, tmp_path, [[demo], []])
    assert len(state["scans"]) == 1, state
    assert state["scans"][0] == ["demo"], state
    nested = next(row for row in manager.list_plugins() if row["key"] == "demo/demo_pkg")
    assert nested["enabled"] is True, (nested, state)
    assert not nested["error"], (nested, state)


def _load_with_varying_entry_scans(monkeypatch, tmp_path, per_scan: list[list[PluginManifest]]):
    """``per_scan[i]`` is returned on the i-th ``_scan_entry_points`` call."""
    from hermes_cli.plugins_manifest import PluginManifest

    bundled = tmp_path / "bundled"
    bundled.mkdir()
    monkeypatch.setenv("HERMES_BUNDLED_PLUGINS", str(bundled))
    monkeypatch.delenv("HERMES_ENABLE_PROJECT_PLUGINS", raising=False)
    home = tmp_path / "hermes"
    home.mkdir(parents=True, exist_ok=True)
    _write_plugin(home / "plugins" / "demo" / "demo_pkg", "nested")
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

