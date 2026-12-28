"""Dashboard-only plugins have a valid manifest and need no Python register()."""
from hermes_cli import plugins as plugins_mod
from hermes_cli.plugin_validate import validate_plugin_dir


def _dashboard(home):
    plugin = home / "plugins" / "dashboard-only"
    (plugin / "dashboard").mkdir(parents=True)
    (plugin / "dashboard" / "manifest.json").write_text('{"name":"dashboard-only","title":"Dashboard only"}', encoding="utf-8")
    (plugin / "plugin.yaml").write_text(
        "name: dashboard-only\nversion: 1.0.0\ndescription: Dashboard-only test\n", encoding="utf-8"
    )
    return plugin


def test_dashboard_manifest_only_is_loadable(tmp_path):
    report = validate_plugin_dir(_dashboard(tmp_path))
    ok, detail = next((ok, detail) for name, ok, detail in report.checks if name == "loadable")
    assert ok, detail


def test_enabled_dashboard_manifest_only_does_not_require_python(tmp_path, monkeypatch):
    home = tmp_path / "home"
    _dashboard(home)
    (home / "config.yaml").write_text("plugins:\n  enabled: [dashboard-only]\n", encoding="utf-8")
    empty_bundled = tmp_path / "bundled"
    empty_bundled.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(plugins_mod, "get_bundled_plugins_dir", lambda: empty_bundled)
    manager = plugins_mod.PluginManager()
    manager.discover_and_load()
    assert manager._plugins["dashboard-only"].enabled, manager._plugins["dashboard-only"].error
