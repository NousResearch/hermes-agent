"""A stale same-named user copy of a bundled plugin (#125437 R): overriding stays allowed, but a copy that
fails to load falls back to the bundled one, and `hermes doctor` names every override."""
from __future__ import annotations

import logging
import os
from pathlib import Path

import pytest


@pytest.mark.parametrize("stale", ["broken-import", "unreadable-manifest", "no-register"])
def test_a_stale_user_copy_of_a_bundled_plugin_falls_back_to_the_bundled_one_and_doctor_names_it(stale, caplog):
    from hermes_cli import doctor
    from hermes_cli.plugins import PluginManager

    home = Path(os.environ["HERMES_HOME"])
    (home / "config.yaml").write_text("plugins:\n  enabled: [disk-cleanup]\n", encoding="utf-8")
    copy = home / "plugins" / "disk-cleanup"
    copy.mkdir(parents=True)
    manifest = {"broken-import": "name: disk-cleanup\nversion: 1.0.0\n", "unreadable-manifest": "- name: [disk-cleanup\n",
                "no-register": "name: disk-cleanup\nversion: 1.0.0\nprovides_locales: [zz]\n"}[stale]
    (copy / "plugin.yaml").write_text(manifest, encoding="utf-8")
    # What an older install left behind: it imports a module core no longer ships, or has no register()
    # but declared a locale pack, which must not stay live beside the bundled copy.
    (copy / "__init__.py").write_text("" if stale == "no-register" else
                                      "from hermes_cli.module_removed_long_ago import thing\n", encoding="utf-8")
    (copy / "locales").mkdir()
    (copy / "locales" / "zz.yaml").write_text("proof: stale\n", encoding="utf-8")

    with caplog.at_level(logging.WARNING):
        manager = PluginManager()
        manager.discover_and_load(force=True)

    plugin = manager._plugins["disk-cleanup"]
    assert (plugin.enabled, plugin.manifest.source) == (True, "bundled"), plugin.error
    from agent.i18n_layers import pack_layer
    assert "proof" not in pack_layer("zz"), "the failed copy's registrations were unwound"
    assert any("using the bundled copy" in r.getMessage() and "disk-cleanup" in r.getMessage() for r in caplog.records)
    issues = [issue for _title, check in doctor.DOCTOR_CHECKS if "plugin" in check.__name__
              for issue in check(False).manual_issues if "disk-cleanup" in issue]
    # Only a copy that parses overrides anything; an unreadable one is skipped by discovery itself.
    assert bool(issues) == (stale != "unreadable-manifest"), issues


def test_a_stale_user_copy_of_the_kanban_dashboard_falls_back_to_the_bundled_routes_and_assets(caplog):
    """The reported shape: a leftover ~/.hermes/plugins/kanban dashboard (dashboard/manifest.json, no plugin.yaml)
    whose API calls code core removed. Its routes and assets come from the bundled Kanban instead."""
    import json
    import shutil

    from fastapi import FastAPI

    from hermes_cli import doctor, web_server_dashboard as dashboard
    from hermes_cli.plugins import get_bundled_plugins_dir
    from hermes_cli.plugins_cmd import _get_disabled_set, _get_enabled_set

    home = Path(os.environ["HERMES_HOME"])
    (home / "config.yaml").write_text("plugins:\n  enabled: [kanban]\n", encoding="utf-8")
    bundled = get_bundled_plugins_dir() / "kanban" / "dashboard"
    stale = home / "plugins" / "kanban" / "dashboard"
    stale.mkdir(parents=True)
    shutil.copy(bundled / "manifest.json", stale / "manifest.json")
    (stale / json.loads((bundled / "manifest.json").read_text(encoding="utf-8"))["api"]).write_text(
        "from hermes_cli.kanban_db_removed_long_ago import connect\n", encoding="utf-8")

    plugin = next(p for p in dashboard._discover_dashboard_plugins() if p["name"] == "kanban")
    assert plugin["source"] == "user"  # the override still wins discovery
    app = FastAPI()
    with caplog.at_level(logging.WARNING), dashboard._plugin_api_mount_lock:
        mounted = dashboard._mount_one_plugin_api(app, plugin, _get_enabled_set(), _get_disabled_set())

    assert mounted and dashboard._plugin_api_mounted(app, "kanban")
    assert (plugin["source"], Path(plugin["_dir"])) == ("bundled", bundled)  # assets follow the routes
    assert any("using the bundled copy" in r.getMessage() and "kanban" in r.getMessage() for r in caplog.records)
    issues = [issue for _title, check in doctor.DOCTOR_CHECKS if "plugin" in check.__name__
              for issue in check(False).manual_issues if "kanban (dashboard)" in issue]
    assert issues, "doctor names the dashboard override"
