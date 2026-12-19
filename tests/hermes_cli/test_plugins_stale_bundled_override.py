"""A stale same-named user copy of a bundled plugin (#125437 R): overriding stays allowed, but a copy that
fails to load falls back to the bundled one, and `hermes doctor` names every override."""
from __future__ import annotations

import logging
import os
from pathlib import Path

import pytest


@pytest.mark.parametrize("stale", ["broken-import", "unreadable-manifest"])
def test_a_stale_user_copy_of_a_bundled_plugin_falls_back_to_the_bundled_one_and_doctor_names_it(stale, caplog):
    from hermes_cli import doctor
    from hermes_cli.plugins import PluginManager

    home = Path(os.environ["HERMES_HOME"])
    (home / "config.yaml").write_text("plugins:\n  enabled: [disk-cleanup]\n", encoding="utf-8")
    copy = home / "plugins" / "disk-cleanup"
    copy.mkdir(parents=True)
    manifest = ("name: disk-cleanup\nversion: 1.0.0\n" if stale == "broken-import"
                else "- name: [disk-cleanup\n")
    (copy / "plugin.yaml").write_text(manifest, encoding="utf-8")
    # What an older install left behind: it imports a module core no longer ships.
    (copy / "__init__.py").write_text("from hermes_cli.module_removed_long_ago import thing\n", encoding="utf-8")

    with caplog.at_level(logging.WARNING):
        manager = PluginManager()
        manager.discover_and_load(force=True)

    plugin = manager._plugins["disk-cleanup"]
    assert (plugin.enabled, plugin.manifest.source) == (True, "bundled"), plugin.error
    assert any("using the bundled copy" in r.getMessage() and "disk-cleanup" in r.getMessage() for r in caplog.records)
    issues = [issue for _title, check in doctor.DOCTOR_CHECKS if "plugin" in check.__name__
              for issue in check(False).manual_issues if "disk-cleanup" in issue]
    # Only a copy that parses overrides anything; an unreadable one is skipped by discovery itself.
    assert bool(issues) == (stale == "broken-import"), issues
