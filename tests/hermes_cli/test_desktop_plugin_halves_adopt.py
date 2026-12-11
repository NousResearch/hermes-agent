"""The app runs one copy of each package's desktop half; an explicit pick from another agent sticks.

The Webapp's host pass must keep Electron's order: a copy keeps following the package it was taken
from, and only a name with no copy takes the first home that has it.
"""

import json
from pathlib import Path

import pytest

from hermes_cli.desktop_plugin_halves import PACKAGE_MARKER, adopt_desktop_half, reconcile_desktop_halves


def _package(home: Path, version: str, body: str) -> None:
    folder = home / "plugins" / "xpanel"
    (folder / "desktop").mkdir(parents=True)
    (folder / "plugin.yaml").write_text(f"name: xpanel\nversion: {version}\n", encoding="utf-8")
    (folder / "desktop" / "plugin.js").write_text(body, encoding="utf-8")


def test_a_picked_copy_from_another_agent_survives_later_passes(tmp_path):
    root = tmp_path / "hermes"
    app_root = root / "desktop-plugins"
    _package(root, "1.0.0", "v1")
    _package(root / "profiles" / "work", "2.0.0", "v2")
    copy = app_root / "xpanel"

    reconcile_desktop_halves(root, app_root)
    assert (copy / "plugin.js").read_text(encoding="utf-8") == "v1"
    assert json.loads((copy / PACKAGE_MARKER).read_text(encoding="utf-8"))["version"] == "1.0.0"

    assert adopt_desktop_half(root, app_root, "work", "xpanel")["published"] == [str(copy)]
    assert reconcile_desktop_halves(root, app_root) == []
    assert (copy / "plugin.js").read_text(encoding="utf-8") == "v2"
    assert json.loads((copy / PACKAGE_MARKER).read_text(encoding="utf-8"))["version"] == "2.0.0"

    with pytest.raises(ValueError):
        adopt_desktop_half(root, app_root, "..", "xpanel")
