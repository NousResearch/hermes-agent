"""The app runs one copy of each package's desktop half; an explicit pick from another agent sticks.

The Webapp's host pass must keep Electron's order: a copy keeps following the package it was taken
from, and only a name with no copy takes the first home that has it.
"""

import json
import os
from pathlib import Path

import pytest

from hermes_cli.desktop_plugin_halves import (
    PACKAGE_MARKER,
    adopt_desktop_half,
    materialize_desktop_half,
    reconcile_desktop_halves,
    reconcile_desktop_halves_report,
)
from hermes_cli.plugins_cmd import _read_manifest_info
from hermes_cli.plugins_manifest import parse_manifest_file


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


def test_the_marker_and_the_agent_row_read_an_unquoted_version_the_same_way(tmp_path):
    # YAML reads a bare 1.10 as the float 1.1; a version is the text the manifest declares, on both sides.
    root = tmp_path / "hermes"
    _package(root, "1.10", "v1")
    reconcile_desktop_halves(root, root / "desktop-plugins")

    marker = json.loads((root / "desktop-plugins" / "xpanel" / PACKAGE_MARKER).read_text(encoding="utf-8"))
    package = root / "plugins" / "xpanel"
    loaded = parse_manifest_file(package / "plugin.yaml", package, "user", "")
    # The Desktop's agent row (``plugins.manage`` list) and the loader's manifest.
    assert marker["version"] == _read_manifest_info(package, "")[1] == loaded.version == "1.10"



def test_a_manifest_that_is_not_utf8_declares_no_version_and_breaks_no_listing(tmp_path):
    package = tmp_path / "plugins" / "latin"
    package.mkdir(parents=True)
    (package / "plugin.yaml").write_bytes("name: latin\nversion: 1.0\ndescription: caf\xe9\n".encode("latin-1"))

    assert _read_manifest_info(package, "")[1] == ""


@pytest.mark.platforms("posix")
def test_a_refused_update_of_a_picked_copy_keeps_it_and_says_so(tmp_path):
    root = tmp_path / "hermes"
    app_root = root / "desktop-plugins"
    _package(root, "1.0.0", "v1")
    work = root / "profiles" / "work"
    _package(work, "2.0.0", "v2")
    adopt_desktop_half(root, app_root, "work", "xpanel")

    # work's package updates to a desktop half the plain-tree check refuses (a link inside it).
    (work / "plugins" / "xpanel" / "plugin.yaml").write_text("name: xpanel\nversion: 2.1.0\n", encoding="utf-8")
    updated = work / "plugins" / "xpanel" / "desktop" / "plugin.js"
    updated.write_text("v2.1", encoding="utf-8")
    # An update is told apart from the copy by plugin.js's mtime; on a fast runner both writes can land
    # in the same timestamp tick, which reads as "copy already current" and skips the refusal check.
    stamp = updated.stat().st_mtime + 5
    os.utime(updated, (stamp, stamp))
    (work / "plugins" / "xpanel" / "desktop" / "escape").symlink_to(tmp_path)

    report = reconcile_desktop_halves_report(root, app_root)
    copy = app_root / "xpanel"
    assert (copy / "plugin.js").read_text(encoding="utf-8") == "v2"
    assert json.loads((copy / PACKAGE_MARKER).read_text(encoding="utf-8"))["source"].startswith(str(work))
    assert [entry["name"] for entry in report["refused"]] == ["xpanel"]


def test_an_update_that_keeps_plugin_js_mtime_runs_the_new_js_not_a_relabelled_copy(tmp_path):
    # An update whose plugin.js lands with its old mtime (an archive extracted with its own
    # timestamps, ``cp -p``, a same-tick rewrite) must not leave the old JS under the new version.
    root = tmp_path / "hermes"
    app_root = root / "desktop-plugins"
    _package(root, "1.0.0", "v1")
    entry = root / "plugins" / "xpanel" / "desktop" / "plugin.js"
    reconcile_desktop_halves(root, app_root)
    kept_ns = entry.stat().st_mtime_ns

    (root / "plugins" / "xpanel" / "plugin.yaml").write_text("name: xpanel\nversion: 2.0.0\n", encoding="utf-8")
    entry.write_text("v2", encoding="utf-8")
    os.utime(entry, ns=(kept_ns, kept_ns))

    copy = app_root / "xpanel"
    assert reconcile_desktop_halves(root, app_root) == [str(copy)]
    assert (copy / "plugin.js").read_text(encoding="utf-8") == "v2"
    assert json.loads((copy / PACKAGE_MARKER).read_text(encoding="utf-8"))["version"] == "2.0.0"


def _git_page(app_root: Path, body: str, **marker) -> Path:
    """A page native Desktop installed from Git: its marker names its own folder as the source."""
    copy = app_root / "xpanel"
    copy.mkdir(parents=True)
    (copy / "plugin.js").write_text(body, encoding="utf-8")
    record = {"package": "xpanel", "repo": "https://example.invalid/x/xpanel", "sha": "a" * 40, "version": "2.0.0",
              "source": str(copy), "sourceMtimeMs": 1, **marker}
    (copy / PACKAGE_MARKER).write_text(json.dumps(record), encoding="utf-8")
    return copy


def test_a_page_that_follows_an_agent_on_another_machine_is_not_swapped_for_a_package_here(tmp_path):
    root = tmp_path / "hermes"
    app_root = root / "desktop-plugins"
    _package(root, "1.0.0", "v1")
    copy = _git_page(app_root, "reviewed", follows='["spark","default"]')

    assert reconcile_desktop_halves_report(root, app_root) == {"touched": [], "refused": []}
    # Decided on the marker the copy step itself reads: native Desktop may install the page while a pass runs.
    assert materialize_desktop_half(root / "plugins" / "xpanel", app_root, "xpanel") is None
    assert (copy / "plugin.js").read_text(encoding="utf-8") == "reviewed"
    assert json.loads((copy / PACKAGE_MARKER).read_text(encoding="utf-8"))["follows"] == '["spark","default"]'

    # The explicit pick still switches copies, and later passes keep it.
    assert adopt_desktop_half(root, app_root, "default", "xpanel")["published"] == [str(copy)]
    assert reconcile_desktop_halves(root, app_root) == []
    assert (copy / "plugin.js").read_text(encoding="utf-8") == "v1"
    assert "follows" not in json.loads((copy / PACKAGE_MARKER).read_text(encoding="utf-8"))


def test_a_page_installed_for_no_agent_is_replaced_by_the_package_as_before(tmp_path):
    root = tmp_path / "hermes"
    app_root = root / "desktop-plugins"
    _package(root, "1.0.0", "v1")
    copy = _git_page(app_root, "page only")

    assert reconcile_desktop_halves(root, app_root) == [str(copy)]
    assert (copy / "plugin.js").read_text(encoding="utf-8") == "v1"
