"""An installed (non-linked) desktop half reconciles by content, not by timestamp.

A source ``plugin.js`` whose bytes changed but whose mtime did not (``cp -p``, a restore, a
checkout that keeps timestamps) or went backwards (``git stash pop``) used to leave the published
copy stale: the pass kept it whenever the recorded ``sourceMtimeMs`` was greater than or equal to
the source's. The pass now compares the entry point byte for byte, as it already did for linked
dev checkouts: changed bytes re-copy whatever the clock says, matching bytes never re-copy, and a
missing installed entry point is repaired. ``sourceMtimeMs`` stays in the marker for older writers.
"""

import json
import os
import stat
from pathlib import Path

import pytest

from hermes_cli.desktop_plugin_halves import (
    PACKAGE_MARKER,
    TreeEntry,
    tree_digest,
    materialize_desktop_half,
    mtime_ms,
    reconcile_desktop_halves,
)


def _package(folder: Path, body: str = "v1") -> Path:
    (folder / "desktop").mkdir(parents=True)
    (folder / "plugin.yaml").write_text("name: media\n", encoding="utf-8")
    entry = folder / "desktop" / "plugin.js"
    entry.write_text(body, encoding="utf-8")
    return entry


def _read_marker(app_root: Path, name: str = "media") -> dict:
    return json.loads((app_root / name / PACKAGE_MARKER).read_text(encoding="utf-8"))


def _retime(entry: Path, mtime_ns: int) -> None:
    os.utime(entry, ns=(mtime_ns, mtime_ns))


@pytest.mark.parametrize("shift_ns", [0, -3_600_000_000_000], ids=["same-mtime", "older-mtime"])
def test_changed_content_is_installed_whatever_the_clock_says(tmp_path, shift_ns):
    root, app_root = tmp_path / "hermes", tmp_path / "hermes" / "desktop-plugins"
    entry = _package(root / "plugins" / "media")
    assert reconcile_desktop_halves(root, app_root) == [str(app_root / "media")]
    pinned_ns = entry.stat().st_mtime_ns + shift_ns

    entry.write_text("v2-CHANGED", encoding="utf-8")
    _retime(entry, pinned_ns)

    assert reconcile_desktop_halves(root, app_root) == [str(app_root / "media")]
    assert (app_root / "media" / "plugin.js").read_text(encoding="utf-8") == "v2-CHANGED"


def test_unchanged_content_with_a_newer_mtime_is_not_recopied(tmp_path):
    root, app_root = tmp_path / "hermes", tmp_path / "hermes" / "desktop-plugins"
    entry = _package(root / "plugins" / "media")
    assert reconcile_desktop_halves(root, app_root) == [str(app_root / "media")]
    copy_inode = (app_root / "media" / "plugin.js").stat().st_ino

    _retime(entry, entry.stat().st_mtime_ns + 3_600_000_000_000)

    # Verified by content, so only the marker's stamp moves; the copy itself stays.
    assert reconcile_desktop_halves(root, app_root) == []
    assert (app_root / "media" / "plugin.js").stat().st_ino == copy_inode


def test_a_legacy_marker_is_judged_by_content_not_by_its_timestamp(tmp_path):
    """A marker written before any content fix (package/source/mtime only) needs no migration:
    changed bytes pinned to the recorded mtime still re-copy."""
    root, app_root = tmp_path / "hermes", tmp_path / "hermes" / "desktop-plugins"
    entry = _package(root / "plugins" / "media")
    assert reconcile_desktop_halves(root, app_root) == [str(app_root / "media")]
    recorded_ns = entry.stat().st_mtime_ns
    legacy = {"package": "media", "source": str(entry.parent),
              "sourceMtimeMs": mtime_ms(entry.stat())}
    (app_root / "media" / PACKAGE_MARKER).write_text(json.dumps(legacy), encoding="utf-8")

    entry.write_text("v2-CHANGED", encoding="utf-8")
    _retime(entry, recorded_ns)

    assert reconcile_desktop_halves(root, app_root) == [str(app_root / "media")]
    assert (app_root / "media" / "plugin.js").read_text(encoding="utf-8") == "v2-CHANGED"


def test_a_missing_installed_entry_point_is_repaired(tmp_path):
    root, app_root = tmp_path / "hermes", tmp_path / "hermes" / "desktop-plugins"
    _package(root / "plugins" / "media")
    assert reconcile_desktop_halves(root, app_root) == [str(app_root / "media")]
    (app_root / "media" / "plugin.js").unlink()

    assert reconcile_desktop_halves(root, app_root) == [str(app_root / "media")]
    assert (app_root / "media" / "plugin.js").read_text(encoding="utf-8") == "v1"


def test_a_corrupt_marker_timestamp_is_repaired_without_a_recopy(tmp_path):
    root, app_root = tmp_path / "hermes", tmp_path / "hermes" / "desktop-plugins"
    _package(root / "plugins" / "media")
    assert reconcile_desktop_halves(root, app_root) == [str(app_root / "media")]
    marker_path = app_root / "media" / PACKAGE_MARKER
    marker_path.write_text(json.dumps({**_read_marker(app_root), "sourceMtimeMs": None}),
                           encoding="utf-8")

    assert reconcile_desktop_halves(root, app_root) == []
    assert isinstance(_read_marker(app_root)["sourceMtimeMs"], (int, float))
    assert (app_root / "media" / "plugin.js").read_text(encoding="utf-8") == "v1"


def test_a_fresh_install_stamps_the_marker_older_writers_read(tmp_path):
    root, app_root = tmp_path / "hermes", tmp_path / "hermes" / "desktop-plugins"
    _package(root / "plugins" / "media")

    assert reconcile_desktop_halves(root, app_root) == [str(app_root / "media")]
    marker = _read_marker(app_root)
    assert (marker["package"], marker["source"]) == ("media", str(root / "plugins" / "media" / "desktop"))
    assert marker["sourceMtimeMs"] > 0


@pytest.mark.platforms("posix")
@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root writes read-only files")
def test_an_unwritable_marker_repair_leaves_current_content_alone(tmp_path):
    """The timestamp repair is best-effort: content already current stays current (no raise, no
    recopy) when the marker cannot be rewritten; the next pass retries the repair."""
    root, app_root = tmp_path / "hermes", tmp_path / "hermes" / "desktop-plugins"
    _package(root / "plugins" / "media")
    assert reconcile_desktop_halves(root, app_root) == [str(app_root / "media")]
    target = app_root / "media"
    marker_path = target / PACKAGE_MARKER
    marker_path.write_text(json.dumps({**_read_marker(app_root), "sourceMtimeMs": None}), encoding="utf-8")
    # The marker file itself: a read-only folder still lets an existing file be overwritten.
    os.chmod(marker_path, stat.S_IREAD)
    try:
        assert materialize_desktop_half(root / "plugins" / "media", app_root, "media") is None
    finally:
        os.chmod(marker_path, 0o600)
    assert _read_marker(app_root)["sourceMtimeMs"] is None
    assert (target / "plugin.js").read_text(encoding="utf-8") == "v1"


def _half_with_assets(folder: Path, version: str) -> Path:
    (folder / "desktop" / "assets").mkdir(parents=True)
    (folder / "plugin.yaml").write_text(f"name: media\nversion: {version}\n", encoding="utf-8")
    (folder / "desktop" / "plugin.js").write_text("import './chunk.js'; export default {}", encoding="utf-8")
    (folder / "desktop" / "chunk.js").write_text("export const v = 1", encoding="utf-8")
    (folder / "desktop" / "assets" / "app.css").write_text("body{color:red}", encoding="utf-8")
    return folder / "desktop"


@pytest.mark.parametrize("version", ["1.0.0", "1.1.0"], ids=["same-version", "version-bump"])
def test_an_update_that_changes_only_a_stylesheet_or_chunk_is_installed(tmp_path, version):
    """plugin.js keeps its bytes (a git pull leaves an unchanged file alone); the copy must still take the
    new chunk and stylesheet, and never name a version whose files it does not hold."""
    root, app_root = tmp_path / "hermes", tmp_path / "hermes" / "desktop-plugins"
    half = _half_with_assets(root / "plugins" / "media", "1.0.0")
    assert reconcile_desktop_halves(root, app_root) == [str(app_root / "media")]

    (half.parent / "plugin.yaml").write_text(f"name: media\nversion: {version}\n", encoding="utf-8")
    (half / "chunk.js").write_text("export const v = 2", encoding="utf-8")
    (half / "assets" / "app.css").write_text("body{color:#00f}", encoding="utf-8")

    copy = app_root / "media"
    assert reconcile_desktop_halves(root, app_root) == [str(copy)]
    assert (copy / "chunk.js").read_text(encoding="utf-8") == "export const v = 2"
    assert (copy / "assets" / "app.css").read_text(encoding="utf-8") == "body{color:#00f}"
    assert _read_marker(app_root)["version"] == version


def test_a_same_size_rewrite_in_the_same_tick_is_installed(tmp_path):
    """Equal size and an identical mtime: only the bytes tell, inside the window a timestamp cannot split."""
    root, app_root = tmp_path / "hermes", tmp_path / "hermes" / "desktop-plugins"
    entry = _package(root / "plugins" / "media")
    assert reconcile_desktop_halves(root, app_root) == [str(app_root / "media")]
    kept_ns = entry.stat().st_mtime_ns

    entry.write_text("v2", encoding="utf-8")
    _retime(entry, kept_ns)

    assert reconcile_desktop_halves(root, app_root) == [str(app_root / "media")]
    assert (app_root / "media" / "plugin.js").read_text(encoding="utf-8") == "v2"


@pytest.mark.platforms("posix")
@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root reads unreadable files")
def test_a_settled_verified_half_is_current_without_reading_its_bytes(tmp_path):
    """The steady state costs a listing, not a read of every file: a source whose listing matches the stamp
    and did not change since well before the verification is current as it stands."""
    root, app_root = tmp_path / "hermes", tmp_path / "hermes" / "desktop-plugins"
    _half_with_assets(root / "plugins" / "media", "1.0.0")
    assert reconcile_desktop_halves(root, app_root) == [str(app_root / "media")]
    # A later pass verified it (files written this instant are inside the racy window).
    marker_path = app_root / "media" / PACKAGE_MARKER
    marker = _read_marker(app_root)
    marker_path.write_text(json.dumps({**marker, "sourceTreeVerifiedAtMs": marker["sourceTreeVerifiedAtMs"] + 60_000}),
                           encoding="utf-8")
    unreadable = app_root / "media" / "chunk.js"
    os.chmod(unreadable, 0)
    try:
        assert reconcile_desktop_halves(root, app_root) == []
    finally:
        os.chmod(unreadable, 0o600)


def test_both_writers_stamp_the_same_tree_digest():
    # Electron's ``treeDigest`` pins the same vector (desktop-plugins-root.test.ts).
    listing = {"plugin.js": TreeEntry("file", 2, 1_700_000_000_123_456_789, 9),
               "assets/app.css": TreeEntry("file", 15, 7, 9), "assets/\u00e9.svg": TreeEntry("file", 0, 0, 9),
               "img": TreeEntry("link", 0, 0, 0)}
    assert tree_digest(listing) == "d089cead2ab42e773fef0c64ed3c60499d774e0fcf79a7d9eda3c9ffbd1a4cd8"
