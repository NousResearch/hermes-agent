"""P1, the verified backup. The command runs in a subprocess (``kill_wrapper``):
its holder scans are only meaningful outside the pytest process."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from persistence.sqlite._schema_ddl import SCHEMA_VERSION
from persistence.sqlite_v2.migrate import _backup
from persistence.sqlite_v2.migrate._layout import Layout
from tests.persistence_sqlite_v2.migrate import kill_wrapper as kw


@pytest.fixture(scope="module")
def template(tmp_path_factory) -> Path:
    return kw.build_template(tmp_path_factory.mktemp("backup") / "template" / "home")


@pytest.fixture
def home(template, tmp_path) -> Path:
    return kw.copy_home(template, tmp_path / "case" / "home")


def test_backup_is_verified_and_manifested_before_any_write(home, tmp_path):
    """MANIFEST.json's sha256 is the backup's, quick_check is ok, and no sqlite-v2 file exists until P1 is done."""
    live_sha = kw.sha(home / "state.db")
    for point in ("P1:copied", "P1:manifest", "P1:renamed"):
        case_home = kw.copy_home(home, tmp_path / point.replace(":", "_") / "home")
        done = kw.run(case_home, {"kind": "point", "target": point, "marker": str(case_home.parent / "m.json")})
        assert done.returncode == -9, done.stdout + done.stderr
        assert not Layout(case_home).staged_dir.exists(), point
        assert kw.sha(case_home / "state.db") == live_sha
    done = kw.run(home, {"kind": "point", "target": "P2:entry", "marker": str(home.parent / "m.json")})
    assert done.returncode == -9, done.stdout + done.stderr
    layout = Layout(home)
    led = json.loads(layout.migration_json.read_text())
    assert led["phases"]["P1"]["status"] == "done" and not layout.staged_dir.exists()
    [backup_dir] = layout.backups()
    manifest = json.loads((backup_dir / "MANIFEST.json").read_text())
    assert manifest["sha256"] == kw.sha(backup_dir / "state.db") == led["backup"]["sha256"]
    assert manifest["quick_check"] == "ok" == _backup.quick_check(backup_dir / "state.db")
    assert manifest["schema_version"] == SCHEMA_VERSION and manifest["sessions"] > 0 and manifest["messages"] > 0
    assert manifest["source"] == led["source"] and manifest["live_sha256"] == live_sha
    assert not (backup_dir / "state.db.partial").exists()
    assert (backup_dir / "state.db").stat().st_mode & 0o777 == 0o600


def test_a_killed_backup_is_redone_into_one_directory(home):
    """A P1 killed inside the copy leaves a .partial only; the rerun redoes P1 into the same directory."""
    done = kw.run(home, {"kind": "backup_copy", "marker": str(home.parent / "m.json")})
    assert done.returncode == -9, done.stdout + done.stderr
    [backup_dir] = Layout(home).backups()
    assert not (backup_dir / "state.db").exists()
    done = kw.run(home, {"kind": "point", "target": "P2:entry", "marker": str(home.parent / "m2.json")})
    assert done.returncode == -9, done.stdout + done.stderr
    assert Layout(home).backups() == [backup_dir] and (backup_dir / "state.db").exists()
    assert not (backup_dir / "state.db.partial").exists()


def test_backup_bytes_equal_the_quiesced_source_or_both_are_kept(home):
    """Either the backup API copy is byte-identical to the checkpointed source and the legacy link is released, or
    it is not and both are kept and reported."""
    original = kw.sha(home / "state.db")
    done = kw.run(home, {})
    assert done.returncode == 0, done.stdout + done.stderr
    layout = Layout(home)
    led = json.loads(layout.migration_json.read_text())
    [backup_dir] = layout.backups()
    manifest = json.loads((backup_dir / "MANIFEST.json").read_text())
    assert manifest["live_sha256"] == original
    if manifest["sha256"] == original:
        assert led["kept_legacy"] is None and not layout.legacy_link.exists()
    else:
        assert led["kept_legacy"] == str(layout.legacy_link) and kw.sha(layout.legacy_link) == original
        assert "both are kept" in done.stdout
    print(f"backup on this platform: byte_identical={manifest['sha256'] == original}")
