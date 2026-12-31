"""The emergency disk reserve: real bytes held while there is room, given back when the disk fills."""

import shutil
import sqlite3
import zipfile
from argparse import Namespace
from collections import namedtuple
from pathlib import Path

import pytest

import storage_space
from storage_space import ensure_reserve, no_space_at, release_reserve, release_reserve_if_full

MB = 1 << 20
_Usage = namedtuple("_Usage", "total used free")


@pytest.fixture
def reserve(tmp_path, monkeypatch):
    root = tmp_path / "hermes-root"
    root.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(root))
    return root / ".disk_reserve"


def test_arming_writes_real_incompressible_bytes_and_release_gives_them_back(reserve):
    ensure_reserve(2)
    held = reserve.read_bytes()
    assert len(held) == 2 * MB
    assert len(set(held[:4096])) > 64  # not a sparse or zero-filled file a filesystem could shrink away
    assert release_reserve() and not reserve.exists() and not release_reserve()


def test_arming_never_takes_the_last_of_the_disk(reserve, monkeypatch):
    """A reserve released on a full disk must not come straight back and refill it."""
    monkeypatch.setattr(shutil, "disk_usage", lambda _path: _Usage(100 * MB, 90 * MB, 10 * MB))
    ensure_reserve(2)
    assert list(reserve.parent.iterdir()) == []


def test_a_changed_size_replaces_the_reserve_and_zero_removes_it(reserve):
    ensure_reserve(1)
    ensure_reserve(2)
    assert reserve.stat().st_size == 2 * MB
    ensure_reserve(0)
    assert not reserve.exists()


def test_the_startup_check_goes_by_the_refused_write_not_by_the_free_space_reported(reserve, monkeypatch):
    """A user over quota is refused every write on a disk that reports gigabytes free."""
    ensure_reserve(1)
    assert not release_reserve_if_full() and reserve.exists()
    monkeypatch.setattr(storage_space, "no_space_at", lambda _root: True)
    assert release_reserve_if_full() and not reserve.exists()


def test_a_store_write_that_finds_the_disk_full_releases_the_reserve(reserve, caplog):
    """The first SQLITE_FULL in a running process frees the reserve so the writes after it have room."""
    from persistence import DiskFull
    from persistence.sqlite._backend import translated

    ensure_reserve(1)
    store = sqlite3.connect(reserve.parent / "full.db")
    store.execute("PRAGMA max_page_count = 2")
    with caplog.at_level("WARNING", logger="hermes_state"), pytest.raises(DiskFull), translated():
        store.execute("CREATE TABLE t (x)")
        store.execute("INSERT INTO t VALUES (zeroblob(1 << 20))")
    store.close()
    assert not reserve.exists()
    assert "emergency reserve" in caplog.text and "worktree prune --emergency" in caplog.text



@pytest.mark.parametrize("reader", ["schema_version_of", "table_names_of"])
def test_inspecting_another_file_keeps_the_current_roots_reserve(reserve, tmp_path, monkeypatch, reader):
    from persistence import DiskFull
    from persistence_assembly import open_store_admin

    def full(*args, **kwargs):
        raise sqlite3.OperationalError("database or disk is full")

    ensure_reserve(1)
    path = tmp_path / "state.db"
    admin = open_store_admin(path, provider="sqlite")
    monkeypatch.setattr(sqlite3, "connect", full)
    with pytest.raises(DiskFull):
        getattr(admin, reader)(path, timeout_s=1)
    assert reserve.exists()

def test_gateway_housekeeping_arms_the_reserve_at_the_root_profiles_configured_size(reserve):
    from gateway.run_housekeeping_disk import tend_reserve
    from hermes_cli.resource_limits import configured_disk_reserve_mb

    assert configured_disk_reserve_mb() == 16  # the documented default
    (reserve.parent / "config.yaml").write_text("runtime:\n  disk_reserve_mb: 1\n", encoding="utf-8")
    tend_reserve()
    assert reserve.stat().st_size == MB
    (reserve.parent / "config.yaml").write_text("runtime:\n  disk_reserve_mb: 0\n", encoding="utf-8")
    tend_reserve()
    assert not reserve.exists()


def test_gateway_housekeeping_outlives_an_unavailable_config_backend(reserve, monkeypatch):
    """``ConfigBackendUnavailable`` is a ``SystemExit``: the chore runner's ``except Exception`` lets it through."""
    from gateway.run_housekeeping_disk import tend_reserve
    from hermes_cli import resource_limits
    from hermes_cli.config_backend import ConfigBackendUnavailable

    def unavailable():
        raise ConfigBackendUnavailable("backend down")

    ensure_reserve(1)
    monkeypatch.setattr(resource_limits, "configured_disk_reserve_mb", unavailable)
    tend_reserve()
    assert reserve.exists()


def test_the_space_probe_says_no_for_a_writable_directory_and_for_a_missing_one(tmp_path):
    roomy = tmp_path / "roomy"
    roomy.mkdir()
    assert not no_space_at(roomy) and list(roomy.iterdir()) == []
    assert not no_space_at(tmp_path / "missing")


def test_the_reserve_stays_with_its_root_out_of_backups_and_clones(tmp_path, monkeypatch):
    """It is 16 MB of random bytes only the root's own release path manages: a backup would carry
    it on every run, and a --clone-all copy would hold it in a profile where nothing releases it."""
    from hermes_cli.backup import run_backup
    from hermes_cli.profiles import create_profile

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    root = tmp_path / ".hermes"
    root.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(root))
    (root / "config.yaml").write_text("model: test\n", encoding="utf-8")
    ensure_reserve(1)
    assert (root / ".disk_reserve").exists()

    run_backup(Namespace(output=str(tmp_path / "backup.zip")))
    with zipfile.ZipFile(tmp_path / "backup.zip") as archive:
        assert "config.yaml" in archive.namelist()
        assert not [name for name in archive.namelist() if name.endswith(".disk_reserve")]
    clone = create_profile("coder", clone_all=True, no_alias=True)
    assert (clone / "config.yaml").exists() and not (clone / ".disk_reserve").exists()
