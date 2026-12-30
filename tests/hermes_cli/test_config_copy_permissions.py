"""config.yaml copies made outside the config writer drop world access too (#59726).

Restores, imports, clones and distribution installs publish a config.yaml with copy2 or an
atomic extract that keeps the old/source mode, so each must narrow it the way the writer does.
"""

import os
import shutil
import sqlite3
import stat
import zipfile
from argparse import Namespace
from contextlib import closing
from pathlib import Path

import pytest

import hermes_constants

pytestmark = pytest.mark.platforms("posix")  # POSIX permission bits


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    for name in ("HERMES_MANAGED", "HERMES_CONTAINER", "HERMES_SKIP_CHMOD"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(hermes_constants, "_detect_container", lambda: False)
    (home / "config.yaml").write_text("model:\n  default: old\n", encoding="utf-8")
    os.chmod(home / "config.yaml", 0o666)
    return home


def _mode(path):
    return stat.S_IMODE(path.stat().st_mode)


def _make_db(path, page_size=4096):
    with closing(sqlite3.connect(path)) as conn:
        conn.execute(f"PRAGMA page_size={page_size}")
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("CREATE TABLE t (v TEXT)")
        conn.commit()


def test_snapshot_restore(home):
    from hermes_cli.backup import create_quick_snapshot, restore_quick_snapshot
    snap_id = create_quick_snapshot(hermes_home=home)
    snap_config = home / "state-snapshots" / snap_id / "config.yaml"
    os.chmod(snap_config, 0o666)  # a snapshot taken while the file was wide

    assert restore_quick_snapshot(snap_id, hermes_home=home)

    assert _mode(home / "config.yaml") == 0o660


@pytest.mark.parametrize(("live_mode", "snapshot_mode", "expected"), [
    (0o600, 0o644, 0o600), (None, 0o644, 0o600), (0o660, 0o660, 0o660), (0o644, 0o644, 0o640)])
def test_snapshot_restore_never_widens_a_database(home, live_mode, snapshot_mode, expected):
    """Snapshots written before they were made owner-only hold 0644 databases (#77470)."""
    from hermes_cli.backup import create_quick_snapshot, restore_quick_snapshot
    names = ("state.db", "projects.db")
    for name in names:
        _make_db(home / name)
        os.chmod(home / name, live_mode or 0o600)
    snap_id = create_quick_snapshot(hermes_home=home)
    for name in names:
        os.chmod(home / "state-snapshots" / snap_id / name, snapshot_mode)
        if live_mode is None:
            (home / name).unlink()

    assert restore_quick_snapshot(snap_id, hermes_home=home)

    assert {name: _mode(home / name) for name in names} == dict.fromkeys(names, expected)


@pytest.mark.parametrize("name", ["state.db", "projects.db"])
@pytest.mark.parametrize(("live_mode", "snapshot_mode"), [(0o600, 0o644), (0o660, 0o660)])
def test_replacing_a_database_file_never_widens_it(home, tmp_path, monkeypatch, name, live_mode, snapshot_mode):
    """The unlink+move fallback, for the session store and for the other databases."""
    from hermes_cli.backup_restore import _safe_restore_db
    from persistence.sqlite.admin import _backup, _doctor
    for module in (_backup, _doctor):  # another account's processes on the test host are not the subject
        monkeypatch.setattr(module, "foreign_state_db_holders", lambda _path: [])
    snapshot, live = tmp_path / "snapshot.db", home / name
    _make_db(snapshot, page_size=8192)
    _make_db(live)  # SQLite cannot copy pages into a WAL database of another page size
    os.chmod(snapshot, snapshot_mode)
    os.chmod(live, live_mode)

    assert _safe_restore_db(snapshot, live)

    with closing(sqlite3.connect(live)) as conn:
        assert conn.execute("PRAGMA page_size").fetchone()[0] == 8192, "the file was replaced"
    assert _mode(live) == live_mode


def _old_snapshot_of(home, *names):
    """A quick snapshot holding 0644 databases, as older releases wrote them."""
    from hermes_cli.backup import create_quick_snapshot
    snap_id = create_quick_snapshot(hermes_home=home)
    for name in names:
        os.chmod(home / "state-snapshots" / snap_id / name, 0o644)
    return snap_id


@pytest.mark.parametrize("name", ["state.db", "projects.db"])
def test_interrupted_restore_of_a_missing_database_stays_owner_only(home, monkeypatch, name):
    from hermes_cli import sqlite_safe_read
    from hermes_cli.backup import restore_quick_snapshot
    live = home / name
    _make_db(live)
    snap_id = _old_snapshot_of(home, name)
    live.unlink()
    connect = sqlite_safe_read.connect_tracked

    def interrupted(*args, **kwargs):
        conn = connect(*args, **kwargs)
        if kwargs.get("tracking_path") == live:
            conn.close()
            raise KeyboardInterrupt
        return conn

    with monkeypatch.context() as patch:
        patch.setattr(sqlite_safe_read, "connect_tracked", interrupted)
        with pytest.raises(KeyboardInterrupt):
            restore_quick_snapshot(snap_id, hermes_home=home)
    assert _mode(live) == 0o600

    assert restore_quick_snapshot(snap_id, hermes_home=home)
    assert _mode(live) == 0o600
    with closing(sqlite3.connect(live)) as conn:
        assert conn.execute("SELECT name FROM sqlite_master").fetchall() == [("t",)]


@pytest.mark.parametrize("name", ["state.db", "projects.db"])
def test_restoring_through_a_dangling_link_keeps_the_link(home, name):
    from hermes_cli.backup import restore_quick_snapshot
    live, target = home / name, home / "data" / name
    _make_db(live)
    snap_id = _old_snapshot_of(home, name)
    live.unlink()
    target.parent.mkdir()
    live.symlink_to(target)

    assert restore_quick_snapshot(snap_id, hermes_home=home)

    assert live.is_symlink()
    assert _mode(target) == 0o600


def test_snapshot_restore_leaves_out_a_boards_wal_files(home):
    from hermes_cli.backup import restore_quick_snapshot
    board = home / "kanban" / "boards" / "work"
    board.mkdir(parents=True)
    _make_db(board / "kanban.db")
    sidecars = ["kanban.db-shm", "kanban.db-wal"]
    with closing(sqlite3.connect(board / "kanban.db")) as conn:
        conn.execute("INSERT INTO t VALUES ('saved')")
        conn.commit()
        snap_id = _old_snapshot_of(home, "kanban/boards/work/kanban.db")
        for name in sidecars:  # the manifest lists them; whether the files stay depends on the directory's order
            staged = home / "state-snapshots" / snap_id / "kanban" / "boards" / "work" / name
            shutil.copyfile(board / name, staged)
            os.chmod(staged, 0o644)
    (board / "kanban.db").unlink()

    assert restore_quick_snapshot(snap_id, hermes_home=home)

    assert {p.name: _mode(p) for p in board.glob("kanban.db*")} == {"kanban.db": 0o600}
    with closing(sqlite3.connect(board / "kanban.db")) as conn:
        assert conn.execute("SELECT v FROM t").fetchall() == [("saved",)]


def test_backup_import(home, tmp_path, monkeypatch):
    from hermes_cli import backup
    monkeypatch.setattr(backup, "_revive_gateway_after_import", lambda _root: None)
    archive = tmp_path / "backup.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("config.yaml", "model:\n  default: imported\n")

    backup.run_import(Namespace(zipfile=str(archive), force=True))

    assert "imported" in (home / "config.yaml").read_text(encoding="utf-8")
    assert _mode(home / "config.yaml") == 0o660


def test_profile_clone(home):
    from hermes_cli.config import DEFAULT_CONFIG
    from hermes_cli.profiles import create_profile
    # Current version: no migration rewrite (save_config) runs on the clone.
    (home / "config.yaml").write_text(f"_config_version: {DEFAULT_CONFIG['_config_version']}\n", encoding="utf-8")

    profile_dir = create_profile("coder", clone_config=True, no_alias=True)

    assert _mode(profile_dir / "config.yaml") == 0o660


def test_distribution_install(home, tmp_path):
    from hermes_cli.profile_distribution import DistributionManifest, install_distribution, write_manifest
    staged = tmp_path / "staged"
    staged.mkdir()
    (staged / "config.yaml").write_text("model:\n  default: dist\n", encoding="utf-8")
    os.chmod(staged / "config.yaml", 0o666)
    write_manifest(staged, DistributionManifest(name="dist"))

    plan = install_distribution(str(staged), name="dist")

    assert _mode(plan.target_dir / "config.yaml") == 0o660


def test_snapshot_restore_env_is_owner_only(home):
    from hermes_cli.backup import create_quick_snapshot, restore_quick_snapshot
    (home / ".env").write_text("OPENAI_API_KEY=" + "sk-" + "fake\n", encoding="utf-8")
    snap_id = create_quick_snapshot(hermes_home=home)
    os.chmod(home / "state-snapshots" / snap_id / ".env", 0o666)

    assert restore_quick_snapshot(snap_id, hermes_home=home)

    assert _mode(home / ".env") == 0o600


def test_profile_import(home, tmp_path):
    import tarfile
    from hermes_cli.profiles import import_profile
    src = tmp_path / "src" / "evil"
    src.mkdir(parents=True)
    for name, body in (("config.yaml", "model:\n  default: x\n"), (".env", "A=" + "b\n")):
        (src / name).write_text(body, encoding="utf-8")
        os.chmod(src / name, 0o666)
    archive = tmp_path / "evil.tar.gz"
    with tarfile.open(archive, "w:gz") as tf:
        tf.add(src, arcname="evil")

    profile_dir = import_profile(str(archive))

    assert _mode(profile_dir / "config.yaml") == 0o660
    assert _mode(profile_dir / ".env") == 0o600
