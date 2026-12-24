"""A Gluster FUSE store is a network store: ``fuse.glusterfs`` is classified, and the warning names the mount.

Regression for a Hermes deployment whose SQLite WAL stores sat on ``- fuse.glusterfs 192.168.2.10:/ha0`` mounted
at ``/opt/data``. ``_NETWORK_FS_FSTYPES`` listed ``fuse.sshfs`` as its only FUSE member, so ``_detect_network_fs``
answered False, no store was ever classified as network-backed, and the operator's only signal was a generic
"on-disk database is already WAL" message that named no mount — while the gateway kept dying inside a WAL-index
mmap of that mount. The family default is now the other way round: an unlisted ``fuse.*`` fstype is a network
store, and only the locally-known FUSE filesystems are exempt (a remote FUSE filesystem reports a name of its own
choosing, so it cannot be identified by shape).

The mountinfo row below is the crashing container's own, verbatim — including its ``user_id``/``max_read`` super
options, so the parser is exercised against a real row and not a simplified one.
"""

import logging
import os
import sqlite3
from pathlib import Path

import pytest

import sqlite_support
from sqlite_support import apply_wal_with_fallback

# `grep ' /opt/data ' /proc/self/mountinfo` in the crashing gateway container, wrapped only for line length.
GLUSTER_FUSE_ROW = (
    "8232 8191 0:90 /queque /opt/data rw,noatime - fuse.glusterfs 192.168.2.10:/ha0 rw,user_id=0,group_id=0,"
    "default_permissions,allow_other,max_read=131072"
)
ROOT_EXT4_ROW = "25 1 8:1 / / rw,relatime shared:1 - ext4 /dev/sda1 rw"


@pytest.fixture(autouse=True)
def _isolate(monkeypatch, tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(sqlite_support, "is_sqlite_wal_reset_vulnerable", lambda *a, **k: False)
    monkeypatch.setattr(sqlite_support, "path_on_cross_vm_fs", lambda p: False)
    for name in ("_network_fs_warned_paths", "_network_fs_new_store_warned_paths"):
        getattr(sqlite_support, name).clear()
    getattr(sqlite_support, "_network_fs_cache", {}).clear()


@pytest.fixture()
def mountinfo(tmp_path, monkeypatch):
    """The gluster row plus an ext4 root, on a mountinfo the detector is pointed at explicitly."""
    path = tmp_path / "mountinfo"
    path.write_text(f"{ROOT_EXT4_ROW}\n{GLUSTER_FUSE_ROW}\n", encoding="utf-8")
    return str(path)


@pytest.fixture()
def gluster_store(tmp_path, monkeypatch):
    """A store directory the fixture mountinfo calls FUSE-gluster, with the warnings reading that table.

    The verbatim row mounts at ``/opt/data``, which a test cannot own, so the same row is repeated at the test's
    own directory — only its id and mount point differ — and the warning's description is pointed at that table.
    """
    store = tmp_path / "ha0"
    store.mkdir()
    store = Path(os.path.realpath(store))
    table = tmp_path / "mountinfo"
    table.write_text(f"{ROOT_EXT4_ROW}\n{GLUSTER_FUSE_ROW}\n8233 8191 0:90 /queque {store} rw,noatime "
                     "- fuse.glusterfs 192.168.2.10:/ha0 rw,user_id=0,group_id=0,"
                     "default_permissions,allow_other,max_read=131072\n", encoding="utf-8")
    real = sqlite_support._network_mount_description
    monkeypatch.setattr(
        sqlite_support, "_network_mount_description",
        lambda path, *a, **k: real(path, mountinfo_path=str(table)),
    )
    return store


def _on_network_fs(monkeypatch, value):
    """Answer the network question for ``tmp_path`` stores the way the fixture mountinfo would."""
    monkeypatch.setattr(sqlite_support, "_detect_network_fs", lambda directory, *a, **k: value, raising=False)
    getattr(sqlite_support, "_network_fs_cache", {}).clear()


def _seed(path, mode):
    seed = sqlite3.connect(str(path))
    got = str(seed.execute(f"PRAGMA journal_mode={mode}").fetchone()[0]).lower()
    if got != mode.lower():
        seed.close()
        pytest.skip(f"environment refuses journal_mode={mode}")
    seed.execute("CREATE TABLE t (x)")
    seed.commit()
    seed.close()


def _open(path):
    conn = sqlite3.connect(str(path))
    try:
        return apply_wal_with_fallback(conn, db_label=path.name), conn.execute("PRAGMA journal_mode").fetchone()[0]
    finally:
        conn.close()


@pytest.mark.platforms("linux")
def test_gluster_fuse_mount_is_classified_as_network(mountinfo):
    # The regression itself: on the pre-change code both of these were False.
    assert sqlite_support._detect_network_fs("/opt/data", mountinfo_path=mountinfo) is True
    assert sqlite_support._detect_network_fs("/opt/data/kanban", mountinfo_path=mountinfo) is True
    # …and the same table still says no for a local path.
    assert sqlite_support._detect_network_fs("/opt/hermes", mountinfo_path=mountinfo) is False


@pytest.mark.platforms("linux")
def test_warning_names_the_mount_fstype_and_server(mountinfo):
    described = sqlite_support._network_mount_description("/opt/data/profiles/dave/state.db", mountinfo_path=mountinfo)
    assert described == "mount /opt/data, fstype fuse.glusterfs, server 192.168.2.10:/ha0"


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("fstype,network", [
    ("fuse.glusterfs", True),
    ("glusterfs", True),          # a native gluster client mount reports this
    ("fuse.s3fs", True),          # unlisted FUSE is network by default: the class, not one name
    ("fuse.rclone", True),
    ("fuse.ceph", True),
    ("fuse.ntfs3g", False),       # locally-known FUSE stays exempt
    ("fuseblk", False),
    ("fuse.rofs", False),
    ("fuse.mergerfs", False),
    ("ext4", False),
    ("overlay", False),
    ("tmpfs", False),
])
def test_fuse_default_is_network_except_locally_known(tmp_path, fstype, network):
    mi = tmp_path / "mountinfo"
    mi.write_text(f"{ROOT_EXT4_ROW}\n700 25 0:90 / /mnt/store rw - {fstype} srv:/export rw\n", encoding="utf-8")
    assert sqlite_support._detect_network_fs("/mnt/store", mountinfo_path=str(mi)) is network


@pytest.mark.platforms("linux")
def test_existing_wal_store_on_gluster_warns_once_naming_the_mount(gluster_store, monkeypatch, caplog):
    db = gluster_store / "state.db"
    _seed(db, "WAL")
    _on_network_fs(monkeypatch, True)
    with caplog.at_level(logging.WARNING, logger=sqlite_support.logger.name):
        for _ in range(3):
            assert _open(db) == ("wal", "wal")  # never live-downgraded, on every open
    lines = [r for r in caplog.records if "network filesystem" in r.getMessage()]
    assert len(lines) == 1 and lines[0].levelno == logging.WARNING
    text = lines[0].getMessage()
    assert f"mount {gluster_store}" in text
    assert "fstype fuse.glusterfs" in text
    assert "192.168.2.10:/ha0" in text
    assert "hermes sessions set-journal-mode delete" in text
    assert "move these stores off that mount onto local disk" in text
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]


@pytest.mark.platforms("linux")
def test_warns_once_per_store_and_goes_quiet_once_the_store_is_local(gluster_store, monkeypatch, caplog):
    first, second = gluster_store / "state.db", gluster_store / "executions.db"
    _seed(first, "WAL")
    _seed(second, "WAL")
    _on_network_fs(monkeypatch, True)
    with caplog.at_level(logging.WARNING, logger=sqlite_support.logger.name):
        for _ in range(2):
            _open(first)
            _open(second)
    named = [r.getMessage() for r in caplog.records if "network filesystem" in r.getMessage()]
    assert len(named) == 2  # one per store, not one per process and not one per open
    assert any(str(first) in line for line in named) and any(str(second) in line for line in named)

    # The cutover to local storage: same stores, an fstype the detector no longer calls network -> silence.
    caplog.clear()
    getattr(sqlite_support, "_network_fs_warned_paths", set()).clear()
    _on_network_fs(monkeypatch, False)
    with caplog.at_level(logging.WARNING, logger=sqlite_support.logger.name):
        for _ in range(2):
            _open(first)
            _open(second)
    assert not [r for r in caplog.records if "network filesystem" in r.getMessage()]


@pytest.mark.platforms("linux")
def test_fresh_store_on_gluster_falls_back_to_delete_and_names_the_mount(gluster_store, monkeypatch, caplog):
    monkeypatch.setattr(sqlite_support, "resolve_journal_mode", lambda: "wal")
    monkeypatch.setattr(sqlite_support, "_journal_mode_explicitly_configured", lambda: False)
    _on_network_fs(monkeypatch, True)
    with caplog.at_level(logging.WARNING, logger=sqlite_support.logger.name):
        assert _open(gluster_store / "fresh.db") == ("delete", "delete")
    text = next(r.getMessage() for r in caplog.records if "network filesystem" in r.getMessage())
    assert f"mount {gluster_store}" in text and "fstype fuse.glusterfs" in text
    assert "192.168.2.10:/ha0" in text
