"""A live writer's WAL generation survives lock cancellation and sibling closes.

SQLite guards a WAL generation with per-PROCESS POSIX locks, so any raw ``open()``/``close()`` of
``state.db`` or ``-shm`` inside the holder (howtocorrupt.html §2.2) silently drops them; the next
last-connection close anywhere then checkpoints and unlinks ``-wal``/``-shm`` and the holder
sticky-halts with ``DeletedWalGenerationError`` (#109727, #110042, #110276, Desktop "chat fails
after update"). ``persistence.sqlite._state.lockguard`` re-holds the same ranges as OFD locks that a stray
close cannot cancel. Linux-only: the scenario needs ``/proc``-visible POSIX lock semantics.
"""

import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from persistence.sqlite._holder import StoreHolder
from persistence.sqlite._state import lockguard as lg
from persistence.sqlite.conversation._store.messages import append_message
from tests.persistence_sqlite.core._wal_generation import make_db, pin_wal, require_wal

pytestmark = pytest.mark.platforms("linux")


def _foreign_open_close(db_path: Path) -> None:
    """Another process opens state.db, reads, closes: SQLite's last-connection WAL reset runs there."""
    subprocess.run([sys.executable, "-c",
                    f"import sqlite3; c = sqlite3.connect({str(db_path)!r}); "
                    "c.execute('select count(*) from messages').fetchone(); c.close()"], check=True)


def test_holder_survives_stray_close_then_sibling_closes(tmp_path, monkeypatch):
    pin_wal(monkeypatch)
    db = make_db(tmp_path / "state.db", "s", "seed")
    wal = require_wal(db)
    wal_inode = wal.stat().st_ino
    try:
        for name in ("state.db", "state.db-shm"):  # the §2.2 bug, e.g. a raw header probe
            os.close(os.open(tmp_path / name, os.O_RDONLY))
        # Same-process second handle (Desktop backend / Herder tab shape) closing...
        sibling = StoreHolder(db.db_path)
        append_message(sibling, "s", role="user", content="tab")
        sibling.close()
        # ...and a foreign process (cron worker / one-shot CLI shape) closing.
        _foreign_open_close(db.db_path)
        assert wal.exists() and wal.stat().st_ino == wal_inode, "a sibling close unlinked the live WAL"
        append_message(db, "s", role="user", content="after")  # would raise DeletedWalGenerationError
    finally:
        db.close()
    assert sqlite3.connect(db.db_path).execute("SELECT COUNT(*) FROM messages").fetchone()[0] == 3


def test_guard_scan_filters_descriptors_before_fstat(tmp_path, monkeypatch):
    """#176294: with candidate paths the scan must decide by readlink BEFORE fstat — an unrelated
    descriptor is never fstat'ed (its backing filesystem may be stalled), while the database's own
    descriptors are still found, so the device/inode safety checks keep their inputs."""
    pin_wal(monkeypatch)
    db = make_db(tmp_path / "state.db", "s", "seed")
    require_wal(db)
    with (tmp_path / "other").open("wb") as other:
        other_fd = other.fileno()
        fstat_seen: list[int] = []
        real_fstat = os.fstat

        def tracked_fstat(fd):
            fstat_seen.append(fd)
            return real_fstat(fd)

        monkeypatch.setattr(os, "fstat", tracked_fstat)
        descriptors = lg.own_descriptors(lg._candidate_paths(db.db_path))
    assert descriptors is not None
    db_stat = os.stat(db.db_path)
    assert (db_stat.st_dev, db_stat.st_ino) in {ident for _, ident in descriptors}, \
        "the database's own descriptor dropped out of the scan"
    assert other_fd not in fstat_seen, \
        "an unrelated descriptor was fstat'ed despite the readlink filter"
    db.close()


def test_unreadable_fd_link_keeps_the_full_scan(tmp_path, monkeypatch):
    """#176294 fallback: where the kernel refuses the fd link (macOS/BSD raise EINVAL on
    ``readlink("/dev/fd/<n>")``), every descriptor must still be fstat'ed — the filter may only
    ever make the scan narrower on a *successful* read, never drop a descriptor it could not read.
    """
    pin_wal(monkeypatch)
    db = make_db(tmp_path / "state.db", "s", "seed")
    require_wal(db)
    with (tmp_path / "other").open("wb") as other:
        other_fd = other.fileno()
        fstat_seen: list[int] = []
        real_fstat = os.fstat

        def tracked_fstat(fd):
            fstat_seen.append(fd)
            return real_fstat(fd)

        def refusing_readlink(path):
            raise OSError(22, "Invalid argument")  # the Darwin/BSD /dev/fd shape

        monkeypatch.setattr(os, "readlink", refusing_readlink)
        monkeypatch.setattr(os, "fstat", tracked_fstat)
        descriptors = lg.own_descriptors(lg._candidate_paths(db.db_path))
    assert descriptors is not None
    db_stat = os.stat(db.db_path)
    assert (db_stat.st_dev, db_stat.st_ino) in {ident for _, ident in descriptors}, \
        "an unreadable fd link made the scan skip the database's own descriptor"
    assert other_fd in fstat_seen, \
        "an unreadable fd link must fall back to the full scan, not silently drop descriptors"
    db.close()
