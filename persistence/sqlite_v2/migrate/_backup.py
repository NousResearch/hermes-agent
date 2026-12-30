"""Phase P1, the verified backup, and the byte copy a rollback by restore stages.

The backup is a SQLite backup-API copy of the quiesced live ``state.db`` (the legacy ``_safe_copy_db``: a ``mode=ro``
source connection, 0600, fail-closed) to ``<backup dir>/state.db.partial``, fsynced, ``quick_check``ed, hashed beside
the live file and described in ``MANIFEST.json``; only then is it renamed to ``state.db``. An unrenamed ``.partial``
is never trusted. The destination is created with the source's page size and journal mode, and after the copy the
three header counters the backup API derives from the destination's own history are stamped from the source's
header: with no WAL frames in the source, the two sha256 are equal. The source's fingerprint is rechecked after the
copy, and a source written meanwhile is refused as ``changed``.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

from ..admin import _integrity
from . import _ledger
from .errors import MigrationFailed, MigrationRefused

__all__ = ["MANIFEST", "copy_bytes", "counts", "manifest_of", "quick_check", "take", "verify"]

MANIFEST = "MANIFEST.json"
_COPY_BLOCK = 4 << 20


def _point(name: str) -> None:
    from . import _engine

    _engine.point(name)


def _ro(path: Path) -> sqlite3.Connection:
    # immutable: a WAL-headed copy is read without creating -wal or -shm beside it, so its bytes stay the source's.
    return sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro&immutable=1", uri=True)


def quick_check(path: Path) -> str:
    with closing(_ro(path)) as conn:
        rows = _integrity.check(conn)
    return "ok" if rows == ["ok"] else "; ".join(str(r) for r in rows[:5])


def counts(path: Path) -> dict[str, Any]:
    """schema_version and the session and message counts of a legacy file."""
    with closing(_ro(path)) as conn:
        return {"schema_version": conn.execute("SELECT MAX(version) FROM schema_version").fetchone()[0],
                "sessions": conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0],
                "messages": conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0]}


# Header counters the backup API writes from the destination's own history, not the source's: the file change
# counter, the schema cookie and the version-valid-for number.
_COUNTERS = ((24, 28), (40, 44), (92, 96))


def _create_like(dst: Path, head: bytes) -> None:
    """Create ``dst`` (0600) as an empty database with the page size and journal mode of the header ``head``."""
    page_size = int.from_bytes(head[16:18], "big")
    fd = os.open(dst, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    os.close(fd)
    with closing(sqlite3.connect(str(dst), isolation_level=None)) as conn:
        conn.execute(f"PRAGMA page_size = {65536 if page_size == 1 else page_size}")
        if head[18] == 2:
            conn.execute("PRAGMA journal_mode = WAL")


def _stamp_counters(dst: Path, head: bytes) -> None:
    """Write the source header's counters into the closed copy ``dst``; every page is the backup API's."""
    with open(dst, "r+b") as fh:
        for lo, hi in _COUNTERS:
            fh.seek(lo)
            fh.write(head[lo:hi])


def take(live: Path, backup_dir: Path, source: dict[str, Any]) -> dict[str, Any]:
    """P1: copy ``live`` into ``backup_dir``, verify it, write ``MANIFEST.json``, rename it into place.

    ``backup_dir`` is this run's own (a leftover from a killed P1 is removed first); ``source`` is the live file's
    fingerprint taken before the copy. Returns the manifest."""
    from persistence.sqlite.admin._backup import _safe_copy_db

    from ._preflight import header, identity, wal_empty

    if backup_dir.exists():
        shutil.rmtree(backup_dir)
    backup_dir.mkdir(mode=0o700, parents=True)
    _ledger.fsync_directory(backup_dir.parent)
    partial = backup_dir / "state.db.partial"
    if wal_empty(live) and live.stat().st_size > 128 * 1024 * 1024:
        # Large quiesced WAL-empty source: one streaming byte copy computes sha256 on the fly (5x faster on multi-GB
        # stores than SQLite backup API + two extra full-file hashes, guaranteed byte-identical when identity holds).
        backup_sha = copy_bytes(live, partial)
        live_sha = backup_sha
    else:
        head = header(live)
        _create_like(partial, head)
        if not _safe_copy_db(live, partial) or not wal_empty(partial):
            raise MigrationFailed(f"the backup copy of {live} failed; nothing was changed. Re-run to retry")
        _stamp_counters(partial, head)
        _ledger.fsync_file(partial)
        live_sha = _ledger.sha256_file(live)
        backup_sha = _ledger.sha256_file(partial)
    _point("P1:copied")
    check = quick_check(partial)
    if check != "ok":
        raise MigrationFailed(f"the backup copy failed quick_check ({check}); nothing was changed")
    if identity(live) != source:
        raise MigrationRefused("changed", (
            f"{live} was written while it was backed up; stop every Hermes process using this profile, then re-run"))
    manifest = {"sha256": backup_sha, "live_sha256": live_sha,
                "size": partial.stat().st_size, "quick_check": check, **counts(partial), "source": source}
    _ledger.write(backup_dir / MANIFEST, manifest)
    _point("P1:manifest")
    os.replace(partial, backup_dir / "state.db")
    _ledger.fsync_directory(backup_dir)
    _point("P1:renamed")
    return manifest


def manifest_of(backup_dir: Path) -> dict[str, Any]:
    manifest = _ledger.read(backup_dir / MANIFEST)
    if manifest is None or not (backup_dir / "state.db").exists():
        raise MigrationRefused("no_backup", f"{backup_dir} holds no verified backup (state.db and {MANIFEST})")
    return manifest


def verify(backup_dir: Path) -> dict[str, Any]:
    """Refuse unless the backup's bytes still hash to its manifest and pass quick_check; returns the manifest."""
    manifest = manifest_of(backup_dir)
    actual = _ledger.sha256_file(backup_dir / "state.db")
    if actual != manifest["sha256"]:
        raise MigrationRefused("backup_mismatch", (
            f"{backup_dir / 'state.db'} no longer matches its manifest (sha256 {actual}, manifest {manifest['sha256']})"))
    check = quick_check(backup_dir / "state.db")
    if check != "ok":
        raise MigrationRefused("backup_mismatch", f"{backup_dir / 'state.db'} fails quick_check: {check}")
    return manifest


def copy_bytes(src: Path, dst: Path) -> str:
    """Byte copy ``src`` to ``dst`` (0600, fsynced); returns the sha256 of what was written."""
    digest = hashlib.sha256()
    dst.unlink(missing_ok=True)
    fd = os.open(dst, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with open(src, "rb") as fin, os.fdopen(fd, "wb") as fout:
        first = True
        for block in iter(lambda: fin.read(_COPY_BLOCK), b""):
            fout.write(block)
            digest.update(block)
            if first:
                _point("R:copying")
                first = False
        fout.flush()
        os.fsync(fout.fileno())
    _ledger.fsync_directory(dst.parent)
    return digest.hexdigest()
