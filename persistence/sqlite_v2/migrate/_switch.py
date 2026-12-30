"""Phase P7, the switch, and its mirror image for a rollback.

At every instant ``<home>/state.db`` names either the whole legacy store or the whole sqlite-v2 store, never nothing: the
legacy file is hard-linked aside first, the siblings go in, and the staged ``state.db`` takes the name by one
``os.replace``. The config write comes after the files and is the commit point. Each step's completion is written to
``SWITCH.json`` (``ROLLBACK.json`` for a rollback) before the next starts, and every step is idempotent, so a rerun
rolls forward from the recorded state.
"""

from __future__ import annotations

import os
import shutil
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from typing import Any, Callable, Optional

from .._ddl import STAMPS
from .._holder import JOURNAL_SIZE_LIMIT
from . import _ledger
from ._layout import V2_FILES, Layout
from ._preflight import check_holders, check_v2_holders, connect_ro, is_v2, wal_empty
from .errors import MigrationRefused

__all__ = [
    "SIBLINGS", "SIDECARS", "STATES", "checkpoint_truncate", "fingerprint", "forward", "locations", "open_writer",
    "renamed", "reverse",
]

STATES = ("planned", "linked", "replaced", "configured")
SIBLINGS = ("payloads.db", "projections.db")
SIDECARS = ("-wal", "-shm", "-journal")


def _point(name: str) -> None:
    from . import _engine

    _engine.point(name)


def fingerprint(paths: dict[str, Path]) -> dict[str, str]:
    return {name: _ledger.sha256_file(path) for name, path in sorted(paths.items())}


def locations(layout: Layout, state: Optional[str]) -> dict[str, Path]:
    """Where each sqlite-v2 file is now: staged before ``linked``; live after ``replaced``; in between, wherever it is."""
    if state in ("replaced", "configured"):
        return {name: layout.live(name) for name in V2_FILES}
    out = {}
    for name in V2_FILES:
        staged = layout.staged(name)
        keep_staged = staged.exists() or name == "state.db" or state in (None, "planned")
        out[name] = staged if keep_staged else layout.live(name)
    return out


def renamed(layout: Layout, record: dict[str, Any]) -> bool:
    """Whether a switch recorded at ``linked`` already moved the staged ``state.db`` into the home (a kill between
    the rename and the ``replaced`` record)."""
    return record.get("state") == "linked" and not layout.staged("state.db").exists() and is_v2(layout.state_db)


def _write(layout: Layout, state: str, extra: dict[str, Any]) -> dict[str, Any]:
    record = {**extra, "state": state}
    _ledger.write(layout.switch_json, record)
    return record


def _move_sidecars(of: Path, into: Path) -> None:
    """Move ``of``'s leftover ``-wal``/``-shm``/``-journal`` into directory ``into``; a non-empty WAL is refused."""
    for suffix in SIDECARS:
        side = Path(f"{of}{suffix}")
        if not side.exists():
            continue
        if suffix != "-shm" and side.stat().st_size:
            raise MigrationRefused("held", f"{side} is not empty: a process wrote the store; nothing was switched")
        os.replace(side, into / side.name)


def _drop_staged_sidecars(layout: Layout) -> None:
    for name in V2_FILES:
        for suffix in SIDECARS:
            side = Path(f"{layout.staged(name)}{suffix}")
            if side.exists():
                if suffix != "-shm" and side.stat().st_size:
                    raise MigrationRefused("changed", f"{side} is not empty: the staged files changed after P5")
                side.unlink()


def _preconditions(layout: Layout, checks: Optional[dict[str, Any]], source: dict[str, Any],
                   identity_of: Callable[[Path], dict[str, Any]]) -> dict[str, str]:
    """Refuse unless the checks passed on these exact staged files, the live store is unchanged since the backup,
    nothing holds either side and every WAL is empty; sets sqlite-v2's leftover siblings aside. Returns the fresh staged
    fingerprint."""
    if not checks or not checks.get("all_pass"):
        raise MigrationRefused("checks_failed", "the post-migration checks did not pass (CHECKS.json); not switching")
    staged = {name: layout.staged(name) for name in V2_FILES}
    missing = [str(p) for p in staged.values() if not p.exists()]
    if missing:
        raise MigrationRefused("changed", f"staged files are missing: {', '.join(missing)}")
    fresh = fingerprint(staged)
    if fresh != checks.get("staged_fingerprint"):
        raise MigrationRefused("changed", "a staged file changed after the checks ran; re-run to check again")
    if identity_of(layout.state_db) != source:
        raise MigrationRefused("changed", (
            f"{layout.state_db} was written after the backup was taken; re-run to start over from a new backup"))
    check_holders([layout.state_db])
    check_v2_holders(staged["state.db"])
    check_holders([path for path in staged.values() if path.parent != staged["state.db"].parent])
    for path in (layout.state_db, *staged.values()):
        if not wal_empty(path):
            raise MigrationRefused("held", f"{path}-wal is not empty; nothing was switched")
    _set_leftovers_aside(layout)
    return fresh


def _stamp(path: Path) -> Optional[int]:
    """The file's application_id, asked through SQLite: a young sqlite-v2 file can hold it only in its WAL."""
    try:
        with closing(connect_ro(path)) as conn:
            return conn.execute("PRAGMA application_id").fetchone()[0]
    except sqlite3.DatabaseError:
        return None


def _set_leftovers_aside(layout: Layout) -> None:
    """Beside a legacy store the sibling names are leftovers of an earlier sqlite-v2 store (an import put an older backup
    over it); they are kept, out of the way of the new files. A file that is not sqlite-v2's own is refused."""
    taken = [name for name in SIBLINGS if layout.live(name).exists()]
    if not taken:
        return
    if any(_stamp(layout.live(name)) != STAMPS[name].application_id for name in taken):
        raise MigrationRefused("changed", f"{', '.join(taken)} already exist in {layout.home}; nothing was switched")
    check_holders([layout.live(name) for name in taken])
    at = time.time()
    while layout.retired_dir(at).exists():  # named by the second: never into another rollback's folder
        at += 1
    aside = layout.retired_dir(at)
    aside.mkdir(parents=True)
    for name in taken:
        for suffix in ("", *SIDECARS):
            path = Path(f"{layout.live(name)}{suffix}")
            if path.exists():
                os.replace(path, aside / path.name)
    _ledger.fsync_directory(layout.home)


def _link_or_copy(path: Path, dst: Path) -> None:
    """Keep ``path`` under ``dst`` too: a hard link, else a synced copy (no ``os.link`` on Termux; exFAT and some SMB
    shares refuse links)."""
    try:
        os.link(path, dst)
    except (OSError, AttributeError):
        shutil.copy2(path, dst)
        _ledger.fsync_file(dst)


def forward(layout: Layout, *, checks: Optional[dict[str, Any]], source: dict[str, Any],
            identity_of: Callable[[Path], dict[str, Any]], write_provider: Callable[[str], None]) -> dict[str, Any]:
    """Run (or resume) the switch to the sqlite-v2 store; returns the final ``SWITCH.json`` record."""
    record = _ledger.read(layout.switch_json) or {}
    state = record.get("state")
    if state in (None, "planned"):
        fresh = _preconditions(layout, checks, source, identity_of)
        _drop_staged_sidecars(layout)
        for name in V2_FILES:
            _ledger.fsync_file(layout.staged(name))
        _ledger.fsync_directory(layout.staged_dir)
        record = _write(layout, "planned", {"fingerprint": fresh})
        _point("P7:planned")
        layout.legacy.mkdir(parents=True, exist_ok=True)
        _move_sidecars(layout.state_db, layout.legacy)
        _point("P7:sidecars")
        link = layout.legacy_link
        if link.exists() and not os.path.samefile(link, layout.state_db):
            link.unlink()
        if not link.exists():
            _link_or_copy(layout.state_db, link)
        _ledger.fsync_directory(layout.legacy)
        record = _write(layout, "linked", record)
        _point("P7:linked")
        state = "linked"
    if state == "linked":
        for name in SIBLINGS:
            if layout.staged(name).exists():
                os.replace(layout.staged(name), layout.live(name))
        _ledger.fsync_directory(layout.home)
        _point("P7:siblings")
        if layout.staged("state.db").exists():
            _move_sidecars(layout.state_db, layout.legacy)
            os.replace(layout.staged("state.db"), layout.state_db)
            _point("P7:state-replaced")
        elif not is_v2(layout.state_db):
            raise MigrationRefused("changed", f"{layout.staged('state.db')} is gone and the home holds no sqlite-v2 store")
        _ledger.fsync_directory(layout.home)
        _ledger.fsync_directory(layout.staged_dir)
        record = _write(layout, "replaced", record)
        _point("P7:replaced")
        state = "replaced"
    if state == "replaced":
        live = fingerprint(locations(layout, state))
        if not checks or not checks.get("all_pass") or live != checks.get("staged_fingerprint"):
            raise MigrationRefused("changed", (
                "the sqlite-v2 files in the home do not match the checked fingerprint; the config was not switched"))
        write_provider("sqlite-v2")
        _point("P7:config-written")
        record = _write(layout, "configured", record)
        _point("P7:configured")
    return record


def open_writer(path: Path) -> sqlite3.Connection:
    """A writable autocommit connection on ``path`` with the provider writers' WAL size limit."""
    conn = sqlite3.connect(str(path), isolation_level=None)
    conn.execute(f"PRAGMA journal_size_limit = {JOURNAL_SIZE_LIMIT}").fetchone()
    return conn


def checkpoint_truncate(path: Path) -> None:
    """``wal_checkpoint(TRUNCATE)`` of a file nobody holds; refuse unless its WAL is then empty."""
    if not path.exists():
        return
    with closing(open_writer(path)) as conn:
        busy = conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0]
    if busy or not wal_empty(path):
        raise MigrationRefused("held", f"{path}-wal could not be emptied; another process holds the store")


def reverse(layout: Layout, ledger: Path, record: dict[str, Any], *, staging: Path, retired: Path,
            write_provider: Callable[[str], None], is_restored: Callable[[Path], bool]) -> dict[str, Any]:
    """The switch back to a legacy store: the sqlite-v2 ``state.db`` is linked into ``retired``, ``staging`` takes its
    name, the siblings and every sidecar move into ``retired``, then the config names ``sqlite``. ``record`` is the
    rollback ledger, at state ``staged`` or later; ``is_restored(home/state.db)`` tells a done replace."""
    state = record["state"]
    if state == "staged":
        for name in V2_FILES:
            checkpoint_truncate(layout.live(name))
        retired.mkdir(parents=True, exist_ok=True)
        link = retired / "state.db"
        if link.exists() and not os.path.samefile(link, layout.state_db):
            link.unlink()
        if not link.exists():
            _link_or_copy(layout.state_db, link)
        _move_sidecars(layout.state_db, retired)
        _ledger.fsync_directory(retired)
        record = {**record, "state": "linked"}
        _ledger.write(ledger, record)
        _point("R:linked")
        state = "linked"
    if state == "linked":
        if staging.exists():
            _move_sidecars(layout.state_db, retired)
            os.replace(staging, layout.state_db)
            _point("R:state-replaced")
        elif not is_restored(layout.state_db):
            raise MigrationRefused("changed", f"{staging} is gone and {layout.state_db} is not the restored store")
        for name in SIBLINGS:
            live = layout.live(name)
            if live.exists():
                os.replace(live, retired / name)
            _move_sidecars(live, retired)
        _ledger.fsync_directory(layout.home)
        _ledger.fsync_directory(retired)
        record = {**record, "state": "replaced"}
        _ledger.write(ledger, record)
        _point("R:replaced")
        state = "replaced"
    if state == "replaced":
        _point("R:config")
        write_provider("sqlite")
        _point("R:config-written")
        record = {**record, "state": "configured"}
        _ledger.write(ledger, record)
        _point("R:configured")
    return record
