"""Offline transcript recovery of a damaged sqlite-v2 ``state.db``: copy the tables that read whole into a new file.

SQLite never opens the source: its bytes (and its ``-wal``/``-journal``) are copied into a work folder first, and
every read runs on that copy. The output is a fresh sqlite-v2 ``state.db`` created whole by the provider's DDL; each
table of the record is copied ``chunk_size`` rows at a time in declaration order, with foreign keys off during the
copy and checked after it by ``PRAGMA foreign_key_check`` (declaration order is not parents first: ``prefixes`` is
declared before the two body tables it references). The host-local runtime tables (backends, session runtime,
subscription runtime, hygiene runtime) are losable by design and left empty, but for each session's sidecar config
keys (``session_runtime.sidecars_json``), which are carried. The source's large bodies (the ``payloads.db`` beside it, or
an emergency snapshot's ``<source>.payloads.db``) are a second output file, which the report names as
``payloads_output``: ``payloads.db`` beside an output named ``state.db``, else ``<output>.payloads.db``. The recovered
record is installed with it, as ``state.db`` and ``payloads.db``; alone it does not open.

It does not read around damage. A source whose ``sessions``, ``messages`` or ``parts`` does not read whole is refused, a
partial recovery (``allow_partial``) included; any other table that does not read whole is not copied, and the report names
it as ``missing``. What a partial recovery adds is to go on past the rows the output's schema rejects, which it counts.

The output carries no segment value: a source holding a non-NULL segment column is refused before any output exists,
naming what it holds. A source holding the alias table is a store of an older schema version, which the version
refusal refuses; the output schema has no alias table, so salvage reads none. Inspect-only reports a readable
source's refusals (a segment value, another schema version) as not recoverable, in the words the recover raises.
"""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import tempfile
import time
from contextlib import closing
from pathlib import Path
from typing import Any, Callable, Optional

from persistence.core.admin import SessionRecoverySafetyError, SessionRecoverySourceError

from .. import _ddl, sql_registry
from ..ddl.state import RECEIPT_TYPED, TURN_TYPED, receipt_typed_text, turn_typed
from .._holder import JOURNAL_SIZE_LIMIT, create_owner_only, new_ulid
from ._base import COUNT_MESSAGES, COUNT_SESSIONS, PAYLOADS_DB, STATE_DB, writer

__all__ = ["ALIAS_TABLE", "SEGMENT_COLUMNS", "alias_data_refusal", "recover"]

_SIDECARS = ("", "-wal", "-journal")
_PROTECTED = ("", "-wal", "-shm", "-journal")
_REQUIRED = ("sessions", "messages", "parts")
_LOSABLE = frozenset({"backends", "session_runtime", "subscription_runtime", "hygiene_runtime"})
#: The folded-segment alias table of older schema versions, and the columns that named one of its rows: data no
#: salvage or move carries (the profile-repair import refuses a payload carrying either).
ALIAS_TABLE = "session_aliases"
SEGMENT_COLUMNS = frozenset({"segment", "from_segment", "origin_segment"})


def _declare_copies() -> dict[str, tuple[str, str, int]]:
    """``table -> (select, insert, columns)`` for every copied table of ``state.db``, each statement registered."""
    columns = _ddl._reference(STATE_DB)[0]
    declared = (m.group(1) for statement in _ddl.statements(STATE_DB) if (m := _ddl._CREATE_TABLE.match(statement)))
    # schema_version: the output records the version of the release that created it, as any new store does.
    order = [name for name in declared if name not in _LOSABLE and name != "schema_version"]
    out = {}
    for table in order:
        width = len(columns[table])
        select = sql_registry.declare(f"admin.recover.read.{table}", "admin", f"SELECT * FROM {table}",
                                      reason="admin salvage: one pass over a table of an offline copy",
                                      expect=f"SCAN {table}")
        insert = sql_registry.declare(f"admin.recover.write.{table}", "admin",
                                      f"INSERT OR IGNORE INTO {table} VALUES ({', '.join('?' * width)})")
        out[table] = (select, insert, width)
    return out


_COPIES = _declare_copies()
# The session config keys kept on the losable runtime row (``session_runtime.sidecars_json``): carried, the rest of
# that row is not.
_READ_SIDECARS = sql_registry.declare(
    "admin.recover.sidecars.read", "admin",
    "SELECT r.session_id, r.sidecars_json FROM session_runtime r WHERE r.sidecars_json IS NOT NULL",
    reason="admin salvage: one pass over the runtime rows of an offline copy", expect="SCAN r")
_WRITE_SIDECARS = sql_registry.declare(
    "admin.recover.sidecars.write", "admin",
    "INSERT OR IGNORE INTO session_runtime(session_id, sidecars_json, updated_at) VALUES (?1, ?2, ?3)")
_SOURCE_STORE_ID = sql_registry.declare("admin.recover.store_id", "admin",
                                        "SELECT store_id FROM store WHERE singleton = 1 AND store_id IS NOT NULL")
_CLEAR_STORE = sql_registry.declare("admin.recover.clear_store", "admin", "DELETE FROM store WHERE singleton = 1")
_MISSING_BODIES = sql_registry.declare(
    "admin.recover.missing_bodies", "admin",
    "SELECT COUNT(DISTINCT p.blob_sha256) FROM parts p WHERE p.blob_sha256 IS NOT NULL "
    "AND NOT EXISTS (SELECT 1 FROM pl.payloads y WHERE y.sha256 = p.blob_sha256)",
    reason="admin salvage: one check of every spilled body of the recovered record", expect="parts_blob")


def _sidecar(path: Path, suffix: str) -> Path:
    return path if not suffix else path.with_name(path.name + suffix)


_NAMED_BODIES = sql_registry.declare(
    "admin.recover.named_bodies", "admin",
    "SELECT COUNT(DISTINCT p.blob_sha256) FROM parts p WHERE p.blob_sha256 IS NOT NULL",
    reason="admin salvage: every spilled body the recovered record names, all of them missing when none was carried",
    expect="parts_blob")


def _bodies(source: Path, output: Optional[Path]) -> Optional[tuple[Path, Path]]:
    """``(source payloads.db, output payloads.db)`` when the salvage carries the bodies: ``<source>.payloads.db`` (an
    emergency snapshot's) or the ``payloads.db`` beside the source. An output not named ``state.db`` keeps its bodies
    at ``<output>.payloads.db``, where a restore finds them."""
    if output is None:
        return None
    kept = (source.with_name(f"{source.name}.{PAYLOADS_DB}"), source.with_name(PAYLOADS_DB))
    found = next((path for path in kept if path.is_file()), None)
    name = PAYLOADS_DB if output.name == STATE_DB else f"{output.name}.{PAYLOADS_DB}"
    return None if found is None else (found, output.with_name(name))


def _validate(source: Path, output: Optional[Path], work_dir: Optional[Path]) -> tuple[Path, Optional[Path], Path]:
    source = source.expanduser().resolve(strict=True)
    if not source.is_file():
        raise SessionRecoverySafetyError(f"Source is not a file: {source}")
    resolved: Optional[Path] = None
    if output is not None:
        resolved = output.expanduser().parent.resolve(strict=True) / output.name
        protected = {_sidecar(source, suffix).resolve(strict=False) for suffix in _PROTECTED}
        if resolved.resolve(strict=False) in protected:
            raise SessionRecoverySafetyError(
                "The recovery output must not be the source database or one of its journal sidecars.")
        bodies = _bodies(source, resolved)
        for base in (resolved,) + (() if bodies is None else (bodies[1],)):
            for suffix in _PROTECTED:
                candidate = _sidecar(base, suffix)
                if os.path.lexists(candidate):
                    raise SessionRecoverySafetyError(f"Refusing to overwrite existing recovery output: {candidate}")
    root = (work_dir.expanduser().resolve(strict=True) if work_dir is not None
            else (resolved.parent if resolved is not None else source.parent))
    if not root.is_dir():
        raise SessionRecoverySafetyError(f"Recovery work directory is not a directory: {root}")
    return source, resolved, root


def _fingerprint(*files: Path) -> dict[str, tuple[int, int]]:
    out = {}
    for path in files:
        for suffix in _SIDECARS:
            try:
                st = _sidecar(path, suffix).stat()
            except FileNotFoundError:
                continue
            out[path.name + suffix] = (st.st_size, st.st_mtime_ns)
    return out


def _snapshot(source: Path, directory: Path) -> Path:
    """Copy ``source`` and its journal sidecars into ``directory`` byte for byte; SQLite opens only the copy."""
    directory.mkdir(exist_ok=True)
    copy = directory / source.name
    for suffix in _SIDECARS:
        part = _sidecar(source, suffix)
        if part.exists():
            shutil.copy2(part, _sidecar(copy, suffix))
    return copy


def alias_data_refusal(held: dict[str, int]) -> Optional[str]:
    """What ``held`` (``<table>`` or ``<table>.<column>`` -> count) names, as the refusal's opening, or None when it
    names nothing."""
    found = [f"{count} {ALIAS_TABLE} row(s)" if what == ALIAS_TABLE else f"{count} non-NULL {what} value(s)"
             for what, count in held.items() if count]
    return f"holds session alias data: {', '.join(found)}" if found else None


def _count(cursor: sqlite3.Cursor, table: str, held: dict[str, int]) -> int:
    """The rows of ``cursor`` (a whole table), adding each non-NULL segment cell to ``held`` by column (a column
    name matched as SQLite matches it, whatever its case)."""
    names = [column[0] for column in cursor.description]
    segments = [(index, f"{table}.{name}") for index, name in enumerate(names) if name.lower() in SEGMENT_COLUMNS]
    rows = 0
    for row in cursor:
        rows += 1
        for index, key in segments:
            if row[index] is not None:
                held[key] = held.get(key, 0) + 1
    return rows


def _inspect(conn: sqlite3.Connection, held: Optional[dict[str, int]] = None) -> dict[str, Any]:
    """Every copied table's readability and row count; with ``held``, its non-NULL segment cells counted into it."""
    report: dict[str, Any] = {"tables": {}, "errors": []}
    for table, (select, _insert, _width) in _COPIES.items():
        try:
            rows = _count(conn.execute(select), table, {} if held is None else held)
            report["tables"][table] = {"available": True, "rows": rows}
        except (sqlite3.Error, UnicodeDecodeError) as exc:   # a garbled schema: SQLite quotes it in an error that is no text
            report["tables"][table] = {"available": False, "rows": None, "error": str(exc)}
    for table in _REQUIRED:
        if not report["tables"][table]["available"]:
            report["errors"].append(f"{table}: {report['tables'][table]['error']}")
    report["recoverable"] = not report["errors"]
    return report


def _check_source_stamp(conn: sqlite3.Connection, source: Path, file: str = STATE_DB) -> None:
    """Refuse a source that is not a sqlite-v2 ``file`` at this Hermes's schema version: the copy writes each row
    by position into this version's tables, and a reordered table of the same width would be scrambled, not refused;
    a ``payloads.db`` at another version would be copied whole into a bundle this Hermes cannot open."""
    stamp = _ddl.STAMPS[file]
    try:
        app = conn.execute("PRAGMA application_id").fetchone()[0]
        version = conn.execute("PRAGMA user_version").fetchone()[0]
    except sqlite3.DatabaseError as exc:
        raise SessionRecoverySourceError(f"{_ddl.version_refusal(source.name, None)} (its stamp: {exc})") from exc
    if app != stamp.application_id:
        raise SessionRecoverySourceError(
            f"{_ddl.version_refusal(source.name, None)} (it does not carry the sqlite-v2 {file} stamp: "
            f"application_id={app}, user_version={version}; expected {stamp.application_id}/{stamp.user_version})")
    if version != stamp.user_version:
        raise SessionRecoverySourceError(_ddl.version_refusal(source.name, version))


def _refuse_source(conn: sqlite3.Connection, source: Path, held: dict[str, int]) -> None:
    """The refusals of a readable source that recover raises before it writes and inspect-only reports: a segment
    value (``held``, counted by ``_inspect`` over this version's tables, so never an alias row: a store holding the
    alias table is one of an older version, refused by its stamp), then a stamp that is not this version's
    ``state.db``."""
    if (found := alias_data_refusal(held)) is not None:
        raise SessionRecoverySourceError(
            f"The source {found}. Salvage cannot carry session aliases or segment values: nothing was written. "
            "Restore a backup of this store instead.")
    _check_source_stamp(conn, source)


def _create_output(output: Path, store_id: str) -> sqlite3.Connection:
    """A fresh sqlite-v2 ``state.db`` at ``output`` (created whole by the provider's DDL), open with foreign keys
    off for the copy."""
    create_owner_only(output)
    conn = sqlite3.connect(str(output), isolation_level=None)
    conn.execute(f"PRAGMA journal_size_limit = {JOURNAL_SIZE_LIMIT}").fetchone()

    def begin() -> None:
        conn.execute("BEGIN IMMEDIATE")

    try:
        _ddl.initialize(conn, STATE_DB, store_id=store_id, now=time.time(), file_generation=new_ulid(), begin=begin)
        conn.execute("PRAGMA foreign_keys = OFF")
        return conn
    except BaseException:
        conn.close()
        raise


def _turn_typed_text(text: str) -> tuple:
    return turn_typed(json.loads(text))


# The tables whose typed columns derive from a body: ``table -> (body column, typed columns, fill)``.
_TYPED = {"turns": ("payload_json", TURN_TYPED, _turn_typed_text),
          "receipts": ("result_json", RECEIPT_TYPED, receipt_typed_text)}


def _refill(table: str, names: list[str]) -> Optional[Callable[[tuple], tuple]]:
    """For a table whose typed columns derive from a body, each row with those columns recomputed from the body it
    carries, with the fill the provider's writers use: a typed cell is never copied as found, so a source whose cells
    are out of step with its bodies yields an output in step. A body that does not decode gets NULL cells; the row is
    kept (salvage exists to get the data out)."""
    if table not in _TYPED:
        return None
    body, typed, fill = _TYPED[table]
    at, slots = names.index(body), [names.index(column) for column in typed]

    def refill(row: tuple) -> tuple:
        try:
            cells = (None,) * len(typed) if row[at] is None else fill(row[at])
        except (ValueError, RecursionError):
            cells = (None,) * len(typed)
        out = list(row)
        for slot, cell in zip(slots, cells):
            out[slot] = cell
        return tuple(out)

    return refill


def _copy_table(src: sqlite3.Connection, dst: sqlite3.Connection, table: str, *, chunk_size: int,
                allow_partial: bool, progress_cb: Optional[Callable[[dict[str, Any]], None]]) -> dict[str, Any]:
    """Copy one table ``chunk_size`` rows per transaction, counting the rows the output took: a row the schema
    rejects refuses the salvage, or (``allow_partial``) is counted as rejected."""
    select, insert, width = _COPIES[table]
    copied = rejected = 0
    try:
        cursor = src.execute(select)
        refill = _refill(table, [column[0] for column in cursor.description])
        while True:
            rows = cursor.fetchmany(chunk_size)
            if not rows:
                break
            if len(rows[0]) != width:
                raise sqlite3.DatabaseError(f"{table} has {len(rows[0])} columns, expected {width}")
            if refill is not None:
                rows = [refill(row) for row in rows]
            before = dst.total_changes
            dst.execute("BEGIN IMMEDIATE")
            dst.executemany(insert, rows)
            dst.execute("COMMIT")
            taken = dst.total_changes - before
            copied += taken
            rejected += len(rows) - taken
            if rejected and not allow_partial:
                raise SessionRecoverySourceError(f"Could not copy {table}: {rejected} row(s) were rejected by the "
                                                 "schema; re-run with --allow-partial to keep the rest")
            if progress_cb is not None:
                progress_cb({"table": table, "copied_rows": copied})
    except sqlite3.Error as exc:
        if dst.in_transaction:
            dst.execute("ROLLBACK")
        if not allow_partial:
            raise SessionRecoverySourceError(f"Could not copy {table}: {exc}") from exc
        return {"status": "partial", "copied_rows": copied, "rejected_rows": rejected, "error": str(exc)}
    if rejected:
        return {"status": "partial", "copied_rows": copied, "rejected_rows": rejected}
    return {"status": "copied", "copied_rows": copied}


def _copy_sidecars(src: sqlite3.Connection, dst: sqlite3.Connection) -> None:
    """Carry each session's sidecar set (the config keys its runtime row holds) into the output; an unreadable runtime
    table, losable by design, loses only those."""
    try:
        rows = src.execute(_READ_SIDECARS).fetchall()
    except sqlite3.Error:
        return
    if rows:
        now = time.time()
        dst.execute("BEGIN IMMEDIATE")
        dst.executemany(_WRITE_SIDECARS, [(sid, text, now) for sid, text in rows])
        dst.execute("COMMIT")


def _verify(output: Path, expected: dict[str, Optional[int]], copy: dict[str, dict[str, Any]],
            bodies: Optional[Path]) -> dict[str, Any]:
    """The recovered record's integrity, its foreign keys, every table's row count against the source's, and (with
    ``bodies``, the recovered payloads.db) every spilled body its parts name."""
    errors: list[str] = []
    missing = 0
    with closing(sqlite3.connect(str(output))) as conn:
        integrity = [str(row[0]) for row in conn.execute("PRAGMA integrity_check")]
        if integrity != ["ok"]:
            errors.append(f"integrity check: {'; '.join(integrity[:5])}")
        counts = {"sessions": conn.execute(COUNT_SESSIONS).fetchone()[0],
                  "messages": conn.execute(COUNT_MESSAGES).fetchone()[0]}
        dangling = conn.execute("PRAGMA foreign_key_check").fetchall()
        if dangling:
            errors.append(f"{len(dangling)} row(s) reference a missing parent (first in {dangling[0][0]})")
        damaged = False
        if bodies is None:
            missing = int(conn.execute(_NAMED_BODIES).fetchone()[0])
        else:
            conn.execute("ATTACH DATABASE ? AS pl", (str(bodies),))
            missing = int(conn.execute(_MISSING_BODIES).fetchone()[0])
            found = [str(row[0]) for row in conn.execute("PRAGMA pl.integrity_check(5)")]
            if damaged := found != ["ok"]:
                errors.append(f"{bodies.name} integrity check: {'; '.join(found)}")
    loss = [table for table, rows in expected.items() if rows is None or copy[table]["copied_rows"] < rows]
    return {"errors": errors, "table_counts": counts, "loss_detected": bool(loss or missing or damaged),
            "short_tables": loss, "missing_bodies": missing,
            "complete": not (loss or missing or damaged) and all(entry["status"] == "copied" for entry in copy.values()),
            "healthy": not errors}


def recover(source: Path, output: Path, *, inspect_only: bool = False, work_dir: Optional[Path] = None,
            chunk_size: int = 1_000, progress_cb: Optional[Callable[[dict[str, Any]], None]] = None,
            allow_partial: bool = False) -> dict[str, Any]:
    """``StoreAdmin.recover_transcripts`` for a sqlite-v2 store (see the module docstring). A recovery that raises leaves
    no output file, so the same command can be run again."""
    if not inspect_only and chunk_size <= 0:
        raise SessionRecoverySafetyError("chunk_size must be greater than zero")
    source, resolved, root = _validate(source, None if inspect_only else output, work_dir)
    bodies = _bodies(source, resolved)
    try:
        return _recover(source, resolved, bodies, root, inspect_only=inspect_only, chunk_size=chunk_size,
                        progress_cb=progress_cb, allow_partial=allow_partial)
    except BaseException:                                 # both were absent (``_validate``): what is there is this run's
        for path in () if resolved is None else (resolved, *(() if bodies is None else (bodies[1],))):
            for suffix in _PROTECTED:
                _sidecar(path, suffix).unlink(missing_ok=True)
        raise


def _recover(source: Path, resolved: Optional[Path], bodies: Optional[tuple[Path, Path]], root: Path, *,
             inspect_only: bool, chunk_size: int, progress_cb: Optional[Callable[[dict[str, Any]], None]],
             allow_partial: bool) -> dict[str, Any]:
    watched = (source,) if bodies is None else (source, bodies[0])
    before = _fingerprint(*watched)
    with tempfile.TemporaryDirectory(prefix="hermes-session-recovery-", dir=str(root)) as work:
        copy = _snapshot(source, Path(work))
        bodies_copy = None if bodies is None else _snapshot(bodies[0], Path(work) / "bodies")
        if _fingerprint(*watched) != before:
            raise SessionRecoverySafetyError(
                "The source database bundle changed while it was being copied. Stop every Hermes process using this "
                "profile and retry, or point --source at an immutable snapshot copy of the database.")
        with closing(sqlite3.connect(str(copy), isolation_level=None)) as src:
            held: dict[str, int] = {}
            inspection = _inspect(src, held)
            if inspect_only:
                if inspection["recoverable"]:
                    try:
                        _refuse_source(src, source, held)
                    except SessionRecoverySourceError as exc:
                        inspection["errors"].append(str(exc))
                        inspection["recoverable"] = False
                return {"operation": "inspect", "source": str(source), **inspection,
                        "source_unchanged": _fingerprint(*watched) == before}
            if not inspection["recoverable"]:
                raise SessionRecoverySourceError(
                    f"Required canonical tables are not readable: {'; '.join(inspection['errors'])}. "
                    "A sqlite-v2 store has no page-level salvage: restore a backup instead.")
            _refuse_source(src, source, held)
            assert resolved is not None
            if bodies is not None and bodies_copy is not None:
                with closing(sqlite3.connect(str(bodies_copy), isolation_level=None)) as src_bodies:
                    _check_source_stamp(src_bodies, bodies[0], PAYLOADS_DB)
            row = src.execute(_SOURCE_STORE_ID).fetchone() if inspection["tables"]["store"]["available"] else None
            dst = _create_output(resolved, row[0] if row else new_ulid())
            try:
                copied: dict[str, dict[str, Any]] = {}
                for table in _COPIES:
                    if not inspection["tables"][table]["available"]:
                        copied[table] = {"status": "missing", "copied_rows": 0}
                        continue
                    if table == "store":
                        dst.execute(_CLEAR_STORE)
                    copied[table] = _copy_table(src, dst, table, chunk_size=chunk_size, allow_partial=allow_partial,
                                                progress_cb=progress_cb)
                _copy_sidecars(src, dst)
            finally:
                dst.close()
        payloads = "absent"
        if bodies is not None and bodies_copy is not None:
            with closing(sqlite3.connect(str(bodies_copy))) as src_bodies, writer(bodies[1]) as dst_bodies:
                src_bodies.backup(dst_bodies)                     # the WAL's committed bodies included
            payloads = "copied"
    verification = _verify(resolved, {t: inspection["tables"][t]["rows"] for t in _COPIES}, copied,
                           None if bodies is None else bodies[1])
    unchanged = _fingerprint(*watched) == before
    if not unchanged:
        verification["errors"].append("the source database bundle changed during recovery")
    return {
        "operation": "recover", "source": str(source), "output": str(resolved), "source_unchanged": unchanged,
        "inspection": inspection, "copy": copied, "payloads": payloads,
        "payloads_output": None if bodies is None else str(bodies[1]), "allow_partial": allow_partial,
        "verification": verification, "complete": bool(verification["complete"] and unchanged),
        "partial": bool(verification["loss_detected"]), "verified": bool(verification["healthy"] and unchanged),
        "installed": False, "runtime_state": {"policy": "host-local runtime tables left empty, each session's sidecar "
                                                        "config keys carried where the source's runtime rows read",
                                              "excluded_tables": sorted(_LOSABLE)},
    }
