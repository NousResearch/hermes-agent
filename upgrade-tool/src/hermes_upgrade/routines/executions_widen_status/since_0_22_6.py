"""Widen the CHECK using the existing table declaration, including local columns."""

import re
import sqlite3
from contextlib import closing

from hermes_upgrade.lib.sqlitex import q
from hermes_upgrade.passes.api import Deviation, Variant
from hermes_upgrade.passes.executions_open_memory import FK_REBUILD, State, run_guarded_widen


# Copied from hermes-agent v0.22.6 cron/executions.py:112-115; changes: flatten nested helper.
def _current_sql(db: sqlite3.Connection) -> str:
    row = db.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name='executions'").fetchone()
    return row[0] if row is not None else ""


# Original: the release checks for 'missed' and only its literal replacement can advance the table.
def _replacement(old_sql: str) -> str:
    return (
        old_sql
        if "'missed'" in old_sql
        else old_sql.replace("'unknown')", "'unknown','cancelled','missed')", 1)
    )


# Original: prove status rejection in the declaration alone, without triggers, foreign keys or indexes.
def _rejects_status(db: sqlite3.Connection, ddl: str) -> bool | None:
    if not ddl:
        return False
    declaration = list(db.execute("PRAGMA table_info(executions)"))
    columns = [row[1] for row in declaration]
    identifiers = {row[1].lower() for row in db.execute("PRAGMA table_xinfo(executions)")}
    if not re.search(r"\bWITHOUT\s+ROWID\b", ddl, re.IGNORECASE):
        identifiers.update(("rowid", "_rowid_", "oid"))
    status = next((name for name in columns if name.lower() == "status"), None)
    if status is None:
        return None
    checks = re.findall(r"\bCHECK\s*\(((?:[^()]|\([^()]*\))*)\)", ddl, flags=re.IGNORECASE)
    if not re.search(r"\bCHECK\b", ddl, re.IGNORECASE):
        return False
    if len(checks) != len(re.findall(r"\bCHECK\b", ddl, re.IGNORECASE)) or re.search(
        r"\b(?:COLLATE|GENERATED)\b|\bAS\s*\(", ddl, re.IGNORECASE
    ):
        return None
    restricted = False
    for expression in checks:
        match = re.fullmatch(
            r"\s*([a-z_]\w*)\s+IN\s*\(\s*(['\"][a-z_]+['\"](?:\s*,\s*['\"][a-z_]+['\"])*)\s*\)\s*",
            expression,
            re.IGNORECASE,
        )
        if match is None or match[1].lower() not in {name.lower() for name in columns}:
            return None
        tokens = [part.strip() for part in match[2].split(",")]
        # Backticks and brackets never enter the literal grammar above. Double quotes
        # resolve against SQLite column names before falling back to string literals.
        if any(token.startswith('"') and token[1:-1].lower() in identifiers for token in tokens):
            return None
        if match[1].lower() == "status":
            literals = {token[1:-1] for token in tokens}
            if {"missed", "cancelled"} <= literals and "unknown" not in literals:
                return None
            restricted |= not {"missed", "cancelled"} <= literals
    if not restricted:
        return False
    # Preserve the hidden key on rowid tables; SQLite can shadow any of its three aliases.
    rowid = next(
        (name for name in ("rowid", "_rowid_", "oid") if name not in {c.lower() for c in columns}), None
    )
    if rowid and not re.search(r"\bWITHOUT\s+ROWID\b", ddl, re.IGNORECASE):
        columns.insert(0, rowid)
    names = ", ".join(map(q, columns))
    examples = db.execute(f"SELECT {names} FROM executions")
    stock = dict(
        id="j19",
        job_id="j19",
        source="cron",
        process_id="j19",
        pid=1,
        claimed_at="2026-01-01T00:00:00",
        handoff_pending=0,
        status="unknown",
    )
    sample = {row[1]: stock.get(row[1].lower()) for row in declaration if row[4] is None or row[1] == status}

    with closing(sqlite3.connect(":memory:", autocommit=False)) as probe:
        probe.execute("PRAGMA foreign_keys=OFF")
        try:
            probe.execute(ddl)
        except sqlite3.Error:
            return None
        for example in examples:
            verdict = _check_witness(probe, dict(zip(columns, example, strict=True)), status)
            if verdict is True:
                return True

        if _check_witness(probe, sample, status) is True:
            return True
    return None


# Original: compare candidate inserts against a valid control, varying only the status value.
def _check_witness(probe: sqlite3.Connection, fields: dict, status: str) -> bool | None:
    names = ", ".join(map(q, fields))
    insert = f"INSERT INTO executions ({names}) VALUES ({', '.join('?' for _ in fields)})"
    inconclusive = False
    for candidate in (fields[status], "missed", "cancelled"):
        control = candidate == fields[status]
        try:
            probe.execute(insert, tuple((fields | {status: candidate}).values()))
        except sqlite3.Error as exc:
            if control:
                return None
            if getattr(exc, "sqlite_errorcode", None) == sqlite3.SQLITE_CONSTRAINT_CHECK:
                return True
            inconclusive = True
        else:
            probe.execute("DELETE FROM executions")
    return None if inconclusive else False


# Original: schedule only a real rebuild or a proved J19 diagnostic.
def pending(db: sqlite3.Connection, state: State) -> bool:
    old_sql = _current_sql(db)
    return old_sql != _replacement(old_sql) or (
        not state.invocation and _rejects_status(db, old_sql) is not False
    )


# Original: the outer guard reports an unchangeable declaration once without locking the table.
def _can_widen(db: sqlite3.Connection, state: State) -> bool:
    old_sql = _current_sql(db)
    if old_sql != _replacement(old_sql):
        return True
    if isinstance(state.invocation, set) and not state.invocation:
        verdict = _rejects_status(db, old_sql)
        if verdict is not False:
            state.invocation.add("J19")
            reason = (
                "unchanged CHECK rejects missed or cancelled"
                if verdict
                else "could not verify whether the declaration admits missed and cancelled"
            )
            if verdict is True:
                state.ctx.owe("damaged", f"J19: {state.key}: {reason}")
            else:
                state.ctx.owe("unknown", f"{state.key}: {reason}")
                return "'missed'" not in old_sql
    return False


# Copied from hermes-agent v0.22.6 cron/executions.py:122-129; changes: caller owns the guarded transaction.
def _rebuild(db: sqlite3.Connection, state: State) -> None:
    old_sql = _current_sql(db)
    new_sql = _replacement(old_sql)
    if not old_sql or "'missed'" in old_sql:
        return
    columns = ", ".join(row[1] for row in db.execute("PRAGMA table_info(executions)"))
    db.execute("ALTER TABLE executions RENAME TO executions_pre_widen")
    db.execute(new_sql)
    db.execute(f"INSERT INTO executions ({columns}) SELECT {columns} FROM executions_pre_widen")
    db.execute("DROP TABLE executions_pre_widen")


# Original: the pass-local helper owns the conditional immediate transaction.
def run(db: sqlite3.Connection, state: State) -> None:
    run_guarded_widen(db, state, _can_widen, _rebuild)


VARIANT = Variant(
    "executions-widen-status",
    "0.22.6",
    pending,
    run,
    deviations=(
        Deviation(
            "J19",
            "Preserve the declaration and rows on proved rejection after an unchanged substitution",
            "Report J19 only when the unchanged CHECK is proved to reject missed or cancelled",
            "docs/catalogue/cron.md:41",
        ),
        FK_REBUILD,
    ),
)
