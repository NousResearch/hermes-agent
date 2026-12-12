"""WAL is sticky: never downgrade an inherited WAL header."""

from sqlite3 import Connection, OperationalError

from hermes_upgrade.passes.state_open_memory import State

ROUTINE = "state-journal-mode"
SINCE = "0.21.3"


# Copied from hermes-agent v0.23.1 hermes_cli/sqlite_runtime.py:17-30; changes: invert vulnerability.
def safe(info: tuple[int, ...]) -> bool:
    info = (*info, 0, 0, 0)[:3]
    return (
        info < (3, 7, 0)
        or info >= (3, 51, 3)
        or (3, 50, 7) <= info < (3, 51, 0)
        or (3, 44, 6) <= info < (3, 45, 0)
    )


# Original: immutable readers cannot report the actual WAL mode; use the header snapshot.
def pending(db: Connection, state: State) -> bool:
    return state.extra.enable_wal


# Original: normalize a single SQLite result cell.
def _mode(db: Connection, sql: str = "PRAGMA journal_mode") -> str:
    row = db.execute(sql).fetchone()
    if not row or row[0] is None:
        return ""
    value = row[0]
    return (value.decode("ascii") if isinstance(value, bytes) else str(value)).strip().lower()


# Copied from hermes-agent v0.23.1 hermes_state_wal.py:62-83; changes: no sleep on private image.
def _probe(db: Connection) -> str:
    for _ in range(4):
        try:
            return _mode(db)
        except UnicodeDecodeError:
            return ""
        except OperationalError as error:
            if "disk i/o error" not in str(error).lower():
                break
    return ""


# Original: bracket the no-wait DELETE pragma without changing subsequent lock policy.
def _delete(db: Connection) -> str:
    timeout = db.execute("PRAGMA busy_timeout").fetchone()[0]
    db.execute("PRAGMA busy_timeout=0")
    try:
        return _mode(db, "PRAGMA journal_mode=DELETE")
    finally:
        db.execute(f"PRAGMA busy_timeout={timeout}")


# Copied from hermes-agent v0.23.1 hermes_state_wal.py:340-416; changes: no sleep, logging or require_wal.
def _enable(db: Connection) -> None:
    try:
        _mode(db, "PRAGMA journal_mode=WAL")
    except OperationalError as error:
        reason = str(error).lower()
        if not any(k in reason for k in ("disk i/o error", "locking protocol", "not authorized")):
            raise
        if "disk i/o error" in reason:
            for _ in range(2):
                try:
                    if _mode(db, "PRAGMA journal_mode=WAL") == "wal":
                        return
                    break
                except OperationalError as retry:
                    if "disk i/o error" not in str(retry).lower():
                        raise
        if _probe(db) in ("wal", ""):
            raise
        try:
            _delete(db)
        except OperationalError:
            _probe(db)


# Copied from hermes-agent v0.23.1 hermes_state_wal.py:303-340; changes: bound policy; omit tuning.
# Copied from hermes-agent v0.23.1 hermes_state_wal.py:450-485; changes: omit warnings and transient settings.
def run(db: Connection, state: State) -> None:
    policy = state.extra.journal_policy
    if policy == "unknown" or (not pending(db, state) and policy == "wal"):
        return
    current = _probe(db)
    if current == "wal":
        state.extra.enable_wal = False
        return
    if policy == "delete":
        if not current or _delete(db) != "delete":
            raise OperationalError("cannot verify configured DELETE mode")
    elif current:
        if policy == "cross-vm":
            _delete(db)
        elif policy == "vulnerable":
            with state.suppressed(OperationalError, source="v0.23.1:hermes_state_wal.py:469-482"):
                _delete(db)
        else:
            _enable(db)
    state.extra.enable_wal = False
