"""Facts kept during one execution ledger open."""

import contextlib
import sqlite3
from collections.abc import Callable, Mapping
from dataclasses import dataclass

from ruamel.yaml import YAMLError

from hermes_upgrade.engine.api import HomeView, StoreCompanionError
from hermes_upgrade.engine.home import LinkedStoreError, StoreUnreadableError
from hermes_upgrade.lib import effective_config, sqlitex, yamlio
from hermes_upgrade.passes.api import Deviation, PassState
from hermes_upgrade.passes.machine import Machine


@dataclass(frozen=True, slots=True)
class Memory:
    enable_wal: bool
    require_delete: bool
    vulnerable: bool
    fallback_readback: bool = False
    cross_vm: bool = False
    guard_unknown: bool = False
    network_default: bool = False
    typed_lock_errors: bool = False
    execution_timeout: int = 5000
    journal_unknown: bool = False
    damage: str = ""


type State = PassState[Memory]

FK_REBUILD = Deviation(
    "J22",
    "Reject the whole pair and keep its preimage",
    "A tagged rebuild would publish a new foreign-key violation",
    "cron.md J22",
)

PREEXISTING_DAMAGE = Deviation(
    "Q07",
    "Keep a pre-damaged SQLite member unchanged and continue with siblings",
    "The tagged initializer can write before encountering or without reading the damaged pages",
    "PASSES.md Q07",
)


# Original: what a private reader raises when it is the original that cannot be looked at or read. The
# other two are refusals of its entries, decided before anything is copied. SQLite only ever opens the
# tool's complete copy, so every other error is the tool's own failure, or damage (``damaged_store``).
UNREADABLE = (StoreUnreadableError, LinkedStoreError, StoreCompanionError)


def damaged_store(exc: sqlite3.DatabaseError) -> bool:
    return getattr(exc, "sqlite_errorcode", 0) & 0xFF in (sqlite3.SQLITE_CORRUPT, sqlite3.SQLITE_NOTADB)


def schema_probe(home: HomeView, key: str) -> sqlite3.Connection | None:
    try:
        db = home.store_reader(key, private=True)
        db.execute("SELECT count(*) FROM sqlite_schema").fetchone()
    except sqlite3.DatabaseError as exc:
        if not damaged_store(exc):
            raise
        return None
    return db


def planning_reader(
    home: HomeView, key: str, what: str, *, full: bool
) -> tuple[sqlite3.Connection | None, str]:
    """A reader of an existing cron store, or why the store is left as it is.

    Asked after ``original_refusal`` and before anything is staged: what cannot be read here is this
    store's one report, not corruption and not the pair's failure. ``full`` runs the Q07 check.
    """
    try:
        db = schema_probe(home, key)
        if db is None:
            return None, f"SQLite could not read the {what} schema"
        if full and integrity_failed(db):
            return None, "SQLite integrity check failed"
    except UNREADABLE:
        return None, "stored file could not be read"
    return db, ""


def integrity_failed(db: sqlite3.Connection) -> bool:
    # Match the publication check in engine/txn.py. Never report SQLite's diagnostic text.
    try:
        return db.execute("PRAGMA integrity_check").fetchall() != [("ok",)]
    except sqlite3.DatabaseError as exc:
        if not damaged_store(exc):
            raise
        return True


# Copied from hermes-agent v2026.8.13 hermes_cli/sqlite_runtime.py:18-37; changes: typed input.
def vulnerable(version: tuple[int, ...]) -> bool:
    v = ((*version, 0, 0, 0))[:3]
    return (
        (3, 7, 0) <= v < (3, 51, 3) and not (3, 50, 7) <= v < (3, 51, 0) and not (3, 44, 6) <= v < (3, 45, 0)
    )


# Original: until the shared reader distinguishes invalid YAML from defaults, fail closed.
def _configured_delete(target: str, home: HomeView, machine: Machine) -> bool | None:
    try:
        # The file backend follows symlinks for stat. ENOENT selects defaults even for a
        # dangling link; it is not the failed-parse branch (v1.0.2:hermes_cli/config.py:1885-1888).
        if home.exists("config.yaml"):
            document = yamlio.load(home.read_text("config.yaml"))
            if document.kind not in ("empty", "comments", "mapping"):
                return None
        config = effective_config.read_home(target, home, machine)
    except OSError, YAMLError, ValueError, TypeError:
        return None
    mode = effective_config.lookup(config, "database.journal_mode")
    if mode is effective_config.UNRESOLVED or mode is effective_config.NOT_REPRODUCIBLE:
        return None
    return isinstance(mode, str) and mode.strip().lower() == "delete"


# Copied from hermes-agent v0.23.2 hermes_state_wal.py:208-221; changes: scoped overlay config.
def network_default(home: HomeView, mount: str) -> bool:
    if mount not in {"nfs", "nfs4", "cifs", "smb", "smb2", "smb3", "sshfs", "fuse.sshfs"}:
        return False
    try:
        raw = yamlio.to_plain(yamlio.load(home.read_text("config.yaml"))) or {}
    except FileNotFoundError:
        return True
    except OSError, YAMLError, ValueError:
        return False
    if not isinstance(raw, Mapping):
        return False
    section = raw.get("database")
    return not isinstance(section, Mapping) or not isinstance(section.get("journal_mode"), str)


# Copied from hermes-agent v0.23.3 storage_errors.py:52-59; changes: use caller's release flag.
def _lock_error(exc: sqlite3.OperationalError, *, typed: bool) -> bool:
    code = getattr(exc, "sqlite_errorcode", None)
    if typed and isinstance(code, int):
        return (code & 255) in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)
    return "locked" in str(exc).lower() or "busy" in str(exc).lower()


def inspect(home: HomeView, machine: Machine, *, target: str) -> Memory:
    # The caller drops ``enable_wal`` for an existing store that is in WAL mode already.
    opted_out = _configured_delete(target, home, machine)
    affected = vulnerable(machine.sqlite_version)
    return Memory(
        opted_out is False and not affected,
        opted_out is True,
        affected,
        journal_unknown=opted_out is None,
    )


# Copied from hermes-agent v2026.8.13 hermes_state.py:1126-1159; changes: DELETE-only caller.
def _set_delete(db: sqlite3.Connection) -> str:
    timeout = 0
    try:
        row = db.execute("PRAGMA busy_timeout").fetchone()
        if row and row[0] is not None:
            timeout = int(row[0])
    except sqlite3.OperationalError, TypeError, ValueError:
        timeout = 0
    db.execute("PRAGMA busy_timeout=0")
    try:
        return _mode(db, "PRAGMA journal_mode=DELETE")
    finally:
        with contextlib.suppress(sqlite3.OperationalError):
            db.execute(f"PRAGMA busy_timeout={timeout}")


# Copied from hermes-agent v2026.8.13 hermes_state.py:749-764,1055-1057; changes: shared mode decoding.
def _mode(db: sqlite3.Connection, query: str = "PRAGMA journal_mode") -> str:
    row = db.execute(query).fetchone()
    if row is None or row[0] is None:
        return ""
    return str(row[0]).strip().lower()


# Copied from hermes-agent v2026.8.13 hermes_state.py:731-769; changes: inject waits, omit logging.
def _probe_mode(db: sqlite3.Connection, machine: Machine) -> str:
    for _ in range(4):
        try:
            row = db.execute("PRAGMA journal_mode").fetchone()
            if row and isinstance(row[0], bytes):
                try:
                    return row[0].decode("ascii").strip().lower()
                except UnicodeDecodeError:
                    return ""
            return str(row[0]).strip().lower() if row and row[0] is not None else ""
        except sqlite3.OperationalError as exc:
            if "disk i/o error" not in str(exc).lower():
                break
            machine.pause(0.05)
    return ""


# Copied from hermes-agent v2026.8.13 hermes_state.py:543-547,1045-1123; changes: omit logs/require_wal.
def _try_wal(db: sqlite3.Connection, machine: Machine, *, fallback_readback: bool) -> str:
    try:
        return _mode(db, "PRAGMA journal_mode=WAL") or "delete"
    except sqlite3.OperationalError as error:
        message = str(error).lower()
        if not any(marker in message for marker in ("locking protocol", "not authorized", "disk i/o error")):
            raise
        if "disk i/o error" in message:
            for _ in range(2):
                machine.pause(0.05)
                try:
                    mode = _mode(db, "PRAGMA journal_mode=WAL")
                except sqlite3.OperationalError as exc:
                    if "disk i/o error" not in str(exc).lower():
                        raise
                    continue
                if mode == "wal":
                    return mode
                break
        if _probe_mode(db, machine) in ("", "wal"):
            raise
        # v2026.9.11:hermes_state_wal.py:298-312: keep the current mode if both requests fail.
        try:
            _set_delete(db)
        except sqlite3.OperationalError:
            if not fallback_readback:
                raise
            with contextlib.suppress(sqlite3.OperationalError):
                return _mode(db) or "delete"
        return "delete"


# Copied from hermes-agent v2026.8.13 hermes_state.py:1000-1044,1181-1227; changes: omit logs/require_wal.
def _journal(db: sqlite3.Connection, memory: Memory, machine: Machine) -> str:
    current = _probe_mode(db, machine)
    if memory.journal_unknown:
        return current
    if current == "wal":
        return current
    if memory.require_delete and not current:
        raise sqlite3.OperationalError("could not verify journal mode before applying configured DELETE")
    if memory.vulnerable and not current:
        return ""  # Release reports WAL but does not apply its companion PRAGMAs here.
    if memory.require_delete or memory.vulnerable:
        try:
            actual = _set_delete(db)
        except sqlite3.OperationalError as exc:
            if memory.require_delete:
                raise
            return current if _lock_error(exc, typed=memory.typed_lock_errors) else "delete"
        if memory.require_delete and actual != "delete":
            raise sqlite3.OperationalError(f"could not set configured journal_mode=delete (got {actual!r})")
        return "delete"
    # v2026.9.14:hermes_state_wal.py:296-314: do not activate WAL on an unreadable or cross-VM file.
    if memory.guard_unknown and not current:
        return ""  # Release reports WAL but does not apply its companion PRAGMAs here.
    if (memory.cross_vm or memory.network_default) and _path_available(db):
        if memory.cross_vm:
            return _set_delete(db) or "delete"
        return current or "delete"
    return _try_wal(db, machine, fallback_readback=memory.fallback_readback)


# Copied from hermes-agent v0.23.2 hermes_state_wal.py:301-307; changes: path identity comes from the overlay.
def _path_available(db: sqlite3.Connection) -> bool:
    try:
        row = db.execute("PRAGMA database_list").fetchone()
        return bool(row and row[2])
    except sqlite3.OperationalError, IndexError, TypeError:
        return False


# Copied from hermes-agent v2026.8.13 cron/executions.py:35-38 and hermes_state.py:805-808,838-843;
# changes: inject scoped settings and machine facts; final FULL supersedes macOS helper's FULL.
def configure(db: sqlite3.Connection, memory: Memory, machine: Machine) -> None:
    db.row_factory = sqlite3.Row
    db.execute(f"PRAGMA busy_timeout={memory.execution_timeout}")
    if _journal(db, memory, machine) == "wal":
        with contextlib.suppress(sqlite3.OperationalError):
            db.execute("PRAGMA journal_size_limit=67108864")
        if machine.family == "darwin":
            for pragma in ("checkpoint_fullfsync=1", "synchronous=FULL"):
                with contextlib.suppress(sqlite3.OperationalError):
                    db.execute(f"PRAGMA {pragma}")
    db.execute("PRAGMA synchronous=FULL")


# Copied from hermes-agent v0.22.6 cron/executions.py:117-133; changes: reuse the transaction helper.
def run_guarded_widen(
    db: sqlite3.Connection,
    state: State,
    pending: Callable[[sqlite3.Connection, State], bool],
    action: Callable[[sqlite3.Connection, State], None],
) -> None:
    if pending(db, state):
        with sqlitex.transaction(db):
            action(db, state)


# Copied from hermes-agent v2026.9.7 hermes_cli/sqlite_util.py:9-22; changes: stop on fatal ALTER.
def add_column(db: sqlite3.Connection, state: State, ddl: str, *, table: str = "executions") -> None:
    try:
        db.execute(f"ALTER TABLE {table} ADD COLUMN {ddl}")
    except sqlite3.OperationalError as exc:
        if "duplicate column name" not in str(exc).lower():
            state.stop("executions-open", f"{state.key}: SQLite could not add a declared column")
