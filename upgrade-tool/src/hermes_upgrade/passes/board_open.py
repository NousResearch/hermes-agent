"""Open each eligible root board once through the staging engine."""

import sqlite3
import stat
from collections.abc import Iterator, Mapping
from contextlib import closing, contextmanager, suppress
from dataclasses import replace
from functools import wraps

from hermes_upgrade import RELEASES, git_tag
from hermes_upgrade.engine.api import HomeView, StepContext, UpgradeError
from hermes_upgrade.lib.writers import since
from hermes_upgrade.passes.api import (
    Binding,
    Group,
    Member,
    NoticePredicate,
    Refused,
    StopBeforeOpen,
    StopMember,
)
from hermes_upgrade.passes.board_open_memory import (
    PARENT_ERROR,
    PATH_ERROR,
    BoardMember,
    EngineReadError,
    Memory,
    ProbeState,
    backup_corrupt,
    blocked_parent,
    busy_timeout,
    configured_journal_mode,
    cross_vm,
    diagnostic_destinations,
    discard_keeping_repair,
    engine_read,
    family_status,
    integrity_messages,
    members,
    missing_parents,
    outside_pin_entries,
    permissions,
    repair_indexes,
    repairable_indexes,
    sqlite_vulnerable,
    stop_sql,
    wants_wal,
)
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.store_look import UNOBSERVED, StoreUnobserved, read_header, unobserved
from hermes_upgrade.routines import (
    kanban_copy_failure_count,
    kanban_copy_failure_error,
    kanban_declared_schema,
    kanban_event_kind_rename,
    kanban_non_heartbeat_index,
    kanban_notify_delivery_mode,
    kanban_rebuild_drifted_ids,
    kanban_scheduled_deadlines,
    kanban_synthesize_running_run,
)


def _tagged_action(action, *, atomic=False):
    @wraps(action)
    def run(db, state):
        if isinstance(state.invocation, ProbeState) and state.invocation.error is not None:
            state.extra.discard_on_stop = not state.invocation.committed
            error = type(state.invocation.error).__name__
            state.stop("K01", f"{state.key}: board pending query failed ({error})")
        before = _progress(db)
        try:
            action(db, state)
        except (StopMember, UpgradeError):
            raise
        except Exception as exc:
            if not atomic:
                state.extra.committed_prefix |= before != _progress(db)
            stop_sql(state, exc)
        else:
            state.extra.committed_prefix |= before != _progress(db)
    return run


def _progress(db):
    return db.total_changes, db.execute("PRAGMA schema_version").fetchone()[0]


def _board_variant(variant):
    pending = ({name: _board_pending(fn) for name, fn in variant.pending.items()}
               if isinstance(variant.pending, Mapping) else _board_pending(variant.pending))
    if variant.run is not None:
        atomic = variant.routine == "kanban-rebuild-drifted-ids"
        return replace(variant, pending=pending, run=_tagged_action(variant.run, atomic=atomic))
    phases = {name: _tagged_action(run) for name, run in variant.phases.items()}
    return replace(variant, pending=pending, phases=phases)


def _board_pending(predicate):
    def pending(db, state):
        try:
            return predicate(db, state)
        except sqlite3.Error as exc:
            state.invocation.error = exc
            return True
    return pending


VARIANTS = tuple(map(_board_variant, (
    *kanban_declared_schema.VARIANTS,
    *kanban_copy_failure_count.VARIANTS,
    *kanban_copy_failure_error.VARIANTS,
    *kanban_notify_delivery_mode.VARIANTS,
    *kanban_scheduled_deadlines.VARIANTS,
    *kanban_synthesize_running_run.VARIANTS,
    *kanban_event_kind_rename.VARIANTS,
    *kanban_rebuild_drifted_ids.VARIANTS,
    *kanban_non_heartbeat_index.VARIANTS,
)))

# For each target: foreign_keys, final declaration, run transaction, event rename, ID transaction, tail index.
_LINES = {
    "0.20.1": (2406, 2740, 2741, 2782, 2796, 2899, 2928, 0),
    "0.20.2": (2381, 2777, 2778, 2819, 2833, 2936, 2965, 0),
    "0.20.3": (2381, 2777, 2778, 2819, 2833, 2936, 2965, 0),
    "0.20.4": (2381, 2777, 2778, 2819, 2833, 2936, 2965, 0),
    "0.20.5": (2381, 2777, 2778, 2819, 2833, 2936, 2965, 0),
    "0.20.6": (2381, 2777, 2778, 2819, 2833, 2936, 2965, 0),
    "0.21.0": (2392, 2788, 2789, 2830, 2844, 2947, 2976, 0),
    "0.21.1": (655, 903, 925, 965, 913, 1059, 1083, 0),
    "0.21.2": (655, 903, 925, 965, 913, 1059, 1083, 0),
    "0.21.3": (655, 900, 922, 962, 910, 1056, 1080, 0),
    "0.21.4": (656, 935, 957, 997, 945, 1091, 1115, 0),
    "0.21.5": (656, 935, 957, 997, 945, 1091, 1115, 0),
    "0.21.6": (656, 985, 1007, 1047, 995, 1141, 1165, 0),
    "0.21.7": (656, 985, 1007, 1047, 995, 1141, 1165, 0),
    "0.22.0": (656, 985, 1007, 1047, 995, 1141, 1165, 0),
    "0.22.2": (656, 985, 1007, 1047, 995, 1141, 1165, 0),
    "0.22.1": (656, 985, 1007, 1047, 995, 1141, 1165, 0),
    "0.22.3": (656, 985, 1007, 1047, 995, 1141, 1165, 0),
    "0.22.4": (656, 985, 1007, 1047, 995, 1141, 1165, 0),
    "0.22.5": (656, 985, 1007, 1047, 995, 1141, 1165, 0),
    "0.22.6": (655, 984, 1006, 1046, 994, 1140, 1164, 0),
    "0.22.7": (655, 984, 1006, 1046, 994, 1140, 1164, 0),
    "0.23.0": (655, 984, 1006, 1046, 994, 1140, 1164, 0),
    "0.23.1": (655, 984, 1006, 1046, 994, 1140, 1164, 0),
    "0.23.2": (655, 984, 1006, 1046, 994, 1140, 1164, 0),
    "0.23.3": (655, 984, 1006, 1046, 994, 1140, 1164, 0),
    "0.23.4": (655, 984, 1006, 1046, 994, 1140, 1164, 0),
    "0.23.5": (655, 984, 1006, 1046, 994, 1140, 1164, 0),
    "0.23.6": (655, 984, 1006, 1046, 994, 1140, 1164, 0),
    "1.0.0": (677, 1014, 1039, 1079, 1024, 1192, 1216, 1029),
    "1.0.1": (677, 1014, 1039, 1079, 1024, 1192, 1216, 1029),
    "1.0.2": (677, 1014, 1039, 1079, 1024, 1192, 1216, 1029),
}


def _source(target: str) -> str:
    suffix = "_connect" if since(target, "0.21.1") else ""
    return f"{git_tag(target)}:hermes_cli/kanban_db{suffix}.py:"


def _groups(target: str) -> tuple[Group, ...]:
    source = _source(target)
    _, declaration, run_start, run_end, events, rebuild_start, rebuild_end, index = _LINES[target]
    result = (
        Group(
            "kanban-declared-schema/base",
            "kanban-declared-schema/rest",
            "autocommit",
            source + str(declaration),
        ),
        Group(
            "kanban-synthesize-running-run",
            "kanban-synthesize-running-run",
            "autocommit",
            source + f"{run_start}-{run_end}",
        ),
        Group("kanban-event-kind-rename", "kanban-event-kind-rename", "autocommit", source + str(events)),
        Group(
            "kanban-rebuild-drifted-ids",
            "kanban-rebuild-drifted-ids",
            "atomic",
            source + f"{rebuild_start}-{rebuild_end}",
        ),
    )
    if index:
        result += (
            Group(
                "kanban-non-heartbeat-index", "kanban-non-heartbeat-index", "autocommit", source + str(index)
            ),
        )
    return result


def _writes(ctx: StepContext, member: Member) -> Iterator[Member]:
    if isinstance(member, BoardMember) and member.problem:
        return
    home, key = member.home, member.key
    machine = Machine.current()
    if blocked_parent(home, key, machine):
        return
    try:
        if family_status(ctx, home, key) == "unavailable":
            return
    except OSError:
        pass  # a declaration only: admission looked before it, and the write open decides by its own look
    for suffix in ("-wal", "-shm", "-journal"):
        if home.exists(key + suffix):
            yield Member(home, key + suffix)
    # Each discovered board has its own parent chain (root, umbrella or boards/<slug>), so one
    # member owns each absent parent; the framework refuses a destination two members declare.
    if machine.platform.posix_modes and not home.store_exists(key):
        for parent in missing_parents(home, key):
            yield Member(home, parent)
    for path in diagnostic_destinations(member):
        yield Member(home, path)


def _inspect(member: Member, set_wal: bool) -> tuple[sqlite3.Connection | None, Memory]:
    home, key = member.home, member.key
    with engine_read():
        entry = home.info(key)
    if entry is not None and entry.kind != "file":
        return None, Memory(header_fault="board is not a regular file")
    if entry is None or entry.size == 0:
        return None, Memory(set_wal=set_wal)
    try:
        header = read_header(home, key)
    except OSError as exc:  # the tool's own failure, never one of the tagged opener's
        raise EngineReadError(str(exc)) from exc
    if not header.startswith(b"SQLite format 3\x00"):
        return None, Memory(header_fault="invalid SQLite header; original retained")
    try:
        with engine_read():
            db = home.store_reader(key)
        messages = integrity_messages(db)
    except sqlite3.OperationalError:
        raise
    except sqlite3.DatabaseError:
        return None, Memory(bad_board=True)
    return db, Memory(
        integrity_messages=messages,
        bad_board=messages != ("ok",),
        set_wal=set_wal and header[18:20] != b"\x02\x02",
        # A read-only reader is a detached image; only the file header carries the board's mode.
        journal_unknown=header[18:20] not in (b"\x01\x01", b"\x02\x02"),
    )


@contextmanager
def _open(
    ctx: StepContext, member: Member, write: bool, machine: Machine
) -> Iterator[tuple[sqlite3.Connection, Memory]]:
    if isinstance(member, BoardMember) and member.problem in (PARENT_ERROR, PATH_ERROR):
        # Nothing under an unsearchable ancestor or behind a link loop may be inspected.
        raise StopBeforeOpen("board-open", f"{member.key}: {member.problem}")
    if isinstance(member, BoardMember) and member.problem:
        reader, memory = None, Memory(unavailable=member.problem)
    else:
        try:
            reader, memory = _prepare(ctx, member, write, machine)
        except BoardOpenError as exc:
            if write and exc.discard:
                discard_keeping_repair(member.home, member.key, machine)
            reader, memory = None, Memory(open_error=exc.__cause__)
        except StoreUnobserved:
            reader, memory = None, Refused("board-open", f"{member.key}: {UNOBSERVED}")
    if reader is None:
        with closing(sqlite3.connect(":memory:", autocommit=True)) as empty:
            yield empty, memory
    else:
        yield reader, memory


class BoardOpenError(Exception):
    def __init__(self, *, discard: bool):
        self.discard = discard




@contextmanager
def _tagged_open(*, discard=False):
    # The per-slug caller catches Exception; typed engine errors never belong to it.
    try:
        yield
    except UpgradeError, StoreUnobserved:
        raise
    except Exception as exc:
        raise BoardOpenError(discard=discard) from exc


def _unreadable(home: HomeView, changes: Mapping[str, int]) -> bool:
    """Whether a member the preflight repairs lacks owner read (0o400) in the visible tree."""
    for path in changes:
        with engine_read():
            entry = home.info(path)
        if entry is not None and entry.mode is not None and not entry.mode & stat.S_IRUSR:
            return True
    return False



def _prepare(ctx: StepContext, member: Member, write: bool, machine: Machine):
    home, key = member.home, member.key
    # Unlike the tagged mkdir-before-preflight, the overlay must be able to publish before staging.
    if blocked_parent(home, key, machine):
        raise StopBeforeOpen("board-open", f"{key}: {PARENT_ERROR}")
    if fault := home.linked_store_fault(key):
        raise StopBeforeOpen("board-open", f"{key}: K01: {fault}")
    try:
        status = family_status(ctx, home, key)
    except OSError as exc:
        unobserved(home, exc, key)
    if status == "unavailable":
        return None, Memory(unavailable="K01: SQLite family is unavailable")
    scope = home.location()
    with _tagged_open():
        changes = permissions(home, key, machine, scope)
    if write:
        for path, mode in changes.items():
            home.chmod(path, mode)
    if not write and _unreadable(home, changes):
        # v1.0.2:sqlite_support.py:999-1018 repairs owner read before the open. The read-only
        # probe cannot; the write pass stages the repair and the engine journals it as a read
        # grant before the first read of the original (Overlay.grant_read).
        return None, Memory(mode_repair=True)
    set_wal = wants_wal(ctx, member, machine)
    try:
        with _tagged_open():
            reader, memory = _inspect(member, set_wal)
    except StoreUnobserved:
        for path in changes if write else ():
            home.discard(path)  # the member is left as it was found, its modes included
        raise
    memory.mode_repair = bool(changes) and not write
    if not write:
        if isinstance(member, BoardMember):
            member.diagnostics.damaged = memory.bad_board
        memory.set_wal |= (
            configured_journal_mode(ctx, machine) == "delete"
            and reader is not None
            and memory.journal_unknown
        )
        return reader, memory
    if memory.header_fault:
        return reader, memory
    indexes = repairable_indexes(memory.integrity_messages) if memory.bad_board else ()
    if memory.bad_board:
        # Overlay.store recovers the stopped WAL on its private image; the
        # source is never opened writable. Back up before any REINDEX.
        home.store(key)
        plan = member.diagnostics.plan if isinstance(member, BoardMember) else None
        memory.backup = backup_corrupt(member, plan)
        if not indexes:
            discard_keeping_repair(home, key, machine)
            return reader, memory
    fresh = not home.store_exists(key)
    if fresh and machine.platform.posix_modes:
        for parent in missing_parents(home, key):
            home.mkdir(parent, mode=machine.created_mode(0o777))
    db = home.store(key)
    if fresh and machine.platform.posix_modes:
        home.chmod(key, machine.created_mode())

    def finish_open() -> None:
        _configure(db, ctx, member, machine)

    if indexes:
        memory.repair = lambda: repair_indexes(db, indexes)
        memory.finish_open = finish_open
    else:
        with _tagged_open(discard=True):
            finish_open()
    return db, memory


def _configure(db: sqlite3.Connection, ctx: StepContext, member: Member, machine: Machine) -> None:
    home = member.home
    with engine_read():
        timeout = busy_timeout(home, machine)
        enable_wal = wants_wal(ctx, member, machine)
        force_delete = configured_journal_mode(ctx, machine) == "delete"
        cross = cross_vm(ctx, member, machine)
    db.execute(f"PRAGMA busy_timeout={timeout}")
    mode = _activate_wal(
        db, ctx.target, machine, enable_wal, force_delete,
        vulnerable=sqlite_vulnerable(machine), cross_vm_mount=cross,
    )
    if mode == "wal" and machine.family == "darwin":
        with suppress(sqlite3.OperationalError):
            db.execute("PRAGMA checkpoint_fullfsync=ON")
    db.execute("PRAGMA synchronous=FULL")
    db.execute("PRAGMA wal_autocheckpoint=100")
    db.execute("PRAGMA journal_size_limit=8388608")
    db.execute("PRAGMA foreign_keys=ON")
    db.execute("PRAGMA secure_delete=ON")
    db.execute("PRAGMA cell_size_check=ON")
    db.text_factory = _lossy_text if since(ctx.target, "0.21.4") else str



def _mode(row: tuple | None) -> str:
    return str(row[0]).strip().lower() if row and row[0] is not None else ""


# v1.0.2:sqlite_support.py:70-91: only retry EIO, at most four attempts.
def _probe_mode(db: sqlite3.Connection, machine: Machine) -> str | None:
    for _ in range(4):
        try:
            return _mode(db.execute("PRAGMA journal_mode").fetchone()) or None
        except sqlite3.OperationalError as exc:
            if "disk i/o error" not in str(exc).lower():
                return None
            machine.pause(0.05)
    return None


# v1.0.2:sqlite_support.py:516-534 (also v2026.8.13:hermes_state.py:1126-1160).
def _delete_no_wait(db: sqlite3.Connection) -> str:
    try:
        row = db.execute("PRAGMA busy_timeout").fetchone()
        timeout = int(row[0]) if row and row[0] is not None else 0
    except sqlite3.OperationalError, TypeError, ValueError:
        timeout = 0
    db.execute("PRAGMA busy_timeout=0")
    try:
        return _mode(db.execute("PRAGMA journal_mode=DELETE").fetchone())
    finally:
        with suppress(sqlite3.OperationalError):
            db.execute(f"PRAGMA busy_timeout={timeout}")


# v2026.8.13:hermes_state.py:1045-1123; v2026.9.11:hermes_state_wal.py:298-311.
def _enable_wal(db: sqlite3.Connection, target: str, machine: Machine) -> str:
    try:
        return _mode(db.execute("PRAGMA journal_mode=WAL").fetchone()) or "delete"
    except sqlite3.OperationalError as exc:
        message = str(exc).lower()
        if not any(marker in message for marker in ("disk i/o error", "not authorized", "locking protocol")):
            raise
        if "disk i/o error" in message:
            for _ in range(2):
                machine.pause(0.05)
                try:
                    mode = _mode(db.execute("PRAGMA journal_mode=WAL").fetchone())
                except sqlite3.OperationalError as retry:
                    if "disk i/o error" not in str(retry).lower():
                        raise
                    continue
                if mode == "wal":
                    return mode
                break
        if _probe_mode(db, machine) in {"wal", None}:
            raise
        try:
            _delete_no_wait(db)
        except sqlite3.OperationalError:
            if not since(target, "0.21.2"):
                raise
            with suppress(sqlite3.OperationalError):
                return _mode(db.execute("PRAGMA journal_mode").fetchone()) or "delete"
        return "delete"


# v1.0.2:sqlite_support.py:392-437 and v0.22.1:hermes_state_wal.py:305-330.
def _activate_wal(
    db: sqlite3.Connection, target: str, machine: Machine, enable: bool, configured_delete: bool,
    *, vulnerable: bool = False, cross_vm_mount: bool = False,
) -> str:
    current = _probe_mode(db, machine)
    if current == "wal":
        return current
    if configured_delete:
        if current is None:
            raise sqlite3.OperationalError("could not verify journal mode before applying configured DELETE")
        actual = _delete_no_wait(db)
        if actual != "delete":
            raise sqlite3.OperationalError(
                f"could not set configured journal_mode=delete (got {actual or 'no result'})"
            )
        return actual
    if vulnerable:
        if current is None:
            return "unknown"
        try:
            _delete_no_wait(db)
        except sqlite3.OperationalError as exc:
            if "locked" in str(exc).lower() or "busy" in str(exc).lower():
                return current
        return "delete"
    if current is None and since(target, "0.21.2"):
        return "unknown"
    if cross_vm_mount:
        return _delete_no_wait(db) or "delete"
    if not enable:
        return current or "delete"
    return _enable_wal(db, target, machine)


# Copied from hermes-agent v2026.9.21 hermes_cli/kanban_db.py:45-47; changes: none.
def _lossy_text(raw: bytes) -> str:
    return raw.decode("utf-8", errors="replace")


def _save(db, state, stopped):
    # No tagged SQL committed: abandon the stage, but retain the mode repair the
    # release performed before opening. REINDEX failure already discarded it.
    if stopped and state.extra.discard_on_stop and not state.extra.committed_prefix:
        discard_keeping_repair(state.home, state.key, Machine.current())
    if isinstance(state.invocation, ProbeState):
        state.invocation.committed |= state.extra.committed_prefix


BINDING = Binding(
    _open,
    members=members,
    writes=_writes,
    save=_save,
    groups={target: _groups(target) for target in RELEASES[1:]},
    invocation=lambda *_: ProbeState(),
)


NOTICES = {"kanban-external-board": NoticePredicate(entries=outside_pin_entries)}
