"""Shared checks for the fixed policy checkpoint declarations of one admitted hosted store."""

import re
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from functools import partial
from pathlib import PurePosixPath

from hermes_upgrade.engine.api import StepContext, UpgradeError
from hermes_upgrade.lib import effective_config
from hermes_upgrade.lib.writers import config as yaml_config
from hermes_upgrade.lib.writers import since
from hermes_upgrade.passes.admission import pair_token
from hermes_upgrade.passes.api import PassState
from hermes_upgrade.passes.launch import resolve_launch_scope
from hermes_upgrade.passes.room_existing_memory import State, schema_transaction

ROUTINE = "rooms-policy-schema"
# v0.22.6:gateway/hosted_room_policy_checkpoint.py:21,121;
# v1.0.2:persistence/sqlite/gateway/hosted_room_policy.py:34,409.
MINIMUM_CAPACITY = 64
_DECLARATION = re.compile(r"\s*CREATE\s+(TABLE|INDEX)\s+IF\s+NOT\s+EXISTS\s+(\w+)", re.IGNORECASE)


def local_gateway(ctx: StepContext) -> str | None:
    try:
        value = ctx.root.read_bytes("install_id").decode("utf-8-sig").strip().lower()
    except OSError, UnicodeError, UpgradeError:
        return None
    return "install:" + value if re.fullmatch(r"[0-9a-f]{32}", value) else None


def budget(db: sqlite3.Connection, state: PassState) -> int:
    """Direct constructor floor unless this placement proves a scoped service use."""
    if state.key.partition("#")[0] != "state.db":
        return MINIMUM_CAPACITY
    try:
        local = local_gateway(state.ctx)
        if not local or not db.execute("""
            SELECT 1 FROM hosted_rooms r JOIN state_meta m
              ON m.key='gateway.hosted.owner.v1:'||r.room_id
            WHERE r.disbanded_at IS NULL AND r.authority_gateway_id=? AND r.room_id<>''
              AND EXISTS(SELECT 1 FROM hosted_room_events e WHERE e.room_id=r.room_id)
            LIMIT 1""", (local,)).fetchone():
            return MINIMUM_CAPACITY
    except sqlite3.Error:
        return MINIMUM_CAPACITY
    home, target = state.home, state.target
    # Gateway answers need no clock; resolve_launch_scope samples one for the scheduler only.
    scope = resolve_launch_scope(state.ctx.homes, target, machine=replace(state.machine, now=lambda: None))
    if scope.gateway_launch_home(home) is None:
        return MINIMUM_CAPACITY
    try:
        if info := home.info("config.yaml", follow_symlinks=False):
            if info.kind != "file":
                return MINIMUM_CAPACITY
            yaml_config.load(target, home.read_bytes("config.yaml"))
        config = effective_config.read_home(target, home, state.machine)
    except (OSError, UpgradeError, ValueError, TypeError, RecursionError,
            yaml_config.YAMLError, yaml_config.yaml.YAMLError):
        return MINIMUM_CAPACITY
    # v1.0.2:tui_gateway/hosted_room_service.py:98-121; gateway/hosted_room_discussion.py:32-35,113-118
    rounds = effective_config.lookup(config, "hosted_rooms.discussion.max_rounds", 3)
    messages = effective_config.lookup(config, "hosted_rooms.discussion.max_messages", 10)
    if any(v is effective_config.UNRESOLVED or v is effective_config.NOT_REPRODUCIBLE
           for v in (rounds, messages)):
        return MINIMUM_CAPACITY
    if not all(type(v) is int and v > 0 for v in (rounds, messages)):
        rounds = 3
    # v0.22.6:tui_gateway/hosted_room_service.py:117; v0.23.0:tui_gateway/hosted_room_service.py:142-146
    # v1.0.2:gateway/hosted_room_router.py:25-29; v1.0.2:tui_gateway/hosted_room_service.py:210-213
    requested = 1 + 2 * 6 * rounds
    if since(target, "0.23.0"):
        requested = (requested + 2) * (5 + 1)
    return min(2**63 - 2, max(MINIMUM_CAPACITY, requested))


def _declared(db: sqlite3.Connection, statement: str) -> bool:
    """Whether the tagged IF NOT EXISTS statement would be a no-op (a same-named table or view
    satisfies a table, only an index satisfies an index; any other holder makes SQLite raise)."""
    match = _DECLARATION.match(statement)
    if match is None:
        raise ValueError("not a tagged policy declaration")
    kinds = ("table", "view") if match[1].upper() == "TABLE" else ("index",)
    row = db.execute(
        f"SELECT 1 FROM sqlite_master WHERE name=? COLLATE NOCASE AND type IN ({','.join('?' * len(kinds))})",
        (match[2], *kinds),
    ).fetchone()
    return row is not None


def capacity_ready(db: sqlite3.Connection, budget: int) -> bool:
    # v1.0.2:persistence/sqlite/gateway/hosted_room_policy.py:97-107. SQLite MAX may
    # keep nonnumeric TEXT over an integer; tagged preparation still converts it.
    try:
        row = db.execute(
            "SELECT max_active_events, MAX(max_active_events, ?) FROM hosted_room_policy_capacity"
            " WHERE singleton=1", (budget,),
        ).fetchone()
        if row is None:
            return False
        int(row[1])
        return row[0] == row[1]
    except sqlite3.Error, ValueError, TypeError, OverflowError:
        return False


def declared(db: sqlite3.Connection, statements: tuple[str, ...]) -> bool:
    """Whether every tagged declaration of the unit is a no-op here, by SQLite's own name rule."""
    return all(_declared(db, statement) for statement in statements)


def pending(db: sqlite3.Connection, state: State, statements: tuple[str, ...], capacity: str | None) -> bool:
    """Missing declaration, or (from 0.22.6) a singleton the constructor's MAX would still change."""
    if not state.extra.admitted:
        return state.extra.unreadable
    try:
        if not declared(db, statements):
            return True
        return capacity is not None and not capacity_ready(db, budget(db, state))
    except sqlite3.Error:
        return True


def tagged_foreign_keys(target: str) -> bool:
    """The foreign-key setting of the target's hosted-room policy writer connections.

    Through 0.23.2 the checkpoint opens a connection with foreign keys off (v2026.8.31:gateway/
    hosted_room_policy_checkpoint.py:47-54, plain sqlite3.connect; from 0.21.3 open_db's default,
    v0.23.2:gateway/hosted_room_policy_checkpoint.py:163-172, hermes_cli/sqlite_util.py:18-24,58).
    From 0.23.3 both placements write on connections with foreign keys on: the profile holder's
    writer (v0.23.3:persistence/sqlite/_holder.py:543; v1.0.2:persistence/sqlite/_holder.py:546-565) and
    the shared file's (v1.0.2:persistence/sqlite/gateway/_hosted_store.py:72-76).
    """
    return since(target, "0.23.3")


@contextmanager
def tagged_connection(db: sqlite3.Connection, target: str) -> Iterator[None]:
    """Run on the stage connection with the tagged writer's foreign-key setting, then restore the
    engine's setting. Both are connection settings, so this needs autocommit on entry and exit."""
    want = int(tagged_foreign_keys(target))
    if db.in_transaction:
        raise UpgradeError("foreign key setting needs autocommit")
    before = int(db.execute("PRAGMA foreign_keys").fetchone()[0])
    db.execute(f"PRAGMA foreign_keys={want}")
    if int(db.execute("PRAGMA foreign_keys").fetchone()[0]) != want:
        raise UpgradeError("foreign key setting rejected")
    try:
        yield
    finally:
        if db.in_transaction:
            db.execute("ROLLBACK")
        db.execute(f"PRAGMA foreign_keys={before}")


def _unit(db: sqlite3.Connection, statements: tuple[str, ...], capacity: str | None, requested: int | None,
          at: list, upsert_unit) -> int | None:
    """The literal tagged unit: each declaration, then from 0.22.6 the capacity upsert at the
    requested budget, whose stored value must convert. ``at[0]`` names the statement running;
    after the conversion it is ``commit``, where SQLite checks deferred foreign keys. Returns the
    stored capacity as the tagged unit reads it, None before 0.22.6."""
    for statement in statements:
        at[0] = statement
        db.execute(statement)
    if capacity is None:
        return None
    at[0] = capacity
    with upsert_unit():
        db.execute(capacity, (requested,))
        at[0] = "hosted_room_policy_capacity"
        row = db.execute("SELECT max_active_events FROM hosted_room_policy_capacity"
                         " WHERE singleton=1").fetchone()
        if row is None:
            raise ValueError("missing capacity singleton")
        stored = int(row[0])
        at[0] = "commit"
    return stored


def _failure(at: str | None, failure: BaseException) -> str:
    match = _DECLARATION.match(at or "")
    name = match[2] if match else (at or "").split("(", 1)[0].split()[-1]
    return f"{name}: {failure}"


_FAILURES = (sqlite3.Error, ValueError, TypeError, OverflowError)


@dataclass(frozen=True, slots=True)
class Prepared:
    """One tagged unit that committed: the budget it requested and the capacity it then read."""

    requested: int | None
    capacity: int | None


# The current migration only: (its pair token, each staged placement's committed unit).
# The engine makes one set of writable views per migration and hands it to every step, so
# room-policy and room-replay share the entry; the next migration (the next release's process) has
# another. The staged file's one connection is the placement: aliases of the file share it, and a
# discarded stage, whose work is lost, never comes back with it. The strong references keep both
# identities from being reused while the entry lives.
_prepared: tuple[object, dict[sqlite3.Connection, Prepared]] | None = None


def _committed(state: PassState) -> dict[sqlite3.Connection, Prepared]:
    global _prepared
    pair = pair_token(state.ctx)
    if _prepared is None or _prepared[0] is not pair:
        _prepared = (pair, {})
    return _prepared[1]


def _covers(done: Prepared, target: str, requested: int | None) -> bool:
    """Whether the release would not run its unit again for this budget. From 0.23.3 the cached
    capacity decides (v1.0.2:persistence/sqlite/gateway/hosted_room_policy.py:424-429); before, the
    service runs it once, in the constructor it calls with its one budget
    (v0.23.2:tui_gateway/hosted_room_service.py:200;
    v0.23.2:gateway/hosted_room_policy_checkpoint.py:145-159)."""
    if requested is None or done.capacity is None:
        return True
    return done.capacity >= requested if since(target, "0.23.3") else done.requested == requested


def prepare(db: sqlite3.Connection, state: PassState, statements: tuple[str, ...],
            capacity: str | None) -> str | None:
    """Execute the target's whole tagged unit on this staged placement as its writer does, and keep
    what that writer commits: None on success, else the failure.

    A unit that already committed on this placement in this migration is not run again, by whichever
    step ran it (see _covers): its triggers fire once and it is not refused a second time. Only a
    COMMIT that succeeded here is recorded. The stored capacity proves nothing by itself: the
    no-growth upsert still runs its UPDATE, its triggers and its foreign-key checks. A failure is not
    recorded either; the release raises it and tries again at the next call.

    Through 0.23.2 every constructor connection is legacy-mode Python sqlite3, so each CREATE commits
    by itself and only the upsert runs in an implicit transaction. From 0.23.3 a ``state.db`` placement
    runs the whole unit in the holder's BEGIN IMMEDIATE and commits it (v1.0.2:persistence/sqlite/
    _holder.py:938-980); ``shared-state.db`` keeps the legacy form under ``with conn``
    (v1.0.2:persistence/sqlite/gateway/_hosted_store.py:143-158). Every transaction ends with a real
    COMMIT on the tagged foreign-key setting, so deferred constraints are checked there; a refused
    transaction is rolled back whole, and only the era's already committed CREATE prefix remains.
    The stage is private: nothing here reaches an original before the engine publishes it.
    """
    atomic = since(state.target, "0.23.3") and PurePosixPath(state.key.partition("#")[0]).name == "state.db"
    requested = budget(db, state) if capacity is not None else None
    committed = _committed(state)
    if (done := committed.get(db)) and _covers(done, state.target, requested):
        return None
    at: list = [None]
    try:
        with tagged_connection(db, state.target), schema_transaction(db) if atomic else nullcontext():
            stored = _unit(db, statements, capacity, requested, at,
                           nullcontext if atomic else partial(schema_transaction, db))
    except _FAILURES as failure:
        return _failure(at[0], failure)
    committed[db] = Prepared(requested, stored)
    return None


def run(db: sqlite3.Connection, state: State, statements: tuple[str, ...], capacity: str | None) -> None:
    """The constructor's declarations, then from 0.22.6 its scoped capacity upsert (see prepare)."""
    if state.extra.unreadable:
        state.stop(ROUTINE, f"{state.key}: cannot read hosted room policy schema")
    if not state.extra.admitted:
        return
    if failure := prepare(db, state, statements, capacity):
        state.stop(ROUTINE, f"{state.key}: {failure}")
