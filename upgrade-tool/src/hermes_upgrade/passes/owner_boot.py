"""Gateway authority initialization over a home's session store, for a represented gateway start.

``initialize_session_authority`` runs once per reserved profile home in every gateway start,
before any adapter connects (v0.22.1:gateway/run_bootstrap.py:715-717, gateway/run_runtime.py:36-55,
gateway/session_authority.py:1056-1086; v1.0.2:gateway/run_bootstrap.py:1029-1037,
gateway/run_runtime.py:39-72, gateway/session_authority.py:1865-1896). In order it stamps the store's
owner onto unowned rows, repairs ``created_source`` on compression roots (0.22.3), releases local
receipts a messaging lane took over, frees a superseded ``Bot Chat`` title (0.22.6), adopts
compression steps a local receipt never tracked (0.22.3) and drops stored viewer closes with nothing
left to finish (0.23.6). PASS-BRIEF class (a): each routine writes only where
``launch.gateway_launch_home`` represents that start for this home and the store is the home's own;
never an assumed default-home boot. Through 0.22.0 and at 0.22.2 the owner stamp has a Desktop caller
only: the Desktop start after the upgrade (ruling Q6) stamps the one store it serves (owner_boot_desktop).

Not this pass: the runtime epoch, admission recovery and unattended settlement of the same
initializer, the routing loader (route-load), a reset-marker sweep, the in-memory restore of local
receipts. No ended root is cleared and no identity is invented.
"""

import sqlite3
from collections.abc import Callable, Iterable, Iterator
from contextlib import closing, contextmanager, suppress
from functools import wraps

from hermes_upgrade import RELEASES
from hermes_upgrade.engine.api import HomeView, StepContext
from hermes_upgrade.lib import sqlitex
from hermes_upgrade.lib.rowid import RowId
from hermes_upgrade.passes import launch, plan
from hermes_upgrade.passes.api import Binding, Group, Member, NoticePredicate, SessionId, Settings
from hermes_upgrade.passes.board_open_memory import existing_boards
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.owner_boot_memory import CHAIN_CAP, POLICY_PREFIX, Memory, boot, chain_step_sql
from hermes_upgrade.routines.gateway_displace_superseded_bot_title import VARIANTS as TITLE
from hermes_upgrade.routines.gateway_displace_superseded_bot_title import unresolved_title
from hermes_upgrade.routines.gateway_forget_finished_closes import VARIANTS as CLOSES
from hermes_upgrade.routines.gateway_release_handed_off_receipts import VARIANTS as RECEIPTS
from hermes_upgrade.routines.gateway_release_handed_off_receipts import unresolved_lane_receipts
from hermes_upgrade.routines.local_adopt_untracked_compression import VARIANTS as ADOPT
from hermes_upgrade.routines.sessions_compression_source import VARIANTS as SOURCE
from hermes_upgrade.routines.sessions_owner_profile import VARIANTS as OWNER

__all__ = ["BINDING", "NOTICES", "VARIANTS"]

PASS = "owner-boot"
VARIANTS = (*OWNER, *SOURCE, *RECEIPTS, *TITLE, *ADOPT, *CLOSES)
_TARGETS = tuple(t for t in RELEASES if PASS in plan.PLANS.get(t, {}))
# The writer of each target whose only caller is the Desktop start: BEGIN IMMEDIATE through the re-raise.
_DESKTOP = {
    "0.20.6": "v2026.8.27:hermes_state.py:4961-4970",
    "0.21.0": "v2026.8.31:hermes_state.py:5728-5737",
    "0.21.1": "v2026.9.7:hermes_state.py:800-810",
    "0.21.2": "v2026.9.11:hermes_state.py:836-846",
    "0.21.3": "v2026.9.14:hermes_state.py:908-918",
    "0.21.4": "v2026.9.21:hermes_state.py:977-987",
    "0.21.5": "v2026.9.24:hermes_state.py:999-1009",
    "0.21.6": "v0.21.6:hermes_state.py:1032-1042",
    "0.21.7": "v0.21.7:hermes_state.py:1032-1042",
    "0.22.0": "v0.22.0:hermes_state.py:1031-1041",
    "0.22.2": "v0.22.2:hermes_state.py:1031-1041",
}


# Original: state-open owns creation, opener repairs and journal policy; this pass updates existing rows.
@contextmanager
def open_work(
    ctx: StepContext, member: Member, write: bool, machine: Machine,
) -> Iterator[tuple[sqlite3.Connection, Memory]]:
    home, key = member.home, member.key
    if not home.store_exists(key):
        # No store, no authority work: the gateway's own open of an absent store is state-open's.
        with closing(sqlite3.connect(":memory:")) as empty:
            yield empty, Memory()
        return
    yield home.store(key) if write else home.store_reader(key), Memory()


# Original: the engine removes sidecars on store publication; respect their levels too.
def _writes(ctx: StepContext, member: Member) -> Iterator[Member]:
    for suffix in ("-wal", "-shm", "-journal"):
        if member.home.info(member.key + suffix, follow_symlinks=False):
            yield Member(member.home, member.key + suffix)


# Every tagged step is one ``_execute_write`` (BEGIN IMMEDIATE, the callback, commit or rollback and
# re-raise).
# Original: the citation of that transaction in the target's own writer.
def _writer(target: str) -> str:
    if target in _DESKTOP:
        return _DESKTOP[target]
    at = RELEASES.index(target)

    # Original: data-order comparison.
    def since(release: str) -> bool:
        return at >= RELEASES.index(release)

    if since("1.0.1"):
        return "v1.0.1:persistence/sqlite/_holder.py:976-986"
    if since("1.0.0"):
        return "v1.0.0:persistence/sqlite/_holder.py:973-983"
    if since("0.23.3"):
        return "v0.23.3:persistence/sqlite/_holder.py:852-862"
    if since("0.23.2"):
        return "v0.23.2:hermes_state.py:1060-1070"
    if since("0.23.1"):
        return "v0.23.1:hermes_state.py:1051-1061"
    if since("0.22.6"):
        return "v0.22.6:hermes_state.py:1047-1057"
    if since("0.22.3"):
        return "v0.22.3:hermes_state.py:1045-1055"
    return "v0.22.1:hermes_state.py:1031-1041"


# Original: one group per slot, each one tagged write transaction.
def _groups(target: str) -> tuple[Group, ...]:
    return tuple(
        Group(slot.name, slot.name, "atomic", _writer(target)) for slot in plan.PLANS[target][PASS]
    )


# Original: the tagged connection's foreign-key setting of each target's store holder.
def _settings(target: str) -> Settings:
    at = RELEASES.index(target)
    if at >= RELEASES.index("1.0.0"):
        return Settings(True, "v1.0.2:persistence/sqlite/_holder.py:565")
    if at >= RELEASES.index("0.23.3"):
        return Settings(True, "v0.23.3:persistence/sqlite/_holder.py:543")
    if at >= RELEASES.index("0.23.2"):
        return Settings(True, "v0.23.2:hermes_state.py:828")
    if at >= RELEASES.index("0.22.3"):
        return Settings(True, "v0.22.3:hermes_state.py:816")
    if at >= RELEASES.index("0.22.1"):
        return Settings(True, "v0.22.1:hermes_state.py:806")
    return Settings(True, "v2026.8.27:hermes_state.py:4375")


BINDING = Binding(
    open_work,
    writes=_writes,
    groups={target: _groups(target) for target in _TARGETS},
    settings={target: _settings(target) for target in _TARGETS},
    invocation=boot,
)


# A notice's evidence that cannot be read, compared or shown is unknown: what was found before stays, no
# claim about the rest, and never an end to the pair. Nothing in here writes.
# Original: the report boundary of this pass; every notice callback goes through it.
def _reported(find: Callable[[StepContext], Iterable[RowId]]) -> Callable[[StepContext], list[RowId]]:
    @wraps(find)
    def entries(ctx: StepContext) -> list[RowId]:
        found: list[RowId] = []
        with suppress(Exception):
            for row_id in find(ctx):
                found.append(row_id)
        return found

    return entries


# Original: read-only reader of this home's store for a notice, None when there is none.
def _reader(ctx: StepContext) -> sqlite3.Connection | None:
    return ctx.home.store_reader("state.db") if ctx.home.store_exists("state.db") else None


# A receipt every tagged release condition admits except that its lane's registration cannot be
# established at the target, one entry per owner.
# Original: PASSES.md section 4 ``gateway-lane-identity`` (G09).
@_reported
def _lane_identity(ctx: StepContext) -> Iterator[RowId]:
    db = _reader(ctx)
    if db is not None:
        yield from map(RowId, unresolved_lane_receipts(db, ctx.target))


# A canonical title held on such a lane without a receipt, by the holder's session id. The routing index
# is the serving process's. Only the root's own process can serve the root home, so its scope is known
# unless a start is ruled out; a named home's needs the launch proof.
# Original: PASSES.md section 4 ``gateway-lane-title`` (G09).
@_reported
def _lane_title(ctx: StepContext) -> Iterator[SessionId]:
    machine = Machine.current()

    def serving() -> HomeView | None:
        process = launch.gateway_launch_home(ctx.home, ctx.target, homes=ctx.homes, machine=machine)
        if process is None and ctx.home.is_root and launch.gateway_start_established(
            ctx.home, ctx.target, homes=ctx.homes, machine=machine,
        ) is not False:
            return ctx.home
        return process

    db = _reader(ctx)
    if db is None:
        return
    holder = unresolved_title(db, ctx.home, serving, ctx.target, machine.now().timestamp())
    if holder is not None:
        yield SessionId(holder)


_UNSET = ("", "unknown", "local")
_EDGE_COLUMNS = {
    "id", "parent_session_id", "end_reason", "created_source", "source", "model_config", "session_key",
    "ended_at", "started_at", "last_activity_at",
}


# From 0.23.6 the preferred continuation no longer follows an unadopted worker-created child below a
# non-worker parent (v0.23.6:persistence/sqlite/conversation/_store/compression.py:31-58). An edge the
# earlier step followed is reported while something stored still waits across it: the parent's unset
# ``created_source`` beside a stamped child, a local receipt or a routing entry still at the parent, or a
# board subscription of the parent or of a segment before it.
# Original: PASSES.md section 4 ``state-backfills-worker-edge`` (S06).
@_reported
def _worker_edges(ctx: StepContext) -> Iterator[RowId]:
    db = _reader(ctx)
    if db is None or not sqlitex.columns(db, "sessions").keys() >= _EDGE_COLUMNS:
        return
    before, after = chain_step_sql(worker_guard=False), chain_step_sql(worker_guard=True)
    parents = db.execute(  # without the messages table or its index the steps raise, here as at the target
        "SELECT DISTINCT parent.id, parent.created_source FROM sessions parent "
        "JOIN sessions child ON child.parent_session_id = parent.id "
        "WHERE parent.end_reason = 'compression' AND child.created_source = 'subagent'"
    ).fetchall()
    subscribed = _subscribed(ctx) if parents else frozenset()
    for parent, surface in parents:
        old = db.execute(before, (parent,)).fetchone()
        if old is None or db.execute(after, (parent,)).fetchone() == old:
            continue
        child = db.execute("SELECT created_source FROM sessions WHERE id = ?", old).fetchone()
        unset = (surface or "") in _UNSET
        if (unset and child and (child[0] or "") not in _UNSET) or _waits(db, parent) or (
            subscribed and not subscribed.isdisjoint(_segments(db, parent, after))
        ):
            yield RowId(parent)


# What another store can fail with; it is that store's own pass that reports it.
_UNREADABLE = (OSError, ValueError, RecursionError, sqlite3.Error)


# Original: the boards that can be found; an uninspectable one ends the list, not the pair.
def _boards(ctx: StepContext) -> list[Member]:
    found = []
    with suppress(*_UNREADABLE):
        for member in existing_boards(ctx):
            found.append(member)
    return found


# The destination of a client's own subscription is a session: ``tui`` with the session key, which is the
# session id (v1.0.2:tools/kanban_tools.py:1195-1258; tui_gateway/session_notifications.py:505-531), and
# ``local`` with the logical session. Any other platform's chat_id is a chat, never a session of this store.
# The platform compares without case (v1.0.2:hermes_cli/kanban_db_notify.py:236). A row naming another
# profile as its notifier belongs to that profile's sessions; one naming none is any owner's (:148-199).
# Original: the sessions of this home that a stored board subscription still targets.
def _subscribed(ctx: StepContext) -> frozenset[str]:
    owners = {"", "default" if ctx.home.is_root else ctx.home.profile}
    found = set()
    for member in _boards(ctx):
        try:
            db = member.home.store_reader(member.key)
            columns = sqlitex.columns(db, "kanban_notify_subs").keys()
            if not columns >= {"platform", "chat_id"}:
                continue
            owner = "COALESCE(notifier_profile, '')" if "notifier_profile" in columns else "''"
            found.update(chat for chat, name in db.execute(
                f"SELECT chat_id, {owner} FROM kanban_notify_subs WHERE LOWER(platform) IN ('tui', 'local')",
            ) if str(name).strip() in owners)
        except _UNREADABLE:  # an unreadable board is board-open's to report
            continue
    return frozenset(found)


# Original: the parent and the compressed segments whose preferred continuation still leads to it.
def _segments(db: sqlite3.Connection, parent: str, step: str) -> set[str]:
    current, seen = parent, {parent}
    for _ in range(CHAIN_CAP):
        row = db.execute("SELECT parent_session_id FROM sessions WHERE id = ?", (current,)).fetchone()
        previous = row and row[0]
        if not previous or previous in seen or db.execute(step, (previous,)).fetchone() != (current,):
            break
        seen.add(previous)
        current = previous
    return seen


# Original: a stored local receipt or routing entry that still names this session as its current target.
def _waits(db: sqlite3.Connection, session_id: str) -> bool:
    target = "CASE WHEN json_valid({col}) THEN json_extract({col}, '$.{path}') END"
    receipt = target.format(col="value", path="entry.session_id")
    if sqlitex.columns(db, "state_meta").keys() >= {"key", "value"} and db.execute(
        f"SELECT 1 FROM state_meta WHERE key GLOB ? AND {receipt} = ?", (POLICY_PREFIX + "*", session_id),
    ).fetchone():
        return True
    routed = target.format(col="entry_json", path="session_id")
    return bool(
        sqlitex.columns(db, "gateway_routing").keys() >= {"entry_json"}
        and db.execute(f"SELECT 1 FROM gateway_routing WHERE {routed} = ?", (session_id,)).fetchone()
    )


NOTICES = {
    "gateway-lane-identity": NoticePredicate(entries=_lane_identity),
    "gateway-lane-title": NoticePredicate(entries=_lane_title, names_session=True),
    "state-backfills-worker-edge": NoticePredicate(entries=_worker_edges),
}
