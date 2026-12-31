"""Hand the standalone backend's Group Chats to the gateway that owns the profile (WA-19).

A native Desktop on a standalone ``hermes serve``/``hermes dashboard`` (no session authority) keeps
its rooms in the root ``shared-state.db`` and drives them in that process (``tui_gateway``
route), while the gateway keeps its own in the profile's ``state.db`` (owner claim and epoch fence
in the room insert's transaction). Once a gateway serves the profile, the standalone backend
forwards ``groups.*`` to it (``tui_gateway/methods_groups_forward.py``); this module moves the rooms
that backend already hosts into the gateway's store so the one list shows them.

Each room moves in two crash-safe steps, so it is driven by exactly one process:

1. **Fence the source.** The room's authority in ``shared-state.db`` moves to
   :func:`handoff_gateway_id` at ``epoch + 1`` (``authority.lost``, the RoomLink demotion). The
   standalone driver binds only rooms of its own authority and every room write checks it, so that
   copy is frozen from here on. The source rows are never deleted.
2. **Copy and claim.** A fenced room the gateway store does not hold is copied with its child rows,
   then claimed for this install at ``epoch + 1`` (``authority.claimed``) and owned by the host
   owner, the subject native Desktop and a signed-in Webapp tab both act as.

Re-running is a no-op: step 1 only takes rooms still on the local authority, step 2 only copies
fenced rooms the target has never known (neither held nor reserved in ``hosted_room_retired_ids``),
so a room the user disbanded in the gateway never comes back once its tombstone is pruned. After
the copy commits, each handed room is recorded in the source's hand-off record, which step 2 never
offers again. A crash between the steps is finished by the next start. Both stores are reached
through the storage interface: the gateway store's handle names the source as its shared file.

``shared-state.db`` is one root file with no profile column, so only the root home's gateway (the
default profile, whose ``state.db`` sits beside it) imports. A standalone room that was not imported
stays listed and driven by the standalone backend from every profile's view, and a named profile's
view reaches the imported ones on the root gateway (``tui_gateway/methods_groups_forward.py``), so
no view loses a room it showed before.

The import runs when the gateway builds its room service (before ``ready``) and once more right
after ``ready`` (:func:`import_after_ready`), covering a room written in between.
"""

from __future__ import annotations

import contextlib
import contextvars
import logging
from pathlib import Path
import threading

logger = logging.getLogger(__name__)

SOURCE_NAME = "shared-state.db"
_IMPORT_SWEEP_LOCK = threading.RLock()


def handoff_gateway_id() -> str:
    """The authority a standalone room is fenced to once the gateway store holds it."""
    from gateway.hosted_rooms import local_authority_gateway_id
    return f"{local_authority_gateway_id()}:gateway-store"


def source_for(target_db: Path) -> Path | None:
    """The standalone store this gateway store imports from, or ``None`` (named profile, tests)."""
    target_db = Path(target_db)
    source = target_db.with_name(SOURCE_NAME)
    return source if target_db.name == "state.db" and source.is_file() else None


def _store(db_path: Path):
    """A storage handle on the home holding ``db_path``: its ``state.db``, or its root ``shared-state.db``."""
    from persistence_assembly import open_persistence, profile_scope
    return open_persistence(profile_scope(home=Path(db_path).parent))


def _fence_source(store, local_id: str, handoff_id: str) -> int:
    from session_rules.hosted_rooms import MAX_ROOM_LIST_LIMIT, _actor_id
    fenced, offset = 0, 0
    while True:
        page = store.hosted_rooms.list_rooms(placement="shared", limit=MAX_ROOM_LIST_LIMIT, offset=offset)
        for room in page:
            if room["authority_gateway_id"] == local_id:
                store.hosted_room_replicas.demote_room(
                    placement="shared", room_id=room["room_id"],
                    observed_gateway_id=_actor_id(handoff_id, "observed_gateway_id"),
                    observed_epoch=int(room["authority_epoch"]) + 1, local_gateway_id=local_id)
                fenced += 1
        if len(page) < MAX_ROOM_LIST_LIMIT:
            return fenced
        offset += len(page)


def handed_room_ids(source: Path) -> set[str]:
    """Every room ``source`` handed to the gateway store (recorded or still only fenced)."""
    with _store(source) as store:
        return set(store.hosted_rooms.handed_room_ids(handoff_gateway_id=handoff_gateway_id()))


def _import_standalone_rooms_detailed(
    target_db: Path | None, *, runtime_epoch: int | None = None, hold_rooms=None
) -> tuple[int, frozenset[str], bool]:
    """Move standalone rooms into ``target_db`` and return ``(copied, newly_claimed, failed)``."""
    from gateway.hosted_rooms import local_authority_gateway_id
    from persistence.gateway.hosted_rooms import HostedRoomError
    from gateway.hosted_rooms_common import clock
    from gateway.owner_identity import host_owner_subject
    from persistence import PersistenceError

    source = source_for(target_db) if target_db is not None else None
    if target_db is None or source is None:
        return 0, frozenset(), False
    try:
        with _IMPORT_SWEEP_LOCK, _store(target_db) as store:
            local_id, handoff_id = local_authority_gateway_id(), handoff_gateway_id()
            _fence_source(store, local_id, handoff_id)
            fenced = store.hosted_rooms.fenced_room_ids(handoff_gateway_id=handoff_id)
            if not fenced:
                if store.hosted_rooms.locally_claimed_room_ids(local_gateway_id=local_id):
                    moved_aside = store.hosted_rooms.move_aside_standalone_member_rows(
                        epoch=runtime_epoch, room_ids=(), local_gateway_id=local_id)
                    if moved_aside:
                        logger.info("hosted rooms: moved %d standalone-era member session row(s) out of the "
                                    "Group Chat title namespace", moved_aside)
                return 0, frozenset(), False
            before_claimed = store.hosted_rooms.locally_claimed_room_ids(local_gateway_id=local_id)
            candidates = fenced - before_claimed
            if hold_rooms is not None and candidates:
                hold_rooms(candidates)
            owner, now = host_owner_subject(), clock(None)
            copied = store.hosted_rooms.import_fenced_rooms(
                epoch=runtime_epoch, room_ids=fenced, owner=owner, local_gateway_id=local_id,
                handoff_gateway_id=handoff_id, now=now)
            store.hosted_rooms.record_room_handoff(room_ids=fenced, now=now)
            after_claimed = store.hosted_rooms.locally_claimed_room_ids(local_gateway_id=local_id)
            newly_claimed = (after_claimed - before_claimed) & fenced
    except (OSError, PersistenceError, HostedRoomError) as exc:
        logger.warning("hosted rooms: could not import the standalone Group Chats from %s (%s); "
                       "will retry on the next start", source, exc)
        return 0, frozenset(), True
    if copied:
        logger.info("hosted rooms: imported %d standalone Group Chat(s) from %s", copied, source)
    return copied, frozenset(newly_claimed), False


def import_standalone_rooms(target_db: Path | None, *, runtime_epoch: int | None = None) -> int:
    """Move the standalone backend's live rooms into ``target_db`` once; returns rooms copied. A store with no file
    (``target_db`` None) has no standalone file beside it, so there is nothing to move.

    ``runtime_epoch``: the authority's writer epoch, checked inside the copy's transaction so a
    superseded gateway process never writes the store. Never raises: a locked or unreadable source
    leaves both stores as they were and is retried on the next start.
    """
    copied, _, _ = _import_standalone_rooms_detailed(target_db, runtime_epoch=runtime_epoch)
    return copied


def _read_established_live_claims(authority, local_id: str) -> frozenset[str]:
    from gateway.session_authorities import owner_scope
    from gateway.session_persistence import authority_persistence
    from persistence_assembly import store_location

    with owner_scope(authority):
        store = authority_persistence(authority)
        claim_db = store_location(store.scope)
        if claim_db is not None and not claim_db.is_file():
            raise OSError(f"claim store unavailable: {claim_db}")
        return store.hosted_rooms.locally_claimed_room_ids(local_gateway_id=local_id)


def _read_source_live_claims(authority, local_id: str) -> frozenset[str]:
    if getattr(authority, "epoch", None) is not None:
        return _read_established_live_claims(authority, local_id)
    from gateway.session_authorities import owner_scope
    from gateway.session_persistence import authority_persistence

    with owner_scope(authority):
        return authority_persistence(authority).hosted_rooms.locally_claimed_room_ids(
            local_gateway_id=local_id)


def _claim_locks(claim_sources) -> tuple:
    seen: set[int] = set()
    locks = []
    for source_authority, _ in claim_sources:
        claim_service = getattr(source_authority, "hosted_room_service", None)
        lock = getattr(claim_service, "peer_route_lock", None)
        if lock is not None and id(lock) not in seen:
            seen.add(id(lock))
            locks.append(lock)
    locks.sort(key=id)
    return tuple(locks)


def _sweep_target_with_claim_check(
    authority, rooms: frozenset[str], claim_authority, local_id: str
) -> tuple[int, frozenset[str]]:
    from gateway.session_authorities import owner_scope
    from gateway.session_persistence import authority_persistence

    claim_service = getattr(claim_authority, "hosted_room_service", None)
    lock = getattr(claim_service, "peer_route_lock", None) or contextlib.nullcontext()
    with lock:
        active = rooms
        deferred: frozenset[str] = frozenset()
        if claim_authority is not None:
            fresh = _read_established_live_claims(claim_authority, local_id)
            live = rooms & fresh
            disbanding = frozenset(getattr(claim_service, "_disbanding_rooms", ()))
            deferred = live & disbanding
            active = live - deferred
            if not active:
                return 0, deferred
        with owner_scope(authority):
            store = authority_persistence(authority)
            epoch = getattr(authority, "epoch", None)
            return store.hosted_rooms.move_aside_standalone_member_rows(
                epoch=epoch, room_ids=active, local_gateway_id=None), deferred


def _sweep_room_ids_in_targets(targets, room_ids, *, claim_authority=None) -> tuple[set[int], set[str]]:
    """Move standalone rows aside for ``room_ids`` across ``targets``; return ``(failed_ids, deferred_rooms)``."""
    from gateway.hosted_rooms import local_authority_gateway_id
    from persistence import PersistenceError

    rooms = frozenset(room_ids)
    if not rooms:
        return set(), set()
    local_id = local_authority_gateway_id() if claim_authority is not None else ""
    failed: set[int] = set()
    deferred_rooms: set[str] = set()
    moved = 0
    for authority in targets:
        try:
            target_moved, target_deferred = _sweep_target_with_claim_check(
                authority, rooms, claim_authority, local_id)
        except (OSError, PersistenceError) as exc:
            failed.add(id(authority))
            logger.warning("hosted rooms: standalone member-row sweep deferred for %s (%s)",
                           getattr(authority, "profile_id", authority), exc)
        else:
            moved += target_moved
            deferred_rooms |= target_deferred
    if moved:
        logger.info("hosted rooms: swept %d standalone-era member session row(s) across profile stores", moved)
    return failed, deferred_rooms


def _sweep_standalone_member_rows_checked(authorities, *, targets=None) -> tuple[int, set[int]]:
    """Sweep standalone member rows and return ``(moved, failed_authority_ids)``."""
    with _IMPORT_SWEEP_LOCK:
        return _sweep_standalone_member_rows_locked(authorities, targets=targets)


def _sweep_authorities_for_service(served, unswept) -> tuple[set[int], bool]:
    """Sweep ``unswept``, or all of ``served`` whenever any unswept authority owns live rooms.

    Returns ``(failed_authority_ids, swept_all)`` under ``_IMPORT_SWEEP_LOCK``."""
    from gateway.hosted_rooms import local_authority_gateway_id
    from persistence import PersistenceError

    served_tuple = tuple(served)
    unswept_tuple = tuple(unswept)
    if not unswept_tuple:
        return set(), False
    with _IMPORT_SWEEP_LOCK:
        local_id = local_authority_gateway_id()
        unswept_has_claims = False
        for authority in unswept_tuple:
            try:
                if _read_source_live_claims(authority, local_id):
                    unswept_has_claims = True
                    break
            except (OSError, PersistenceError):
                return {id(a) for a in unswept_tuple}, False
        targets = served_tuple if unswept_has_claims else unswept_tuple
        _, failed = _sweep_standalone_member_rows_checked(served_tuple, targets=targets)
        return failed, unswept_has_claims


def _sweep_standalone_member_rows_locked(authorities, *, targets=None) -> tuple[int, set[int]]:
    from gateway.hosted_rooms import local_authority_gateway_id
    from gateway.session_authorities import owner_scope
    from gateway.session_persistence import authority_persistence
    from persistence import PersistenceError

    source_list = tuple(authorities)
    target_list = source_list if targets is None else tuple(targets)
    local_id = local_authority_gateway_id()
    claim_sources: list = []
    source_read_failed = False
    for authority in source_list:
        try:
            rooms = _read_source_live_claims(authority, local_id)
            if rooms:
                claim_sources.append((authority, rooms))
        except (OSError, PersistenceError):
            source_read_failed = True
    if not claim_sources:
        return 0, {id(a) for a in target_list} if source_read_failed else set()
    claimed = set().union(*(rooms for _, rooms in claim_sources))
    locks = _claim_locks(claim_sources)

    def fresh_claims() -> tuple[set[str], bool, bool]:
        fresh: set[str] = set()
        had_error = False
        had_deferred = False
        for source_authority, source_rooms in claim_sources:
            try:
                source_fresh = _read_established_live_claims(source_authority, local_id)
            except (OSError, PersistenceError):
                had_error = True
                continue
            claim_service = getattr(source_authority, "hosted_room_service", None)
            disbanding = frozenset(getattr(claim_service, "_disbanding_rooms", ()))
            live = set(source_rooms) & set(source_fresh)
            deferred = live & disbanding
            if deferred:
                had_deferred = True
            fresh |= live - deferred
        return fresh, had_error, had_deferred

    moved = 0
    failed: set[int] = set()
    for authority in target_list:
        try:
            with contextlib.ExitStack() as stack:
                for lock in locks:
                    stack.enter_context(lock)
                fresh, fresh_failed, deferred = fresh_claims()
                active = claimed & fresh
                if active:
                    with owner_scope(authority):
                        store = authority_persistence(authority)
                        epoch = getattr(authority, "epoch", None)
                        moved += store.hosted_rooms.move_aside_standalone_member_rows(
                            epoch=epoch, room_ids=active, local_gateway_id=None)
        except (OSError, PersistenceError) as exc:
            failed.add(id(authority))
            logger.warning("hosted rooms: standalone member-row sweep skipped for %s (%s)",
                           getattr(authority, "profile_id", authority), exc)
        else:
            if source_read_failed or fresh_failed or deferred:
                failed.add(id(authority))
    if moved:
        logger.info("hosted rooms: swept %d standalone-era member session row(s) across profile stores", moved)
    return moved, failed


def sweep_standalone_member_rows(authorities, *, targets=None) -> int:
    """Move pre-migration member rows aside in every served profile store (#149682).

    The standalone import is only visible beside the launch profile's store, so
    ``import_standalone_rooms`` repairs that store; members seated on named profiles
    keep their titled rows in their own stores, which have no import source of their
    own. Claims are read per source store and revalidated immediately before each write
    so a demotion committed before a store's write stops that room's sweep everywhere.
    Idempotent: an already-suffixed row no longer matches its room's title.
    """
    moved, _ = _sweep_standalone_member_rows_checked(authorities, targets=targets)
    return moved


def _other_served_targets(authority, served):
    from gateway.session_authorities import serving_authorities
    runner = getattr(authority, "runner", None)
    current = serving_authorities(runner) if runner is not None else ()
    seen = {id(authority)}
    result = []
    for candidate in (*served, *current):
        cid = id(candidate)
        if cid not in seen:
            seen.add(cid)
            result.append(candidate)
    return result


def _run_ready_import_one(authority, service, target: Path | None, epoch: int | None, served) -> None:
    from gateway.hosted_rooms import local_authority_gateway_id
    from gateway.session_authorities import owner_scope
    from persistence import PersistenceError

    hold = getattr(service, "_hold_imported_rooms", None)
    release = getattr(service, "_release_imported_rooms", None)
    held_snapshot = getattr(service, "_held_imported_rooms_snapshot", None)
    should_wake = False
    with _IMPORT_SWEEP_LOCK:
        with owner_scope(authority):  # a new thread holds the launch profile's scope otherwise
            copied, newly_claimed, import_failed = _import_standalone_rooms_detailed(
                target, runtime_epoch=epoch, hold_rooms=hold if callable(hold) else None)
        if import_failed:
            service._ready_import_started = False
            return
        prior_held = held_snapshot() if callable(held_snapshot) else frozenset()
        if not prior_held and not newly_claimed:
            should_wake = bool(copied)
        else:
            local_id = local_authority_gateway_id()
            try:
                live_claimed = _read_established_live_claims(authority, local_id)
            except (OSError, PersistenceError) as exc:
                logger.warning("hosted rooms: live-claim check deferred for %s (%s)",
                               getattr(authority, "profile_id", authority), exc)
                service._ready_import_started = False
                return
            to_sweep = (newly_claimed | prior_held) & live_claimed
            stale_held = prior_held - to_sweep
            if callable(release) and stale_held:
                release(stale_held)
            if to_sweep:
                failed, deferred_rooms = _sweep_room_ids_in_targets(
                    _other_served_targets(authority, served), to_sweep, claim_authority=authority)
                if failed:
                    service._ready_import_started = False
                    return
                completed = to_sweep - deferred_rooms
                if callable(release) and completed:
                    release(completed)
                if deferred_rooms:
                    service._ready_import_started = False
                    should_wake = bool(completed)
                else:
                    should_wake = bool(copied or (completed and prior_held))
            else:
                should_wake = bool(copied)
    if should_wake:
        service.wakeup()


def import_after_ready(authorities) -> None:
    """Import once more after the gateway published ``ready``, off the event loop.

    The start-up import runs before readiness; a standalone backend that saw no gateway yet may
    still write a room in between. Once ready, that backend forwards every call (or waits while
    the gateway is starting), so this second pass leaves nothing stranded until the next restart.
    Late-imported rooms stay held out of ``bindings()`` while other served profiles are swept
    under ``_IMPORT_SWEEP_LOCK``; only rooms newly claimed by ``import_fenced_rooms`` are swept.
    An import failure, unavailable claim store, active disband fence, or sweep failure retains the
    affected holds and resets ``_ready_import_started`` for retry."""
    from gateway.session_persistence import authority_persistence
    from persistence_assembly import store_location

    served = tuple(authorities)
    pending = []
    for authority in served:
        service = getattr(authority, "hosted_room_service", None)
        if service is None or getattr(service, "_ready_import_started", False):
            continue
        target = store_location(authority_persistence(authority).scope)
        held_snapshot = getattr(service, "_held_imported_rooms_snapshot", None)
        has_held = bool(held_snapshot()) if callable(held_snapshot) else False
        if (target is None or source_for(target) is None) and not has_held:
            continue
        service._ready_import_started = True
        pending.append((authority, service, target, getattr(authority, "epoch", None)))
    if not pending:
        return

    def run(pending=tuple(pending), served=served):
        for authority, service, target, epoch in pending:
            _run_ready_import_one(authority, service, target, epoch, served)

    ctx = contextvars.copy_context()
    threading.Thread(target=ctx.run, args=(run,), name="hosted-rooms-ready-import", daemon=True).start()
