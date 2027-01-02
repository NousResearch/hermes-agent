"""Session-runtime lifecycle owned by the ordinary gateway bootstrap.

One SessionAuthority per reserved profile home. The launch home always has one; under
``gateway.multiplex_profiles`` every served secondary gets its own, built under that
profile's runtime scope against that profile's ``state.db``. ``runner.session_authority``
stays the launch profile's authority so single-profile behaviour is byte-identical.

The served set is not frozen at boot: ``serve_profile_runtime`` / ``unserve_profile_runtime``
grow and shrink it for the hot-serve reconcile, and a secondary whose store cannot be opened
is parked (logged, left out of ``served_profiles``) instead of aborting every other profile.
"""
from __future__ import annotations

import asyncio
from contextlib import suppress
import logging
import os
from pathlib import Path
import sys
import threading
import uuid

from hermes_cli.gateway_start_refusal import START_REFUSED, record_start_refusal
from hermes_cli.mcp_startup import interrupt_boot_mcp_discovery
from hermes_cli.update_downgrade_guard import saved_state_way_back
from session_rules.state_compat import IncompatibleSavedState
from storage_errors import is_lasting_damage
from storage_user_copy import STORAGE_RECOVERY_DOCS_URL

logger = logging.getLogger(__name__)


class _DamagedStore(RuntimeError):
    """*home*'s ``state.db`` is damaged: every start meets it again until the file is replaced. The text leads with
    ``reason``, like ``IncompatibleSavedState``'s: a parked profile's client gets only the text."""

    reason = 'storage_corrupt'  # storage_user_copy's code for the same damage

    def __init__(self, home, error):
        self.detail = (f"the chat database is damaged: {home / 'state.db'}. To recover it, follow "
                       f'{STORAGE_RECOVERY_DOCS_URL}#recovering-readable-rows-from-a-damaged-database')
        super().__init__(f'{self.reason} ({self.detail}): {error}')


def reserved_profile_homes(runner):
    """``(name, home)`` pairs this process reserved: launch home first, then served secondaries."""
    from hermes_constants import get_hermes_home
    launch = get_hermes_home().resolve()
    homes = [(getattr(runner, '_primary_profile_name', None) or 'default', launch)]
    if getattr(runner.config, 'multiplex_profiles', False):
        reserved = getattr(runner.config, '_runtime_profile_homes', None) or ()
        for name, home in reserved:
            canonical = Path(home).resolve()
            if canonical != launch and canonical not in {h for _, h in homes}:
                homes.append((name, canonical))
    return homes


def _foreign_store(home, taken):
    """Why *home* may not be served from the database its ``state.db`` names, else None. That may be a link to another
    disk, but not to another profile's database, and not to a file one of the *taken* databases already is. Reads no
    database: a refused one is never opened."""
    from hermes_constants import get_default_hermes_root
    from persistence_assembly import profile_scope, store_location
    location = store_location(profile_scope(home=home))
    if location is None or not os.path.isfile(location):
        return None
    root, hop = get_default_hermes_root().resolve(), Path(location)
    for _ in range(40):  # the kernel's own limit on a chain of links
        if not hop.is_symlink():
            break
        hop = hop.parent / hop.readlink()
        folder = hop.parent.resolve()
        if folder != home and (folder == root or folder.parent == root / 'profiles'):
            return f'{location} is a link to {hop}, the database of another profile; give this profile a database of its own'
    own = os.stat(location)
    for other in taken:
        with suppress(OSError):  # an unreadable database is its own profile's problem
            if other is not None and os.path.samestat(own, os.stat(other)):
                return (f'{location} is the same file as {other}, which another profile already uses; '
                        'give this profile a database of its own')
    return None


def _refuse_foreign_store(runner, home):
    from gateway.session_persistence import authority_persistence
    from persistence_assembly import store_location

    def taken():
        for other in runner.session_authorities:
            if (handle := authority_persistence(other)) is not None:
                yield store_location(handle.scope)
    if reason := _foreign_store(home, taken()):
        raise RuntimeError(reason)


async def _build_profile_authority(runner, name, home, *, register):
    """One profile's authority against its own ``state.db``; raises when that store is unusable."""
    from gateway.run import _profile_runtime_scope
    from gateway.session_authority import initialize_session_authority
    registry = runner.session_authorities
    instance_id = runner.session_runtime_descriptor['instance_id']
    # Each home's store resolves through the runner's scope-following handle cache, exactly
    # the handle every later scoped read of that profile uses (one writer per state.db).
    await asyncio.to_thread(_refuse_foreign_store, runner, home)
    persistence = await asyncio.to_thread(open_profile_store, runner, home)
    with _profile_runtime_scope(home, hydrate_secrets=False):
        if persistence is None:
            raise _store_open_failure(runner, home)
        from persistence_assembly import open_persistence
        if persistence.scope.profile_dir != home:
            raise RuntimeError(f'session authority database does not belong to the reserved profile {home}')
        registry.add(home, None, name=name)
        # The authority reads and writes through its own reference on its store, held until it retires: the stop
        # closes the runner's handles while startup recovery may still read through the authority, and the store
        # must answer it then.
        reference = open_persistence(persistence.scope)
        try:
            authority = await initialize_session_authority(
                runner, profile_id=str(home), instance_id=instance_id, persistence=reference,
                register=register)
        except BaseException as exc:
            reference.close()
            if not register:  # the launch slot is never removed: the boot fails with the build's own error
                registry.remove(home)
            elif isinstance(exc, IncompatibleSavedState):
                _warn_unreadable_saved_state(name, home, exc)
            if is_lasting_damage(exc):  # the open did not read that page, taking the file over did
                raise _DamagedStore(home, exc) from exc
            raise
        authority.store_reference = reference
    registry.replace(home, authority)
    return authority


def _warn_unreadable_saved_state(name, home, exc):
    """The refusal holds until the store or the release changes, so a restart cannot clear it: name the way back."""
    logger.warning("Profile '%s' (%s) not started: %s. %s",
                   name, home, exc.verdict.reason, saved_state_way_back(exc.verdict.blocking_features))


def _record_refused_boot(homes, exc):
    """Leave the launch store's refusal in every home this boot held: a client of any of them saw that profile's
    gateway starting, and asks there why it went. Returns whether all of them have it."""
    detail = exc.detail if isinstance(exc, _DamagedStore) else (
        f"this version of Hermes cannot use {homes[0][1] / 'state.db'}: {exc.verdict.reason}. "
        f"{saved_state_way_back(exc.verdict.blocking_features)}")
    saved = [record_start_refusal(home, exc.reason, detail) for _name, home in homes]  # every home gets its try
    return all(saved)


def record_late_damage(runner, exc):
    """``_record_refused_boot`` for damage that only a later step met: *exc* ended the start, if anything did. The
    file is the launch profile's: a served one's damage never ends the start (``contain_damage``)."""
    if is_lasting_damage(exc):
        homes = reserved_profile_homes(runner)
        damage = _DamagedStore(homes[0][1], exc)
        logger.error('%s', damage)
        if _record_refused_boot(homes, damage):  # else an earlier start's record would answer for this one
            # Clients already reach this gateway, and a waiting Bot Chat message can keep it closing for 45 s.
            runner.session_runtime_descriptor['drain_reason'] = START_REFUSED


def open_profile_store(runner, home):
    """*home*'s storage interface handle through the runner's scoped handle cache, opened in the CALLING
    thread under that profile's scope (bound here: a worker thread inherits no scope it was not given).

    Callers run it in a worker: a first open runs the schema / FTS setup, about a second per store
    on a loaded host, and run on the loop it froze every connected client for the whole
    multi-profile boot. Later opens of the same path are cache hits."""
    from gateway.run import _profile_runtime_scope
    with _profile_runtime_scope(home, hydrate_secrets=False):
        return getattr(runner, 'persistence', None)


async def _prewarm_profile_stores(runner, homes):
    """Open every secondary's store concurrently off the loop before the authorities are built in
    order. A failed open is not reported here: the cache records it and the authority build that
    follows parks that profile with the recorded reason."""
    def own_stores():
        from persistence_assembly import profile_scope, store_location
        own, taken = [], [store_location(profile_scope())]
        for _name, home in homes:
            if _foreign_store(home, taken) is None:
                own.append(home)
                taken.append(store_location(profile_scope(home=home)))
        return own
    await asyncio.gather(*(asyncio.to_thread(open_profile_store, runner, home)
                           for home in await asyncio.to_thread(own_stores)), return_exceptions=True)


def pin_launch_store():
    """Open the launch profile's state.db in the calling (worker) thread and hold one storage handle
    on it, so the synchronous ``SessionStore`` open inside ``GatewayRunner()`` on the loop shares the
    open store instead of running the schema setup. None when the open fails: the store's own open
    then reports and backs off exactly as before."""
    from persistence_assembly import open_persistence, profile_scope
    try:
        return open_persistence(profile_scope(), eager=True)
    except Exception:
        logger.debug('launch state.db prewarm failed; the store open reports it', exc_info=True)
        return None


def unpin_launch_store(handle):
    if handle is not None:
        handle.close()


def _store_open_failure(runner, home):
    """Why *home*'s ``state.db`` has no handle: the scoped handle caches answer None for a failed open
    (and while they back off), so the park reason named an ownership mismatch over the real cause, a
    legacy store that crashed its migration on every open (#141467). The reason is the exception the
    failed open recorded; reopening here to learn it could create or migrate the store, and would skip
    the caches' backoff."""
    path = home / 'state.db'
    caches = (getattr(getattr(runner, 'session_store', None), '_db_handle_cache', None),
              getattr(runner, '_session_db_handle_cache', None))
    for cache in caches:
        damaged, error = cache.last_error(home) if cache is not None else (False, '')
        if damaged:
            return _DamagedStore(home, error)
        if error:
            return RuntimeError(f'{path} did not open: {error}')
    return RuntimeError(f'{path} is unavailable (its last open failed; retry pending)')


def _park_reserved_profile(runner, name, home, exc):
    """A secondary whose store is unusable is parked: logged, unreserved, left out of
    ``served_profiles`` and named under ``parked_profiles`` in the runtime descriptor. Boot
    continues for every other profile (a runtime hot-add parks the same way)."""
    logger.error("[MULTIPLEX] Profile '%s' not served: its session store is unusable (%s): %s",
                 name, home, exc)
    release_profile_home(runner, home)
    park_profile(runner, name, f'session store unusable: {exc}')


def park_profile(runner, name, reason):
    """Publish *name* under ``parked_profiles`` (name -> reason) in the runtime descriptor and the
    root's ``gateway_state.json``: a client of that profile then gets a terminal ``profile_parked``
    verdict from ``ensure`` instead of waiting its whole deadline for a service that never comes."""
    parked = parked_profile_map(runner)
    parked[name] = str(reason)[:500]
    _record_parked_profiles(parked)


def unpark_profile(runner, name):
    parked = parked_profile_map(runner)
    if parked.pop(name, None) is not None:
        _record_parked_profiles(parked)


def profile_parked(runner, name):
    """True when *name* is parked: not served now, but a rescan serves it again, so its ingress is
    temporarily unavailable (retry it), never an invalid route (refuse it for good)."""
    descriptor = getattr(runner, 'session_runtime_descriptor', None) or {}
    return bool(name) and name in (descriptor.get('parked_profiles') or {})


def refuse_parked_scope(runner):
    """An API request under a parked profile's ``/p/<profile>/`` prefix finds no authority: refuse it
    retryably (``runtime_draining``, a 503 with ``Retry-After``), not with the final
    ``profile_mismatch`` of a profile this gateway does not serve."""
    from gateway.session_authorities import served_profile_name
    from hermes_constants import get_hermes_home
    name = served_profile_name(get_hermes_home())
    if profile_parked(runner, name):
        from gateway.parked_route_refusal import ParkedProfileRefusal
        raise ParkedProfileRefusal(name)


def parked_profile_map(runner):
    descriptor = getattr(runner, 'session_runtime_descriptor', None)
    if descriptor is None:
        descriptor = runner.session_runtime_descriptor = {}
    return descriptor.setdefault('parked_profiles', {})


def _record_parked_profiles(parked):
    try:
        from gateway.status import write_runtime_status
        write_runtime_status(parked_profiles=dict(parked))
    except Exception:
        logger.debug('could not record parked_profiles', exc_info=True)


async def initialize_gateway_runtime(runner):
    from gateway.runtime_bootstrap import TicketStore
    from gateway.runtime_ownership import process_ownership
    from gateway.session_authorities import SessionAuthorities

    homes = reserved_profile_homes(runner)
    for _name, home in homes:
        if not process_ownership.owns(home):
            raise RuntimeError(f'session authority requires reserved profile ownership: {home}')
    instance_id = uuid.uuid4().hex
    descriptor = {
        'instance_id': instance_id, 'runtime_protocol': 1,
        'state': 'starting', 'capabilities': [],
        'served_profiles': [],
    }
    runner.session_runtime_descriptor = descriptor
    registry = SessionAuthorities(homes[0][1], multiplexed=getattr(runner.config, 'multiplex_profiles', False))
    runner.session_authorities = registry
    await _prewarm_profile_stores(runner, homes[1:])
    for index, (name, home) in enumerate(homes):
        try:
            await _build_profile_authority(runner, name, home, register=index == 0)
        except Exception as exc:
            if index == 0:  # the launch profile's store is the process's own; nothing to park it behind
                if isinstance(exc, (IncompatibleSavedState, _DamagedStore)):
                    _record_refused_boot(homes, exc)
                raise
            _park_reserved_profile(runner, name, home, exc)
    descriptor['authority_epoch'] = registry.launch.epoch
    descriptor['served_profiles'] = registry.served_profiles()
    # Publish this boot's verdict (an empty map clears a previous run's parked set).
    _record_parked_profiles(parked_profile_map(runner))
    runner.session_ticket_store = TicketStore(instance_id, registry.profile_ids())
    release_unknown_turn_markers(runner)


def release_unknown_turn_markers(runner):
    """Before the unclean-start pass reads crash-left turn markers: a marked turn whose canonical
    admission recovered ``unknown`` (the owner died before its terminal commit) owes no reply, so
    its marker is cleared rather than ledgered as a delivery the FIFO never committed. A terminal
    admission keeps its marker: its persisted reply is ledgered and sent once, never re-run."""
    from gateway.session_authorities import admission_owner, contain_damage, owner_scope
    from gateway.session_persistence import authority_persistence
    from persistence.core.errors import StoreUnavailable
    store = getattr(runner, 'session_store', None)
    if store is None:
        return
    for authority in _authorities(runner):
        with contain_damage(authority, 'its crash markers'), owner_scope(authority):
            if (persistence := authority_persistence(authority)) is None:
                raise StoreUnavailable(f'no storage handle for {authority.profile_id}')
            unknown = persistence.admissions.pending_targets(statuses=frozenset({'unknown'}))
            if not unknown:
                continue
            for entry in store.list_sessions():
                if entry.active_turn_token and admission_owner(authority, entry.session_id) in unknown:
                    store.clear_turn_active(entry.session_key, entry.active_turn_token)


def _publish_served_set(runner):
    registry = runner.session_authorities
    runner.session_runtime_descriptor['served_profiles'] = registry.served_profiles()
    runner.session_ticket_store.profile_ids = registry.profile_ids()


def reserve_profile_home(runner, name, home, cancel=None):
    """Grow the process reservation by one profile (hot-serve): take its ``gateway.lock`` and add it
    to the frozen boot set, so every reader of the reservation — and the next restart's
    all-or-nothing reserve — sees it. Waits out a transient holder within boot's window (blocking:
    the event loop calls :func:`reserve_profile_home_in_worker`). ``OwnershipConflict`` when another
    gateway owns the home; *cancel* set ends the wait with nothing reserved."""
    from gateway.run_bootstrap import _browse_reconcile_reserve_wait_s
    from gateway.runtime_ownership import process_ownership, reserve_waiting_out_transient_holders
    home = Path(home).resolve()
    reserve_waiting_out_transient_holders(process_ownership, [home], wait_s=_browse_reconcile_reserve_wait_s(),
                                          cancel=cancel)
    reserved = getattr(runner.config, '_runtime_profile_homes', None)
    if reserved is not None and all(Path(h).resolve() != home for _n, h in reserved):
        runner.config._runtime_profile_homes = (*reserved, (name, home))


async def reserve_profile_home_in_worker(runner, name, home):
    """:func:`reserve_profile_home` off the event loop, settled on cancellation. A cancelled bare
    ``to_thread`` await leaves its worker retrying, free to take the flock after the canceller's
    ownership cleanup with no coroutine left to serve or release it. So a cancel stops the worker,
    waits for it to finish (each further cancel is absorbed until then), undoes a reservation it
    completed first, and only then propagates."""
    from gateway.runtime_ownership import process_ownership
    home = await asyncio.to_thread(Path(home).resolve)
    owned_before = process_ownership.owns(home)
    cancel = threading.Event()
    worker = asyncio.ensure_future(asyncio.to_thread(reserve_profile_home, runner, name, home, cancel))
    try:
        await asyncio.shield(worker)
    except asyncio.CancelledError:
        cancel.set()
        while not worker.done():
            with suppress(asyncio.CancelledError):
                await asyncio.wait({worker})
        if not worker.cancelled() and worker.exception() is None and not owned_before:
            release_profile_home(runner, home)
        raise


def release_profile_home(runner, home):
    """Shrink the reservation by one profile (deleted, or parked because it cannot be served)."""
    from gateway.runtime_ownership import process_ownership
    home = Path(home).resolve()
    registry = getattr(runner, 'session_authorities', None)
    if registry is not None and registry.for_home(home) is not None:
        raise RuntimeError('Profile authority must retire before ownership is released')
    _withdraw_profile_home(runner, home)
    process_ownership.release(home)


def _withdraw_profile_home(runner, home):
    """Drop *home* from the served set every startup consumer reads (adapters, served status, cron
    ticks, ingress, spool recovery) without releasing its ``gateway.lock``."""
    reserved = getattr(runner.config, '_runtime_profile_homes', None)
    if reserved is not None:
        runner.config._runtime_profile_homes = tuple(
            entry for entry in reserved if Path(entry[1]).resolve() != home)


def _authority_tasks(authority):
    """Snapshot every async task family owned directly by one session authority."""
    tasks = [live.task for live in authority.sessions.values() if live.task is not None]
    tasks.extend(getattr(authority, '_pending_retry_tasks', ()))
    tasks.extend(getattr(authority, '_bot_receipt_tasks', ()))
    from gateway.session_runtime_workers import mutation_tasks
    tasks.extend(mutation_tasks(authority))
    return list(dict.fromkeys(tasks))


# How long a Stopped turn gets to settle durably before shutdown refuses to release ownership: a managed worker
# acknowledges Stop within STOP_ACK_SECONDS (30) or is terminated, then closed (<=10).
TURN_SETTLE_SECONDS = 45.0
# What a stop keeps of its watchdog leash for the phases after the settle (adapter teardown, executor
# quiesce, SessionDB close, exit-state writes): the settle never spends it.
STOP_TAIL_RESERVE_SECONDS = 10.0


def managed_turn_count(runner):
    """Unmapped claims, managed workers and owner mutations across the served authorities."""
    from gateway.session_runtime_workers import uncounted_runtime_work
    return uncounted_runtime_work(runner)


def stop_authority_turns(authority, *, in_process=False, reason=None):
    """Cooperative Stop for every turn *authority* is executing: the control a user's Stop sends to a
    managed worker (acknowledged, or terminated within STOP_ACK_SECONDS, and the admission settles
    through its own fenced path). ``in_process`` also hard-interrupts the running agent of each
    executing in-process turn, or latches the generation ``adopt_agent`` consumes before it exists.
    ``reason`` (a gateway restart/shutdown) is recorded on each worker it signals, so the turn settles
    with that cause; a worker already stopped (the user's Stop came first) keeps none. A worker
    still being spawned gets the same Stop and cause through latches (``_stop_spawning_managed``).
    ``authority._stop_hands_off`` marks a stop a successor owner follows (whole-runtime shutdown or
    restart, a hot re-serve of the profile): a ``gateway.detached_workers`` worker keeps running for
    it to re-adopt. Any other stop (profile unserve, delete, park) has no successor, so it Stops that
    worker too."""
    hand_off = getattr(authority, '_stop_hands_off', False)
    signalled = 0
    workers = getattr(authority, '_managed_workers', {})
    for sid, worker in list(workers.items()):
        if worker.closed.is_set() or (getattr(worker, 'stop', None) is not None and worker.stop.is_set()):
            continue
        if hand_off and getattr(worker, 'detachable', False):
            if not worker.handed_off:
                live = authority.sessions.get(sid)
                if live is not None:
                    live.handed_off_generation = live.event_stream.execution.get('execution_generation')
                worker.hand_off()
            signalled += 1
            continue
        signalled += _stop_managed_worker(worker, reason)
    signalled += _stop_spawning_managed(authority, workers, reason)
    reattaching = getattr(authority, '_managed_reattaching', {})
    if hand_off:
        # A handshake in flight hands its worker on too, instead of turning the shutdown into a Stop.
        # Without a successor the handshake finishes and the next poll Stops the adopted worker.
        for sid in reattaching:
            reattaching[sid] = True
            signalled += 1
    if not in_process:
        return signalled
    from gateway.run import _AGENT_PENDING_SENTINEL
    from gateway.session_runtime_workers import interrupt_for_stop
    # Not imported here: a stop must load no module boot did not (STOP_PATH_MODULES), and a
    # ManagedWorker is only ever constructed after this module was imported.
    managed = sys.modules.get('gateway.session_managed_worker')
    running = getattr(authority.runner, '_running_agents', {})
    for sid, live in list(authority.sessions.items()):
        generation = live.event_stream.execution.get('execution_generation')
        if (generation is None or sid in workers or sid in reattaching
                or sid in getattr(authority, '_managed_spawning', {})
                or generation == getattr(live, 'handed_off_generation', None)):
            continue
        adopted_generation, agent = authority.adopted.get(sid, (None, None))
        if adopted_generation != generation:
            agent = running.get(live.route)
        if agent is None or agent is _AGENT_PENDING_SENTINEL:
            _latch_shutdown_stop(authority, sid, generation)
        elif managed is not None and isinstance(agent, managed.ManagedWorker):
            # Still adopted after execute_managed dropped it from _managed_workers (settlement pending).
            _stop_managed_worker(agent, reason)
        else:
            interrupt_for_stop(authority, agent, 'Profile stopping', tool_reason='gateway shutdown')
        signalled += 1
    return signalled


def _latch_shutdown_stop(authority, sid, generation):
    """Latch the Stop for a turn whose agent does not exist yet, with the shutdown label its direct interrupt
    carries, for ``fire_latched_stop`` to deliver. A user's Stop latched first keeps no label."""
    if authority.pending_stops.get(sid) != generation:
        causes = getattr(authority, 'pending_stop_causes', None)
        if causes is None:
            causes = authority.pending_stop_causes = {}
        causes[sid] = (generation, 'Profile stopping')
    authority.pending_stops[sid] = generation


def fire_latched_stop(authority, session_id, generation, agent):
    """Deliver the Stop latched for ``generation`` to the agent ``adopt_agent`` installs. One a profile or runtime
    stop latched keeps its shutdown label: unlabelled, the interrupt reads as the person's Stop, which drops a
    leftover steer and ends the chat's open provider outage."""
    from agent.interrupt_compat import request_hard_interrupt
    latched = getattr(authority, 'pending_stop_causes', {}).pop(session_id, None)
    if latched and latched[0] == generation:
        return request_hard_interrupt(agent, latched[1], tool_reason='gateway shutdown')
    return request_hard_interrupt(agent)


def _stop_managed_worker(worker, reason):
    """One shutdown Stop for a managed worker; a closed, handed-off or already-stopped one is skipped
    (the stop join re-polls). Returns 0 or 1."""
    from persistence.core.errors import AuthorityRefusal
    if (worker.closed.is_set() or getattr(worker, 'handed_off', False)
            or (getattr(worker, 'stop', None) is not None and worker.stop.is_set())):
        return 0
    worker.stop_cause = reason
    try:
        worker.control({'type': 'stop'})
    except AuthorityRefusal as exc:
        # A full queue: control() latched worker.stop first (a registered worker's read loop
        # escalates on it; an adopted one's turn already ended). Or control() refused because the
        # worker is closed (lost): no Stop latches.
        logger.debug('managed Stop not queued (%s)', exc.reason)
    return 1


def _stop_spawning_managed(authority, workers, reason):
    """A managed turn whose worker is still being spawned has nothing to signal yet: latch the
    Stop for its generation (``adopt_agent`` delivers it to the worker, which is never
    bootstrapped) and, for a gateway restart/shutdown, the cause its pre-bootstrap interrupted
    result carries (#134889 GW-22). A user's Stop latched first keeps no cause."""
    stopped = 0
    for sid, generation in list(getattr(authority, '_managed_spawning', {}).items()):
        if sid in workers:
            continue
        stops = authority.pending_stops
        if reason and stops.get(sid) != generation:
            causes = getattr(authority, 'pending_stop_causes', None)
            if causes is None:
                causes = authority.pending_stop_causes = {}
            causes[sid] = (generation, reason)
        stops[sid] = generation
        stopped += 1
    return stopped


def stop_managed_turns(runner, reason=None):
    """``stop_authority_turns`` across every served authority (whole-runtime shutdown). Every later
    stop of those authorities (the settle join's polls) hands off too, unless a retire reassigns
    ``_stop_hands_off`` (see ``_retire_profile_authority``)."""
    signalled = 0
    for authority in _authorities(runner):
        authority._stop_hands_off = True
        signalled += stop_authority_turns(authority, reason=reason)
    return signalled


def interrupt_side_agents(runner, reason):
    """Whole-runtime shutdown: interrupt every counted side agent (``session_runtime_workers``) and end
    the waits of turns whose agent is not built yet."""
    from gateway.session_runtime_workers import interrupt_side_agents as interrupt
    interrupt_boot_mcp_discovery()
    return interrupt(runner, reason)


async def _retire_profile_authority(authority, timeout=None, *, hand_off=False):
    """Stop profile-local services and turns before its ownership is released.

    Claims are refused from here on; every executing turn gets a cooperative Stop, and its session
    task is joined (an in-process turn's task ends only after its executor thread returned and the
    admission settled). The hosted-room stop runs alongside that join under the same deadline: it
    never interrupts accepted turns and its room threads wait for the member turns they observe, so
    those turns must be signalled first or the room stop cannot finish. False when a turn or room
    thread misses *timeout* (default TURN_SETTLE_SECONDS): it may still call tools and write
    history, so the caller must keep the profile's reservation and store handles. ``hand_off`` sets
    ``_stop_hands_off`` (``stop_authority_turns``): only a caller that serves the profile again right
    after passes it. Each retire and each whole-runtime stop assigns that field, so it governs only
    workers that turn up after it: a shutdown overlapping an unserve gives the unserve's later join
    polls a hand-off (and an unserve during a shutdown gives the shutdown's a Stop), and a hot re-serve
    refused here (``ProfileOwnershipRetained``) has already marked any in-flight reattach handshake
    handed off."""
    from gateway.session_cron import unbind_owner
    from gateway.session_runtime_workers import join_authority_work, stop_authority_work
    timeout = TURN_SETTLE_SECONDS if timeout is None else timeout
    authority.retiring = True
    authority._stop_hands_off = hand_off
    if getattr(authority.runner, 'session_ticket_store', None) is not None:
        _publish_served_set(authority.runner)  # discovery and tickets stop naming it now
    stop_authority_work(authority)
    from gateway.session_llm_oneshot import stop as stop_oneshots
    stop_oneshots(authority)
    service = getattr(authority, 'hosted_room_service', None)
    rooms = None if service is None else asyncio.ensure_future(asyncio.to_thread(service.stop, timeout=timeout))
    try:
        await join_authority_work(authority, timeout)
        workers_stopped = True
    except TimeoutError:
        logger.error('Profile %s workers did not stop; ownership retained', authority.profile_id)
        workers_stopped = False
    rooms_stopped = rooms is None or await rooms is not False
    if not rooms_stopped:
        logger.error('Profile %s hosted rooms did not stop; ownership retained', authority.profile_id)
    if not (workers_stopped and rooms_stopped):
        return False
    # Lost-turn notices are sent beside recovery: let them finish (bounded) while the adapters are up.
    from gateway.session_unattended_unknown import drain_lost_turn_notices
    await drain_lost_turn_notices(authority)
    # Idle drains and receipt watchers wait on admissions this profile will no longer run.
    rest = _authority_tasks(authority)
    for task in rest:
        task.cancel()
    if rest:
        await asyncio.gather(*rest, return_exceptions=True)
    unbind_owner(authority)
    # Ownership is released next; until a successor bumps the epoch, A's epoch still fences its
    # writes as current, so a stale connection to A must find it retired instead.
    authority.retired = True
    # No drain is left to answer an observer (a session_busy pause keeps API/webhook/Bot ones
    # waiting): release them all. Their rows stay queued for the next owner, so nothing is resent.
    from persistence.core.errors import AuthorityRefusal
    authority.native_waiters.clear()
    authority.admission_raw.clear()  # the rows stay queued for the successor, which never had them
    for waiter in authority.waiters.values():
        if not waiter.done():
            waiter.set_exception(AuthorityRefusal('runtime_draining'))
    authority.waiters.clear()
    # Nothing outside may keep the retired owner: its grace timers would do nothing, for minutes.
    from gateway.session_controls import release_siblings_of
    from gateway.session_viewer_close import cancel_orphan_close
    for session_id in list(getattr(authority, 'orphan_closes', ())):
        cancel_orphan_close(authority, session_id)
    release_siblings_of(authority)
    reference, authority.store_reference = getattr(authority, 'store_reference', None), None
    if reference is not None:
        reference.close()
    return True


class ProfileOwnershipRetained(RuntimeError):
    """A retired attempt's writer is still live: the profile keeps its reservation and authority."""


async def serve_profile_runtime(runner, name, home):
    """Hot-serve one reserved profile's runtime: build its authority, recover its durable state and
    publish it in the descriptor/ticket store — the steps boot performs per secondary. Raises when
    the profile's store is unusable; the caller parks it (and releases the reservation). Its
    queued native rows are recovered once its adapters connect (``recover_served_native_rows``)."""
    from gateway.session_authorities import owner_scope
    from gateway.session_hosted_service import _ensure_hosted_service, start_ready_hosted_services
    from gateway.session_local_startup import recover_local_sessions_async
    from gateway.platforms.webhook_ingress import recover_webhook_finalizations
    home = await asyncio.to_thread(Path(home).resolve)
    registry = runner.session_authorities
    existing = registry.for_home(home)
    if existing is not None and getattr(existing, 'retiring', False):
        # An earlier failed attempt kept this authority because its writer outlived Stop. It refuses
        # every admission, so serving it would start adapters on a dead profile: finish its
        # retirement without waiting, or refuse (the caller parks and keeps the reservation).
        if not await _retire_profile_authority(existing, timeout=0, hand_off=True):
            raise ProfileOwnershipRetained(f'an earlier serve of {home} is still stopping')
        registry.remove(home)
    elif existing is not None:
        return existing
    authority = await _build_profile_authority(runner, name, home, register=False)
    try:
        with owner_scope(authority):
            _drop_retired_local_adapter(authority)
            await recover_bot_mailbox(authority)
            await recover_local_sessions_async(authority, schedule=True)
            await recover_webhook_finalizations(authority)
            _recover_published_api_turns(runner, authority)
        if getattr(runner, 'session_control_server', None) is not None:
            await _ensure_hosted_service(runner, authority)
    except BaseException as exc:
        await _withdraw_failed_serve(registry, home, authority)
        if is_lasting_damage(exc):
            raise _DamagedStore(home, exc) from exc
        raise
    _publish_served_set(runner)
    try:
        # After publication: a resume starts only for a profile the ticket store already names.
        _start_detached_resumes(runner, authority)
    except BaseException:
        await _withdraw_failed_serve(registry, home, authority)
        raise
    start_ready_hosted_services(runner)
    return authority


async def _withdraw_failed_serve(registry, home, authority):
    if await _retire_profile_authority(authority):
        registry.remove(home)


def _drop_retired_local_adapter(authority):
    """A LOCAL adapter still bound to this profile's previous authority, once that authority fully
    retired, gives way to *authority*'s own: restore and create otherwise refuse every local session
    of the served profile as ``runtime_draining``. A retained writer never gets here (the serve is
    refused while the previous authority is still retiring)."""
    from gateway.config import Platform
    from gateway.session_local_recovery import local_adapter_map
    adapters = local_adapter_map(authority)
    previous = getattr(adapters.get(Platform.LOCAL), 'authority', None)
    if previous is not None and previous is not authority and getattr(previous, 'retired', False):
        del adapters[Platform.LOCAL]


def _recover_published_api_turns(runner, authority):
    """Boot recovers queued API turns when the launch API adapter is published
    (``recover_api_turns``); a profile served after that runs the same pass on its own store."""
    from gateway.room_link_listener import api_adapters
    for api in api_adapters(runner)[:1]:
        from gateway.session_api_turn import recover_authority_api_turns
        recover_authority_api_turns(api, authority)


async def recover_served_native_rows(runner):
    """Boot's native-row recovery once hot-served profiles' adapters connected (boot runs it after
    every adapter connects), in every serving ledger: a ``bot_profile`` route runs a bot's messages
    on another profile, so the new bots can carry rows queued in any ledger. A session already
    draining keeps its one drain. A store that cannot answer leaves its rows queued for the next
    start and never stops the other ledgers or the reconcile."""
    if getattr(runner, 'session_authorities', None) is None:
        return
    from gateway.session_authorities import serving_authorities
    for authority in serving_authorities(runner):
        try:
            await recover_profile_native_sessions(runner, authority)
        except Exception:  # health: allow BLE001 -- logged; the rows stay queued for the next start
            logger.error('Native session recovery failed for %s', authority.profile_id, exc_info=True)


async def unserve_profile_runtime(runner, home):
    """Retire one profile's authority (deleted while running) and shrink the published set.
    False when one of its turns outlived the Stop deadline (keep the reservation); True otherwise,
    including for a profile this process never served."""
    home = await asyncio.to_thread(Path(home).resolve)
    registry = runner.session_authorities
    authority = registry.for_home(home)
    if authority is None:
        return True
    retired = await _retire_profile_authority(authority)
    if not retired:
        return False
    registry.remove(home)
    _publish_served_set(runner)
    return retired


def _authorities(runner):
    from gateway.session_authorities import all_authorities
    return all_authorities(runner)


async def recover_bot_mailbox(authority):
    """Owner-startup Bot Chat recovery, skipped when this token cannot use the mailbox dir.

    An elevated install/update can leave ``runtime/bot_live_delivery`` owned by Administrators with
    no entry for the user (#139485, #138872): the gateway cannot even open its ``.lock``. Bot Chat
    deliveries pause (``_locked`` already logged the dir, its owner and the remedy); every other
    client keeps working instead of the whole gateway refusing to start. Any other failure still
    aborts startup."""
    from gateway.session_bot import recover_bot_deliveries
    from bots.live_delivery import MailboxUnusable
    try:
        await recover_bot_deliveries(authority)
    except MailboxUnusable as exc:
        from gateway.session_persistence import authority_persistence
        from persistence_assembly import store_location
        store = authority_persistence(authority)
        logger.warning('Bot Chat recovery skipped for %s: %s',
                       store_location(store.scope) if store is not None else authority.profile_id, exc)


async def _recover_profile_bot_mailbox(runner, authority):
    """Startup Bot Chat recovery of one served profile. A secondary whose durable leftovers cannot
    be recovered is parked like one whose store cannot be opened (retired, unreserved, named under
    ``parked_profiles``): under multiplex it would otherwise take every other profile down with it,
    on every restart (#140018). The launch profile's failure still aborts the start."""
    from gateway.session_authorities import owner_scope
    try:
        with owner_scope(authority):
            await recover_bot_mailbox(authority)
    except Exception as exc:
        registry = getattr(runner, 'session_authorities', None)
        name = None if registry is None else registry.profile_name(authority)
        if name is None:
            raise  # the launch profile's store is the process's own; nothing to park it behind
        logger.error("[MULTIPLEX] Profile '%s' not served: startup recovery failed: %s", name, exc,
                     exc_info=True)
        home = await asyncio.to_thread(Path(authority.profile_id).resolve)
        if not await _retire_profile_authority(authority):
            # A writer outlived Stop: the lock and the retiring authority stay for shutdown to
            # settle, but the profile leaves the served set, so later boot never starts it.
            _withdraw_profile_home(runner, home)
            park_profile(runner, name, f'startup recovery failed; ownership retained (a control-socket rescan, '
                                       f'`hermes -p {name} gateway run`, serves it once its writer stops): {exc}')
            return
        registry.remove(home)
        _publish_served_set(runner)
        if is_lasting_damage(exc):
            _park_reserved_profile(runner, name, home, _DamagedStore(home, exc))
            return
        release_profile_home(runner, home)
        park_profile(runner, name, f'startup recovery failed (a control-socket rescan, '
                                   f'`hermes -p {name} gateway run`, serves it again): {exc}')


async def recover_gateway_native_sessions(runner):
    """Recover against the published routing index and currently connected adapters.

    Stored envelopes are input, not authority to create a route or reconnect a
    transport. The authority preflights every queued sender before any claim.
    A served profile's damaged store never stops the others (``contain_damage``).
    """
    from gateway.session_authorities import contain_damage, owner_scope, serving_authorities
    from persistence.core.errors import CorruptStoreError
    authorities = serving_authorities(runner)
    if not authorities:
        return {}
    from gateway.session_hosted_service import _ensure_hosted_service, ensure_hosted_service
    try:
        await ensure_hosted_service(runner)
    except CorruptStoreError:  # it stops at the damaged one: prepare the others too
        for authority in authorities:
            with contain_damage(authority, 'Group Chats for every profile'):
                await _ensure_hosted_service(runner, authority)
    from gateway.session_local_startup import recover_local_sessions_async
    from gateway.platforms.webhook_ingress import recover_webhook_finalizations
    results = {}
    for authority in authorities:
        with contain_damage(authority, 'its queued work'):
            with owner_scope(authority):
                await recover_local_sessions_async(authority, schedule=True)
                await recover_webhook_finalizations(authority)
            results.update(await recover_profile_native_sessions(runner, authority))
    return results


def _native_recovery_bindings(runner, authority, only=None):
    """An authority's queued rows and the live routes that can carry them (*only*: those of one adapter).

    A store read per profile: the admission scan, the route list, one lineage walk per route
    (``logical_owner``) and the newest native admission that names the route's verified receiving
    bot (``recovered_native_source``). It runs in a worker thread -- a large or slow profile store
    must not park the loop past the startup watchdog, whose exit 75 restarts into the same pass
    (#148023). Only reads happen here; the sources it restores are fresh copies, and the adapter
    egress caches are primed on the loop (``_prime_recovered_egress``).
    """
    from gateway.session_authorities import owner_scope
    from gateway.session_native_recovery_routes import recovered_native_source
    from gateway.session_persistence import authority_persistence
    from persistence.core.errors import StoreUnavailable
    with owner_scope(authority):
        if (store := authority_persistence(authority)) is None:
            raise StoreUnavailable(f'no storage handle for {authority.profile_id}')
        pending = store.admissions.pending_targets(statuses=frozenset({'queued', 'unknown'}))
        bindings = [(owner, origin, runner._adapter_for_source(origin))
                    for entry in runner.session_store.list_sessions() if entry.origin is not None
                    for owner in [authority.logical_owner(entry.session_id)] if owner in pending
                    for origin in [recovered_native_source(runner, authority, entry, owner)]]
    if only is not None:
        mine = {owner for owner, _, adapter in bindings if adapter is only}
        pending, bindings = pending & mine, [binding for binding in bindings if binding[0] in mine]
    return pending, bindings


def _prime_recovered_egress(bindings):
    """Warm a Relay's per-chat egress routing for every session recovery may run. Those caches fill
    only on live inbound, so after a restart a recovered turn's reply would leave without the
    scope/user discriminators the connector requires (or on the primary's platform) and be declined.
    Adapter state: called on the owner loop, never from the binding worker."""
    from gateway.platforms.event import MessageEvent
    for _sid, origin, adapter in bindings:
        prime = getattr(adapter, 'prime_routing_cache', None)
        if callable(prime):
            # Verified provenance restores the relay marker too, but no live inbound warmed this chat.
            prime(MessageEvent(text='', source=origin))


async def recover_profile_native_sessions(runner, authority, only=None):
    """Bind one authority's queued native rows to the adapters connected now, or to *only* one of them."""
    from gateway.session_authorities import owner_scope
    pending, bindings = await asyncio.to_thread(_native_recovery_bindings, runner, authority, only)
    from gateway.session_detached import recover_detached_sessions
    # Recovery still performs per-session validation reads; egress priming, live-session
    # publication and task creation stay on the owner loop, under the same scope as the scan.
    with owner_scope(authority):
        _prime_recovered_egress(bindings)
        outcome = await authority.recover_native_sessions(bindings)
        outcome.update(dict.fromkeys(recover_detached_sessions(authority, pending - set(outcome)), 'detached'))
    for sid, verdict in outcome.items():
        logger.info('Native session startup recovery %s (%s): %s', sid, authority.profile_id, verdict)
    return outcome


def _start_detached_resumes(runner, authority):
    if not getattr(authority, 'detached_resume_slots', None) and not getattr(authority, 'detached_hold_slots', None):
        return
    from gateway.session_authorities import owner_scope
    from gateway.session_detached_workers import schedule_unverified_checks, start_reserved_resume_slots
    if (runner.session_runtime_descriptor['state'] == 'ready'
            and runner._running and not runner._draining
            and not runner.session_api.task.done() and not authority.retiring
            and any(candidate is authority for candidate in _authorities(runner))
            and authority.profile_id in runner.session_ticket_store.profile_ids):
        with owner_scope(authority):
            if getattr(authority, 'detached_resume_slots', None):
                start_reserved_resume_slots(authority)
            if getattr(authority, 'detached_hold_slots', None):
                schedule_unverified_checks(authority)


SESSION_CAPABILITIES = ('session-authority-v1', 'durable-admission-v1', 'event-replay-v1')


def publish_gateway_runtime_ready(runner):
    descriptor = runner.session_runtime_descriptor
    if runner.session_api.task.done() or not runner._running or runner._draining:
        raise RuntimeError('gateway stopped before session API readiness')
    descriptor.update(state='ready', capabilities=list(SESSION_CAPABILITIES))
    from gateway.session_hosted_service import start_ready_hosted_services
    start_ready_hosted_services(runner)
    for authority in _authorities(runner):
        _start_detached_resumes(runner, authority)


async def wait_gateway_runtime(runner):
    """A vanished interactive listener is fatal, not a healthy headless runtime."""
    shutdown = asyncio.create_task(runner.wait_for_shutdown())
    listener = runner.session_api.task
    try:
        done, _ = await asyncio.wait({shutdown, listener}, return_when=asyncio.FIRST_COMPLETED)
        if listener in done and not runner._draining:
            runner.session_runtime_descriptor.update(state='failed', capabilities=[])
            error = None if listener.cancelled() else listener.exception()
            raise RuntimeError('gateway session API stopped unexpectedly') from error
        await shutdown
    finally:
        if not shutdown.done():
            shutdown.cancel()
        await asyncio.gather(shutdown, return_exceptions=True)


# Shared bound for the drain's concurrent inbound stops (all adapters, all profiles).
INBOUND_STOP_SECONDS = 10.0


async def _stop_adapters_inbound(runner):
    adapters = [adapter for group in (runner.adapters, *getattr(runner, '_profile_adapters', {}).values())
                for adapter in list(group.values()) if getattr(adapter, 'stop_inbound', None) is not None]
    if not adapters:
        return
    tasks = {asyncio.ensure_future(adapter.stop_inbound()): adapter for adapter in adapters}
    done, pending = await asyncio.wait(tasks, timeout=INBOUND_STOP_SECONDS)
    for task in done:
        if not task.cancelled() and task.exception() is not None:
            logger.warning('stop_inbound(%s) failed during drain', tasks[task].name, exc_info=task.exception())
    for task in pending:
        task.cancel()  # the adapter's disconnect retries the stop
        logger.warning('stop_inbound(%s) missed %.0fs during drain', tasks[task].name, INBOUND_STOP_SECONDS)
    if pending:
        await asyncio.wait(pending, timeout=1.0)


async def drain_gateway_runtime(runner):
    """Withdraw admission before any await; close sockets before DB teardown."""
    descriptor = getattr(runner, 'session_runtime_descriptor', None)
    if descriptor is None:
        return
    runner._draining = True
    descriptor.update(state='draining', capabilities=[])
    from gateway.drain_control import RESTART_WAIT_REASON
    if descriptor.get('drain_reason') == RESTART_WAIT_REASON:
        del descriptor['drain_reason']  # stopping now: no client attaches to answer anymore
    from gateway.session_hosted_service import stop_hosted_service
    await stop_hosted_service(runner)
    # Stop fetching (long-poll / socket) BEFORE withdrawing the handlers: an update a fetcher acks
    # after the withdrawal is dropped and never redelivered (#143122); one never fetched stays on
    # the platform for the next boot. Egress stays up for admitted work; the disconnect retries a
    # failed stop. Only fetching adapters implement the seam; they stop together under one bound so
    # a wedged fetcher cannot eat the leash the turn settle needs.
    await _stop_adapters_inbound(runner)
    # Withdraw the public ingress callback without disconnecting egress needed
    # by already admitted work. Base adapters refuse before stamping acceptance.
    for adapter in runner.adapters.values():
        adapter.set_message_handler(None)
    for adapters in getattr(runner, '_profile_adapters', {}).values():
        for adapter in adapters.values():
            adapter.set_message_handler(None)


async def settle_gateway_runtime(runner, budget=None, reason=None):
    """Keep authority tasks alive until their last durable settlement write, within a bound.

    A managed turn still running here gets its Stop first (its worker acknowledges or is
    terminated, and the admission settles interrupted or ``unknown``; a ``gateway.detached_workers``
    worker is handed off instead); a task that still misses
    TURN_SETTLE_SECONDS (clamped to ``budget``, what the stop's watchdog leash has left, minus
    STOP_TAIL_RESERVE_SECONDS) is logged and left running for recovery. The stop sequence continues:
    the executor quiesce skips the DB close while a writer is live, and process exit releases
    the ownership lock, so raising here would only skip teardown until the watchdog forces the exit."""
    authorities = _authorities(runner)
    stop_managed_turns(runner, reason)
    from gateway.session_llm_oneshot import stop as stop_oneshots
    for authority in authorities:
        stop_oneshots(authority)  # an answer is no durable settlement: never waited for
    tasks = [task for authority in authorities for task in _authority_tasks(authority)]
    wait = TURN_SETTLE_SECONDS if budget is None else max(0.0, min(TURN_SETTLE_SECONDS,
                                                                   budget - STOP_TAIL_RESERVE_SECONDS))
    deadline = asyncio.get_running_loop().time() + wait
    if tasks:
        done, pending = await asyncio.wait(tasks, timeout=wait) if wait > 0 else (set(), set(tasks))
        for task in done:
            if not task.cancelled():
                task.exception()
        if pending:
            logger.warning('%d authority task(s) did not settle within %.0fs; left for recovery',
                           len(pending), wait)
    from gateway.session_runtime_workers import join_authority_work
    for authority in authorities:
        try:
            await join_authority_work(authority, max(0.0, deadline - asyncio.get_running_loop().time()))
        except TimeoutError:
            logger.warning('Profile %s still has live writers at shutdown; its admissions stay for recovery',
                           getattr(authority, 'profile_id', '?'))
    # Lost-turn notices go out before the adapters are torn down, within what the budget has left.
    from gateway.session_unattended_unknown import NOTICE_SHUTDOWN_GRACE_S, drain_lost_turn_notices
    grace = max(0.0, min(NOTICE_SHUTDOWN_GRACE_S, deadline - asyncio.get_running_loop().time()))
    await asyncio.gather(*(drain_lost_turn_notices(authority, grace) for authority in authorities))
    # Work settled above. ACP has no per-session destroy,
    # so the stop is the end of every ACP session nobody is viewing (#118216).
    for authority in _authorities(runner):
        try:
            from gateway.session_acp_lifecycle import end_idle_acp_sessions
            # Off the event loop: every end is a state.db read and write, and the stop's remaining
            # phases (and every other socket) would wait on the loop meanwhile.
            await asyncio.to_thread(end_idle_acp_sessions, authority)
        except Exception:
            # Best-effort bookkeeping: a store that cannot answer, or a module that no longer imports
            # (its tree replaced under this process), must not abort the stop sequence.
            import logging
            logging.getLogger(__name__).warning('ACP sessions of %s not ended at shutdown',
                                                getattr(authority, 'profile_id', '?'), exc_info=True)
    from gateway.run_api import stop_gateway_api
    store = getattr(runner, 'session_ticket_store', None)
    if store is not None:
        store.revoke()
    handle = getattr(runner, 'session_api', None)
    if handle is not None:
        await stop_gateway_api(handle)
