"""Physical worker liveness and cooperative Stop across every served authority."""
import asyncio
from contextlib import nullcontext, suppress
import logging

from gateway.session_authorities import all_authorities

logger = logging.getLogger(__name__)

WORK_COUNT_PUBLISH_S = 0.25


def cancel_turn_warmup(runner):
    """First input ends speculation for the whole gateway, even if admission later fails."""
    with suppress(AttributeError):  # Standalone adapters may have no gateway runner.
        runner._turn_warmup_cancelled = True


def executing_sessions(authority):
    """The sessions whose turn is running, as (session_id, live, generation).

    ★ ★ ★ A session whose CONVERSATION IS OVER is not live work (#171456). A turn claimed and
      lost inside one epoch keeps its execution stamp forever: the stamp clears when execution
      returns, but a gateway that died mid-turn never got there. The leaked stamp then named a
      dead session as in-flight work on every drain report, so a NORMAL restart waited for it
      indefinitely (a forced restart was the only way out).

    ★ The end REASON decides, not the mere fact of an end (never-patch-predicates):
      - a row ended for a DELIBERATE BOUNDARY (a reset, a daily rotation) ends the conversation
        itself: nothing can continue that turn, so its stamp is stale by construction.
      - a row ended for an ACCIDENTAL reason (agent_close, ws_orphan_reap) leaves the
        conversation resumable — the lane's next message reopens it, so its turn may still be
        the one running.
      - a COMPRESSION root is ended too, and it is the lineage root every turn's admission binds
        to ("compression advances the physical transcript, never the admission identity"), so its
        turn IS live work.

    ★ ★ This predicate feeds ONLY the drain report, the restart wait and ``restart_when_idle`` —
      the leak's whole blast radius. It touches no mount, no picker and no turn migration.
    """
    over = _conversations_over(authority)
    for sid, live in getattr(authority, 'sessions', {}).items():
        execution = getattr(getattr(live, 'event_stream', None), 'execution', None) or {}
        task = live.task
        if execution.get('execution_generation') is not None and task is not None and not task.done():
            if sid in over:
                continue  # the conversation is over: this stamp can never be finished
            yield sid, live, execution['execution_generation']


def _conversations_over(authority):
    """The session ids whose conversation is over (a deliberate boundary end).

    ★ The store's single source of the end-reason taxonomy
    (``BOUNDARY_END_REASONS``) decides — shared with the storage fence
    (persistence/sqlite/authority/_admission_store.recover_session_inputs) and with
    ``hermes sessions release``, so the three cannot drift apart.

    ★ A store that cannot be read leaves the set empty: this predicate then reports what it
    always did, and a leak is fixed by the storage fence instead.
    """
    try:
        from gateway.session_persistence import authority_persistence
        from persistence.conversation.sessions import BOUNDARY_END_REASONS
        store = authority_persistence(authority)
    except Exception:
        logger.debug('Reading the ended sessions of %s failed',
                     getattr(authority, 'profile_id', '?'), exc_info=True)
        return frozenset()
    over = set()
    for sid in getattr(authority, 'sessions', {}):
        try:
            row = store.sessions.get(sid)
        except Exception:
            continue
        if row is not None and row.ended_at is not None and row.end_reason in BOUNDARY_END_REASONS:
            over.add(sid)
    return frozenset(over)


def uncounted_runtime_work(runner):
    """Count claims absent from the ordinary agent map, including pre-bootstrap managed turns."""
    running = getattr(runner, '_running_agents', {})
    authorities = all_authorities(runner)
    managed = sum(not worker.closed.is_set() for authority in authorities
                  for worker in getattr(authority, '_managed_workers', {}).values())
    return (managed + sum(live.route not in running and sid not in getattr(authority, '_managed_workers', {})
                for authority in authorities for sid, live, _ in executing_sessions(authority))
            + sum(len(mutation_tasks(authority)) + len(side_agents(authority)) for authority in authorities))


def _authority_profile_name(runner, authority) -> str | None:
    """Resolve *authority*'s served profile name without assuming the launch home is ``default``."""
    registry = getattr(runner, 'session_authorities', None)
    profile_fn = getattr(registry, 'profile_name', None)
    if callable(profile_fn):
        with suppress(Exception):
            name = profile_fn(authority)
            if name:
                return name
    home = getattr(authority, 'profile_id', None) or getattr(authority, 'home', None)
    if home:
        with suppress(Exception):
            from pathlib import Path
            from hermes_constants import get_default_hermes_root
            resolved = Path(str(home)).resolve()
            root = get_default_hermes_root(home=resolved).resolve()
            if resolved == root:
                return 'default'
            if resolved.parent == root / 'profiles' and resolved.name:
                return resolved.name
    return None


def managed_worker_units(authority, *, profile: str | None = None):
    """One ``active_work`` entry per live managed worker of *authority*: its session and its own process."""
    sessions = getattr(authority, 'sessions', None) or {}
    out = []
    for sid, worker in list(getattr(authority, '_managed_workers', {}).items()):
        if worker.closed.is_set():
            continue
        unit = {'kind': 'managed', 'session': sid, 'pid': (worker.worker or (worker.process.pid,))[0]}
        if profile:
            unit['profile'] = profile
        live = sessions.get(sid)
        route = getattr(live, 'route', None)
        if route:
            unit['route'] = route
        out.append(unit)
    return out


def wedged_managed_turn_count(runner, timeout):
    """Live managed workers that sent no frame for ``timeout`` seconds and hold no open approval or
    clarify prompt (a human may answer it any time): the restart wait must not hold for them."""
    import time
    now = time.monotonic()
    return sum(1 for authority in all_authorities(runner)
               for sid, worker in list(getattr(authority, '_managed_workers', {}).items())
               if not worker.closed.is_set() and now - getattr(worker, 'last_frame_at', now) >= timeout
               and not _open_prompts(authority, sid))


def _open_prompts(authority, sid):
    live = getattr(authority, 'sessions', {}).get(sid)
    return bool(getattr(getattr(live, 'controls', None), 'remote_responders', None))


def annotate_waiting_prompts(runner, units):
    """Mark ``chat``/``managed``/``session`` active-work entries parked on an approval or clarify."""
    if not units:
        return units
    waiting_routes = set()
    waiting_sids = set()
    try:
        authorities = all_authorities(runner)
    except TypeError:
        authorities = []
    for authority in authorities:
        for sid, live in list(getattr(authority, 'sessions', {}).items()):
            controls = getattr(live, 'controls', None)
            waiting_fn = getattr(controls, 'waiting_kinds', None)
            if callable(waiting_fn) and waiting_fn():
                waiting_sids.add(sid)
                route = getattr(live, 'route', None)
                if route:
                    waiting_routes.add(route)
    if not waiting_routes and not waiting_sids:
        return units
    for unit in units:
        if not isinstance(unit, dict):
            continue
        if unit.get('kind') in ('chat', 'managed', 'session'):
            session = unit.get('session')
            route = unit.get('route')
            if session in waiting_routes or session in waiting_sids or route in waiting_routes:
                unit['waiting_for_user'] = True
    return units


def uncounted_runtime_work_units(runner):
    """One ``active_work`` entry per unit ``uncounted_runtime_work`` counts, each naming the real
    unit: a managed worker's session and process, an executing session's id and route, a tracked
    mutation task, a side agent (/bg, /btw) thread."""
    import os
    running = getattr(runner, '_running_agents', {})
    units = []
    for authority in all_authorities(runner):
        profile = _authority_profile_name(runner, authority)
        units.extend(managed_worker_units(authority, profile=profile))
        workers = getattr(authority, '_managed_workers', {})
        units.extend({'kind': 'session', 'session': sid, 'route': live.route, 'pid': os.getpid(),
                      **({'profile': profile} if profile else {})}
                     for sid, live, _ in executing_sessions(authority)
                     if live.route not in running and sid not in workers)
        units.extend({'kind': 'mutation', 'task': task.get_name(), 'pid': os.getpid(),
                      **({'profile': profile} if profile else {})}
                     for task in mutation_tasks(authority))
        units.extend({'kind': 'side_agent', 'thread': thread.name, 'pid': os.getpid(),
                      **({'profile': profile} if profile else {})}
                     for thread, _ in side_agents(authority))
    return units


def side_agents(authority):
    """``(thread, holder)`` for each detached side agent (/bg, /btw, preview restart) whose thread
    has not unwound (``gateway/session_tui_side.py`` ``_spawn``). A stopped ``/btw`` whose fork
    is gone (``_SideQuestionStop.abandoned``) is no longer owner work."""
    from gateway.session_tui_side import _abandoned
    return [(thread, holder) for thread, holder in list(getattr(authority, '_side_agents', {}).items())
            if not _abandoned(holder)]


def interrupt_for_stop(authority, agent, message, tool_reason=None):
    """Hard-interrupt one agent for a profile/runtime stop. Its raise must not abort the stop of every
    other turn: it is logged once per agent until the stop join ends (the join re-polls until its
    deadline). Returns False when it raised."""
    from agent.interrupt_compat import request_hard_interrupt
    try:
        return request_hard_interrupt(agent, message, tool_reason=tool_reason)
    except Exception:
        failed = getattr(authority, '_stop_interrupt_failures', None)
        if failed is None:
            failed = authority._stop_interrupt_failures = {}
        if id(agent) not in failed:
            failed[id(agent)] = agent  # held until the join ends, so no other agent takes this id meanwhile
            logger.warning('Stop interrupt of %s raised; the stop continues', type(agent).__name__, exc_info=True)
        return False


def interrupt_side_agents(runner, reason):
    """Hard-interrupt every counted side agent's holder across served authorities (the stop
    drain waits for them, so its timed-out interrupt must reach them). Returns how many."""
    count = 0
    for authority in all_authorities(runner):
        for _, holder in side_agents(authority):
            if holder and holder[0] is not None:
                count += bool(interrupt_for_stop(authority, holder[0], reason, tool_reason='gateway shutdown'))
    return count


def publish_work_count(authority):
    """Re-publish the runner's in-flight count at once, for owner work that just started: a
    dashboard or lifecycle guard reading ``gateway_state.json`` must not see it idle."""
    persist = getattr(getattr(authority, 'runner', None), '_persist_active_agents', None)
    if persist is not None:
        persist()


def persist_work_count(authority, _task=None):
    """Re-publish the runner's in-flight count when owner work it counts (a drain, a tracked
    mutation, a mailbox operation) ends: the agent-slot release that last wrote
    ``gateway_state.json`` ran while that work was still live, so without this write the
    persisted count never returns to zero. Each publish recounts every mounted session and
    rewrites the file, and a boot's backlog of closes ends work several times per close
    (#160731): on the owner loop, an end within ``WORK_COUNT_PUBLISH_S`` of the publish this
    function made waits for one publish at the end of that window, so after an end the published
    count trails the live one by at most that long."""
    runner = getattr(authority, 'runner', None)
    persist = getattr(runner, '_persist_active_agents', None)
    if runner is None or persist is None:
        return
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        persist()
        return
    if getattr(runner, '_work_count_window', None) is loop:
        runner._work_count_changed = True
        return
    persist()

    def close_window():
        runner._work_count_window = None
        if runner.__dict__.pop('_work_count_changed', False):
            persist_work_count(authority)
    runner._work_count_window = loop
    loop.call_later(WORK_COUNT_PUBLISH_S, close_window)


def mutation_tasks(authority):
    tasks = {*getattr(authority, '_mutation_tasks', ()), *getattr(authority, '_bot_mailbox_operations', ())}
    return [task for task in tasks if not task.done()]


def track_mutation(authority, operation):
    tasks = getattr(authority, '_mutation_tasks', None)
    if tasks is None:
        tasks = authority._mutation_tasks = set()
    task = asyncio.create_task(operation)
    tasks.add(task)
    def finished(done):
        tasks.discard(done)
        if not done.cancelled():
            done.exception()  # the observer may already have disconnected
        persist_work_count(authority)
    task.add_done_callback(finished)
    return task


async def tracked_write(authority, write, then=None, *, ordered=False, after=None, refused=None, runner=None):
    """Run a synchronous ledger write (``write()``) in a worker thread, off the owner loop.

    A held SQLite writer (``_WRITE_PATIENCE_S``) must not freeze every session, timer, socket,
    Stop and approval. The write and its loop-side follow-up (``then(result)``, sync or a
    coroutine: publication, scheduling, the claim's execution stamp) are one task tracked like ``track_mutation``, so
    retirement joins it, and shielded, so a cancelled caller cannot separate a commit from it.
    ``ordered`` writes (admissions) commit in call order, as they did on the loop: worker threads
    alone would let a later input take an earlier FIFO position.

    ``after(result)`` (an admission's drain scheduling) runs in the CALLER's own step once the
    write returns, as it did when admission was synchronous: the caller registers its delivery
    waiter before any drain it scheduled can claim, settle or pause that admission. A caller
    cancelled while the commit is in flight hands ``after`` to the commit's completion instead,
    so a committed row is never stranded without a drain. ``refused(exc)`` (sync or a coroutine)
    runs in the same tracked task when the write raises, so a cancelled caller still runs it."""
    if ordered:  # Includes direct ledger admissions without a SessionAuthority.submit call.
        cancel_turn_warmup(getattr(authority, 'runner', None))
    order = getattr(authority, '_ordered_writes', None)
    if ordered and order is None:
        order = authority._ordered_writes = asyncio.Lock()

    hop = asyncio.to_thread if runner is None else runner

    async def run():
        try:
            if ordered:
                async with order:
                    result = await hop(write)
            else:
                result = await hop(write)
        except Exception as exc:  # health: allow BLE001 -- not swallowed: re-raised after the hook
            if refused is not None and asyncio.iscoroutine(handled := refused(exc)):
                await handled
            raise
        if then is None:
            return result
        followed = then(result)
        return await followed if asyncio.iscoroutine(followed) else followed
    task = track_mutation(authority, run())
    if after is None:
        return await asyncio.shield(task)
    try:
        result = await asyncio.shield(task)
    except asyncio.CancelledError:
        def late(done):
            if not done.cancelled() and done.exception() is None:
                after(done.result())
        task.add_done_callback(late)
        raise
    after(result)
    return result


def start_turn_worker(runner, worker, agent_holder, run_sync):
    authority = track_turn_worker(runner, worker, agent_holder)
    worker.executor_task = asyncio.ensure_future(runner._run_in_executor_with_context(run_sync))
    if authority is not None:
        # Normal settlement releases the retained agent promptly. A cancelled asyncio waiter is
        # not physical completion; leave that entry until worker_done proves the thread exited.
        worker.executor_task.add_done_callback(lambda _: list(physical_workers(authority)))


def track_turn_worker(runner, worker, agent_holder):
    from gateway.session_authorities import active_authority
    authority = active_authority(runner)
    if authority is not None:
        workers = getattr(authority, '_turn_workers', None)
        if workers is None:
            workers = authority._turn_workers = {}
        list(physical_workers(authority))
        workers[id(worker)] = (worker, agent_holder)
    return authority


def physical_workers(authority):
    workers = getattr(authority, '_turn_workers', {})
    for key, (worker, holder) in list(workers.items()):
        if worker.worker_done.is_set():
            del workers[key]
        else:
            yield worker, holder


def track_owner_thread(authority, thread):
    """*thread* (not yet started) does this profile's store work outside any turn: retirement waits
    for it (``join_authority_work``) before the store and the reservation are released."""
    threads = getattr(authority, '_owner_threads', None)
    if threads is None:
        threads = authority._owner_threads = []
    threads[:] = [*owner_threads(authority), thread]


def untrack_owner_thread(authority, thread):
    """Drop *thread* from the owner threads (one that never started)."""
    threads = getattr(authority, '_owner_threads', [])
    if thread in threads:
        threads.remove(thread)


def owner_threads(authority):
    """The tracked owner threads that have not finished (one not yet started counts as running)."""
    return [thread for thread in getattr(authority, '_owner_threads', ())
            if thread.is_alive() or thread.ident is None]


def stop_authority_work(authority):
    authority._stopping = True
    for live in list(getattr(authority, 'sessions', {}).values()):
        lock = getattr(getattr(live, 'event_stream', None), 'lock', None)
        with lock if lock is not None else nullcontext():
            timer = getattr(live, 'pending_retry_timer', None)
            if timer is not None:
                timer.cancel()
                live.pending_retry_timer = None
            live.pending_retry_scheduled = False
            live.pending_retry_dirty = False
            live.pending_retry_pending = False
            live.pending_retry_local_info = False
    from gateway.run_runtime import stop_authority_turns
    # Every join poll repeats it: a worker that turns up mid-join gets the mode ``_stop_hands_off``
    # holds at that poll (hand-off or Stop).
    stop_authority_turns(authority, in_process=True)
    for _, holder in [*physical_workers(authority), *side_agents(authority)]:
        if holder and holder[0] is not None:
            # Labelled like stop_authority_turns' interrupt: an unlabelled hard interrupt reads as the person's
            # Stop, which drops a leftover steer and ends the chat's open provider outage.
            interrupt_for_stop(authority, holder[0], 'Profile runtime is stopping', tool_reason='gateway shutdown')
    for cancel in getattr(authority, '_cron_cancellations', {}).values():
        cancel.set()


async def join_authority_work(authority, timeout):
    deadline = asyncio.get_running_loop().time() + timeout
    try:
        while True:
            stop_authority_work(authority)
            retry_tasks = [task for task in list(getattr(authority, '_pending_retry_tasks', ()))
                           if not task.done()]
            if (not list(physical_workers(authority)) and not list(executing_sessions(authority))
                    and not mutation_tasks(authority) and not side_agents(authority)
                    and not owner_threads(authority) and not retry_tasks):
                return
            if asyncio.get_running_loop().time() >= deadline:
                raise TimeoutError('Profile workers did not stop; ownership retained')
            await asyncio.sleep(.05)
    finally:
        # A retained (timed-out) authority must not keep the agents interrupt_for_stop logged alive.
        with suppress(AttributeError):
            del authority._stop_interrupt_failures
