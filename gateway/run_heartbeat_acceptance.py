"""Accounting at completion of an exact heartbeat admission attempt.

Execution means entering the gateway's agent runner after turn preparation,
not reserving an adapter slot, successful model completion, or outbound delivery.
The done callback retains the watch's profile ContextVars and manager claim.
"""
import asyncio
import logging

logger = logging.getLogger("gateway.run")


async def resolve_heartbeat_owner(runner, event, entry):
    """Keep normal reset/topic resolution, then admit only the original lineage."""
    expected = getattr(event, "_heartbeat_session_id", None)
    if not expected:
        return True
    resolved = entry.session_id
    if resolved != expected:
        def compression_tip():
            from persistence.core.errors import StoreUnavailable
            if (store := runner.session_store._persistence_for_key(entry.session_key)) is None:
                raise StoreUnavailable(f"no storage handle for {entry.session_key}")
            return store.lineage.tip(expected)

        tip = await runner._run_in_executor_with_context(compression_tip)
        if tip != resolved:
            return False
    # Keep a value, not the mutable routing entry: preparation and hooks can yield
    # to /new or /stop before the agent runner starts.
    event._heartbeat_resolved_session_id = resolved
    return heartbeat_owner_is_current(runner, event, entry.session_key)


def heartbeat_owner_is_current(runner, event, session_key):
    expected = getattr(event, "_heartbeat_resolved_session_id", None)
    if not expected:
        return True
    current = runner.session_store.lookup_by_session_key(session_key)
    return current is not None and not current.suspended and current.session_id == expected


def settle_heartbeat_attempt(event, manager):
    if not getattr(event, "_heartbeat_execution_started", False):
        try:
            manager.abandon_fire()
        except Exception:
            logger.warning("Failed to refund unexecuted heartbeat", exc_info=True)


async def _finish_after_cancellation(task):
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            continue  # repeated shutdown cancellations must not orphan the write
    return task.result()


async def refund_heartbeat_off_loop(runner, manager):
    """Finish a started refund before propagating cancellation to the caller."""
    refund = asyncio.create_task(runner._run_in_executor_with_context(manager.abandon_fire))
    try:
        return await asyncio.shield(refund)
    except asyncio.CancelledError:
        try:
            await _finish_after_cancellation(refund)
        except Exception:
            logger.warning("Failed to refund a cancelled heartbeat", exc_info=True)
        raise


async def claim_heartbeat_off_loop(runner, manager):
    """A cancelled poll must wait for and refund a claim already running in a worker."""

    claim = asyncio.create_task(runner._run_in_executor_with_context(manager.due_prompt))
    try:
        return await asyncio.shield(claim)
    except asyncio.CancelledError:
        try:
            if await _finish_after_cancellation(claim):
                await refund_heartbeat_off_loop(runner, manager)
        except Exception:
            logger.warning("Failed to refund a cancelled heartbeat claim", exc_info=True)
        raise


def _route_has_no_committed_input(authority, source, route):
    """A messaging route whose chat has committed no human input yet (only slash commands, which
    are not admissions): an automation admission has no provenance to borrow there and is refused
    ``not_found``. A LOCAL or detached route needs none (it rides ``local_automation_v1``)."""
    from gateway.config import Platform
    from gateway.session_automation import wake_route_envelope
    from gateway.session_detached import detached_route_of, route_entry
    if source.platform == Platform.LOCAL or detached_route_of(source):
        return False
    entry = route_entry(authority, route)
    return entry is not None and wake_route_envelope(authority, entry) is None


async def admit_heartbeat(runner, adapter, source, session_id, route) -> bool:
    """Coalesce overdue ticks behind the canonical FIFO, not an adapter-local slot.

    ``False`` only when the route holds no committed human input yet
    (``_route_has_no_committed_input``): the authority cannot take the tick and the caller runs the
    tick through the adapter, as ``admit_route_wake``'s callers do for a /loop tick; that turn's
    admission commits the provenance every later tick borrows."""
    import json
    from gateway.platforms.event import MessageEvent
    from hermes_cli.heartbeat import HeartbeatManager
    from persistence.core.errors import StoreUnavailable

    from gateway.session_authorities import active_authority
    from gateway.session_persistence import authority_persistence
    authority = active_authority(runner)
    if authority is None:
        return True  # a profile this runtime no longer serves: nobody runs the tick
    if (store := authority_persistence(authority)) is None:
        raise StoreUnavailable(f"no storage handle for {authority.profile_id}")
    # Admissions live on the route's logical owner (the compression root), not its transcript tip;
    # a LOCAL route's heartbeat rides local_automation_v1.
    pending = store.admissions.list(session_id=authority.logical_owner(session_id))
    if any(row.payload.get('native_text_v1', {}).get('automation', {}).get('heartbeat')
           or row.payload.get('local_automation_v1', {}).get('heartbeat') for row in pending):
        return True
    manager = await runner._run_in_executor_with_context(HeartbeatManager, session_id)
    state = manager.state
    if state is None or not state.is_due():
        return True
    if _route_has_no_committed_input(authority, source, route):
        return False
    prompt = await claim_heartbeat_off_loop(runner, manager)
    if prompt is None:
        return True
    store = getattr(runner, "session_store", None)
    if store is not None and store.peek_session_id(route) != session_id:
        await refund_heartbeat_off_loop(runner, manager)
        return True
    state = manager.state
    identity = json.dumps(['heartbeat', session_id, state.created_at, state.fire_count], separators=(',', ':'))
    event = MessageEvent(text=prompt, source=source, internal=True, message_id=identity,
        metadata={'gateway_session_key': route, 'gateway_session_id': session_id})
    event._heartbeat_session_id = session_id
    try:
        await authority.admit_automation(adapter, event, identity)
    except BaseException:
        # Readiness is not a delivery attempt, and cancellation before commit is not ACK.
        if getattr(event, '_gateway_accepted', False) is not True:
            await refund_heartbeat_off_loop(runner, manager)
        raise
    return True
