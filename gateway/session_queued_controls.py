"""Steer, Edit and Send next of a still-queued admission: ``prompt.steer_queued`` /
``prompt.replace_queued`` / ``prompt.send_queued_next``.

The first two consume the queued row inside one owner write transaction, so it can never also run as its
own queued turn, and a retry replays the recorded outcome. Send next keeps the row and gives it the
priority an interrupting submit has (``intent='redirect'``): it runs next, alone, before the FIFO.

A steer is a TRANSFER to the running claim, not an outcome: the row goes queued -> terminal
``steering`` bound to the claim's generation, and settles with that claim (``steered`` once the claim
completes with the text delivered, ``interrupted`` otherwise; queued again in its own FIFO place when
the text never reached the claim's agent). The fence is ``authority.steer_transfers``, changed only
under the session's ``event_stream.lock`` (the lock the drain clears ``executing`` under): no storage
write ever waits under that lock, which loop-side receipts, attaches and publication take.
"""
import asyncio
import time
from dataclasses import asdict
from functools import partial

from gateway.session_contract import SessionRef
from gateway.session_operator import is_viewer_input
from gateway.session_persistence import authority_persistence
from gateway.session_worker_return import worker_returned
from persistence.authority.admissions import QueuedReplacement, steer_replayed, SteerTransfers
from persistence.authority.vocabulary import STEERING
from persistence.core.errors import AuthorityRefusal

# A steer carries plain text and its presentation only. Attachments, finite runs, classic-CLI turns,
# native envelopes and automation rows are whole turns: neither verb may drop what they carry.
_TEXT_ONLY = frozenset({'text', 'surface_v1', 'display_v1', 'local_operator_v1'})
# Sessions launched from an interactive local surface (classic CLI, TUI, Desktop, ACP editor): their
# plain-text rows are prompt.submit input, whose observers settle a ``steered``/``cancelled`` row.
# ``desktop`` is the label a Desktop chat migrated from main keeps (hermes_state_local_migration).
# cron, kanban, a2a and hosted-room (bot_room) producers read a saved result for every outcome they
# do not name, so a transfer or replacement would strand them: never offered, refused by name.
_INTERACTIVE_SOURCES = frozenset({'cli', 'tui', 'gui', 'desktop', 'acp'})
_UNREAD = object()


def handlers(connection):
    from gateway.session_detached_workers import recheck_held_turn
    from gateway.session_queue_hold import resume_queue
    return {'prompt.steer_queued': partial(steer_queued, connection),
            'prompt.recheck_detached_hold': partial(recheck_held_turn, connection),
            'prompt.replace_queued': partial(replace_queued, connection),
            'prompt.send_queued_next': partial(send_queued_next, connection),
            'prompt.resume_queue': partial(resume_queue, connection)}


def _interactive(authority, session_id):
    """The session's frozen launch source (a local session's row records it) names a local surface.
    One plain read per session, cached (``get_session`` flushes token counts, a write), done by the
    readers of ``read_then_lock`` outside the stream lock. Read into a local: a retirement may drop the
    cached entry meanwhile."""
    sources = authority.launch_sources
    source = sources.get(session_id, _UNREAD)
    if source is _UNREAD:
        found = authority_persistence(authority).sessions.list_row(session_id)
        if found is None:
            return False
        source = found.source
        if source == 'local':
            # The transcript stores a routing label; the immutable binding records the actual
            # launcher (e.g. gui). A local producer alone is not an interactive viewer.
            try:
                source = authority_persistence(authority).bindings.receipt(session_id).policy.get('source')
            except AuthorityRefusal:
                return False
        sources[session_id] = source
    return source in _INTERACTIVE_SOURCES


def queued_controls(authority, row):
    """The queued-row verbs this owner serves for ``row``: a client shows only these (an older owner
    lists none, so its clients show none)."""
    if row.get('status') != 'queued':
        return []
    # A viewer's own input can run next as the whole turn it is (attachments, quote, command); a
    # producer's row waits its place.
    controls = _text_controls(row.get('payload') or {}) + (['send_next'] if is_viewer_input(row) else [])
    return controls if controls and _interactive(authority, row['target_session_id']) else []


def read_launch_source(authority, session_id):
    """In an admission's worker, before its commit: cache what ``queued_controls`` asks of the session,
    so publishing the new row on the owner loop reads no storage."""
    _interactive(authority, session_id)


def _text_controls(payload):
    """``steer`` / ``replace`` for a payload that is plain text and its presentation."""
    text = payload.get('text')
    # Desktop sends its batch-clarification preference with plain input. Other per-turn
    # fields (model override, API text, author) must still travel as a whole turn.
    cli = payload.get('cli_turn_v1', {})
    if (set(payload) - _TEXT_ONLY - {'cli_turn_v1'}
            or cli not in ({}, {'clarify_batch': True}) or not isinstance(text, str) or not text.strip()
            or (payload.get('display_v1') or {}).get('kind') == 'hidden'):
        return []
    # A quoted row cannot be steered as plain text: the transfer carries no display metadata, so the
    # quote (and the reply header the eventual turn persists) would be dropped. Editing it preserves.
    # Slash commands execute as commands rather than plain model text, so they cannot be steered either.
    # Use MessageEvent.get_command() so ordinary messages starting with a Unix file path stay steerable.
    from gateway.platforms.event import MessageEvent
    if (payload.get('display_v1') or {}).get('reply_to') or MessageEvent(text=text).get_command() is not None:
        return ['replace']
    return ['steer', 'replace']


def pending_rows(authority, ref):
    """The pending rows a viewer is shown, plus each queued admission in transfer to the running
    claim: listed ``started`` and ``steering``, because it may still go back to its queue place, and a
    client must not retire an admission it no longer sees. Callers do NOT hold the stream lock:
    transfer IDs are snapshotted under a brief lock, then all storage reads run outside it."""
    from gateway.session_authority import admission_row
    pending = authority._pending_rows(ref)
    if any(row['status'] == 'unknown' for row in pending):
        from gateway.session_detached_workers import project_held_turns, read_hold_slots
        # Only unknown turns need this extra read. Sample holds BEFORE the final rows:
        # a concurrent promotion must show started, not a discardable unknown.
        holds = read_hold_slots(authority)
        pending = authority._pending_rows(ref)
        project_held_turns(holds, ref, pending)
    rows = {row['admission_id']: row for row in pending}
    live = authority.sessions.get(ref.session_id)
    if live is not None:
        with live.event_stream.lock:
            entry = authority.steer_transfers.get(ref.session_id)
            transfer_ids = tuple(entry[1]) if entry is not None else ()
    else:
        entry = authority.steer_transfers.get(ref.session_id)
        transfer_ids = tuple(entry[1]) if entry is not None else ()
    for admission_id in transfer_ids:
        row = authority_persistence(authority).admissions.get(admission_id=admission_id)
        if row is not None and row.status == 'terminal' and row.outcome == STEERING:
            rows[admission_id] = admission_row(row)
    from gateway.session_queue_hold import queue_order
    return sorted(rows.values(), key=queue_order)


def pending_receipts(authority, ref):
    """The session's pending admissions as receipts, no input text: what ``session.info`` reports so a
    read-only observer tells a queue waiting behind a turn lost across an owner restart (``unknown``,
    resolved only by the owner's ``prompt.resolve_unknown`` / ``/discard``) from one that is running,
    without attaching. The same rows the stream's ``session.info`` event publishes."""
    with authority.sessions[ref.session_id].event_stream.lock:
        return [asdict(authority._receipt(row)) for row in pending_rows(authority, ref)]


async def _queued(connection, ref, admission_id):
    from gateway.session_authority import admission_row
    receipt = await connection.authority.receipt(connection.actor, ref, admission_id)
    return receipt, admission_row(authority_persistence(connection.authority).admissions.get(admission_id=admission_id))


def steer_transfers(authority, session_id, generation) -> SteerTransfers | None:
    """``{admission_id: delivered}`` handed to this claim; the caller holds the stream lock. Read by
    the claim's settlement after its execution returned, when no transfer can still be delivered.
    The agent settles each one by its ticket (the admission id), never by its text: one no drain of
    the turn consumed (still buffered, or dropped unread) reads undelivered and goes back to its queue."""
    entry = authority.steer_transfers.get(session_id)
    if entry is None or entry[0] != generation:
        return None
    adopted_generation, agent = authority.adopted.get(session_id, (None, None))
    withdraw = getattr(agent, 'withdraw_steer', None) if adopted_generation == generation else None
    evidence = getattr(agent, 'steer_evidence', None) if callable(withdraw) else None
    transfers = {}
    for admission_id, delivered in entry[1].items():
        # Read before the withdrawal settles the ticket: a delivered transfer carries what it reached
        # (truthy, so the outcome is unchanged); the store keeps it for ``prompt.receipt``.
        reached = evidence(admission_id) if delivered and callable(evidence) else None
        if delivered and callable(withdraw) and withdraw(admission_id):
            entry[1][admission_id] = False
        elif reached:
            # The withdrawal dropped the agent's copy: a retried or fenced settlement after a rolled-back
            # write reads this one, never a bare True (``unknown``). ``publish_transfers`` drops the entry.
            entry[1][admission_id] = reached
        transfers[admission_id] = entry[1][admission_id] or False
    return transfers


def _register(authority, session_id, generation, admission_id):
    """``{admission_id: delivered}`` for the claim ``generation``."""
    entry = authority.steer_transfers.get(session_id)
    if entry is None or entry[0] != generation:
        entry = authority.steer_transfers[session_id] = (generation, {})
    entry[1].setdefault(admission_id, False)  # a concurrent duplicate never resets a delivery


def _unregister(authority, session_id, generation, admission_id):
    entry = authority.steer_transfers.get(session_id)
    if entry is not None and entry[0] == generation and entry[1].get(admission_id) is False:
        del entry[1][admission_id]


def _receiving_agent(authority, session_id, generation):
    """The agent the running claim adopted, while that claim still executes and has not returned
    (``_execution_returned``: its finished agent would carry the text into the next turn). None
    before adoption (a latched text would be dropped if construction then failed), once its worker
    returned (``worker_returned``: only delivery is left, the finished agent never reads it), once the
    claim failed or was cancelled (``executing`` cleared, no result: its settlement may already have
    read the transfers, stranding the row at ``steering``), and for a turn with no steer seam."""
    adopted_generation, agent = authority.adopted.get(session_id, (None, None))
    if (adopted_generation != generation
            or authority.executing.get(session_id) != generation
            or authority._execution_returned(SessionRef(authority.profile_id, session_id), generation)
            or worker_returned(authority, session_id, generation)
            or not callable(getattr(agent, 'steer', None))):
        return None
    return agent


def _deliver(authority, session_id, generation, agent, admission_id, text, yield_goal):
    """Hand the committed text to the claim's agent; the caller holds the stream lock. Returns
    ``(delivered, newly_delivered)``: False once the claim stopped executing (its settlement then
    decides the row) or its agent refused the text; ``newly_delivered`` is True only when this call
    transitions the transfer from undelivered to delivered."""
    entry = authority.steer_transfers.get(session_id)
    if (entry is None or entry[0] != generation or admission_id not in entry[1]
            or _receiving_agent(authority, session_id, generation) is not agent):
        return False, False
    if not entry[1][admission_id]:
        # Ticketed by its admission id: settlement withdraws exactly it if no drain of the turn consumed it.
        ticketed = callable(getattr(agent, 'withdraw_steer', None))
        kwargs = {'ticket': admission_id} if ticketed else {}
        redirect = getattr(agent, 'redirect', None) if yield_goal and ticketed else None
        delivered = bool((callable(redirect) and redirect(text, **kwargs)) or agent.steer(text, **kwargs))
        entry[1][admission_id] = delivered
        return delivered, delivered
    return True, False


def _deliver_and_notify(authority, ref, generation, agent, admission_id, text, connection, yield_goal) -> tuple[bool, bool]:
    """Deliver under ``live.event_stream.lock`` and notify the running turn on first delivery only."""
    delivered, newly_delivered = _deliver(authority, ref.session_id, generation, agent, admission_id, text, yield_goal)
    if newly_delivered and authority.executing.get(ref.session_id) == generation:
        from gateway.session_busy_controls import notify_person_joined
        notify_person_joined(authority, ref, connection)
    return delivered, newly_delivered


# The ``detail`` an exact steer retry is refused with once the turn that took it ended ``interrupted``:
# the reason stays ``admission_started`` (it never runs again) and the detail says what its delivery
# reached, the same evidence ``prompt.receipt`` answers as ``steer_evidence`` (EDGE-031).
_INTERRUPTED_STEER_DETAIL = {
    'consumed': 'a model response came back after it before the turn ended; it will not run again',
    'needs_confirmation': 'the turn ended before any model response to it; it will not run again, check what changed',
    'unknown': 'the turn ended and its delivery could not be confirmed; it will not run again, check what changed',
}


async def interrupted_steer_evidence(authority, receipt):
    """Delivery evidence for an interrupted steered admission, or ``None`` for any other row."""
    if (receipt.status, receipt.outcome) != ('terminal', 'interrupted'):
        return None
    return await asyncio.to_thread(
        authority_persistence(authority).admissions.steer_evidence,
        admission_id=receipt.admission_id,
    )


async def _started_refusal(authority, receipt) -> AuthorityRefusal:
    """``admission_started`` for a steer of an admission no longer queued; a delivered-then-interrupted
    transfer also names its delivery evidence (field ``admission_id``), every other row stays bare."""
    evidence = await interrupted_steer_evidence(authority, receipt)
    if evidence in _INTERRUPTED_STEER_DETAIL:
        return AuthorityRefusal('admission_started', field='admission_id',
                                detail=f'steer_evidence={evidence}: {_INTERRUPTED_STEER_DETAIL[evidence]}')
    return AuthorityRefusal('admission_started')


async def steer_queued(connection, ref, params):
    from gateway.session_control_actions import has_running_goal, pause_interrupted_goal
    interrupted_at = time.time()
    authority, admission_id = connection.authority, params['admission_id']
    authority.authorize(connection.actor, ref, 'session:control')
    receipt, row = await _queued(connection, ref, admission_id)
    # Read outside the stream lock, including recovery of a committed but undelivered transfer.
    yield_goal = await asyncio.to_thread(has_running_goal, authority, ref)
    if steer_replayed(row):
        if row['outcome'] == STEERING:
            # A transfer committed under an uncertain failure is still fenced to its claim: deliver it.
            fresh = False
            with authority.sessions[ref.session_id].event_stream.lock:
                agent = _receiving_agent(authority, ref.session_id, row['generation'])
                if agent is not None:
                    _, fresh = _deliver_and_notify(authority, ref, row['generation'], agent, admission_id,
                                                   row['payload']['text'], connection, yield_goal)
            if fresh:
                await pause_interrupted_goal(authority, ref, interrupted_at)
        return asdict(receipt)  # an exact retry replays the committed transfer
    if receipt.status != 'queued':
        raise await _started_refusal(authority, receipt)
    if 'steer' not in await asyncio.to_thread(queued_controls, authority, row):
        raise AuthorityRefusal('unsupported_control')
    committed = await transfer_to_running(authority, ref, admission_id, row['payload']['text'], connection=connection,
                                          yield_goal=yield_goal, interrupted_at=interrupted_at)
    from gateway.session_authority import admission_row
    return asdict(authority._receipt(admission_row(committed)))


async def transfer_to_running(authority, ref, admission_id, text, *, generation=None, connection=None,
                              yield_goal=False, interrupted_at=None):
    """Hand the queued admission *admission_id* (its *text*) to the session's running claim (only
    claim *generation* when given) -> the committed row. Refused (``session_idle``,
    ``steer_unavailable``, ``admission_started``) with the row left in its queue place; the caller
    decided the row may be steered at all."""
    from gateway.session_control_actions import pause_interrupted_goal
    interrupted_at = time.time() if interrupted_at is None else interrupted_at
    handle = authority._handle(ref)
    if handle.execution_state != 'running' or generation not in (None, handle.execution_generation):
        raise AuthorityRefusal('session_idle')
    generation, live = handle.execution_generation, authority.sessions[ref.session_id]
    session_id = ref.session_id
    with live.event_stream.lock:
        agent = _receiving_agent(authority, session_id, generation)
        if agent is None:
            # Refused before the row is touched: it stays queued and runs in FIFO order.
            raise AuthorityRefusal('steer_unavailable', field='admission_id',
                                   detail='the running turn has no agent to take a steer yet')
        _register(authority, session_id, generation, admission_id)
    from gateway.session_runtime_workers import tracked_write
    admissions = authority_persistence(authority).admissions
    try:
        # The storage wait runs with no lock held; the registration above is the claim's fence.
        committed, fresh = await tracked_write(authority, partial(
            admissions.steer, epoch=authority.epoch, admission_id=admission_id, generation=generation))
    except AuthorityRefusal:
        # A definite refusal: nothing committed. Any other failure may follow a commit, so the fence
        # stays and the claim's settlement decides the row (a no-op when nothing committed).
        with live.event_stream.lock:
            _unregister(authority, session_id, generation, admission_id)
        raise
    if fresh:
        with live.event_stream.lock:
            delivered, fresh = _deliver_and_notify(authority, ref, generation, agent, admission_id, text,
                                                   connection, yield_goal)
        if not delivered:
            # The claim ended first: the text reached nobody, so the admission is queued again.
            await tracked_write(authority, partial(admissions.revert_steer, epoch=authority.epoch,
                                                   admission_id=admission_id, generation=generation))
            with live.event_stream.lock:
                _unregister(authority, session_id, generation, admission_id)
            authority._publish_pending(ref)
            authority._schedule(ref)
            raise AuthorityRefusal('steer_unavailable', field='admission_id',
                                   detail='the running turn ended before the steer reached it')
        authority._publish_pending(ref)  # the card leaves the queue: its text is in the running turn
        if fresh:
            await pause_interrupted_goal(authority, ref, interrupted_at)
    return committed


def publish_transfers(authority, ref, generation):
    """After the claim's settlement: each admission it carried publishes the outcome it settled to
    (``steered``, or ``cancelled`` for an interrupted transfer, as a turn's completion reports it)."""
    live = authority.sessions.get(ref.session_id)
    entry = authority.steer_transfers.get(ref.session_id)
    if live is None or entry is None or entry[0] != generation:
        return
    with live.event_stream.lock:
        authority.steer_transfers.pop(ref.session_id, None)
    for admission_id in entry[1]:
        row = authority_persistence(authority).admissions.get(admission_id=admission_id)
        if row is not None and row.status == 'terminal' and row.outcome in ('steered', 'interrupted'):
            authority._settle_cancelled(ref, admission_id,
                                        outcome='steered' if row.outcome == 'steered' else 'cancelled')
    authority._publish_pending(ref)  # an undelivered transfer is queued again


async def send_queued_next(connection, ref, params):
    """Run the queued admission next, alone: it goes ahead of the FIFO and the turn running now is
    interrupted, as an interrupting submit does. It is a person's input, so it also resumes a queue
    their Stop held. A row the drain already started is where it was asked to be: its receipt answers."""
    from gateway.session_authority import admission_row
    from gateway.session_busy_controls import resume_and_interrupt
    from gateway.session_runtime_workers import tracked_write
    authority, admission_id = connection.authority, params['admission_id']
    authority.authorize(connection.actor, ref, 'session:control')
    live = authority.sessions[ref.session_id]
    # Read before any wait: a later Stop outranks this, and only the turn running now is interrupted.
    stops, running = live.hold_stops, live.event_stream.execution.get('admission_id')
    receipt, row = await _queued(connection, ref, admission_id)
    if receipt.status == 'started':
        return asdict(receipt)
    if receipt.status != 'queued':
        raise AuthorityRefusal('admission_started')
    if 'send_next' not in await asyncio.to_thread(queued_controls, authority, row):
        raise AuthorityRefusal('unsupported_control')

    async def sent(result):
        committed, kept = result
        await resume_and_interrupt(authority, connection.actor, ref, running, stops=stops, kept=kept)
        authority._publish_pending(ref)
        authority._schedule(ref)
        return committed
    committed = await tracked_write(authority, partial(
        authority_persistence(authority).admissions.send_next, epoch=authority.epoch, admission_id=admission_id),
        then=sent, ordered=True)
    return asdict(authority._receipt(admission_row(committed)))


async def replace_queued(connection, ref, params):
    """Cancel the queued admission and admit the edit at the FIFO tail under a new identity, in one
    write. The replacement is bound to the admission it retired: an exact retry (same old admission,
    same new ``submission_id``) answers the same new admission; any other old admission under that
    ``submission_id`` is ``admission_conflict``, decided inside the admission's own transaction."""
    authority, actor, old_id = connection.authority, connection.actor, params['admission_id']
    # Editing a text-only queued prompt must not sweep in or consume unrelated composer-staged images.
    # Validate the submission (including subscription fencing) before looking up the queued row.
    request_params = {key: value for key, value in params.items() if key != 'admission_id'}
    request = connection.submission(ref, request_params, use_staged_images=False)
    receipt, row = await _queued(connection, ref, old_id)
    # An edit that says nothing about the quote keeps the one the queued row already carries: the
    # replacement is the same message, and its eventual turn must still persist the reply header.
    committed_reply = ((row.get('payload') or {}).get('display_v1') or {}).get('reply_to')
    if committed_reply:
        request_params.setdefault('reply_to', committed_reply)
    if (row['payload'].get('cli_turn_v1') or {}).get('clarify_batch'):
        request_params.setdefault('clarify_batch', True)
    if committed_reply or 'clarify_batch' in request_params:
        request = connection.submission(ref, request_params, use_staged_images=False)
    store = authority_persistence(authority)
    replacement = await asyncio.to_thread(store.admissions.find, principal_id=actor.subject,
                                          session_id=ref.session_id, request_id=request.request_id)
    if replacement is None:
        if receipt.status != 'queued':
            raise AuthorityRefusal('admission_started')
        if 'replace' not in await asyncio.to_thread(queued_controls, authority, row):
            raise AuthorityRefusal('unsupported_control')
        authority.cancel_obligations.add(old_id)  # owed from before the write, like prompt.cancel
        from gateway.session_queue_hold import reserve
        # Before the write is enqueued: an edit of a held row stays held, and a Stop racing the edit
        # holds the replacement with the row it replaces (``session_queue_hold``).
        reserve(authority, ref, old_id, request.request_id, actor.subject, old_request_id=row['request_id'])
    elif (receipt.status, receipt.outcome) != ('terminal', 'cancelled'):
        raise AuthorityRefusal('admission_conflict')  # that request id names other work
    try:
        admitted = await authority.submit(actor, request, queue_while_restarting=connection._operator is True,
                                          replaces=QueuedReplacement(old_id))
    except Exception:
        # Refused before its write (whose own task retires the reservation, even for a cancelled caller).
        from gateway.session_queue_hold import retire
        retire(authority, ref, request.request_id)
        raise
    finally:
        old = store.admissions.get(admission_id=old_id)
        if old_id in authority.cancel_obligations and (old.status, old.outcome) == ('terminal', 'cancelled'):
            authority._settle_cancelled(ref, old_id)
        elif old.status == 'queued':
            authority.cancel_obligations.discard(old_id)  # refused: nothing committed
    from gateway.session_ingress_media import release_admission_media
    await asyncio.to_thread(release_admission_media, store, old_id)
    return asdict(admitted)
