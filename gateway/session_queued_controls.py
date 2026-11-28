"""Steer and Edit of a still-queued admission: ``prompt.steer_queued`` / ``prompt.replace_queued``.

Both consume the queued row inside one owner write transaction, so it can never also run as its own
queued turn, and a retry replays the recorded outcome. There is no reorder verb: one FIFO per session.

A steer is a TRANSFER to the running claim, not an outcome: the row goes queued -> terminal
``steering`` bound to the claim's generation, and settles with that claim (``steered`` once the claim
completes with the text delivered, ``interrupted`` otherwise; queued again in its own FIFO place when
the text never reached the claim's agent). The fence is ``authority.steer_transfers``, changed only
under the session's ``event_stream.lock`` (the lock the drain clears ``executing`` under): no storage
write ever waits under that lock, which loop-side receipts, attaches and publication take.
"""
import asyncio
import uuid
from dataclasses import asdict
from functools import partial

from gateway.session_persistence import authority_persistence
from persistence.authority.admissions import GateRefusal, QueuedReplacement, SteeringTarget, steer_replayed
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


def handlers(connection):
    return {'prompt.steer_queued': partial(steer_queued, connection),
            'prompt.replace_queued': partial(replace_queued, connection)}


def _interactive(authority, session_id):
    """The session's frozen launch source (a local session's row records it) names a local surface.
    Callers hold the stream lock: one plain read per session, cached (``get_session`` flushes token
    counts, a write). Under WAL it takes the lock-free reader pool, as ``_pending_rows`` does there."""
    sources = authority.launch_sources
    if session_id not in sources:
        found = authority_persistence(authority).sessions.list_row(session_id)
        if found is None:
            return False
        sources[session_id] = found.source
    return sources[session_id] in _INTERACTIVE_SOURCES


def queued_controls(authority, row):
    """The queued-row verbs this owner serves for ``row``: a client shows only these (an older owner
    lists none, so its clients show none)."""
    payload = row.get('payload') or {}
    text = payload.get('text')
    if (row.get('status') != 'queued' or set(payload) - _TEXT_ONLY or not isinstance(text, str) or not text.strip()
            or (payload.get('display_v1') or {}).get('kind') == 'hidden'
            or not _interactive(authority, row['target_session_id'])):
        return []
    return ['steer', 'replace']


def pending_rows(authority, ref):
    """The pending rows a viewer is shown, plus each queued admission in transfer to the running
    claim: listed ``started`` and ``steering``, because it may still go back to its queue place, and a
    client must not retire an admission it no longer sees. The caller holds the stream lock."""
    from gateway.session_authority import admission_row
    rows = {row['admission_id']: row for row in authority._pending_rows(ref)}
    entry = authority.steer_transfers.get(ref.session_id)
    for admission_id in entry[1] if entry is not None else ():
        row = authority_persistence(authority).admissions.get(admission_id=admission_id)
        if row is not None and row.status == 'terminal' and row.outcome == STEERING:
            rows[admission_id] = admission_row(row)
    return sorted(rows.values(), key=lambda row: row['seq'])


async def _queued(connection, ref, admission_id):
    from gateway.session_authority import admission_row
    receipt = await connection.authority.receipt(connection.actor, ref, admission_id)
    return receipt, admission_row(authority_persistence(connection.authority).admissions.get(admission_id=admission_id))


def steer_transfers(authority, session_id, generation):
    """``{admission_id: delivered}`` handed to this claim; the caller holds the stream lock. Read by
    the claim's settlement after its execution returned, when no transfer can still be delivered.
    The agent settles each one by its ticket (the admission id), never by its text: one no drain of
    the turn consumed (still buffered, or dropped unread) reads undelivered and goes back to its queue."""
    entry = authority.steer_transfers.get(session_id)
    if entry is None or entry[0] != generation:
        return None
    adopted_generation, agent = authority.adopted.get(session_id, (None, None))
    withdraw = getattr(agent, 'withdraw_steer', None) if adopted_generation == generation else None
    for admission_id, delivered in entry[1].items():
        if delivered and callable(withdraw) and withdraw(admission_id):
            entry[1][admission_id] = False
    return dict(entry[1])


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
    """The agent the running claim adopted, while that claim still executes. None before adoption (a
    latched text would be dropped if construction then failed) and for a turn with no steer seam."""
    adopted_generation, agent = authority.adopted.get(session_id, (None, None))
    if (adopted_generation != generation or authority.executing.get(session_id) != generation
            or not callable(getattr(agent, 'steer', None))):
        return None
    return agent


def _deliver(authority, session_id, generation, agent, admission_id, text):
    """Hand the committed text to the claim's agent; the caller holds the stream lock. False once the
    claim stopped executing (its settlement then decides the row) or its agent refused the text."""
    entry = authority.steer_transfers.get(session_id)
    if (entry is None or entry[0] != generation or admission_id not in entry[1]
            or _receiving_agent(authority, session_id, generation) is not agent):
        return False
    if not entry[1][admission_id]:
        # Ticketed by its admission id: settlement withdraws exactly it if no drain of the turn consumed it.
        ticketed = callable(getattr(agent, 'withdraw_steer', None))
        entry[1][admission_id] = bool(agent.steer(text, ticket=admission_id) if ticketed else agent.steer(text))
    return entry[1][admission_id]


async def durable_steer(connection, ref, params):
    """A disconnect cannot separate a durable admission from its transfer/requeue follow-up."""
    from gateway.session_runtime_workers import track_mutation
    return await asyncio.shield(track_mutation(connection.authority, _durable_steer(connection, ref, params)))


async def _durable_steer(connection, ref, params):
    authority, actor = connection.authority, connection.actor
    authority.authorize(actor, ref, 'session:submit')
    live = authority.sessions[ref.session_id]
    async with live.mutation_lock:
        authority.authorize(actor, ref, 'session:control')
        authority.authorize(actor, ref, 'session:submit')
        admissions = authority_persistence(authority).admissions
        existing = await asyncio.to_thread(admissions.find, principal_id=actor.subject,
                                           session_id=ref.session_id, request_id=params['submission_id'])
        provisional = existing is None
        admission_id = existing.admission_id if existing is not None else uuid.uuid4().hex
        target = SteeringTarget(params['expected_authority_epoch'], params['execution_generation'], admission_id)
        payload = {'text': params['text']}
        from gateway.owner_identity import same_owner
        if live.source is not None and not same_owner(live.source.user_id, actor.subject):
            payload['local_operator_v1'] = {'profile_id': authority.profile_id, 'session_id': ref.session_id,
                                            'principal_id': actor.subject}
        interactive = _interactive(authority, ref.session_id)
        with live.event_stream.lock:
            agent = _receiving_agent(authority, ref.session_id, target.generation)
            supported = interactive and ref.session_id not in getattr(authority, '_managed_workers', {})
            gate = None if supported and agent is not None else GateRefusal(
                'steer_unavailable' if supported else 'unsupported_control')
            if provisional and gate is None and target.epoch == authority.epoch:
                # Settlement must see the candidate BEFORE its storage write can commit.
                _register(authority, ref.session_id, target.generation, admission_id)
        from gateway.session_runtime_workers import tracked_write
        def write():
            return admissions.admit(epoch=authority.epoch, principal_id=actor.subject, session_id=ref.session_id,
                                    request_id=params['submission_id'], payload=payload, intent='steer', steer=target,
                                    gate=authority.gate_refusal() or gate)
        try:
            return await tracked_write(authority, write,
                then=partial(_durable_committed, authority, ref, target, agent, params['text'], provisional), ordered=True)
        except AuthorityRefusal:
            if provisional:
                with live.event_stream.lock:
                    _unregister(authority, ref.session_id, target.generation, admission_id)
            raise


async def _durable_committed(authority, ref, target, agent, text, provisional, committed):
    from gateway.session_authority import admission_row
    from gateway.session_runtime_workers import tracked_write
    row, _fresh = committed
    live, admissions = authority.sessions[ref.session_id], authority_persistence(authority).admissions
    if row.outcome == STEERING and row.owner_epoch == target.epoch == authority.epoch:
        with live.event_stream.lock:
            delivered = _deliver(authority, ref.session_id, target.generation, agent, row.admission_id, text)
        if not delivered:
            await tracked_write(authority, partial(admissions.revert_steer, epoch=authority.epoch,
                                                   admission_id=row.admission_id, generation=target.generation))
            row = await asyncio.to_thread(admissions.get, admission_id=row.admission_id)
    with live.event_stream.lock:
        if provisional and row.outcome != STEERING:
            _unregister(authority, ref.session_id, target.generation, target.admission_id)
    authority._publish_pending(ref)
    if row.status == 'queued':
        authority._schedule(ref)
    return asdict(authority._receipt(admission_row(row)))


async def steer_queued(connection, ref, params):
    authority, admission_id = connection.authority, params['admission_id']
    authority.authorize(connection.actor, ref, 'session:control')
    receipt, row = await _queued(connection, ref, admission_id)
    if steer_replayed(row):
        if row['outcome'] == STEERING:
            # A transfer committed under an uncertain failure is still fenced to its claim: deliver it.
            with authority.sessions[ref.session_id].event_stream.lock:
                agent = _receiving_agent(authority, ref.session_id, row['generation'])
                if agent is not None:
                    _deliver(authority, ref.session_id, row['generation'], agent, admission_id, row['payload']['text'])
        return asdict(receipt)  # an exact retry replays the committed transfer
    if receipt.status != 'queued':
        raise AuthorityRefusal('admission_started')
    if 'steer' not in queued_controls(authority, row):
        raise AuthorityRefusal('unsupported_control')
    handle = authority._handle(ref)
    if handle.execution_state != 'running':
        raise AuthorityRefusal('session_idle')
    generation, text, live = handle.execution_generation, row['payload']['text'], authority.sessions[ref.session_id]
    session_id = ref.session_id
    with live.event_stream.lock:
        agent = _receiving_agent(authority, session_id, generation)
        if agent is None:
            # Refused before the row is touched: it stays queued and runs in FIFO order.
            raise AuthorityRefusal('steer_unavailable', field='admission_id',
                                   detail='the running turn has no agent to take a steer yet')
        _register(authority, session_id, generation, admission_id)
    from gateway.session_authority import admission_row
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
            delivered = _deliver(authority, session_id, generation, agent, admission_id, text)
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
    return asdict(authority._receipt(admission_row(committed)))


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


async def replace_queued(connection, ref, params):
    """Cancel the queued admission and admit the edit at the FIFO tail under a new identity, in one
    write. The replacement is bound to the admission it retired: an exact retry (same old admission,
    same new ``submission_id``) answers the same new admission; any other old admission under that
    ``submission_id`` is ``admission_conflict``, decided inside the admission's own transaction."""
    authority, actor, old_id = connection.authority, connection.actor, params['admission_id']
    request = connection.submission(ref, {key: value for key, value in params.items() if key != 'admission_id'})
    receipt, row = await _queued(connection, ref, old_id)
    store = authority_persistence(authority)
    replacement = await asyncio.to_thread(store.admissions.find, principal_id=actor.subject,
                                          session_id=ref.session_id, request_id=request.request_id)
    if replacement is None:
        if receipt.status != 'queued':
            raise AuthorityRefusal('admission_started')
        if 'replace' not in queued_controls(authority, row):
            raise AuthorityRefusal('unsupported_control')
        authority.cancel_obligations.add(old_id)  # owed from before the write, like prompt.cancel
    elif (receipt.status, receipt.outcome) != ('terminal', 'cancelled'):
        raise AuthorityRefusal('admission_conflict')  # that request id names other work
    try:
        admitted = await authority.submit(actor, request, queue_while_restarting=connection._operator is True,
                                          replaces=QueuedReplacement(old_id))
    finally:
        old = store.admissions.get(admission_id=old_id)
        if old_id in authority.cancel_obligations and (old.status, old.outcome) == ('terminal', 'cancelled'):
            authority._settle_cancelled(ref, old_id)
        elif old.status == 'queued':
            authority.cancel_obligations.discard(old_id)  # refused: nothing committed
    from gateway.session_ingress_media import release_admission_media
    await asyncio.to_thread(release_admission_media, store, old_id)
    return asdict(admitted)
