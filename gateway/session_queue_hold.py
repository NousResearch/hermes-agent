"""A person's Stop holds the queued input behind the turn it stopped.

Desktop's Stop pauses the queue (apps/docs/content/en/user-guide/desktop.md): the queued messages stay listed,
and none runs until the person resumes the queue, sends new input, or edits/deletes the rows. The
queue is this owner's FIFO, so the hold is too; a client that only paused its own panel showed
"paused" while the owner ran the next message.

The hold names request ids, not admission ids: an edit (``prompt.replace_queued``) admits its
replacement under the client's new submission id, which is held through the row it replaces from
before it is admitted, so the drain never claims it in between (ids are never pruned while held: an
edit's id is reserved before its row exists), and held under its own id once its write committed. Input admitted after the Stop (a background-process wake) is not held, but
waits behind the held rows in FIFO order. Cancelling a held row leaves every other row held.

The hold and the claim are one decision on the owner loop: the drain checks the head before its
preflight, and the claim's loop-side stamp checks it again, returning a row a Stop held while that
claim was in flight to the queue unstarted (``SessionAuthority._claim_next``). The release is one
decision too: new input lifts the hold in its admission's commit step, only when that write created
the row (a duplicate's receipt never does) and no ``unknown`` turn fences the FIFO, and a drain exits
on a hold only if the hold still names the head in the step it exits in, so a Resume that lands
mid-claim is never lost.

The hold is durable (``AdmissionRepository.hold_queue``): it outlives the owner, so a restart keeps
the queue paused until that Resume or new input. ``held_requests`` is this owner's view of it. The
store's own claim refuses a held head (``queue_held``) in the claim's transaction, and the replacement
of a held row inherits the hold in its admission's write, so a view an owner has not read yet (one
started after the Stop) cannot run a held row; its drain reads the stored hold before the head's
preflight, and again on that refusal. A release clears the store before the view (a Resume clears the
store, then the view); a Stop and an edit change the view first, which can only hold more. A claim that
still meets a stored hold the view does not name (a Stop stored after a person's input lifted the view)
is refused ``queue_held``, and the drain reads the hold back. ``hold_version`` counts the view's lifts
and reads, so a stored hold read before a lift is never put back.

A Stop outranks every release begun before it: ``hold_stops`` counts the Stops, a Resume or a person's
new input captures it before its write is enqueued, and lifts the view only if no Stop landed since (that
Stop's own write stores its hold after the release). A replacement in flight (an edit, an automation
supersede or fold) is reserved in ``hold_successors`` (with the request id it replaces) before its write
is enqueued: a Stop holds it through the row it replaces, and the Stop's write stores it once it
committed; a replacement whose write runs after the Stop's inherits the stored hold in its own
admission write. A refused replacement was never held: its id stays out of the view and the store.

New input is reserved there too, from its arrival (``in_flight``): a Stop outranks every message sent
before it, also one still waiting for the session's lock or copying its attachments, with no row yet.
Overlapping retries of one request id share the reservation, which lasts until all of them have left.
"""
import logging
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from functools import partial

from gateway.session_persistence import authority_persistence
from persistence.core.errors import STORE_FAILURES, AuthorityRefusal

logger = logging.getLogger(__name__)


@dataclass(eq=False)
class Reservation:
    """An admission whose row does not exist yet (``LiveSession.hold_successors``, by request id)."""
    principal_id: str
    replaces: str | None = None  # the request id of the queued row it replaces; None for new input
    stopped: int = 0  # new input a Stop overtook: that Stop's ``hold_stops``
    callers: list[int] = field(default_factory=list)  # ``hold_stops`` as each caller sharing it arrived
    writes: list[int] = field(default_factory=list)  # the same for each enqueued write, its caller's count

    def held(self, live):
        return bool(self.stopped) or self.replaces in live.held_requests


def next_queued(pending):
    """Mirror the transactional claim: redirects first, otherwise keep admission order."""
    return min((row for row in pending if row['status'] == 'queued'),
               key=queue_order, default=None)


def queue_order(row):
    """Active rows first, then queued corrections before ordinary messages."""
    queued = row['status'] == 'queued'
    return queued, queued and row.get('intent') != 'redirect', row.get('seq', 0)


def is_held(live, request_id):
    """Whether the view holds *request_id*: a held row, a reserved replacement (``reserve``) of a held
    row or new input a Stop overtook, both still tentative until their write commits (``retire``)."""
    if request_id in live.held_requests:
        return True
    reserved = live.hold_successors.get(request_id)
    return reserved is not None and reserved.held(live)


def holds_head(live, first):
    """Whether the drain must leave ``first`` (the FIFO head) queued."""
    return first is not None and is_held(live, first['request_id'])


def queue_held(live, pending):
    """The pending snapshot's ``queue_held``: a queued row in it is held."""
    return any(row['status'] == 'queued' and is_held(live, row['input_id']) for row in pending)


def hold(authority, ref, generation):
    """Hold every row queued now (the Stop's caller already stopped *generation*, in this same loop
    step); a reserved replacement of one of them is held through it (``is_held``). A row a claim
    committed after that generation is held too: its stamp has not run yet (it runs on this loop), and
    returns it to the queue. So is new input still on its way (``in_flight``). Returns the held rows,
    admission id -> request id, for the caller to store (``store_hold``), or None when there was nothing
    to hold: an empty hold would only gate unrelated input admitted later."""
    live = authority.sessions[ref.session_id]
    queued = {row['admission_id']: row['request_id'] for row in authority._pending_rows(ref)
              if row['status'] == 'queued' or (row['status'] == 'started' and (row['generation'] or 0) > generation)}
    # A transfer is temporarily absent from pending rows. If Stop discards its unread
    # ticket, settlement restores the original request at the front of this FIFO.
    transfers = authority.steer_transfers.get(ref.session_id)
    if transfers and transfers[0] == generation:
        admissions = authority_persistence(authority).admissions
        for admission_id in transfers[1]:
            row = admissions.get(admission_id=admission_id)
            if row is not None:
                queued[admission_id] = row.request_id
    arriving = [reserved for reserved in live.hold_successors.values() if reserved.replaces is None]
    if not queued and not arriving:
        return None
    live.hold_stops += 1
    for reserved in arriving:
        reserved.stopped = live.hold_stops
    live.held_requests.update(queued.values())
    authority._publish_pending(ref)
    return queued


async def store_hold(authority, ref, queued=None):
    """Store this owner's hold, in admission order with the writes around it (a Resume after it). A
    reservation the view holds is stored only once its write committed (an earlier write in that order);
    one still behind this write stores the hold in its own. A row of *queued* (``hold``'s snapshot) that
    an earlier write in that order moved to another session (a reset's ``rehome_queued``) keeps its
    admission id: its hold is stored where it is now, or a restart there claims it. False when a write failed: the view still holds the queue for this owner's life, but a
    restart releases it."""
    from gateway.session_runtime_workers import tracked_write
    live = authority.sessions.get(ref.session_id)
    if live is None:
        return True
    admissions = authority_persistence(authority).admissions
    pending = {new: reserved.principal_id for new, reserved in live.hold_successors.items() if reserved.held(live)}
    held = frozenset(live.held_requests)
    if not held and not pending:
        return True

    def write():
        # Skip only if a concurrent Resume/lift cleared the view; restore() only adds to held_requests.
        if not (held <= live.held_requests):
            return
        committed = {new for new, principal in pending.items() if is_held(live, new) and admissions.find(
            principal_id=principal, session_id=ref.session_id, request_id=new) is not None}
        if held | committed:
            admissions.hold_queue(epoch=authority.epoch, session_id=ref.session_id, request_ids=held | committed)
        moved = {}
        for admission_id, request_id in (queued or {}).items():
            row = admissions.get(admission_id=admission_id)
            if row is not None and row.status == 'queued' and row.target_session_id != ref.session_id:
                moved.setdefault(row.target_session_id, set()).add(request_id)
        for target, request_ids in moved.items():
            admissions.hold_queue(epoch=authority.epoch, session_id=target, request_ids=request_ids)
    try:
        await tracked_write(authority, write, ordered=True)
    except (AuthorityRefusal, *STORE_FAILURES):
        logger.warning('Session %s: the Stop\'s queue hold was not stored; a restart releases it',
                       ref.session_id, exc_info=True)
        return False
    return True


def store_overtaken(authority, live, ref, request_id):
    """The last step of an input's ordered write, once its row committed: store the hold of one a Stop
    overtook, whose own write may have run first and found no row. The view is read here, not when the
    write was enqueued: a Resume ordered between the two has already lifted it. On a failure the view
    still holds the row, as when a Stop's own store fails."""
    if not is_held(live, request_id):
        return
    try:
        authority_persistence(authority).admissions.hold_queue(
            epoch=authority.epoch, session_id=ref.session_id, request_ids={request_id})
    except (AuthorityRefusal, *STORE_FAILURES):
        logger.warning('Session %s: the Stop\'s hold of new input was not stored; '
                       'a restart releases it', ref.session_id, exc_info=True)


async def restore(authority, ref, live):
    """Read the stored hold (one an earlier owner stored) into the view, unless a lift landed while it
    was read. From then on the view counts as read (``hold_version``)."""
    version = live.hold_version
    held = await authority_persistence(authority).aio.admissions.queue_hold(session_id=ref.session_id)
    if live.hold_version != version:
        return
    live.hold_version += 1
    if not held <= live.held_requests:
        live.held_requests |= held
        authority._publish_pending(ref)


def waits(authority, ref, live, first):
    """``holds_head``, or the chat waits for what the start owes it (``gateway.early_attach``)."""
    from gateway.early_attach import holds
    return holds_head(live, first) or holds(authority, ref)


async def drain_holds_head(authority, ref, live, first):
    """``holds_head`` for the drain's claim. A view that has neither read nor lifted the stored hold (a
    new owner, a rebuilt ``LiveSession``) reads it first: the head's preflight (a deferred pick, the
    workspace, editor MCP, the local session's reopen write) must not run for a row the store's claim
    would refuse ``queue_held``."""
    if first is not None and not live.hold_version:
        await restore(authority, ref, live)
    return waits(authority, ref, live, first)


def reserve(authority, ref, old_admission_id, new_request_id, principal_id, old_request_id=None):
    """Reserve a replacement of the queued row *old_admission_id* before its write is enqueued (an edit,
    an automation supersede or fold): while that row is held, in the view now or by a Stop until the
    write settles, the replacement is held through it (``is_held``; the store's admission write
    inherits the stored hold as well). Tentative: ``retire`` ends the reservation in the write's own
    tracked task, holding the id itself only if that write committed."""
    live = authority.sessions.get(ref.session_id)
    if live is None:
        return
    if old_request_id is None:
        old_request_id = next((row['request_id'] for row in authority._pending_rows(ref)
                               if row['admission_id'] == old_admission_id), None)
    live.hold_successors[new_request_id] = Reservation(principal_id, replaces=old_request_id)


@contextmanager
def in_flight(live, request_id, principal_id):
    """Reserve new input from its arrival, before it waits for anything. A retry overlapping it, or the
    submission of an edit already reserved, shares that reservation: a caller that leaves takes no Stop
    from the others. An enqueued write keeps it too (``retire``), also for a cancelled caller."""
    reserved, arrived = live.hold_successors.setdefault(request_id, Reservation(principal_id)), live.hold_stops
    reserved.callers.append(arrived)
    try:
        yield
    finally:
        reserved.callers.remove(arrived)
        _left(live, request_id, reserved)


def carry(live, arrival_id, request_id):
    """Input reserved as *arrival_id* before its request id was known is now reserved as *request_id*: a
    Stop that overtook it holds it there too."""
    reserved = live.hold_successors[request_id]
    reserved.stopped = max(reserved.stopped, live.hold_successors[arrival_id].stopped)


def _left(live, request_id, reserved):
    """A caller or a write of *reserved* ended without a new row: the last one ends the reservation, and
    a Stop no longer holds it once only retries that arrived after that Stop, or their writes, are left."""
    if arrivals := reserved.callers + reserved.writes:
        if min(arrivals) >= reserved.stopped:
            reserved.stopped = 0
    elif live.hold_successors.get(request_id) is reserved:
        del live.hold_successors[request_id]


def start_write(live, request_id, stops):
    """The reserved admission's write is enqueued in this same step: its own task ends its share
    (``retire``). *stops* is ``hold_stops`` as its caller arrived, so the write outlives a cancelled caller
    as input from before or after a Stop, as that caller was."""
    if (reserved := live.hold_successors.get(request_id)) is not None:
        reserved.writes.append(stops)


def retire(authority, ref, new_request_id, *, committed=False, stops=None):
    """End a reservation once its write committed, or only that write's share of it (*stops*, as given to
    ``start_write``; None when no write was started) when it was refused or found its row already there.
    Committed new input a Stop overtook, or a committed replacement of a row still held, stays held under
    its own id (a later Stop holds it as a queued row), and a refused one is never held for it (the same id
    admitted alone later, a fold's fallback, is new input). A held id is never dropped here: a committed row can already own a real hold."""
    live = authority.sessions.get(ref.session_id)
    reserved = live.hold_successors.get(new_request_id) if live is not None else None
    if reserved is None:
        return
    if committed:
        del live.hold_successors[new_request_id]
        if reserved.held(live):
            live.held_requests.add(new_request_id)
        return
    if stops in reserved.writes:
        reserved.writes.remove(stops)
    _left(live, new_request_id, reserved)


def inherit_stored(authority, ref, request_id, held):
    """A replacement whose admission write inherited the stored hold (*held*, read in that write's
    ordered step) is held in the view before its admission schedules a drain."""
    live = authority.sessions.get(ref.session_id)
    if held and live is not None:
        live.held_requests.add(request_id)


def lift(live):
    """Clear the view and count the lift (``hold_version``), so a stored hold read before it is never
    put back. The caller lifts after its write released the store's hold, and publishes and schedules
    (``release``, or the admission of a person's new input no ``unknown`` turn fenced, whose own
    publish and drain scheduling follow in the same step), except when the ``unknown`` fence clears
    between that admission write and the caller's read of the rows: the store kept its hold, so its
    claim refuses ``queue_held`` and the drain reads the hold back."""
    live.held_requests.clear()
    for reserved in live.hold_successors.values():
        reserved.stopped = 0
    live.hold_version += 1


def release(authority, ref, *, stops, stored=False):
    """Lift the hold and let the FIFO run. A no-op (no publish) when nothing was held, in the view or
    (``stored``) the store, or when a Stop landed since the release was enqueued (*stops*, the view's
    ``hold_stops`` then): that Stop holds the queue again, and its write stores it after this one. A
    drain still running (one returning a claim the hold caught) re-checks the hold before it exits, so
    the ``rescan`` this schedule leaves it claims the head (``SessionAuthority._claim_with_retry``)."""
    live = authority.sessions.get(ref.session_id)
    held = live is not None and (live.held_requests or any(r.stopped for r in live.hold_successors.values()))
    if live is None or not (held or stored) or live.hold_stops != stops:
        return False
    lift(live)
    authority._publish_pending(ref)
    authority._schedule(ref)
    return True


async def resume_queue(connection, ref, params):
    """``prompt.resume_queue``: the person resumes the queue their Stop held. The store's hold clears
    first, then this owner's view, so no claim in between meets a hold the view no longer names. The
    view's release is the write's own follow-up: a caller cancelled mid-write (a closing socket) must not
    leave a cleared store behind a view that still holds, or an empty view that schedules nothing."""
    from gateway.session_runtime_workers import tracked_write
    authority = connection.authority
    authority.authorize(connection.actor, ref, 'session:control')
    stops = authority.sessions[ref.session_id].hold_stops  # captured before the write is enqueued
    await tracked_write(authority, partial(authority_persistence(authority).admissions.release_queue_hold,
                                           epoch=authority.epoch, session_id=ref.session_id),
                        lambda stored: release(authority, ref, stops=stops, stored=stored), ordered=True)
    return asdict(authority._handle(ref))
