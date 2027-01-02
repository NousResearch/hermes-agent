"""A prompt from an app or a terminal goes back to the queue when the gateway stops before its turn started.

The claim checks the stop inside its own write (``session_queue_batch.claim_ready``), so a stop that begins
after that commit meets a claimed row at the turn's drain gate. The gate's "not accepting new work" notice
settled the row ``completed`` with the message in no transcript. The claim is undone instead
(``SessionAuthority._return_claim``) and the next gateway runs the message, once.

One rule decides (``_only_the_row``): a claim goes back only if its row is all there is to it. A chat message
is more than its row: its adapter holds the private reply lane, the interaction token, the raw message and the
sender's waiter in this process only, so the next gateway could answer in the wrong place. Such a turn, a
command, a script's prompt, another agent's message (it sends again itself), and a claim a Stop or a steer reached first get the notice, which goes out now
through the lane they came by and holds up no shutdown.
"""
import asyncio

from gateway.config import Platform
from gateway.platforms.event import MessageEvent
from gateway.session_operator import is_viewer_input
from gateway.session_persistence import authority_persistence
from persistence.core.errors import AuthorityRefusal


class ClaimReturned(Exception):
    """The executing claim is queued again: no turn ran, so no settlement follows."""


def _only_the_row(authority, live, row):
    from gateway.session_ingress import row_turn_author
    from gateway.session_policy import policy_for_source
    return (is_viewer_input(row) and live.source.platform != Platform.API_SERVER
            and row['payload'].get('finite') is not True
            and row_turn_author(policy_for_source(authority.runner, live.source), row) is None
            and MessageEvent(text=row['payload']['text']).get_command() is None
            and authority.waiters.keys().isdisjoint((row['admission_id'], *row.get('batch_ids', ()))))


async def give_back_claim(event):
    """At the drain gate: raises ``ClaimReturned`` once *event*'s message is queued again; returns when the
    gate answers with its notice."""
    if event._drain_claim is None:
        return
    authority, ref, row = event._drain_claim
    live = authority.sessions.get(ref.session_id)
    if live is None or live.claim is None or not _only_the_row(authority, live, row):
        return
    returning = _start_return(authority, ref, live, live.claim, row['generation'])
    if returning is not None and await asyncio.shield(returning):
        raise ClaimReturned


async def return_unstamped(authority, ref, live, claim):
    """A claim whose write committed after the stop began goes back before its turn exists. False when a Stop
    already landed on it: that Stop was latched for this turn, which starts and ends at the drain gate."""
    returning = _start_return(authority, ref, live, claim, claim.generation, stamped=False)
    if returning is None:
        return False
    await asyncio.shield(returning)
    return True


def _start_return(authority, ref, live, claim, generation, *, stamped=True):
    """The task that queues *claim* again (its result: whether it did); None when a Stop or a steer landed on it
    first. A Stop from here on is ``stop_returned``'s."""
    sid = ref.session_id
    with live.event_stream.lock:  # the lock a Stop and a steer latch under: one that landed keeps the claim
        touched = (authority.pending_stops.get(sid), authority.delivered_stops.get(sid),
                   authority.pending_steers.get(sid, (None,))[0], authority.steer_transfers.get(sid, (None,))[0])
        if generation in touched or claim.generation != generation or (
                stamped and authority.executing.get(sid) != generation):
            return None
        live.claim, live.returned_generation = claim, generation

    async def write():
        try:
            await authority._return_claim(authority_persistence(authority), claim)
            return True
        except AuthorityRefusal:  # a steer committed into the claim first
            live.returned_generation = None
            return False
    from gateway.session_runtime_workers import track_mutation
    live.return_task = track_mutation(authority, write())
    return live.return_task


def release_returned(authority, ref, live):
    """The drain's exit after ``ClaimReturned``: nothing executes here any more."""
    with live.event_stream.lock:
        live.event_stream.execution = {}
        live.event_stream.turn_segments = None
    authority._publish_pending(ref)
    authority._pause(ref, 'runtime_draining')


async def stop_returned(authority, actor, ref, live, on_stopped, tool_reason=None):
    """A Stop of a turn whose claim is going, or went, back to the queue ends its message, as it ends any turn
    that has not reached its agent. What waits behind it follows the caller's own choice (*on_stopped*)."""
    from gateway.session_runtime_workers import track_mutation
    claim, returning = live.claim, live.return_task
    if on_stopped is not None:
        on_stopped(True)

    async def end():
        if await returning:
            for member in (claim, *claim.batch):
                if (started := await authority.cancel_or_claimed(actor, ref, member.admission_id)) is not None:
                    return started['generation']  # the stop was called off and the row claimed again
    again = await asyncio.shield(track_mutation(authority, end()))
    return authority._handle(ref) if again is None else await authority.interrupt(actor, ref, again, tool_reason=tool_reason)
