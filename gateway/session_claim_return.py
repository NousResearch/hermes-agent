"""A claimed message whose turn has not started goes back to the queue when the gateway stops.

The claim checks the stop inside its own write (``session_queue_batch.claim_ready``), so a stop that begins
after that commit meets a claimed row at the turn's drain gate. Answering it there with the "not accepting new
work" notice settled the row ``completed`` with the message in no transcript. The claim is undone instead
(``SessionAuthority._return_claim``) and the next gateway runs the message, once.

Only an untouched claim goes back. One a Stop or a steer reached, or a slash command (its side effects may have
begun), runs under the ordinary rules: the turn stores the message and the Stop, or the gateway's stop, ends it.
A Stop that arrives while the claim goes back, or after, holds the message in the queue across the restart.
"""
import asyncio

from gateway.session_persistence import authority_persistence
from persistence.core.errors import AuthorityRefusal


class ClaimReturned(Exception):
    """The executing claim is queued again: no turn ran, so no settlement follows."""


async def claim_outlives_drain(event) -> bool:
    """The drain gate's question for *event*: True when its claimed turn runs although the gateway is stopping,
    False when the gate answers with its notice. Raises ``ClaimReturned`` once the message is queued again."""
    authority, ref, row = getattr(event, '_drain_claim', None) or (None, None, None)
    if row is None or row['payload'].get('finite') is True:
        return False  # not a claim, or a script's prompt: its caller reads the refusal as a failure and sends again
    from gateway.platforms.event import MessageEvent
    if MessageEvent(text=row['payload']['text']).get_command() is None and await _give_back(authority, ref, row):
        raise ClaimReturned
    return True


async def _give_back(authority, ref, row) -> bool:
    live, sid, generation = authority.sessions.get(ref.session_id), ref.session_id, row['generation']
    claim = getattr(live, 'claim', None)
    if claim is None or claim.generation != generation:
        return False
    with live.event_stream.lock:  # the lock a Stop and a steer latch under: one that landed keeps the claim
        touched = (authority.pending_stops.get(sid), authority.delivered_stops.get(sid),
                   authority.pending_steers.get(sid, (None,))[0], authority.steer_transfers.get(sid, (None,))[0])
        if generation in touched or authority.executing.get(sid) != generation:
            return False
        live.returned_generation = generation

    async def write():
        try:
            await authority._return_claim(authority_persistence(authority), claim)
            return True
        except AuthorityRefusal:  # a steer committed into the claim first: the turn it joined runs
            with live.event_stream.lock:
                live.returned_generation = None
                if claim.request_id in live.held_requests:
                    authority.pending_stops[sid] = generation  # ``stop_returned`` took this Stop for the queue
            return False
    from gateway.session_runtime_workers import track_mutation
    return await asyncio.shield(track_mutation(authority, write()))


def release_returned(authority, ref, live):
    """The drain's exit after ``ClaimReturned``: nothing executes here any more, and whoever waits for the reply
    learns that the message is saved for the next gateway."""
    with live.event_stream.lock:
        live.event_stream.execution = {}
        live.event_stream.turn_segments = None
    authority._publish_pending(ref)
    authority._pause(ref, 'runtime_draining')


async def stop_returned(authority, ref, live):
    """A person's Stop of a turn whose claim is going, or went, back to the queue: the message stays queued and
    held, also across the restart, until they resume it."""
    from gateway.session_queue_hold import store_hold
    live.hold_stops += 1
    live.held_requests.update(member.request_id for member in (live.claim, *live.claim.batch))
    await store_hold(authority, ref)
    authority._publish_pending(ref)
    return authority._handle(ref)
