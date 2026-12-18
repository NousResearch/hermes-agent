"""A person's Stop holds the queued input behind the turn it stopped.

Desktop's Stop pauses the queue (apps/docs/content/en/user-guide/desktop.md): the queued messages stay listed,
and none runs until the person resumes the queue, sends new input, or edits/deletes the rows. The
queue is this owner's FIFO, so the hold is too; a client that only paused its own panel showed
"paused" while the owner ran the next message.

The hold names request ids, not admission ids: an edit (``prompt.replace_queued``) admits its
replacement under the client's new submission id, which inherits the hold before it is admitted, so
the drain never claims it in between (ids are never pruned while held: an edit's id is reserved
before its row exists). Input admitted after the Stop (a background-process wake) is not held, but
waits behind the held rows in FIFO order.

The hold and the claim are one decision on the owner loop: the drain checks the head before its
preflight, and the claim's loop-side stamp checks it again, returning a row a Stop held while that
claim was in flight to the queue unstarted (``SessionAuthority._claim_next``). The release is one
decision too: new input lifts the hold in its admission's commit step, only when that write created
the row (a duplicate's receipt never does), and a drain exits on a hold only if the hold still names
the head in the step it exits in, so a Resume that lands mid-claim is never lost.

The hold is in memory: a gateway restart releases it, as it ends the turn the Stop was about.
"""
from dataclasses import asdict


def next_queued(pending):
    """Mirror the transactional claim: redirects first, otherwise keep admission order."""
    return min((row for row in pending if row['status'] == 'queued'),
               key=queue_order, default=None)


def queue_order(row):
    """Active rows first, then queued corrections before ordinary messages."""
    queued = row['status'] == 'queued'
    return queued, queued and row.get('intent') != 'redirect', row.get('seq', 0)


def holds_head(live, pending, first):
    """Whether the drain must leave ``first`` (the FIFO head) queued."""
    return first is not None and first['request_id'] in live.held_requests


def queue_held(live, pending):
    """The pending snapshot's ``queue_held``: a queued row in it is held."""
    return any(row['status'] == 'queued' and row['input_id'] in live.held_requests for row in pending)


def hold(authority, ref, generation):
    """Hold every row queued now (the Stop's caller already stopped *generation*, in this same loop
    step). A row a claim committed after that generation is held too: its stamp has not run yet (it
    runs on this loop), and returns it to the queue. False when nothing was queued: an empty hold
    would only gate unrelated input admitted later."""
    live = authority.sessions[ref.session_id]
    queued = {row['request_id'] for row in authority._pending_rows(ref)
              if row['status'] == 'queued' or (row['status'] == 'started' and (row['generation'] or 0) > generation)}
    if not queued:
        return False
    live.held_requests |= queued
    authority._publish_pending(ref)
    return True


def inherit(authority, ref, old_request_id, new_request_id):
    """An edit of a held row stays held under its replacement's request id."""
    live = authority.sessions.get(ref.session_id)
    if live is not None and old_request_id in live.held_requests:
        live.held_requests.add(new_request_id)


def lift(live):
    """Clear the hold; the caller publishes and schedules (``release``, or the admission of a
    person's new input, whose own publish and drain scheduling follow in the same step)."""
    live.held_requests.clear()


def release(authority, ref):
    """Lift the hold and let the FIFO run. A no-op (no publish) when nothing was held. A drain still
    running (one returning a claim the hold caught) re-checks the hold before it exits, so the
    ``rescan`` this schedule leaves it claims the head (``SessionAuthority._claim_with_retry``)."""
    live = authority.sessions.get(ref.session_id)
    if live is None or not live.held_requests:
        return False
    lift(live)
    authority._publish_pending(ref)
    authority._schedule(ref)
    return True


async def resume_queue(connection, ref, params):
    """``prompt.resume_queue``: the person resumes the queue their Stop held."""
    connection.authority.authorize(connection.actor, ref, 'session:control')
    release(connection.authority, ref)
    return asdict(connection.authority._handle(ref))
