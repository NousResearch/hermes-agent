"""The window between a turn's worker returning and its claim storing the result.

The agent is finished there while its reply is still being sent, so a Stop must not interrupt it and a
steer must not be buffered on it. Imports nothing from ``gateway``, so the authority and ingress can both use it.
"""
from contextvars import ContextVar

# ``(authority, session_id, generation, workers)`` of the claim ``_execute_claimed`` is running, for
# ``mark_worker_returned``; ``workers`` collects the turn workers started under it (``note_claim_worker``).
claimed_execution: ContextVar = ContextVar('claimed_execution', default=None)


def note_claim_worker(worker):
    """``start_turn_worker``: *worker* runs this claim's agent; ``mark_worker_returned`` waits for its
    ``worker_done``. A no-op outside an authority claim."""
    claim = claimed_execution.get()
    if claim is not None:
        claim[3].append(worker)


def worker_completed(result):
    """``_run_agent_await_turn_worker``: the turn's worker returned *result* normally. Mark the claim
    now, before ``_run_agent`` awaits stream cleanup and delivery; -> *result*."""
    mark_worker_returned()
    return result


def mark_worker_returned():
    """The running claim's turn got its worker's result back (``worker_completed``, and again once the
    outer ``_run_agent`` returned, for paths without a local worker); only delivery and post-turn work
    (stream cleanup, response shaping, hooks, transcript) is left before ``_execute_claimed`` stores the
    result, unless a follow-up under this claim adopts an agent again (``adopt_agent`` clears it). From
    here a Stop or steer has no live turn to reach (``worker_returned``). Not written
    when that await was cancelled or raised, nor when it returned on an inactivity timeout with a
    worker of this claim unfinished: that worker may still be running (hard-interrupted, yet perhaps
    stuck in a tool, or still building an agent no Stop has reached), so Stops must keep reaching
    and latching for it. Only for the claim ``authority.executing`` still names; settlement clears it
    (``clear_worker_returned``)."""
    claim = claimed_execution.get()
    live = None if claim is None else claim[0].sessions.get(claim[1])
    if live is None:
        return
    authority, session_id, generation, workers = claim
    if any(not worker.worker_done.is_set() for worker in workers):
        return
    with live.event_stream.lock:
        if authority.executing.get(session_id) == generation:
            authority._worker_returned[session_id] = generation


def worker_returned(authority, session_id, generation):
    """``mark_worker_returned`` recorded *generation*'s claim; callers hold event_stream.lock."""
    return authority._worker_returned.get(session_id) == generation


def clear_worker_returned(authority, session_id, generation):
    """Drop the mark at settlement, unless it already names a later claim."""
    if authority._worker_returned.get(session_id) == generation:
        del authority._worker_returned[session_id]


def spare_finished_agent(authority, session_id, generation, agent):
    """A Stop reached *agent*, which this claim adopted -> ``(parent, agent)`` to interrupt. Once its worker is
    done the Stop still counts, but only the children it registered are stopped; the Stop it would have carried
    into a follow-up under this claim waits for the agent that follow-up adopts (``adopt_agent``)."""
    if not worker_returned(authority, session_id, generation):
        return None, agent
    authority.pending_stops[session_id] = generation
    return agent, None


def latch_stop(authority, session_id, generation, tool_reason):
    """Keep a Stop for the agent *generation* has yet to adopt, with its system issuer (callers hold
    ``event_stream.lock``). The person's Stop (no issuer) wins in either order: latched first it takes no
    label, and one that follows drops the label."""
    if tool_reason is None:
        authority.pending_stop_reasons.pop(session_id, None)
    elif authority.pending_stops.get(session_id) != generation:
        authority.pending_stop_reasons[session_id] = (generation, tool_reason)
    authority.pending_stops[session_id] = generation


def clear_turn_latches(authority, session_id):
    """Drop what was held for a turn that ended: its Stop and steers, and the agent it adopted."""
    for latch in (authority.pending_stops, authority.pending_stop_causes, authority.pending_stop_reasons,
                  authority.pending_steers, authority.adopted):
        latch.pop(session_id, None)
