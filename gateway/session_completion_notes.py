"""A completion for a local session no viewer is watching is written into it as a note (#134889 LC-7).

Main's CLI and TUI hosted async delegations and background processes in their own process, so once
the user left nothing started a turn for them. Under the gateway the owner outlives its viewers. The
completion is admitted like any producer input. Producers still coalesce a batch into one admission
under its primary identity, the siblings' identities in its descriptor: a lookup by any of them finds
it (``completion_admission``), results already admitted are left out of a new batch, and the one
outcome, note or turn, covers the whole batch. When that admission comes up for execution with no
viewer attached (the authority's own subscriber records) the executor records it in the session's
history, where the next turn sees it, and settles the admission without a model call. Queue order, restart survival and
exactly-once are the admission contract's. With a viewer attached it runs as the turn it always was,
except a local cron result, which is always a note; messaging, Kanban, ``/loop`` and heartbeat wakes
never reach here.

A result the parent carries on from (``resumes_parent``: an async delegation's final result, a
background process's exit) runs as a turn with no viewer too. A viewer going away is not the user
ending the work: a laptop asleep, a dropped socket or a closed browser tab leaves the session's plan
mid-flight, and the parent dispatched that work to carry on when it finished. Only a chat the user
closed (exit, /new, a resume or branch switch) keeps its results as notes. An async delegation whose
final result has a failed child (``wakes_parent``) is a resume too, bounded: at most
``UNATTENDED_WAKE_LIMIT`` failed-result wakes in a row while nobody watches. Only failed delegations
spend that limit: successful results and process exits, whatever their exit code, are not counted.
"""
import asyncio
import json
import logging
from functools import partial

from persistence.core.errors import TurnLeaseLost

logger = logging.getLogger(__name__)

# ``_completion_delivery_identity`` kinds: an async delegation's result, a background process's exit
# and its watch-pattern notices.
_NOTED_PRODUCERS = frozenset({'async_delegation', 'completion', 'watch_match', 'watch_disabled'})
# A cron result for a local chat (``session_cron.deliver_to_local_chat``) is finished text: a note
# with or without a viewer, since a turn over it would only spend a model call (#143547 CRON-11).
# A plugin card (``gateway/plugin_cards.py``) is never a turn either, on a local or a messaging route.
_ALWAYS_NOTED = frozenset({'cron', 'plugin-card'})
_NATIVE_NOTED = frozenset({'plugin-card'})
# Failed-delegation wakes one session may run in a row with nobody watching. A woken parent that
# re-dispatches into the same failure (billing, a usage limit) would otherwise wake itself forever; past
# the limit the failure is a note again until a viewer attaches or the user sends something.
UNATTENDED_WAKE_LIMIT = 3


def _producer(identity):
    try:
        return json.loads(identity)[0]
    except (ValueError, TypeError, IndexError, KeyError):
        return None


def _noted_descriptor(row):
    payload = (row or {}).get('payload', {})
    local = payload.get('local_automation_v1')
    if local is not None:
        return local if _producer(local['identity']) in _NOTED_PRODUCERS | _ALWAYS_NOTED else None
    native = (payload.get('native_text_v1') or {}).get('automation')
    return native if native is not None and _producer(native['identity']) in _NATIVE_NOTED else None


def noted_completion(row):
    """*row* is a local completion admission (or a plugin card): a note when it runs with no viewer
    attached (unless it wakes its parent, which ``note_if_unviewed`` decides when it runs)."""
    return _noted_descriptor(row) is not None


def _closed_by_user(authority, session_id):
    """The user ended this chat's work: exit or /new refused its dispatches (``refuse_for_session``,
    held in memory), its close is still pending in ``pending_closes`` (re-armed from the store after a
    restart, while its FIFO is busy), or its row ended for a reason recovery does not resume (which
    outlives a restart). An orphan reap (the last viewer vanished) and an agent close are not the user's.
    A wake in a closed chat would also run its re-dispatched child inside the wake turn, refused the
    background."""
    from agent.subagents.background import refused_for_session
    from gateway.session_viewer_close import ORPHAN_REASONS, _physical_target
    # A close still pending (its FIFO was busy) outlives a restart in ``pending_closes``; the refusal does not.
    pending = authority.pending_closes.get(session_id)
    if refused_for_session((authority.profile_id, session_id)) or (
            pending is not None and pending.reason not in ORPHAN_REASONS):
        return True
    from gateway.session_persistence import authority_persistence
    from persistence.conversation.sessions import RECOVERABLE_END_REASONS
    row = authority_persistence(authority).sessions.get(_physical_target(authority, session_id))
    return row is not None and bool(row.ended_at) and row.end_reason not in RECOVERABLE_END_REASONS


def _wakes_unviewed_parent(authority, session_id, live, descriptor):
    """A result the parent carries on from (``resumes_parent``) or a failed async delegation
    (``wakes_parent``) with no viewer attached: the parent dispatched that work and is waiting on it,
    so it runs as the parent's turn instead of stalling until a human returns. Not in a chat the user
    closed (``_closed_by_user``); a failed delegation not past ``UNATTENDED_WAKE_LIMIT`` (a process
    exit is a resume whatever its exit code)."""
    failed = descriptor.get('wakes_parent')
    if not (failed or descriptor.get('resumes_parent')) or _closed_by_user(authority, session_id):
        return False
    if not failed:
        return True
    if live.unattended_wakes >= UNATTENDED_WAKE_LIMIT:
        return False
    live.unattended_wakes += 1
    return True


async def reopen_for_turn(authority, ref):
    """A turn (never a note) makes *ref*'s finalized row live again: a local session's receipt tip, or
    the row of a conversation its chat moved past (gateway/session_detached.py), which the chat's /new
    ended."""
    from gateway.session_runtime_workers import tracked_write
    live = authority.sessions.get(ref.session_id)
    if live is not None and live.detached:
        from gateway.session_api import reopen_api_session as reopen
    else:
        from gateway.session_local_recovery import reopen_local_session as reopen
    await tracked_write(authority, partial(reopen, authority, ref))


async def _write_note(authority, ref, live, write):
    """``tracked_write(write)``, waiting out a live turn the FIFO did not see.

    Every agent turn holds the session's turn lease (``agent/turn_facade_lease.py``), but
    ``_classic_turn_holds`` only sees the route's running slot. A turn in another process on the
    profile, or a local turn that did not come through this FIFO, holds the lease without the slot,
    so the note is claimed mid-turn and its write refuses the live lease (``reject_active_turn_lease``).
    The head then waits for the lease as it waits behind a classic turn, retrying on the claim's
    storage backoff, instead of failing the admission and dropping the result (#150055). A dead or
    expired holder does not hold it up: the guard reclaims that row. A draining runtime, a retiring
    profile or a replaced live entry (``_drain_stopping``'s tests, without its pause) ends the wait
    and the refusal surfaces as before.
    """
    from gateway.session_authority import _CLAIM_RETRY_MAX_S, _CLAIM_RETRY_MIN_S
    from gateway.session_runtime_workers import tracked_write
    delay = _CLAIM_RETRY_MIN_S
    while True:
        try:
            return await tracked_write(authority, write)
        except TurnLeaseLost:
            if authority.runner._draining or authority.retiring or authority.sessions.get(ref.session_id) is not live:
                raise
            if delay == _CLAIM_RETRY_MIN_S:
                logger.info('Session %s completion note waits for a live turn lease', ref.session_id)
            await asyncio.sleep(delay)
            delay = min(delay * 2, _CLAIM_RETRY_MAX_S)


async def note_if_unviewed(authority, ref, row):
    """The claimed *row*'s response when it was written as a note instead of running, else None.
    It is the FIFO head, so the note lands after every input committed before it and before every
    input committed after; the viewer check and the decision share one loop step."""
    descriptor = _noted_descriptor(row)
    live = authority.sessions.get(ref.session_id)
    if live is not None and (live.subscribers or (descriptor is None and 'local_automation_v1' not in row['payload'])):
        live.unattended_wakes = 0  # someone is watching, or the user sent this: recoveries count afresh
    if descriptor is None:
        return None
    if (live is None or (live.subscribers and _producer(descriptor['identity']) not in _ALWAYS_NOTED)
            or _wakes_unviewed_parent(authority, ref.session_id, live, descriptor)):
        # The claim left a closed row closed for a note; the turn reopens it as any first turn does.
        await reopen_for_turn(authority, ref)
        return None
    from gateway.session_persistence import authority_persistence
    from gateway.session_viewer_close import _physical_target
    metadata = {'completion_note': sorted(set(descriptor.get('identities') or ()) | {descriptor['identity']})}
    metadata.update({key: descriptor[key] for key in ('display_text', 'notification_category', 'plugin_card')
                     if key in descriptor})
    target = _physical_target(authority, ref.session_id)
    # Keyed by its admission: a claim is never replayed, and this keeps a write retry exact.
    await _write_note(authority, ref, live, partial(
        authority_persistence(authority).messages.append_completion_note, target, row['admission_id'], row['payload']['text'],
        descriptor.get('display_kind', 'internal_notification'), metadata))
    refresh = getattr(authority.runner, '_refresh_agent_cache_message_count', None)
    if refresh is not None:  # the owner's own row: a cached agent stays, as after a turn's writes
        await refresh(live.route, target)
    if 'plugin_card' in descriptor:  # viewers attached now paint it; a later one hydrates the row
        card = {**descriptor['plugin_card'], 'text': descriptor['display_text']}
        live.event_stream.publish(ref.session_id, card, event_type='plugin.card')
    authority.pending_results[row['admission_id']] = {'result': {'final_response': '', 'messages': []}, 'usage': {}}
    return ''
