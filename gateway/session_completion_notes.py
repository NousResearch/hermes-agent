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
except a local cron result, which is always a note; messaging, ``/loop``, goal and heartbeat wakes never
reach here. A local Kanban wake is a resume (below): a finished card the session subscribed to.

A result the parent carries on from (``resumes_parent``: an async delegation's final result, a
background process's exit) runs as a turn with no viewer too. A viewer going away is not the user
ending the work: a laptop asleep, a dropped socket or a closed browser tab leaves the session's plan
mid-flight, and the parent dispatched that work to carry on when it finished. Only a chat the user
closed (exit, /new, a resume or branch switch, or a deliberate archive, which also parks the viewers
attached to it: ``session_viewer_close.park_viewers``) keeps its results as notes, and
a finished Kanban card is a note only in a chat the user archived: a board keeps its pipeline moving
through the chat that subscribed to it after exit or /new, as it always did. An async delegation whose
final result has a failed child (``wakes_parent``) is a resume too, bounded: at most
``UNATTENDED_WAKE_LIMIT`` failed-result wakes in a row while nobody watches. Only failed delegations
spend that limit: successful results and process exits, whatever their exit code, are not counted.
"""
import json
from functools import partial

# ``_completion_delivery_identity`` kinds: an async delegation's result, a background process's exit
# and its watch-pattern notices.
_NOTED_PRODUCERS = frozenset({'async_delegation', 'completion', 'watch_match', 'watch_disabled'})
# A cron result for a local chat (``session_cron.deliver_to_local_chat``) is finished text: a note
# with or without a viewer, since a turn over it would only spend a model call (#143547 CRON-11).
# A plugin card (``gateway/plugin_cards.py``) is never a turn either, on a local or a messaging route.
_ALWAYS_NOTED = frozenset({'cron', 'plugin-card'})
_NATIVE_NOTED = frozenset({'plugin-card'})
# A finished card a local chat subscribed to (``gateway/wake.py``) is a turn with or without a viewer,
# except in a chat the user archived (``_archived_by_user``). Exit, /new and a TUI close do not stop it.
_RESUMING_PRODUCERS = frozenset({'kanban-wake'})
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
        return local if _producer(local['identity']) in _NOTED_PRODUCERS | _ALWAYS_NOTED | _RESUMING_PRODUCERS else None
    native = (payload.get('native_text_v1') or {}).get('automation')
    return native if native is not None and _producer(native['identity']) in _NATIVE_NOTED else None


def reopens_at_claim(authority, ref, row):
    """Whether *row*'s claim reopens the finalized conversation it lands in, under the claim's storage retry.
    A note leaves it closed, and most completions decide note or turn only when they run
    (``note_if_unviewed``). A Kanban wake is a turn unless the user archived the chat, so it reopens here:
    after the claim, one locked write would end the card's only wake as failed."""
    descriptor = _noted_descriptor(row)
    if descriptor is None:
        return True
    if _producer(descriptor['identity']) not in _RESUMING_PRODUCERS:
        return False
    from gateway.session_viewer_close import watched
    live = authority.sessions.get(ref.session_id)
    return (live is not None and watched(live)) or not _archived_by_user(_session_row(authority, ref.session_id))


def _closed_by_user(authority, session_id):
    """The user ended this chat's work: exit or /new refused its dispatches (``refuse_for_session``,
    held in memory), its close is still pending in ``pending_closes`` (re-armed from the store after a
    restart, while its FIFO is busy), or its row ended for a reason recovery does not resume (which
    outlives a restart). An orphan reap (the last viewer vanished) and an agent close are not the user's.
    A wake in a closed chat would also run its re-dispatched child inside the wake turn, refused the
    background."""
    from agent.subagents.background import refused_for_session
    from gateway.session_viewer_close import ORPHAN_REASONS
    # A close still pending (its FIFO was busy) outlives a restart in ``pending_closes``; the refusal does not.
    pending = authority.pending_closes.get(session_id)
    if refused_for_session((authority.profile_id, session_id)) or (
            pending is not None and pending.reason not in ORPHAN_REASONS):
        return True
    from persistence.conversation.sessions import RECOVERABLE_END_REASONS
    row = _session_row(authority, session_id)
    return row is not None and ((bool(row.ended_at) and row.end_reason not in RECOVERABLE_END_REASONS)
                                or _archived_by_user(row))


def _session_row(authority, session_id):
    from gateway.session_persistence import authority_persistence
    from gateway.session_viewer_close import _physical_target
    return authority_persistence(authority).sessions.get(_physical_target(authority, session_id))


def _archived_by_user(row):
    """A deliberate archive, not the idle sweep's ``auto_archived`` (#173667)."""
    return row is not None and bool(row.archived) and not row.auto_archived


def _wakes_unviewed_parent(authority, session_id, live, descriptor):
    """A result the parent carries on from (``resumes_parent``) or a failed async delegation
    (``wakes_parent``) with no viewer attached: the parent dispatched that work and is waiting on it,
    so it runs as the parent's turn instead of stalling until a human returns. Not in a chat the user
    closed (``_closed_by_user``), or for a local Kanban wake, archived; a failed delegation not past
    ``UNATTENDED_WAKE_LIMIT`` (a process exit is a resume whatever its exit code)."""
    failed = descriptor.get('wakes_parent')
    kanban = _producer(descriptor['identity']) in _RESUMING_PRODUCERS
    if not (failed or kanban or descriptor.get('resumes_parent')):
        return False
    if _archived_by_user(_session_row(authority, session_id)) if kanban else _closed_by_user(authority, session_id):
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


_BUDGETED_JOB_ADMISSION_PREFIX = "budgeted_job_admission:"


async def claim_budgeted_job_turn(authority, session_id: str, row: dict) -> bool:
    """Claim or consume a budgeted-job session's single-shot launch turn before execution.

    Only the very first finite user turn claims the job (recording its ``admission_id`` in
    ``state_meta`` and returning ``True``). Any later user turn (including ``--resume <id> -q``
    or interactive resume) marks it ``"done"`` and returns ``False``. Background completion
    descriptors never mutate this state.
    """
    if _noted_descriptor(row) is not None or 'local_automation_v1' in row['payload']:
        return False
    from gateway.session_persistence import authority_persistence
    from gateway.session_policy import policy_for_source
    from gateway.session_runtime_workers import tracked_write
    sessions = getattr(authority, "sessions", None)
    live = sessions.get(session_id) if isinstance(sessions, dict) else None
    policy = policy_for_source(authority.runner, live.source) if live is not None else None
    if not bool(getattr(policy, 'budgeted_job', False)):
        return False
    meta = authority_persistence(authority).state_meta
    meta_key = _BUDGETED_JOB_ADMISSION_PREFIX + session_id
    existing = meta.get(meta_key)
    finite = row['payload'].get('finite') is True
    if existing == row['admission_id'] and finite:
        return True
    new_val = row['admission_id'] if (existing is None and finite) else "done"
    if live is not None and new_val != "done":
        live.job_viewers = frozenset(live.subscribers)
    if existing != new_val:
        await tracked_write(authority, partial(meta.set, meta_key, new_val))
    return new_val == row['admission_id']


def _budgeted_job_active(authority, session_id, live, policy) -> bool:
    """Whether a background result still belongs to the one-shot job, so it is a note and not a turn.
    The job is over once a later user turn ran, or once its launch turn settled and someone reopened the
    session. The client that launched it may still be attached while it exits; that is not a reopen."""
    if not bool(getattr(policy, 'budgeted_job', False)):
        return False
    from gateway.session_persistence import authority_persistence
    store = authority_persistence(authority)
    launch = store.state_meta.get(_BUDGETED_JOB_ADMISSION_PREFIX + session_id)
    if launch is None or launch == "done":
        return launch is None
    record = store.admissions.get(admission_id=launch)
    if record is not None and record.status != 'terminal':
        return True
    return not any(key not in live.parked and key not in live.job_viewers for key in live.subscribers)


async def note_if_unviewed(authority, ref, row):
    """The claimed *row*'s response when it was written as a note instead of running, else None.
    It is the FIFO head, so the note lands after every input committed before it and before every
    input committed after; the viewer check and the decision share one loop step."""
    descriptor = _noted_descriptor(row)
    from gateway.session_viewer_close import watched
    from gateway.session_policy import policy_for_source
    from gateway.session_runtime_workers import tracked_write
    live = authority.sessions.get(ref.session_id)
    policy = policy_for_source(authority.runner, live.source) if live is not None else None
    if live is not None and (watched(live) or (descriptor is None and 'local_automation_v1' not in row['payload'])):
        live.unattended_wakes = 0  # someone is watching, or the user sent this: recoveries count afresh
    if descriptor is None:
        return None
    if live is None or (not _budgeted_job_active(authority, ref.session_id, live, policy) and (
        (watched(live) and _producer(descriptor['identity']) not in _ALWAYS_NOTED)
        or _wakes_unviewed_parent(authority, ref.session_id, live, descriptor)
    )):
        # The claim left a closed row closed for a note; the turn reopens it as any first turn does, except
        # a Kanban wake's row its claim already reopened, and a finished cron run about to refuse this input.
        from gateway.session_cron import refuses_input
        kanban = _producer(descriptor['identity']) in _RESUMING_PRODUCERS
        stored = _session_row(authority, ref.session_id) if kanban else None
        if (stored is None or stored.end_reason is not None) and not refuses_input(authority, ref, row):
            await reopen_for_turn(authority, ref)
        return None
    from gateway.session_persistence import authority_persistence
    from gateway.session_viewer_close import _physical_target
    from session_rules.display_kinds import notice_presentation
    # A note is always a producer's result: it declares notice presentation.
    metadata = notice_presentation({'completion_note': sorted(set(descriptor.get('identities') or ()) | {descriptor['identity']})})
    metadata.update({key: descriptor[key] for key in ('display_text', 'notification_category', 'plugin_card')
                     if key in descriptor})
    target = _physical_target(authority, ref.session_id)
    # Keyed by its admission: a claim is never replayed, and this keeps a write retry exact.
    await tracked_write(authority, partial(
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
