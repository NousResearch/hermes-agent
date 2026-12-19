"""An ``unknown`` turn nobody is waiting on settles as interrupted (#134889 GW-10, #139532).

A turn lost across an owner restart is fenced ``unknown`` and pauses its session's FIFO, because
only the person who sent it knows whether to resend it. An automation delivery has no such person:
a cron run (``CRON_PRINCIPAL_ID``), a process completion or heartbeat (``automation:<route>``,
``local_automation_v1``, a native envelope's ``automation`` block) or a webhook delivery
(``webhook_delivery``) or a Kanban card attempt (``kanban_card_v1``, set by the dispatcher). Pausing on it stalls every message queued behind it until an operator
notices (a Bot Chat sat ten hours behind one).

Such a row settles through the same fenced resolution a person's Discard uses
(``admissions.resolve_unknown``): terminal ``interrupted``, never requeued or replayed, with a
Hermes transcript notice committed in the same transaction. No second recovery store.
"""
from __future__ import annotations

import logging

from persistence.authority.vocabulary import CRON_PRINCIPAL_ID

logger = logging.getLogger(__name__)


def is_unattended(row) -> bool:
    """True for an admission no person submitted (so nobody can be asked to resend it)."""
    principal = row.get('principal_id') or ''
    if principal == CRON_PRINCIPAL_ID or principal.startswith('automation:'):
        return True
    payload = row.get('payload') or {}
    native = payload.get('native_text_v1') or {}
    # A webhook delivery: the provider already got its 202 and nobody can be asked to resend it.
    # A Kanban card attempt (#134889 KB-8): the dispatcher's marker, committed only by
    # ``SessionAuthority.submit(_kanban_card=...)``; a card row main minted without it still pauses.
    return ('local_automation_v1' in payload or 'kanban_card_v1' in payload
            or 'automation' in native or 'webhook_delivery' in native)


def _unattended_unknown(records):
    from gateway.session_authority import admission_row
    # Resolution settles the whole execution. Even a single human message in a
    # batch requires an explicit decision, regardless of which item came first.
    groups = {}
    for record in records:
        if record.status == 'unknown':
            key = record.target_session_id, record.owner_epoch, record.generation
            groups.setdefault(key, []).append(admission_row(record))
    return [group[0] for group in groups.values() if all(map(is_unattended, group))]


def _end_cron_run_session(store, session_id: str, outcome: str | None) -> None:
    """Close a cron run's own session once its lost admission settles terminal, so Inbox
    does not leave a finished or interrupted run badged as running (#171478)."""
    record = store.sessions.get(session_id)
    if record is None or (record.user_id != CRON_PRINCIPAL_ID and record.created_source != 'cron'):
        return
    tip = store.lineage.tip(session_id) or session_id
    end_reason = 'cron_complete' if outcome == 'completed' else 'cron_incomplete_no_output'
    store.sessions.end(tip, end_reason)


def settle_recovered_unattended(store, epoch) -> int:
    """Boot recovery, right after ``admissions.recover`` fenced lost turns ``unknown`` and before
    any FIFO is scheduled: settle every unattended one and warn about each person's lost turn,
    which stays a barrier even when no route or adapter recovers to show its pause notice.
    Synchronous; runs off the owner loop. *store* is the profile's storage interface handle."""
    from agent.turn_failure_copy import AUTOMATION_INTERRUPTED_NOTICE
    from gateway.session_ingress_media import release_admission_media
    from persistence.core.errors import AuthorityRefusal
    records = store.admissions.list_unknown()
    # A detached worker this owner could not verify keeps its execution out of every settlement: the
    # owner's re-check names that session and its remedy, and /discard is refused for it.
    held = {hold['admission_id'] for hold in store.worker_executions.detached_holds(epoch=epoch)}
    held_executions = {(r.target_session_id, r.owner_epoch, r.generation) for r in records if r.admission_id in held}
    records = [r for r in records if (r.target_session_id, r.owner_epoch, r.generation) not in held_executions]
    unattended = _unattended_unknown(records)
    executions = {(row['target_session_id'], row['owner_epoch'], row['generation']) for row in unattended}
    for record in records:
        if (record.target_session_id, record.owner_epoch, record.generation) not in executions:
            logger.warning('Session %s admission %s (profile=%s) remains unknown_execution; queued input is '
                           'blocked, not replayed. Use /discard (Slack: /hermes discard) to acknowledge the '
                           'lost turn, or /reset', record.target_session_id, record.admission_id,
                           store.scope.hermes_home_key)
    settled = 0
    for row in unattended:
        try:
            resolved = store.admissions.resolve_unknown(
                epoch=epoch, admission_id=row['admission_id'],
                generation=row['generation'], notice=AUTOMATION_INTERRUPTED_NOTICE,
            )
        except AuthorityRefusal as exc:
            logger.warning('Lost automation admission %s left unknown: %s', row['admission_id'], exc.reason)
            continue
        if row.get('principal_id') == CRON_PRINCIPAL_ID:
            _end_cron_run_session(store, row['target_session_id'], resolved.outcome)
        release_admission_media(store, row['admission_id'])
        settled += 1
        logger.info('Lost automation admission %s on session %s settled interrupted (not replayed)',
                    row['admission_id'], row['target_session_id'])
    return settled


async def settle_unattended_unknown(authority, ref) -> bool:
    """The drain found an ``unknown`` head (fenced in this owner, e.g. a lost managed worker):
    settle the unattended ones through the owner's resolution. True when any settled, so the
    drain re-reads its FIFO instead of pausing; a person's ``unknown`` row still pauses it."""
    import asyncio

    from agent.turn_failure_copy import AUTOMATION_INTERRUPTED_NOTICE
    from gateway.session_persistence import authority_persistence
    from persistence.core.errors import AuthorityRefusal
    store = authority_persistence(authority)
    rows = await asyncio.to_thread(store.admissions.list, session_id=ref.session_id)
    settled = False
    for row in _unattended_unknown(rows):
        try:
            resolved = await authority.resolve_unknown_as_owner(
                ref, row['admission_id'], row['generation'], notice=AUTOMATION_INTERRUPTED_NOTICE,
            )
        except AuthorityRefusal as exc:
            logger.warning('Lost automation admission %s left unknown: %s', row['admission_id'], exc.reason)
            continue
        if row.get('principal_id') == CRON_PRINCIPAL_ID:
            await asyncio.to_thread(_end_cron_run_session, store, row['target_session_id'], resolved.outcome)
        settled = True
    return settled
