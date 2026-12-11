"""Boot-time reconciliation for fenced sessions (``unknown`` admissions).

A turn lost across an owner crash is fenced ``unknown`` by
``admissions.recover`` and pauses its session's FIFO: only an operator
Discard (``hermes sessions discard``) or the owner's own resolution clears
it. In practice fences sat for hours because nothing at boot owned them.
Unattended admissions (cron, automation, kanban, webhooks) already settle
themselves at boot (``gateway.session_unattended_unknown``); this module is
the same reconciliation for the remaining, person-submitted rows.

Why failing closed at boot is sound: the profile ownership lock admits
exactly one owner process per profile store, and ``begin_epoch`` has
already advanced the epoch before this runs. An ``unknown`` row whose
``owner_epoch`` differs from the new epoch was being executed by a process
that no longer exists, so its execution cannot exist in this process and
its outcome can never be captured by a live owner. Such a row settles
through the same resolution a person's Discard uses
(``store.admissions.resolve_unknown``): terminal ``interrupted``, never
requeued or replayed, with a Hermes transcript notice committed in the
same transaction, and a log line naming the session and the admission.

A row stamped with the CURRENT epoch is never touched: its execution may
still exist in this process (a turn fenced in-process, e.g. a lost managed
worker), so it keeps waiting for its owner or an operator, exactly as
before.

Strict hold (opt-in): ``gateway.strict_unknown_hold: true`` in the
profile's config.yaml, or ``HERMES_GATEWAY_STRICT_UNKNOWN_HOLD=1`` in the
environment (env wins), preserves the pre-reconciliation behavior: every
``unknown`` row is left in place for manual Discard, and each one is named
in a log line so the hold is visible instead of silent.
"""
from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)

ENV_FLAG = 'HERMES_GATEWAY_STRICT_UNKNOWN_HOLD'


def strict_unknown_hold() -> bool:
    """The opt-in strict hold: env first, then the profile's config.yaml."""
    env = os.environ.get(ENV_FLAG)
    if env is not None:
        return env.strip().lower() in ('1', 'true', 'yes', 'on')
    try:
        from hermes_cli.config import load_config_readonly
        config = load_config_readonly()
        gateway_cfg = config.get('gateway') if isinstance(config, dict) else None
        if isinstance(gateway_cfg, dict):
            return bool(gateway_cfg.get('strict_unknown_hold'))
    except Exception:
        logger.debug('strict_unknown_hold: config read failed; defaulting to reconcile', exc_info=True)
    return False


def reconcile_unknown_at_boot(store, epoch, *, strict=None) -> int:
    """Fail closed every dead-owner ``unknown`` admission. Synchronous; runs
    off the owner loop, right after ``admissions.recover`` and the
    unattended settle, before any FIFO is scheduled. Returns the number of
    admissions reconciled."""
    if strict is None:
        strict = strict_unknown_hold()
    from gateway.session_authority import admission_row
    rows = [admission_row(record) for record in store.admissions.list_unknown()]
    if strict:
        for row in rows:
            logger.warning(
                'Boot reconciliation: session %s admission %s held unknown '
                '(strict_unknown_hold is on; resolve it with hermes sessions discard)',
                row['target_session_id'], row['admission_id'])
        return 0
    from agent.turn_failure_copy import BOOT_RECONCILED_NOTICE
    from gateway.session_ingress_media import release_admission_media
    from persistence.core.errors import AuthorityRefusal
    reconciled = 0
    for row in rows:
        if row['owner_epoch'] == epoch:
            # Fenced inside THIS process: its execution may still exist here.
            continue
        try:
            store.admissions.resolve_unknown(
                epoch=epoch, admission_id=row['admission_id'], generation=row['generation'],
                notice=BOOT_RECONCILED_NOTICE)
        except AuthorityRefusal as exc:
            logger.warning(
                'Boot reconciliation: fenced admission %s on session %s left unknown: %s',
                row['admission_id'], row['target_session_id'], exc.reason)
            continue
        release_admission_media(store, row['admission_id'])
        reconciled += 1
        logger.warning(
            'Boot reconciliation: session %s admission %s failed closed as interrupted '
            '(owner epoch %s cannot exist in this process, current epoch %s); '
            'the session queue may proceed',
            row['target_session_id'], row['admission_id'], row['owner_epoch'], epoch)
    return reconciled
