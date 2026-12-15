"""A turn a process death cut short resumes on the next boot, unattended (Teknium ruling).

A crash, reboot or SIGKILL leaves the turn's admission ``started``; boot recovery fences it
``unknown``. A SIGTERM whose drain cap interrupted the turn leaves it ``started`` too
(``left_for_boot_resume``), so both reach the same place. ``resume_recovered_lost_turns`` then
queues each fresh one again in its own FIFO place, ahead of anything a person queued behind it,
for local (Desktop/TUI/CLI) and messaging sessions and automation wakes alike. Its execution is
NOT a replay of the dead request: ``crash_resume_scope`` makes the turn runner hand the model the
gateway's existing recovery note (tools may already have run; inspect state before redoing).

Bounded by ``desktop.auto_continue`` (``enabled``, ``freshness_minutes``, ``max_attempts``), the
knob the Desktop's attach-time auto-continue already reads: one resume per interruption, and a
turn that dies again on every boot stops after ``max_attempts`` resumes. A user's Stop settles the
turn and is never resumed; cron keeps its own fire semantics, a Kanban card its dispatcher's.
"""
from __future__ import annotations

import logging
import time
from contextlib import contextmanager
from contextvars import ContextVar

logger = logging.getLogger(__name__)

_crash_resume: ContextVar[dict | None] = ContextVar('crash_resume', default=None)
_FRESHNESS_MINUTES_DEFAULT = 15
_MAX_ATTEMPTS_DEFAULT = 2


def auto_continue_settings(profile_dir) -> tuple[bool, float, int]:
    """``(enabled, freshness window in seconds, max attempts)`` from the profile's ``desktop.auto_continue``."""
    from hermes_cli.config_effective import load_user_config_effective
    from utils import is_truthy_value
    try:
        loaded = load_user_config_effective(profile_dir / 'config.yaml')
    except Exception:  # health: allow BLE001 -- one profile's bad config must not abort boot recovery
        logger.warning('Unreadable config.yaml in %s: lost turns are not resumed this boot', profile_dir,
                       exc_info=True)
        return False, 0.0, 0
    desktop = loaded.get('desktop') if isinstance(loaded, dict) else None
    cfg = desktop.get('auto_continue') if isinstance(desktop, dict) else None
    cfg = cfg if isinstance(cfg, dict) else {}
    try:
        minutes = float(cfg.get('freshness_minutes', _FRESHNESS_MINUTES_DEFAULT))
    except (TypeError, ValueError):
        minutes = float(_FRESHNESS_MINUTES_DEFAULT)
    try:
        attempts = max(0, int(cfg.get('max_attempts', _MAX_ATTEMPTS_DEFAULT)))
    except (TypeError, ValueError):
        attempts = _MAX_ATTEMPTS_DEFAULT
    return is_truthy_value(cfg.get('enabled'), default=True), max(0.0, minutes) * 60.0, attempts


def resume_recovered_lost_turns(store, epoch) -> list[str]:
    """Boot recovery, right after ``admissions.recover`` fenced lost turns ``unknown``: requeue the
    resumable ones before the unattended settle and the person's-turn pause see them. Synchronous;
    runs off the owner loop. *store* is the profile's storage interface handle."""
    from persistence.authority.vocabulary import CRON_PRINCIPAL_ID
    enabled, window, max_attempts = auto_continue_settings(store.scope.profile_dir)
    if not enabled or max_attempts <= 0:
        return []
    resumed = store.admissions.resume_lost(epoch=epoch, cutoff=time.time() - window, max_attempts=max_attempts,
                                           skip_principals=(CRON_PRINCIPAL_ID,))
    for admission_id in resumed:
        logger.info('Turn %s lost when the gateway stopped is queued to resume (profile=%s)',
                    admission_id, store.scope.hermes_home_key)
    return resumed


@contextmanager
def crash_resume_scope(payload):
    """Bind the executing admission's ``crash_resume_v1`` marker (None for an ordinary turn)."""
    marker = payload.get('crash_resume_v1') if isinstance(payload, dict) else None
    token = _crash_resume.set(marker if isinstance(marker, dict) else None)
    try:
        yield
    finally:
        _crash_resume.reset(token)


def crash_resume_active() -> bool:
    """True while the executing turn is a resume of a turn a process death cut short."""
    return _crash_resume.get() is not None


def crash_resume_message(reason, original, *, interactive, history) -> tuple[str, str]:
    """``(model message, persisted user row)`` for a resumed turn: main's recovery note (the one
    the messaging auto-resume sends). The lost request already sits in the transcript when the dead
    turn got that far; otherwise the note quotes it, so the resume never answers nothing."""
    from gateway.run import build_resume_recovery_note
    note = build_resume_recovery_note(reason or 'restart_interrupted', '', interactive=interactive, history=history)
    text = original.strip() if isinstance(original, str) else ''
    if text and not any(m.get('role') == 'user' and isinstance(m.get('content'), str) and text in m['content']
                        for m in history or ()):
        note += f'\n\nThe interrupted request was:\n\n{text}'
    return note, note


def left_for_boot_resume(authority, row, captured) -> bool:
    """A turn the gateway's own shutdown interrupted (never a user's Stop: the cause is the one the
    turn recorded) stays ``started`` instead of settling, so the next boot resumes it exactly as it
    resumes a turn a crash left behind. Cron and Kanban rows settle as before."""
    from gateway.run import _INTERRUPT_REASON_GATEWAY_RESTART, _INTERRUPT_REASON_GATEWAY_SHUTDOWN
    from gateway.session_persistence import authority_persistence
    from persistence.authority.vocabulary import CRON_PRINCIPAL_ID
    result = (captured or {}).get('result') or {}
    if result.get('interrupt_message') not in (_INTERRUPT_REASON_GATEWAY_RESTART, _INTERRUPT_REASON_GATEWAY_SHUTDOWN):
        return False
    if row.get('principal_id') == CRON_PRINCIPAL_ID or 'kanban_card_v1' in (row.get('payload') or {}):
        return False
    try:
        enabled, _window, max_attempts = auto_continue_settings(authority_persistence(authority).scope.profile_dir)
    except Exception:
        logger.debug('auto-continue settings unreadable; settling turn %s', row.get('admission_id'), exc_info=True)
        return False
    if not enabled or max_attempts <= 0:
        return False
    logger.info('Turn %s interrupted by the gateway stopping is left for the next boot to resume', row['admission_id'])
    return True
