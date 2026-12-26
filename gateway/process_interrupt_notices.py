"""Owed death notices and refused-injection settling for the gateway process watcher.

A background process killed by lifecycle cleanup (``agent_close`` / ``kill_all`` /
``gateway_shutdown`` / ``gateway_restart``) — or found dead when the gateway came back —
that carried a completion contract (``notify_on_complete`` / ``persist_on_release``) owed
its owner a death notice. The helpers here keep that notice on the SAME wake chain as a
completion notification (see ``terminal_backends.process_registry_results`` for the
durable receipt ledger and ``ProcessCheckpointMixin.arm_interrupt_notices`` for the boot
replay) and never let it go silent.
"""

from agent.completion_notices.rendering import format_process_notification
from agent.retry_utils import jittered_backoff
from gateway.warning_notifications import present_notification
from terminal_backends import process_registry_results as _receipts

import logging
from typing import Any, Callable

logger = logging.getLogger("gateway.run_notifications")

# Process-watcher retries of a refused completion: ~5 min at the default 5 s check interval.
MAX_COMPLETION_INJECTION_ATTEMPTS = 8
COMPLETION_INJECTION_RETRY_MAX_DELAY = 60


def final_notice_warranted(notify_mode: str, exit_code, interrupted_death: bool) -> bool:
    """Whether a finished process warrants the plain chat notice in this mode; an owed
    death notice (``interrupted_death``) always does."""
    return bool(interrupted_death or notify_mode in {"concise", "all", "result"} or (
        notify_mode == "error" and exit_code not in {0, None}))


__all__ = [
    "COMPLETION_INJECTION_RETRY_MAX_DELAY",
    "MAX_COMPLETION_INJECTION_ATTEMPTS",
    "ProcessInterruptNoticeMixin",
    "final_notice_warranted",
]


class ProcessInterruptNoticeMixin:
    """Death-notice bookkeeping and refusal settling for the process watcher."""

    # Provided by the sibling mixins of GatewayNotificationsMixin; declared for typing.
    _build_process_completion_event: Callable[..., Any]
    _completion_delivery_identity: Callable[..., Any]
    _completion_event_scope: Callable[..., Any]
    _format_process_final_message: Callable[..., Any]
    _send_watcher_message: Callable[..., Any]

    @staticmethod
    def _session_death_interrupted(session) -> bool:
        """True when the process's death owed its owner an interruption notice (see
        ``terminal_backends.process_registry_results.needs_interrupt_notice``): a lifecycle kill or a
        downtime loss of a completion-contract holder. Such deaths are delivered even when
        the kill sweep forced ``consume_output`` — that mark means the KILLER took the
        output, not that the agent ever learned the task died."""
        try:
            return bool(_receipts.needs_interrupt_notice(session))
        except Exception:  # health: allow BLE001 -- a broken notice predicate must never take down the watcher
            return False

    @staticmethod
    def _mark_interrupt_notice(session_id: str) -> None:
        """Stamp the receipt's owed death notice delivered (best-effort; an undelivered stamp
        means the next gateway boot replays the notice — duplicates beat silence)."""
        try:
            _receipts.mark_interrupt_notice_delivered(session_id)
        except Exception:  # health: allow BLE001 -- the notice is already sent; a stamp failure must not raise
            logger.debug("Could not mark interruption notice delivered for %s", session_id, exc_info=True)

    async def _settle_refused_completion(
        self, completion_evt, *, session_id: str, attempts: int, interval: float, notify_mode: str,
    ) -> tuple[str, int, float]:
        """Disposition after a refused completion injection: ``("retry", ...)`` to offer it again
        with backoff, ``("break", ...)`` when the last refusal was a lost ACK and the turn is
        committed, or ``("fallthrough", ...)`` to fall back to the plain notice instead of
        dropping it. A refusal may clear (adapter reconnecting, store draining), so retry with
        backoff for a few minutes first."""
        attempts += 1
        if attempts < MAX_COMPLETION_INJECTION_ATTEMPTS:
            return "retry", attempts, jittered_backoff(
                attempts, base_delay=max(interval, 1) * 2,
                max_delay=COMPLETION_INJECTION_RETRY_MAX_DELAY, jitter_ratio=0.0)
        if (getattr(self, 'session_authority', None) is not None
                and self._completion_delivery_identity(completion_evt) is not None):
            from gateway.session_automation import completion_admission
            try:
                # The owning profile's authority, as on the delivery path.
                async with self._completion_event_scope(completion_evt):
                    committed = completion_admission(self, completion_evt) is not None
            except Exception:
                # Failing open sends the notice; a dead watcher would send nothing.
                logger.debug("Process watcher: admission recheck failed for %s", session_id,
                             exc_info=True)
                committed = False
            if committed:
                return "break", attempts, interval  # The last refusal was a lost ACK: the turn is committed.
        logger.warning(
            "Process watcher: completion for %s was refused %d times; falling back to the "
            "notify_mode=%s notice", session_id, attempts, notify_mode,
        )
        return "fallthrough", attempts, interval

    async def _present_final_watcher_notice(
        self, watcher, session, *, session_id: str, platform_name: str, chat_id: str,
        thread_id: str, notify_mode: str, interrupted_death: bool,
    ) -> None:
        """Terminal disposition for a finished watched process: the plain chat notice (an owed
        death notice reads as "task interrupted"; an ordinary completion keeps the mode's text).
        Presented through the user's warning-notification setting; an owed death notice is
        stamped delivered here — the wake chain had its chances and must never replay."""
        message_text = self._format_process_final_message(session_id, session, notify_mode)
        if interrupted_death:
            notice_evt = self._build_process_completion_event(watcher, session, session_id)
            message_text = format_process_notification(notice_evt) or message_text
        # Non-zero exit is the automatic diagnostic; a clean completion is the requested result.
        await present_notification(
            lambda: self._send_watcher_message(platform_name, chat_id, thread_id, message_text, watcher),
            platform=platform_name, diagnostic=interrupted_death or session.exit_code not in {0, None})
        if interrupted_death:
            # Terminal disposition reached without an exception: never replay this one again.
            self._mark_interrupt_notice(session_id)
