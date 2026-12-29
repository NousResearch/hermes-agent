"""Queued input behind a turn that skipped the compression hold goes back through fresh admission.

A turn marked ``deferred_session`` started on a snapshot taken while a background compression held
the session. Its queued follow-up must not run recursively on that turn's in-memory messages and
inherit the marker: normal admission reloads the history, rechecks the message limit and holds or
marks the follow-up for itself. The marker routes the hand-back even once its holder has finished
(``active()`` false): the in-memory messages are still the uncompressed snapshot.

The follow-up returns to the adapter FIFO head exactly as the recursion cap returns one
(``_requeue_at_depth_cap``), so queue order and the adapter's post-handler drain are reused. An
event-less leftover /steer on an authority-run row no adapter drain follows goes back on the turn's
receipt instead, as on the compression-exhausted reset.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from agent.compaction.persistence.locks import deferred_session
from gateway.platforms.event import MessageEvent
from gateway.session import SessionSource


def stale_goal(runner: Any, session_id: str | None, event: MessageEvent | None) -> bool:
    """Discard obsolete goals before either recursion or queue hand-back."""
    return (event is not None and runner._is_goal_continuation_event(event)
            and not runner._goal_still_active_for_session(session_id, event._goal_round))


def defers_to_admission() -> bool:
    """True for any follow-up queued behind a turn that ran on a deferred snapshot."""
    return deferred_session.get() is not None


def finish_without_recursion(
    runner: Any, session_id: str | None, session_key: Optional[str], source: SessionSource,
    pending_event: Optional[MessageEvent], pending: Optional[str],
) -> bool:
    """Finish stale goals or hand detached follow-ups back before reusing in-memory history."""
    if stale_goal(runner, session_id, pending_event):
        logging.getLogger("gateway.run").info("Discarding stale goal continuation for session %s", session_key or "?")
        return True
    if not defers_to_admission():
        return False
    if pending_event is None and pending and session_key and not runner._adapter_drains_after_turn(session_key):
        runner._return_steer_on_receipt(session_key, pending)
    else:
        runner._requeue_at_depth_cap(session_key, source, pending_event, pending)
    return True


def pending_wake(runner, result, adapter, source, session_key, media_placeholder):
    """Run only receipted wakes during shutdown. The spool owns the queued user messages."""
    if not (result and adapter and session_key):
        return None, None
    head = getattr(adapter, "_pending_messages", {}).get(session_key)
    if runner._defer_past_failed_settlement(result, adapter, source, session_key, head):
        return None, None
    wake = runner._take_wake_admitted_before_drain(session_key, adapter)
    return (wake, wake.text or media_placeholder(wake)) if wake is not None else (None, None)
