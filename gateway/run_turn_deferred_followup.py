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

from typing import Any, Optional

from agent.compression_lock_attestation import deferred_session
from gateway.platforms.event import MessageEvent
from gateway.session import SessionSource


def defers_to_admission() -> bool:
    """True for any follow-up queued behind a turn that ran on a deferred snapshot."""
    return deferred_session.get() is not None


def hand_back_to_admission(
    runner: Any, session_key: Optional[str], source: SessionSource,
    pending_event: Optional[MessageEvent], pending: Optional[str], result: Any,
) -> Any:
    """Return the dequeued follow-up to the FIFO head for the adapter drain; *result* ends this chain."""
    if pending_event is None and pending and session_key and not runner._adapter_drains_after_turn(session_key):
        runner._return_steer_on_receipt(session_key, pending)
    else:
        runner._requeue_at_depth_cap(session_key, source, pending_event, pending)
    return result
