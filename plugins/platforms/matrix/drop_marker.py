"""Never-silent floor for dropped authority messages in the REQUESTS room (t_e50efda9).

The requests-room gate (t_ead14519) drops everything the strict hearing rule
refuses. A dropped AGENT message deserves silence — that is what deafness means,
and reacting to agent traffic would open a fresh agent-to-agent signal path in
the one room whose whole contract is agent→Evan only. A dropped AUTHORITY
message does not: Evan posts into the fleet's ask channel and today gets no sign
his message went nowhere (t_05dbe1d3 option 3 — the floor under the #357 fix).

The floor: when the dropped sender is the authority AND no seat could possibly
have heard the message, stamp one visible warning reaction on it. "No seat"
means top-level with an empty/absent ``m.mentions.user_ids``: a thread reply
belongs to the seat that opened that thread (post-#357 it hears, others drop —
stamping there would falsely warn on traffic that gets answered), and a message
with explicit ``user_ids`` was addressed to that specific bot (its seat hears).

Anti-loop: the stamp is fire-and-forget (the drop path never awaits the network
mid-gate), sent at most once per event id (``/sync`` redelivers the same event),
and at most ``_MAX_MARKERS_PER_WINDOW`` per rolling window so a storm of
distinct dropped events cannot stamp the room without bound. Only the authority
branch can ever stamp — a non-authority sender returns before any send. The
stamp rides ``adapter._send_reaction``: ``m.reaction`` events create no turn,
are not in the reaction-trigger map, and their own-account echoes are not
learned as ask roots (ask_ledger skips annotations), so a stamp can arm nothing.

Module contract (same as ask_ledger.py / echo_guard.py): import nothing from
the adapter; the adapter passes itself in explicitly.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import deque
from typing import Any, Optional

logger = logging.getLogger(__name__)

WARNING_EMOJI = "\u26a0\ufe0f"  # "this message was dropped", distinct from ask ❓ / verdict 👍
_MAX_MARKERS_PER_WINDOW = 10
_WINDOW_SECONDS = 60.0
_SEEN_EVENTS_MAX = 2048


class _FloorState:
    """Per-adapter bookkeeping, attached lazily to the adapter instance (the
    adapter module is line-frozen; the floor owns its own state)."""

    def __init__(self) -> None:
        self.seen: deque = deque()        # event ids already stamped, FIFO for eviction
        self.seen_ids: set = set()        # same ids, O(1) membership
        self.sent_at: deque = deque()     # monotonic times of scheduled stamps
        self.tasks: set = set()           # live fire-and-forget tasks (GC anchor)


def _state(adapter: Any) -> _FloorState:
    state = getattr(adapter, "_drop_marker_state", None)
    if not isinstance(state, _FloorState):
        state = _FloorState()
        adapter._drop_marker_state = state
    return state


def _heard_by_any_seat(thread_id: Optional[str], source_content: dict) -> bool:
    """True when some seat can hear this message, so silence is not a loss.

    A thread reply belongs to the seat that opened the thread, and an explicit
    MSC3952 ``m.mentions.user_ids`` list addresses a specific bot — in both
    cases somebody answers. Only top-level traffic addressing nobody falls on
    deaf ears everywhere (the strict rule requires thread-ownership or an
    explicit mention of THAT bot; ``@room`` is neither)."""
    if thread_id:
        return True
    mentions = source_content.get("m.mentions")
    user_ids = mentions.get("user_ids") if isinstance(mentions, dict) else None
    return bool(isinstance(user_ids, list) and user_ids)


def _rate_allows(state: _FloorState) -> bool:
    now = time.monotonic()
    while state.sent_at and now - state.sent_at[0] >= _WINDOW_SECONDS:
        state.sent_at.popleft()
    return len(state.sent_at) < _MAX_MARKERS_PER_WINDOW


def _claim(state: _FloorState, event_id: str) -> bool:
    """First sighting of this event id wins the stamp; bounded memory."""
    if event_id in state.seen_ids:
        return False
    state.seen_ids.add(event_id)
    state.seen.append(event_id)
    while len(state.seen) > _SEEN_EVENTS_MAX:
        state.seen_ids.discard(state.seen.popleft())
    return True


async def _stamp(adapter: Any, room_id: str, event_id: str) -> None:
    try:
        await adapter._send_reaction(room_id, event_id, WARNING_EMOJI)
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # health: allow BLE001 -- a failed stamp must never break the drop path
        logger.debug("Matrix: requests-room drop marker send failed for %s: %s", event_id, exc)


def note_drop(adapter: Any, room_id: str, sender: str, event_id: str,
              thread_id: Optional[str], source_content: dict) -> None:
    """Log a requests-room drop (the t_ead14519 line, verbatim) and apply the
    never-silent floor for authority traffic (t_e50efda9)."""
    logger.info(
        "Matrix: requests-room drop %s from %s%s — that room hears only its authority "
        "(requests-room contract, t_ead14519)",
        event_id, sender, f" in thread {thread_id}" if thread_id else "")
    if not event_id or not adapter._is_requests_authority(sender):
        return  # deaf-by-design traffic stays silent: no agent-to-agent signal path
    if _heard_by_any_seat(thread_id, source_content):
        return  # some seat answers this message; warning on it would lie
    state = _state(adapter)
    if not _rate_allows(state) or not _claim(state, event_id):
        logger.debug("Matrix: requests-room drop marker suppressed for %s (seen or rate-limited)",
                     event_id)
        return
    state.sent_at.append(time.monotonic())
    task = asyncio.create_task(_stamp(adapter, room_id, event_id))
    state.tasks.add(task)
    task.add_done_callback(state.tasks.discard)
