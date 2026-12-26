"""Park unmentioned MSC3245 voice messages until the sender's bare @mention claims them.

Element X sends a mention typed while recording as a SEPARATE ``m.text`` event after the
voice event (which carries an empty ``m.mentions``). Under ``require_mention`` the voice is
parked instead of forgotten; a bare mention from the same sender in the same room and
thread within the window claims it. Room-root events form a separate lane, except that a
voice also counts for the thread started on it. Unmentioned voices are never downloaded or
transcribed while parked.
"""

from __future__ import annotations

import asyncio
import time
from typing import Dict, List, Optional, Tuple

CLAIM_WINDOW_SECONDS = 120.0
# How long a bare mention waits for a voice from the same /sync batch that is still being gated.
SETTLE_TIMEOUT_SECONDS = 5.0
# Voices a sender can have parked per room at once, across all its threads (oldest by arrival
# dropped beyond this). Known
# limit: if this many (or more) newer voices park while a bare mention is still settling, the
# older voice it was owed is dropped and the mention is answered as text, as on main.
MAX_PARKED_PER_SENDER = 4

# (voice event_id, content, relates_to)
ParkedVoice = tuple[str, dict, dict]


def has_voice_marker(content: dict) -> bool:
    """The single MSC3245 voice-message check (shared with the adapter's media classifier)."""
    return content.get("org.matrix.msc3245.voice") is not None


def is_voice_event(content: dict) -> bool:
    return content.get("msgtype") == "m.audio" and has_voice_marker(content)


class VoiceGate:
    """One voice being gated; ``seq`` orders voices from the same sender by arrival."""

    __slots__ = ("done", "event_id", "seq")

    def __init__(self, seq: int, event_id: str = "") -> None:
        self.seq = seq
        self.event_id = event_id
        self.done = asyncio.Event()


def _started_thread(entry: tuple, thread_id: Optional[str]) -> bool:
    """A room-root voice is the root of the thread a mention was sent in."""
    return thread_id is not None and entry[2] is None and entry[3][0] == thread_id


class ParkedVoices:
    def __init__(self) -> None:
        # (room_id, sender) -> parked voices as (parked_at, seq, thread_id, voice), ordered by seq and
        # bounded across the sender's threads; thread_id None is the room root.
        self._parked: dict[tuple[str, str], list[tuple[float, int, Optional[str], ParkedVoice]]] = {}
        # (room_id, sender, thread_id) -> every voice of that sender still being gated. mautrix runs one
        # /sync batch's events as concurrent tasks, so a voice may still be awaiting room
        # identity when its bare mention is handled -- and a sender can have several in flight.
        self._inflight: dict[tuple[str, str, Optional[str]], list[VoiceGate]] = {}
        # Same lane key -> seq of the last claimed voice while gates were in flight, so an
        # older voice finishing late never parks after (and outlives) that claim.
        self._floor: dict[tuple[str, str, Optional[str]], int] = {}
        self._next_seq = 0

    def _prune(self) -> None:
        cutoff = time.monotonic() - CLAIM_WINDOW_SECONDS
        kept = {k: [e for e in v if e[0] >= cutoff] for k, v in self._parked.items()}
        self._parked = {k: v for k, v in kept.items() if v}

    def _root_gates(self, room_id: str, sender: str, thread_id: Optional[str]) -> list[VoiceGate]:
        """The gate of a room-root voice that ``thread_id`` was started on, while it is in flight."""
        if thread_id is None:
            return []
        return [g for g in self._inflight.get((room_id, sender, None), ()) if g.event_id == thread_id]

    def pending(self, room_id: str, sender: str, *, thread_id: Optional[str] = None) -> bool:
        """Cheap pre-check: an unexpired voice is parked or one is still being gated."""
        if (room_id, sender, thread_id) in self._inflight or self._root_gates(room_id, sender, thread_id):
            return True
        cutoff = time.monotonic() - CLAIM_WINDOW_SECONDS
        return any(e[0] >= cutoff and (e[2] == thread_id or _started_thread(e, thread_id))
                   for e in self._parked.get((room_id, sender), ()))

    def mark(self) -> int:
        """Arrival limit for a bare mention: only voices that began before this may be claimed."""
        return self._next_seq

    def begin(self, room_id: str, sender: str, *, thread_id: Optional[str] = None,
              event_id: str = "") -> VoiceGate:
        """Mark a parkable voice as being gated. Call before the first await; always pair with
        ``release`` (idempotent, so it may run early and again in a ``finally``)."""
        gate = VoiceGate(self._next_seq, event_id)
        self._next_seq += 1  # unbounded Python int: never wraps
        self._inflight.setdefault((room_id, sender, thread_id), []).append(gate)
        return gate

    def release(self, room_id: str, sender: str, gate: VoiceGate, *, thread_id: Optional[str] = None) -> None:
        gate.done.set()
        key = (room_id, sender, thread_id)
        gates = self._inflight.get(key)
        if gates and gate in gates:
            gates.remove(gate)
            if not gates:  # no older voice can park any more
                del self._inflight[key]
                self._floor.pop(key, None)

    async def settle(self, room_id: str, sender: str, *, thread_id: Optional[str] = None) -> None:
        """Wait (bounded) for this sender's concurrently gated voices in this lane to park or drop."""
        gates = [*self._inflight.get((room_id, sender, thread_id), ()), *self._root_gates(room_id, sender, thread_id)]
        if gates:
            waits = [asyncio.ensure_future(g.done.wait()) for g in gates]
            try:
                await asyncio.wait(waits, timeout=SETTLE_TIMEOUT_SECONDS)
            finally:
                for w in waits:
                    w.cancel()

    def park(self, room_id: str, sender: str, gate: VoiceGate, event_id: str, content: dict,
             relates_to: dict, *, thread_id: Optional[str] = None) -> None:
        if gate.seq <= self._floor.get((room_id, sender, thread_id), -1):
            return  # a newer voice from this sender was already claimed in this lane
        self._prune()
        entries = self._parked.setdefault((room_id, sender), [])
        entries.append((time.monotonic(), gate.seq, thread_id, (event_id, content, relates_to)))
        entries.sort(key=lambda e: e[1])
        del entries[:-MAX_PARKED_PER_SENDER]

    def claim(self, room_id: str, sender: str, before: int, *, thread_id: Optional[str] = None) -> Optional[ParkedVoice]:
        """Pop the sender's newest parked voice for this lane that began before ``before``
        (``mark()`` taken when the bare mention arrived); the lane's older ones are dropped, later
        voices stay for their own mention. With none in a thread, the room-root voice the thread
        was started on is claimed alone. The caller re-dispatches it with ``mention_claimed=True``."""
        self._prune()
        entries = self._parked.get((room_id, sender), [])
        lane = [e for e in entries if e[2] == thread_id and e[1] < before]
        drop = lane or [e for e in entries if _started_thread(e, thread_id) and e[1] < before][:1]
        if not drop:
            return None
        claimed = drop[-1]
        entries[:] = [e for e in entries if not any(e is d for d in drop)]
        if not entries:
            del self._parked[(room_id, sender)]
        key = (room_id, sender, thread_id)
        if lane and key in self._inflight:  # a late older voice must not park after this claim
            self._floor[key] = max(self._floor.get(key, -1), claimed[1])
        return claimed[3]
