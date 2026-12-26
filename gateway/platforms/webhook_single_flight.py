"""Per-entity single-flight sessions for agent webhook routes (route ``single_flight: true``).

Without it, every delivery starts its own run: a second event for one entity (another comment
on one issue) while the first is still working spawns a sibling session that must discover the
first and stand down. With ``single_flight`` the route's ``coalesce.key`` names the entity and
events for it share one session chat id — the authority's per-route ``keyed_turn`` FIFO and the
session's admission queue then give each event its own turn in order in the SAME session:

- An event arriving while the entity has live work is *parked* (the POST answers ``queued``)
  and admitted as the session's next turn when the live turn settles. Queued webhook rows are
  never steered mid-run (``session_queued_controls`` offers that verb to interactive surfaces
  only), so the parked event lands when the current turn ends, not at a tool boundary.
- The wait is bounded by the route's ``coalesce.max_wait_seconds`` (default 300): a parked
  batch that outlives it bumps the lane's generation and opens a FRESH session — a wake is
  never delayed indefinitely, and the whole batch still rides one new session (at most the
  old live run plus this one, never N siblings).
- The session stays reusable for ``single_flight_idle_seconds`` (default 1800) after the last
  turn: finalization is deferred that long, and ``end_after_settlement``'s own guard (all
  admissions terminal, same generation) makes a stale deferred close a no-op, so reuse is
  "while a run is live and for the idle window after its last turn" exactly.

The park queue is bounded (``_PARKED_MAX``; a full queue refuses with 429 and releases the
delivery so a provider retry is processed). In-memory like the coalesce buffer — a process
kill loses parked events (``disconnect`` admits them first); the durable admissions ledger
and the replay receipts are untouched. Only ever driven from the aiohttp event loop → no
locking.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Optional

logger = logging.getLogger(__name__)

DEFAULT_IDLE_SECONDS = 1800.0
_PARKED_MAX = 50
_MAX_LANES = 512


def validate_single_flight_config(route_name: str, route: dict) -> None:
    """Startup validation of a route's ``single_flight`` flag; raises ValueError like the other
    route validators so a typo'd route fails fast. Agent-mode routes only."""
    flag = route.get("single_flight")
    if flag in (None, False):
        return
    if flag is not True:
        raise ValueError(f"[webhook] Route '{route_name}' single_flight must be a boolean true when set, "
                         f"got {flag!r}.")
    coalesce = route.get("coalesce")
    key = coalesce.get("key") if isinstance(coalesce, dict) else None
    if not isinstance(key, str) or not key.strip():
        raise ValueError(f"[webhook] Route '{route_name}' sets single_flight without a coalesce.key — the "
                         f"entity key is what names the shared session. Set coalesce.key to a payload "
                         f"field or template (e.g. '{{repository.full_name}}#{{number}}').")
    idle = route.get("single_flight_idle_seconds")
    if idle is not None and (isinstance(idle, bool) or not isinstance(idle, (int, float)) or idle <= 0):
        raise ValueError(f"[webhook] Route '{route_name}' single_flight_idle_seconds must be a positive "
                         f"number, got {idle!r}.")


@dataclass
class ParkedEvent:
    """One event held behind the entity's live run, plus its dispatch bookkeeping."""
    payload: Any
    prompt: str
    delivery_id: str
    now: float
    deadline: float
    dispatch_kwargs: dict[str, Any]


@dataclass
class GenState:
    """Live-admission tracking for one generation of a lane's session."""
    live: int = 0
    drained: asyncio.Event = field(default_factory=asyncio.Event)
    session_id: Optional[str] = None

    def __post_init__(self) -> None:
        self.drained.set()  # no live admissions yet


@dataclass
class SingleFlightLane:
    """One entity's session lane: the current chat id plus its parked queue."""
    key: str
    chat_id: str
    mint_args: tuple
    generation: int = 0
    idle_seconds: float = DEFAULT_IDLE_SECONDS
    parked: deque[ParkedEvent] = field(default_factory=deque)
    gens: dict[str, GenState] = field(default_factory=dict)
    pump: Optional[asyncio.Task] = None

    def gen(self, chat_id: str) -> GenState:
        return self.gens.setdefault(chat_id, GenState())


class SingleFlight:
    """Lane registry + park pump.

    ``mint(mint_args, generation)`` builds a generation's chat id (adapter-supplied: the
    ``webhook:v2`` identity encoding needs ``_WebhookDeliveryIdentity``). ``admit(lane, item)``
    is the adapter's keyed admission into ``lane.chat_id`` — returns its outcome, never
    re-parks; the adapter releases a failed admission's delivery ids inside it.
    """

    def __init__(self, *, mint: Callable[[tuple, int], str],
                 admit: Callable[[SingleFlightLane, ParkedEvent], Awaitable[Any]],
                 track: Optional[Callable[[asyncio.Task], None]] = None,
                 clock: Callable[[], float] = time.time):
        self._mint = mint
        self._admit = admit
        self._track = track or (lambda task: None)
        self._clock = clock
        self._lanes: dict[str, SingleFlightLane] = {}

    def _start_pump(self, lane: SingleFlightLane) -> None:
        lane.pump = asyncio.create_task(self._pump(lane))
        self._track(lane.pump)

    def lane(self, key: str, *, mint_args: tuple, idle_seconds: float) -> SingleFlightLane:
        lane = self._lanes.get(key)
        if lane is None:
            self._prune()
            lane = self._lanes[key] = SingleFlightLane(
                key=key, chat_id=self._mint(mint_args, 0), mint_args=mint_args, idle_seconds=idle_seconds)
        return lane

    def _prune(self) -> None:
        """Bound lane memory: drop non-busy lanes (oldest insertion first) past the cap."""
        for key in [k for k, v in self._lanes.items()
                    if not v.parked and all(g.live == 0 for g in v.gens.values())]:
            del self._lanes[key]
            if len(self._lanes) < _MAX_LANES:
                return

    def busy(self, lane: SingleFlightLane) -> bool:
        """Live admissions on the current session, or parked events a new arrival must queue behind."""
        return bool(lane.parked) or lane.gen(lane.chat_id).live > 0

    def park(self, lane: SingleFlightLane, item: ParkedEvent) -> bool:
        """Queue *item* behind the lane's live work; False when the queue is full."""
        if len(lane.parked) >= _PARKED_MAX:
            return False
        lane.parked.append(item)
        if lane.pump is None or lane.pump.done():
            self._start_pump(lane)
        return True

    def admitted(self, lane: SingleFlightLane, chat_id: str, session_id: Optional[str]) -> GenState:
        gen = lane.gen(chat_id)
        gen.live += 1
        gen.drained.clear()
        gen.session_id = session_id or gen.session_id
        return gen

    def settled(self, gen: GenState) -> None:
        """One lane admission reached a terminal row; wakes a parked pump when its lane drained."""
        if gen.live <= 0:
            return
        gen.live -= 1
        if gen.live == 0:
            gen.drained.set()

    def session_id(self, lane: SingleFlightLane) -> Optional[str]:
        return lane.gen(lane.chat_id).session_id

    async def _pump(self, lane: SingleFlightLane) -> None:
        """Wait out the lane's live run (bounded by the first parked event's deadline), then admit
        the whole parked batch in order — into the live session's next turns, or into a fresh
        session (generation bump) on timeout."""
        try:
            gen = lane.gens.get(lane.chat_id)
            if gen is not None and gen.live > 0:
                deadline = lane.parked[0].deadline
                try:
                    await asyncio.wait_for(gen.drained.wait(), timeout=max(0.0, deadline - self._clock()))
                except TimeoutError:
                    lane.generation += 1
                    lane.chat_id = self._mint(lane.mint_args, lane.generation)
                    logger.info("[webhook] single-flight parked batch on %s exceeded its wait bound — "
                                "dispatching as a new session", lane.key)
            while lane.parked:
                item = lane.parked.popleft()
                await self._admit(lane, item)
        finally:
            lane.pump = None
            task = asyncio.current_task()
            if lane.parked and not (task is not None and task.cancelling()):
                self._start_pump(lane)

    async def flush(self) -> None:
        """Admit every parked event now (disconnect/reconnect drops nothing); a hard process kill
        still loses the parked queue, as for the coalesce buffer. The pump keeps its in-flight
        admission and exits on the emptied queue — never cancelled mid-commit."""
        for lane in list(self._lanes.values()):
            parked, lane.parked = lane.parked, deque()
            pump = lane.pump
            if pump is not None and not pump.done():
                gen = lane.gens.get(lane.chat_id)
                if gen is not None:
                    gen.drained.set()  # wake the wait so it exits on the empty queue
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(pump, timeout=30)
            for item in parked:
                await self._admit(lane, item)
