"""Per-route event coalescing for the webhook adapter (opt-in ``coalesce`` route block).

Rapid distinct events on one logical entity (five pushes to a PR, a burst of ticket edits) each
carry a fresh delivery ID, so idempotency cannot suppress them and every event wakes an agent
run. Coalescing groups events by a payload-derived key and debounces them: only the LATEST event
of a group is dispatched once the quiet window passes, bounded by ``max_wait_seconds`` past the
group's first event so a steady stream cannot starve dispatch (one durable run per entity, stale
heads superseded). #92066

The sender is told ``202 coalesced`` before the run is admitted, so the gateway owes it that run: a
waiting group is a file in the routed profile's home (``webhook_coalesce/<group id>.json``) from before
its delivery receipt is written until admission commits it. The listener loads the files when it
connects, so a killed or stopped gateway runs the group on its next start.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from collections.abc import Awaitable, Callable, Coroutine
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Optional

from utils.files import atomic_json_write

logger = logging.getLogger(__name__)

DEFAULT_WINDOW_SECONDS = 30.0
DEFAULT_MAX_WAIT_SECONDS = 300.0
GROUPS_DIRNAME = "webhook_coalesce"
# A refused group (the session store is busy, the listener is not registered yet) is tried again after 30 s,
# then ever less often, until a day after its first refusal.
RETRY_SECONDS, MAX_RETRY_SECONDS = 30.0, 900.0
GIVE_UP_SECONDS = 24 * 3600.0
_PLACEHOLDER_RE = re.compile(r"\{[a-zA-Z0-9_.]+\}")


def validate_coalesce_config(route_name: str, route: dict) -> None:
    """Startup validation of a route's ``coalesce`` block; raises ValueError so a typo'd route fails
    fast instead of silently dispatching every event. Agent-mode routes only."""
    coalesce = route.get("coalesce")
    if coalesce is None:
        return
    for exclusive in ("deliver_only", "cron_job"):
        if route.get(exclusive):
            raise ValueError(f"[webhook] Route '{route_name}' combines {exclusive} with coalesce. Coalescing only "
                             f"applies to agent-mode routes.")
    key = coalesce.get("key") if isinstance(coalesce, dict) else None
    if not isinstance(key, str) or not key.strip():
        raise ValueError(f"[webhook] Route '{route_name}' has a coalesce block without a non-empty string 'key'. "
                         f"Set coalesce.key to a payload field (e.g. 'pull_request.number') or a template "
                         f"(e.g. '{{repository.full_name}}#{{number}}').")
    for field in ("window_seconds", "max_wait_seconds"):
        value = coalesce.get(field)
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0):
            raise ValueError(f"[webhook] Route '{route_name}' coalesce.{field} must be a positive number, got {value!r}.")


@dataclass(frozen=True)
class CoalescedGroup:
    """The newest event of a coalesce group plus the group's bookkeeping. This is the whole stored record:
    the route's config is looked up when the group runs, so its secret is never copied here."""
    group_id: str
    key: str
    route_name: str
    profile: Optional[str]
    event_type: str
    payload: Any
    prompt: str
    delivery_id: str
    first_at: float  # the group's first event: caps the wait
    last_at: float  # this event: orders two stored groups of one key
    window_seconds: float
    max_wait_seconds: float
    superseded: tuple[str, ...] = ()  # delivery ids of the earlier events this one replaced
    first_refused_at: Optional[float] = None  # starts the retry budget; a newer event starts a new one

    @property
    def delivery_ids(self) -> tuple[str, ...]:
        return (*self.superseded, self.delivery_id)

    def due_in(self, now: float) -> float:
        """Seconds until the group runs: a quiet window from *now*, capped at max_wait past its FIRST event."""
        return min(self.window_seconds, max(0.0, self.first_at + self.max_wait_seconds - now))

    def retry_in(self, now: float) -> float:
        return min(MAX_RETRY_SECONDS, max(RETRY_SECONDS, now - (self.first_refused_at or now)))

    def following(self, older: CoalescedGroup) -> CoalescedGroup:
        """This group once it has replaced *older*, an earlier group of the same key."""
        replaced = dict.fromkeys((*older.delivery_ids, *self.superseded))
        replaced.pop(self.delivery_id, None)
        return replace(self, first_at=older.first_at, superseded=tuple(replaced))

    def prompt_with_note(self) -> str:
        if not self.superseded:
            return self.prompt
        return (f"{self.prompt}\n\n(Note: {len(self.delivery_ids)} webhook events for this item arrived in quick succession "
                f"and were coalesced — this is the most recent one; earlier events are superseded.)")


def save_group(home: Path, group: CoalescedGroup) -> None:
    folder = Path(home) / GROUPS_DIRNAME
    folder.mkdir(mode=0o700, exist_ok=True)
    atomic_json_write(folder / f"{group.group_id}.json", asdict(group), indent=None, mode=0o600)


def discard_group(home: Path, group_id: str) -> None:
    (Path(home) / GROUPS_DIRNAME / f"{group_id}.json").unlink(missing_ok=True)


def load_groups(home: Path) -> list[CoalescedGroup]:
    """The groups an earlier listener saved and did not finish; an unreadable file is logged and kept."""
    groups = []
    for path in (Path(home) / GROUPS_DIRNAME).glob("*.json"):
        try:
            stored = json.loads(path.read_text(encoding="utf-8-sig"))
            stored["superseded"] = tuple(stored["superseded"])
            groups.append(CoalescedGroup(**stored))
        except (OSError, ValueError, TypeError, KeyError) as exc:
            logger.warning("[webhook] Could not read the waiting coalesced group %s: %s", path, exc)
    return groups


class WebhookCoalescer:
    """Debounce-and-supersede buffer: one key has at most one group waiting and one being admitted, and an
    admission starts only after the key's previous one has ended, so an older event never runs after a newer one.

    ``admit(group)`` answers None once the group is finished, else the group that is still owed; that one joins
    the newer group waiting under its key, or waits to be tried again. Driven from the aiohttp event loop only.
    Every change to a waiting group and its file happens under *claims*, the adapter's delivery-claim lock."""

    def __init__(self, admit: Callable[[CoalescedGroup], Awaitable[Optional[CoalescedGroup]]],
                 render: Callable[[str, dict, str, str], str], home_of: Callable[[Optional[str]], Path],
                 spawn: Callable[[Coroutine[Any, Any, None]], asyncio.Task], claims: asyncio.Lock):
        self._admit = admit
        self._render = render
        self._home_of = home_of
        self._spawn = spawn
        self._claims = claims
        self._closing = False
        self.pending: dict[str, CoalescedGroup] = {}  # by key, as the two below
        self._timers: dict[str, asyncio.Task] = {}
        self._admissions: dict[str, asyncio.Task] = {}
        self._replaced: dict[str, set[str]] = {}  # group ids whose files a merge has yet to remove

    def group_key(self, route_name: str, key_template: str, payload: dict, event_type: str) -> Optional[str]:
        """``"{route}|{rendered key}"`` for a bare dotted field or a brace template; ``None`` when a field did
        not resolve — unrelated entities must not collapse into one shared group (review finding on #92066)."""
        template = key_template.strip()
        if "{" not in template:
            template = "{" + template + "}"
        rendered = self._render(template, payload, event_type, route_name)
        if _PLACEHOLDER_RE.search(rendered):
            logger.info("[webhook] coalesce key %r unresolved on route %s — dispatching immediately", key_template,
                        route_name)
            return None
        return f"{route_name}|{rendered}"

    def joined(self, event: CoalescedGroup) -> CoalescedGroup:
        """*event* as the newest of the group waiting under its key, else as a group of its own. A delivery
        the group already holds (its receipt was never written) leaves the group as it is."""
        waiting = self.pending.get(event.key)
        if waiting is None or event.delivery_id in waiting.delivery_ids:
            return waiting or event
        logger.info("[webhook] coalesced delivery %s superseded by %s (group=%s, %d events)", waiting.delivery_id,
                    event.delivery_id, event.key, len(waiting.delivery_ids) + 1)
        return replace(event.following(waiting), group_id=waiting.group_id)

    def hold(self, group: CoalescedGroup, delay: float) -> None:
        """Make *group* its key's waiting group and run it after *delay*."""
        self.pending[group.key] = group
        if (timer := self._timers.pop(group.key, None)) is not None:
            timer.cancel()
        if not self._closing:
            self._timers[group.key] = asyncio.create_task(self._timer(group.key, delay))

    async def restore(self, groups: list[CoalescedGroup]) -> None:
        """Hold the groups an earlier listener saved, as one group per key."""
        self._closing = False
        async with self._claims:
            for group in sorted(groups, key=lambda g: g.last_at):
                if (older := self.pending.get(group.key)) is not None:
                    await self._merge(older, group)
                else:
                    self.hold(group, group.due_in(time.time()))

    async def _merge(self, older: CoalescedGroup, newer: CoalescedGroup) -> None:
        merged = newer.following(older)
        self.hold(merged, merged.due_in(time.time()))
        self._replaced.setdefault(merged.key, set()).add(older.group_id)
        await asyncio.to_thread(save_group, self._home_of(merged.profile), merged)
        await self._discard_replaced(merged)

    async def _discard_replaced(self, group: CoalescedGroup) -> None:
        """Remove the files of the groups *group* replaced, once it is saved or finished: left behind, one
        would run on the next start. A removal that fails is tried again when *group* finishes."""
        for group_id in tuple(self._replaced.get(group.key, ())):
            await asyncio.to_thread(discard_group, self._home_of(group.profile), group_id)
            self._replaced[group.key].discard(group_id)

    async def _timer(self, key: str, delay: float) -> None:
        try:
            await asyncio.sleep(delay)
            if (running := self._admissions.get(key)) is not None:
                await asyncio.wait({running})
            async with self._claims:
                del self._timers[key]
                self._start(key)
        except asyncio.CancelledError:
            return  # a newer event's timer replaced this one — the group stays

    def _start(self, key: str) -> None:
        group = self.pending.pop(key)
        logger.info("[webhook] coalesce settled group=%s events=%d delivery=%s", key, len(group.delivery_ids),
                    group.delivery_id)
        self._admissions[key] = self._spawn(self._run(group))

    async def _run(self, group: CoalescedGroup) -> None:
        owed = await self._admit(group)
        async with self._claims:
            del self._admissions[group.key]
            try:
                if owed is None:
                    await asyncio.to_thread(discard_group, self._home_of(group.profile), group.group_id)
                    await self._discard_replaced(group)
                elif (newer := self.pending.get(group.key)) is not None:
                    await self._merge(owed, newer)
                else:
                    self.hold(owed, owed.retry_in(time.time()))
                    await asyncio.to_thread(save_group, self._home_of(owed.profile), owed)
            except OSError:
                # A finished group's file is loaded again on the next start, where admission answers it as a
                # duplicate; an owed group is still held here.
                logger.exception("[webhook] Could not update the file of coalesced group %s", group.group_id)

    def _stop_timers(self) -> None:
        self._closing = True
        for timer in self._timers.values():
            timer.cancel()
        self._timers.clear()

    def close(self) -> None:
        """Forget the waiting groups without running them; their files stay for the next listener."""
        self._stop_timers()
        self.pending.clear()

    async def flush(self) -> None:
        """Run every waiting group now, each after its key's running admission. One the gateway cannot admit
        any more (it is stopping) stays on disk for the next start."""
        async with self._claims:  # an event being saved joins its group first
            self._stop_timers()
        await asyncio.gather(*self._admissions.values(), return_exceptions=True)
        for key in list(self.pending):
            self._start(key)
        await asyncio.gather(*self._admissions.values(), return_exceptions=True)
        self.pending.clear()
