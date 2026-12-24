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
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Callable, Optional

from utils.files import atomic_json_write

logger = logging.getLogger(__name__)

DEFAULT_WINDOW_SECONDS = 30.0
DEFAULT_MAX_WAIT_SECONDS = 300.0
GROUPS_DIRNAME = "webhook_coalesce"
# A group the gateway could not admit (its store is busy, the routed profile is parked, the listener is not
# registered yet) is tried again this often, until it is a day old.
RETRY_SECONDS = 30.0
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
    first_at: float
    window_seconds: float
    max_wait_seconds: float
    superseded: tuple[str, ...] = ()  # delivery ids of the earlier events this one replaced

    @property
    def delivery_ids(self) -> tuple[str, ...]:
        return (*self.superseded, self.delivery_id)

    def due_in(self, now: float) -> float:
        """Seconds until the group runs: a quiet window from *now*, capped at max_wait past its FIRST event."""
        return min(self.window_seconds, max(0.0, self.first_at + self.max_wait_seconds - now))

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
    """Debounce-and-supersede buffer. ``dispatch(group)`` starts the group's admission and returns its task.
    Only ever driven from the aiohttp event loop. *claims* is the adapter's delivery-claim lock: a timer takes
    it to release a group, so a group never leaves while a claim is saving an event into it."""

    def __init__(self, dispatch: Callable[[CoalescedGroup], asyncio.Task], render: Callable[[str, dict, str, str], str],
                 claims: asyncio.Lock):
        self._dispatch = dispatch
        self._render = render
        self._claims = claims
        self._closed = False
        self._pending: dict[str, CoalescedGroup] = {}  # by group id
        self._timers: dict[str, asyncio.Task] = {}
        self._admissions: set[asyncio.Task] = set()

    @property
    def pending(self) -> dict[str, CoalescedGroup]:
        return self._pending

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
        waiting = max((g for g in self._pending.values() if g.key == event.key), key=lambda g: g.first_at, default=None)
        if waiting is None or event.delivery_id in waiting.delivery_ids:
            return waiting or event
        logger.info("[webhook] coalesced delivery %s superseded by %s (group=%s, %d events)", waiting.delivery_id,
                    event.delivery_id, event.key, len(waiting.delivery_ids) + 1)
        return replace(event, group_id=waiting.group_id, first_at=waiting.first_at, superseded=waiting.delivery_ids)

    def hold(self, group: CoalescedGroup, delay: float) -> None:
        """Run *group* after *delay*, replacing its earlier state. Once closed, its file alone keeps it."""
        if self._closed:
            return
        self._pending[group.group_id] = group
        if (timer := self._timers.pop(group.group_id, None)) is not None:
            timer.cancel()
        self._timers[group.group_id] = asyncio.create_task(self._timer(group.group_id, delay))

    async def _timer(self, group_id: str, delay: float) -> None:
        try:
            await asyncio.sleep(delay)
            async with self._claims:
                group = self._pending.pop(group_id)
                del self._timers[group_id]
        except asyncio.CancelledError:
            return  # superseded by a newer event's timer — the pending entry stays
        self._admit(group)

    def _admit(self, group: CoalescedGroup) -> None:
        logger.info("[webhook] coalesce settled group=%s events=%d delivery=%s", group.key, len(group.delivery_ids),
                    group.delivery_id)
        task = self._dispatch(group)
        self._admissions.add(task)
        task.add_done_callback(self._admissions.discard)

    def open(self) -> None:
        self._closed = False

    def close(self) -> list[CoalescedGroup]:
        """Stop every timer and hand back the groups still waiting; their files stay."""
        self._closed = True
        for timer in self._timers.values():
            timer.cancel()
        self._timers.clear()
        waiting, self._pending = list(self._pending.values()), {}
        return waiting

    async def flush(self) -> None:
        """Dispatch every pending group now and wait for every admission, so none still running removes a file
        the next connect has added an event to. A group the gateway cannot admit any more (it is stopping)
        stays on disk for the next start."""
        async with self._claims:  # an event being saved joins its group first
            waiting = self.close()
        for group in waiting:
            self._admit(group)
        await asyncio.gather(*self._admissions, return_exceptions=True)
