"""Opt-in event batching for ``cron_job`` webhook routes (route ``batch`` block).

Without it every accepted event fires the job on its own; a burst of distinct events (three alerts,
three new tickets) races the job's in-flight claim and all but one are lost. With ``batch`` each
distinct event is kept and the queue for one (profile, job) pair is handed to ONE run carrying every
event, after a quiet window, at ``max_events``, or on a manual flush. Unlike ``coalesce`` (latest
event wins, agent routes only) nothing is superseded. Provider retries are already dropped by the
adapter's delivery-id guard before they get here; the queue also ignores an id it already holds.

A batch is claimed atomically: the timer, ``max_events`` and a manual flush all pop the same queue
object, so whichever runs first starts the one run and the others find nothing to start. Events
that arrive after the pop form the next batch, which waits until the running batch finishes.
Only ever driven from the aiohttp event loop, so there is no locking.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional

from hermes_constants import get_hermes_home
from utils.files import atomic_json_write

logger = logging.getLogger(__name__)

BATCH_SPOOL_FILENAME = "webhook_cron_batch.json"
_spool_lock = threading.Lock()

DEFAULT_WINDOW_SECONDS = 30.0
DEFAULT_MAX_WAIT_SECONDS = 300.0
DEFAULT_MAX_EVENTS = 20
_MAX_EVENTS_CEILING = 200


def validate_batch_config(route_name: str, route: dict) -> None:
    """Startup validation of a route's ``batch`` block; ``cron_job`` routes only."""
    batch = route.get("batch")
    if batch is None:
        return
    if not isinstance(batch, dict):
        raise ValueError(f"[webhook] Route '{route_name}' batch must be a mapping (window_seconds, "
                         f"max_wait_seconds, max_events).")
    if not route.get("cron_job"):
        raise ValueError(f"[webhook] Route '{route_name}' sets batch without cron_job. Batching queues events "
                         f"for one cron job run; agent routes use coalesce instead.")
    for name in ("window_seconds", "max_wait_seconds"):
        value = batch.get(name)
        if value is not None and (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0
        ):
            raise ValueError(f"[webhook] Route '{route_name}' batch.{name} must be a positive number, got {value!r}.")
    max_events = batch.get("max_events")
    if max_events is not None and (isinstance(max_events, bool) or not isinstance(max_events, int)
                                   or not 1 <= max_events <= _MAX_EVENTS_CEILING):
        raise ValueError(f"[webhook] Route '{route_name}' batch.max_events must be an integer from 1 to "
                         f"{_MAX_EVENTS_CEILING}, got {max_events!r}.")


@dataclass
class QueuedEvent:
    delivery_id: str
    route_name: str
    event_type: str
    prompt: str
    render: Optional[Callable[[int], str]] = None  # the same prompt held to a character limit
    recovered: bool = False


@dataclass
class _Batch:
    first_at: float
    events: list[QueuedEvent] = field(default_factory=list)
    timer: Optional[asyncio.Task] = None
    ready: bool = False  # due to start, but the previous batch for this key is still running


def batch_key(profile: Optional[str], job_ref: str) -> tuple[str, str]:
    """One queue per routed profile ("" = the gateway's own) and job reference."""
    return (profile or "", job_ref)


class CronEventBatcher:
    """``run(key, events)`` starts one job run for the given events and is awaited to completion."""

    def __init__(self, run: Callable[[tuple[str, str], list[QueuedEvent]], Awaitable[Any]],
                 clock: Callable[[], float]):
        self._run = run
        self._clock = clock
        self._pending: dict[tuple[str, str], _Batch] = {}
        self._running: dict[tuple[str, str], asyncio.Task] = {}

    def status(self, key: tuple[str, str]) -> dict[str, Any]:
        batch = self._pending.get(key)
        return {"pending": len(batch.events) if batch else 0,
                "delivery_ids": [e.delivery_id for e in batch.events] if batch else [],
                "running": key in self._running}

    def add(self, key: tuple[str, str], event: QueuedEvent, settings: dict) -> dict[str, Any]:
        """Queue one event; returns the key's status after it (``queued`` False for a held id)."""
        batch = self._pending.get(key)
        if batch is None:
            batch = self._pending[key] = _Batch(first_at=self._clock())
        if any((e.route_name, e.delivery_id) == (event.route_name, event.delivery_id) for e in batch.events):
            return {**self.status(key), "queued": False}
        raw_max_events = settings.get("max_events")
        max_events = int(DEFAULT_MAX_EVENTS if raw_max_events is None else raw_max_events)
        if len(batch.events) >= max_events:
            # Full and waiting on the running batch: refuse instead of growing without bound.
            return {**self.status(key), "queued": False, "full": True}
        batch.events.append(event)
        if len(batch.events) >= max_events:
            self._settle(key, batch)
        else:
            raw_window = settings.get("window_seconds")
            raw_max_wait = settings.get("max_wait_seconds")
            window = float(DEFAULT_WINDOW_SECONDS if raw_window is None else raw_window)
            max_wait = float(DEFAULT_MAX_WAIT_SECONDS if raw_max_wait is None else raw_max_wait)
            delay = min(window, max(0.0, batch.first_at + max_wait - self._clock()))
            if batch.timer is not None and not batch.timer.done():
                batch.timer.cancel()
            if not batch.ready:
                batch.timer = asyncio.create_task(self._timer(key, batch, delay))
        return {**self.status(key), "queued": True}

    def flush(self, key: tuple[str, str]) -> dict[str, Any]:
        """Start the pending batch now (or as soon as the running one ends). Idempotent."""
        batch = self._pending.get(key)
        if batch is None:
            return {**self.status(key), "flushed": 0, "started": False}
        count = len(batch.events)
        self._settle(key, batch)
        # started False: the batch is marked due and starts when the current run for this key ends.
        return {**self.status(key), "flushed": count, "started": self._pending.get(key) is not batch}

    async def _timer(self, key: tuple[str, str], batch: _Batch, delay: float) -> None:
        try:
            if delay > 0:
                await asyncio.sleep(delay)
        except asyncio.CancelledError:
            return
        self._settle(key, batch)

    def _settle(self, key: tuple[str, str], batch: _Batch) -> None:
        # Identity check: a timer or flush holding an already-started batch must not start the next one.
        if self._pending.get(key) is not batch:
            return
        if batch.timer is not None and batch.timer is not asyncio.current_task() and not batch.timer.done():
            batch.timer.cancel()
        batch.timer = None
        if key in self._running:
            batch.ready = True  # starts when the current run ends; more arrivals may still join it
            return
        del self._pending[key]
        logger.info("[webhook] batch start job=%s profile=%s events=%d deliveries=%s", key[1], key[0] or "default",
                    len(batch.events), ",".join(e.delivery_id for e in batch.events))
        task = asyncio.create_task(self._run_then_next(key, batch.events))
        self._running[key] = task

    async def _run_then_next(self, key: tuple[str, str], events: list[QueuedEvent]) -> None:
        cancelled = False
        try:
            await self._run(key, events)
        except asyncio.CancelledError:
            cancelled = True
            raise
        except Exception:
            logger.exception("[webhook] batched run failed job=%s profile=%s", key[1], key[0])
        finally:
            self._running.pop(key, None)
            if not cancelled:
                nxt = self._pending.get(key)
                if nxt is not None and nxt.ready:
                    self._settle(key, nxt)

    async def flush_all(self) -> None:
        """Start every pending batch without blocking shutdown on long-running cron jobs."""
        for key in list(self._pending):
            batch = self._pending[key]
            batch.ready = True
            self._settle(key, batch)
        for key in self._running:
            still_pending = self._pending.get(key)
            pending_ids = [e.delivery_id for e in still_pending.events] if still_pending else []
            if pending_ids:
                logger.warning("[webhook] shutdown leaving queued cron batch waiting job=%s profile=%s deliveries=%s",
                               key[1], key[0] or "default", ",".join(pending_ids))

    def remove_pending_event(self, key: tuple[str, str], event: QueuedEvent) -> None:
        """Roll back an unpersisted event from the pending queue."""
        batch = self._pending.get(key)
        if batch is None:
            return
        batch.events = [
            e for e in batch.events
            if (e.route_name, e.delivery_id) != (event.route_name, event.delivery_id)
        ]
        if not batch.events:
            if batch.timer is not None and not batch.timer.done():
                batch.timer.cancel()
            del self._pending[key]


def _read_spool(path: Path) -> dict[str, list[dict[str, str]]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError, RecursionError):
        logger.warning("[webhook] Cron batch spool %s is unreadable", path, exc_info=True)
        return {}
    if not isinstance(data, dict):
        return {}
    out: dict[str, list[dict[str, str]]] = {}
    for job_ref, raw_events in data.items():
        if isinstance(job_ref, str) and isinstance(raw_events, list):
            items = [item for item in raw_events if isinstance(item, dict)]
            if items:
                out[job_ref] = items
    return out


def spool_record_event(home: Path, job_ref: str, event: QueuedEvent) -> None:
    """Persist an accepted cron batch event to the profile's home before answering 202."""
    path = Path(home) / BATCH_SPOOL_FILENAME
    with _spool_lock:
        data = _read_spool(path)
        bucket = data.setdefault(job_ref, [])
        identity = (event.route_name, event.delivery_id)
        if not any((item.get("route_name"), item.get("delivery_id")) == identity for item in bucket):
            bucket.append({
                "delivery_id": event.delivery_id,
                "route_name": event.route_name,
                "event_type": event.event_type,
                "prompt": event.prompt,
            })
            atomic_json_write(path, data, indent=None, mode=0o600)


def spool_remove_events(home: Path, job_ref: str, events: list[QueuedEvent]) -> None:
    """Remove completed or released batch events from the profile's spool."""
    path = Path(home) / BATCH_SPOOL_FILENAME
    done = {(e.route_name, e.delivery_id) for e in events}
    if not done:
        return
    with _spool_lock:
        data = _read_spool(path)
        bucket = data.get(job_ref)
        if not bucket:
            return
        remaining = [item for item in bucket if (item.get("route_name"), item.get("delivery_id")) not in done]
        if len(remaining) == len(bucket):
            return
        if remaining:
            data[job_ref] = remaining
        else:
            del data[job_ref]
        atomic_json_write(path, data, indent=None, mode=0o600)


def spool_load_all(home: Path) -> dict[str, list[QueuedEvent]]:
    """Load persisted cron batch events from one profile home, marked as recovered."""
    path = Path(home) / BATCH_SPOOL_FILENAME
    with _spool_lock:
        data = _read_spool(path)
    loaded: dict[str, list[QueuedEvent]] = {}
    for job_ref, raw_events in data.items():
        events: list[QueuedEvent] = []
        for item in raw_events:
            delivery_id = item.get("delivery_id")
            route_name = item.get("route_name")
            event_type = item.get("event_type")
            prompt = item.get("prompt")
            if (
                isinstance(delivery_id, str)
                and isinstance(route_name, str)
                and isinstance(event_type, str)
                and isinstance(prompt, str)
            ):
                events.append(QueuedEvent(
                    delivery_id=delivery_id,
                    route_name=route_name,
                    event_type=event_type,
                    prompt=prompt,
                    recovered=True,
                ))
        if events:
            loaded[job_ref] = events
    return loaded


def _share_one_limit(events: list[QueuedEvent]) -> list[str]:
    """The events' prompts, together near ONE tool-result limit: each may be whole alone, but twenty whole
    events are a first message no compaction can shrink. Room small events leave goes to the large ones."""
    from tools.results import DEFAULT_RESULT_SIZE_CHARS  # health: allow PLC0415 -- only a started batch needs it
    left = share = DEFAULT_RESULT_SIZE_CHARS
    for done, size in enumerate(sorted(len(e.prompt) for e in events)):
        share = max(0, left) // (len(events) - done)
        left -= min(size, share)
    return [e.render(max(1, share)) if e.render and len(e.prompt) > share else e.prompt for e in events]


def batch_context(events: list[QueuedEvent]) -> str:
    """Per-run context listing every queued event, oldest first."""
    recovery_note = ""
    if any(e.recovered for e in events):
        recovery_note = (
            "Note: this batch includes events recovered after a gateway restart; "
            "an interrupted run may already have handled part of them.\n\n"
        )
    if len(events) == 1:
        e = events[0]
        return (f"{recovery_note}This run was triggered by webhook event '{e.event_type}' on route '{e.route_name}' "
                f"(not the schedule).\n\n{e.prompt}")
    parts = [f"{recovery_note}This run was triggered by {len(events)} webhook events (not the schedule), queued together "
             f"for one run. Handle every one of them."]
    for i, (e, prompt) in enumerate(zip(events, _share_one_limit(events), strict=True), 1):
        parts.append(f"### Event {i} of {len(events)}: '{e.event_type}' on route '{e.route_name}' "
                     f"(delivery {e.delivery_id})\n{prompt}")
    return "\n\n".join(parts)


async def run_cron_batch(adapter, key: tuple[str, str], events: list[QueuedEvent]) -> None:
    """Fire the job once for the batch; when the run is not claimed (job busy, paused, missing) give
    the delivery ids back so the provider's retries are accepted instead of dropped as duplicates."""
    profile = key[0] or None
    with adapter._profile_scope(profile):  # a trimmed event is saved in the routed profile's home
        home = get_hermes_home()
        context = batch_context(events)
    result = await adapter._fire_cron_job(key[1], context, events[0].route_name, profile)
    if not (result or {}).get("claimed"):
        by_route: dict[str, list[str]] = {}
        for e in events:
            by_route.setdefault(e.route_name, []).append(e.delivery_id)
        for route_name, ids in by_route.items():
            await adapter._release_deliveries(profile, route_name, tuple(ids))
    await asyncio.to_thread(spool_remove_events, home, key[1], events)


async def queue_cron_event(adapter, route_config: dict, route_name: str, event_type: str, delivery_id: str,
                           profile: Optional[str], prompt: str,
                           render: Optional[Callable[[int], str]] = None):
    from aiohttp import web  # lazy: the adapter is only constructed when aiohttp is installed
    job_ref = str(route_config["cron_job"])
    key = batch_key(profile, job_ref)
    event = QueuedEvent(delivery_id, route_name, event_type, prompt, render)
    state = adapter._batcher.add(key, event, route_config["batch"])
    body = {"route": route_name, "cron_job": job_ref, "event": event_type, "delivery_id": delivery_id,
            "pending": state["pending"], "running": state["running"]}
    if state.get("full"):
        await adapter._release_deliveries(profile, route_name, (delivery_id,))
        return web.json_response({**body, "status": "error", "error": "Batch queue is full"}, status=429)
    if state.get("queued"):
        with adapter._profile_scope(profile):
            home = get_hermes_home()
        try:
            await asyncio.to_thread(spool_record_event, home, job_ref, event)
        except OSError:
            logger.exception("[webhook] Could not persist batched event %s for route %s", delivery_id, route_name)
            adapter._batcher.remove_pending_event(key, event)
            await adapter._release_deliveries(profile, route_name, (delivery_id,))
            return web.json_response({"status": "error", "error": "Batch persistence unavailable; retry this delivery"},
                                     status=503)
    return web.json_response({**body, "status": "queued"}, status=202)


async def recover_pending_cron_batches(adapter) -> int:
    """Re-queue any persisted ``cron_job`` batch events left over from a previous gateway run."""
    profiles_to_check: list[Optional[str]] = [None]
    with adapter._profile_scope(None):
        default_home = get_hermes_home()
    profiles_dir = Path(default_home) / "profiles"
    if profiles_dir.is_dir():
        for child in sorted(profiles_dir.iterdir()):
            if child.is_dir():
                profiles_to_check.append(child.name)
    for route in adapter._routes.values():
        if isinstance(route, dict) and isinstance(route.get("profile"), str) and route["profile"] not in profiles_to_check:
            profiles_to_check.append(route["profile"])

    seen_homes: set[Path] = set()
    recovered_count = 0
    for profile in profiles_to_check:
        with adapter._profile_scope(profile):
            home = get_hermes_home().resolve()
        if home in seen_homes:
            continue
        seen_homes.add(home)
        spooled = await asyncio.to_thread(spool_load_all, home)
        for job_ref, events in spooled.items():
            key = batch_key(profile, job_ref)
            for event in events:
                route_cfg = adapter._routes.get(event.route_name, {})
                settings = route_cfg.get("batch") if isinstance(route_cfg, dict) else None
                adapter._batcher.add(key, event, settings if isinstance(settings, dict) else {})
                recovered_count += 1
    if recovered_count:
        logger.info("[webhook] Recovered %d pending/interrupted cron batch event(s) from disk", recovered_count)
    return recovered_count


async def handle_batch_control(adapter, request):
    """``POST /webhooks/<route>/batch`` signed like a delivery: ``{"action": "status"}`` returns the
    pending count, ``{"action": "flush"}`` starts the queued batch now. A replay can only start a run
    early or read counts, never add events."""
    from aiohttp import web
    route_name, route_config, profile, error = adapter._resolve_route(request)
    if error is None:
        raw_body, _family, error = await adapter._read_authenticated_body(request, route_name, route_config)
    if error is not None:
        return error
    if not isinstance(route_config.get("batch"), dict):
        return web.json_response({"error": f"Route {route_name} has no batch queue"}, status=404)
    payload = adapter._parse_body(raw_body) if raw_body.strip() else {}
    action = payload.get("action", "status") if isinstance(payload, dict) else None
    key = batch_key(profile, str(route_config["cron_job"]))
    if action == "flush":
        state = adapter._batcher.flush(key)
    elif action == "status":
        state = adapter._batcher.status(key)
    else:
        return web.json_response({"error": "action must be 'status' or 'flush'"}, status=400)
    return web.json_response({"route": route_name, "cron_job": key[1], **state}, status=200)
