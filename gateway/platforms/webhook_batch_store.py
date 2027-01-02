"""On-disk copy of batched ``cron_job`` webhook events: one file per event in the routed profile's home,
written before the event's 202 and deleted when its run ends. What a start finds there was waiting or
interrupted when the previous gateway stopped."""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from utils.files import atomic_json_write

logger = logging.getLogger(__name__)

DIRNAME = "webhook_cron_events"
# An event whose runs keep being cut off by a restart may be what restarts the gateway.
MAX_RUNS = 2
_FIELDS = ("delivery_id", "route_name", "event_type", "prompt")

_lock = threading.Lock()
_owned: set[Path] = set()  # files a batcher in this process still holds: a rebuilt adapter must not take them


def _path(home: Path, key: tuple[str, str], event: Any) -> Path:
    identity = json.dumps([*key, event.route_name, event.delivery_id])
    return Path(home) / DIRNAME / f"{hashlib.sha256(identity.encode()).hexdigest()}.json"


def save(home: Path, key: tuple[str, str], events: Iterable[Any]) -> None:
    for event in events:
        path = _path(home, key, event)
        with _lock:
            _owned.add(path)
            try:
                at = json.loads(path.read_text(encoding="utf-8-sig"))["at"]
            except (OSError, ValueError, KeyError, TypeError):
                at = time.time_ns()
            atomic_json_write(path, {"at": at, "profile": key[0], "job": key[1], "runs": event.runs,
                                     **{name: getattr(event, name) for name in _FIELDS}}, mode=0o600)


def remove(home: Path, key: tuple[str, str], events: Iterable[Any]) -> None:
    for event in events:
        path = _path(home, key, event)
        with _lock:
            _owned.discard(path)
            try:
                path.unlink(missing_ok=True)
            except OSError:
                logger.exception("[webhook] Could not delete finished batched event %s", path)


def disown(home: Path, key: tuple[str, str], events: Iterable[Any]) -> None:
    with _lock:
        _owned.difference_update(_path(home, key, event) for event in events)


def take_left_behind(
    home: Path, paused: Callable[[str], bool],
) -> tuple[dict[tuple[str, str], list[dict[str, Any]]], set[str]]:
    """``(profile, job) -> events`` oldest first, now owned by this process, and the jobs whose events stay on disk
    because they are paused. An unreadable file stays."""
    found: list[tuple[int, tuple[str, str], dict[str, Any]]] = []
    held: dict[str, bool] = {}
    for path in (Path(home) / DIRNAME).glob("*.json"):
        with _lock:
            if path in _owned:
                continue
            try:
                row = json.loads(path.read_text(encoding="utf-8-sig"))
                runs = int(row["runs"])
                event = {**{name: str(row[name]) for name in _FIELDS}, "runs": runs}
                at, key = int(row["at"]), (str(row["profile"]), str(row["job"]))
            except (OSError, ValueError, KeyError, TypeError):
                logger.warning("[webhook] Saved batched event %s is unreadable", path, exc_info=True)
                continue
            if key[1] not in held:
                held[key[1]] = paused(key[1])
            if held[key[1]]:
                continue
            if runs >= MAX_RUNS:
                logger.error("[webhook] Giving up event %s for job %s: a restart cut off %d runs",
                             event["delivery_id"], key[1], runs)
                path.unlink(missing_ok=True)
                continue
            _owned.add(path)
        found.append((at, key, event))
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for _at, key, event in sorted(found, key=lambda item: item[0]):
        grouped.setdefault(key, []).append(event)
    return grouped, {job for job, is_held in held.items() if is_held}
