"""When the user is usually active, and the quiet hours that follow from it.

Activity is counted per local hour (the profile's timezone) from what Hermes already sees: the times
of the user's own Hermes sessions (state.db), the mail they send and their Slack messages. Quiet hours
are the longest run of hours they are (nearly) never active, kept between 5 and 12 hours long and
ending when their day starts. The daily digest comes ``DIGEST_AFTER_DAY_START`` after that start.
Too little activity, or no clear rest, falls back to the default 22:00-07:00 and an 08:00 digest.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, time, timedelta
from typing import Iterable, Optional, Sequence

from awareness import queue

__all__ = ["Activity", "add_activity", "infer_quiet", "inferred_digest_at", "inferred_quiet_hours",
    "learned_digest_at", "read_activity", "replace_activity"]

MIN_SAMPLES = 20  # fewer active moments than this say nothing about a rhythm
# The digest lands this long after the hour the user's day usually starts: there when they first look.
DIGEST_AFTER_DAY_START = timedelta(minutes=30)
MIN_QUIET_HOURS, MAX_QUIET_HOURS = 5, 12
_RARE = 0.02  # an hour holding at most this share of the activity counts as resting


@dataclass(frozen=True)
class Activity:
    """Active moments per local hour (24 counts) and how many came from each source."""

    hours: tuple[int, ...] = (0,) * 24
    sources: tuple[tuple[str, int], ...] = ()

    @property
    def samples(self) -> int:
        return sum(self.hours)

    @classmethod
    def count(cls, moments: Iterable[tuple[datetime, str]]) -> Activity:
        hours = [0] * 24
        sources: dict[str, int] = {}
        for moment, source in moments:
            hours[moment.hour] += 1
            sources[source] = sources.get(source, 0) + 1
        return cls(hours=tuple(hours), sources=tuple(sorted(sources.items())))

    def plus(self, other: Activity) -> Activity:
        merged = dict(self.sources)
        for source, n in other.sources:
            merged[source] = merged.get(source, 0) + n
        return Activity(hours=tuple(a + b for a, b in zip(self.hours, other.hours)),
                        sources=tuple(sorted(merged.items())))


def infer_quiet(hours: Sequence[int]) -> Optional[tuple[int, int]]:
    """``(start_hour, end_hour)`` of the longest circular run of resting hours, or None when there is
    too little activity or no run of at least ``MIN_QUIET_HOURS``. A run longer than
    ``MAX_QUIET_HOURS`` keeps its end (when the user's day starts) and starts later."""
    total = sum(hours)
    if total < MIN_SAMPLES:
        return None
    resting = [count <= _RARE * total for count in hours]
    if all(resting):
        return None
    best_start, best_len = 0, 0
    for start in range(24):
        if not resting[start] or resting[(start - 1) % 24]:
            continue  # only a run's first hour starts one
        length = 0
        while length < 24 and resting[(start + length) % 24]:
            length += 1
        if length > best_len:
            best_start, best_len = start, length
    if best_len < MIN_QUIET_HOURS:
        return None
    end = (best_start + best_len) % 24
    return ((end - min(best_len, MAX_QUIET_HOURS)) % 24, end)


def read_activity() -> Activity:
    stored = queue.read_state(queue.STATE_ACTIVITY)
    if stored is None:
        return Activity()
    raw = json.loads(stored[0])
    hours = raw.get("hours")
    if not (isinstance(hours, list) and len(hours) == 24):
        return Activity()
    return Activity(hours=tuple(int(n) for n in hours),
                    sources=tuple(sorted((str(k), int(v)) for k, v in dict(raw.get("sources") or {}).items())))


def replace_activity(activity: Activity) -> None:
    """Store the full rebuild's count (``awareness.people.refresh``)."""
    queue.write_state(queue.STATE_ACTIVITY, json.dumps({"hours": list(activity.hours),
                                                         "sources": dict(activity.sources)}))


def add_activity(moments: Iterable[tuple[datetime, str]]) -> None:
    """Moments seen between rebuilds (mail the user sent, read by the watcher)."""
    extra = Activity.count(moments)
    if extra.samples:
        replace_activity(read_activity().plus(extra))


def inferred_quiet_hours() -> Optional[tuple[time, time]]:
    """Quiet hours from the stored activity, or None (too little of it, or no clear rest)."""
    found = infer_quiet(read_activity().hours)
    return (time(found[0]), time(found[1])) if found else None


def learned_digest_at(hours: Sequence[int]) -> Optional[time]:
    """``DIGEST_AFTER_DAY_START`` after the hour the user's day usually starts (where their quiet hours
    end), or None when the activity shows no rhythm."""
    found = infer_quiet(hours)
    if found is None:
        return None
    minutes = (found[1] * 60 + int(DIGEST_AFTER_DAY_START.total_seconds() // 60)) % (24 * 60)
    return time(minutes // 60, minutes % 60)


def inferred_digest_at() -> Optional[time]:
    """The learned digest time from the stored activity, or None."""
    return learned_digest_at(read_activity().hours)
