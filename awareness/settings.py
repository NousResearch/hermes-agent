"""The ``awareness:`` config section, parsed once per call into a frozen value.

Every key falls back to its default when missing or malformed: a typo in config.yaml must never turn
the rationing off (an unreadable cap is the default cap, not "unlimited").
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, time
from typing import Any, Iterable

from hermes_cli import config_defaults_awareness as defaults

__all__ = ["AwarenessSettings", "awareness_settings", "local_day_start"]

_HHMM = re.compile(r"^([01]?\d|2[0-3]):([0-5]\d)$")


def _clock(value: Any, default: str) -> time:
    match = _HHMM.match(str(value or "").strip()) or _HHMM.match(default)
    assert match is not None
    return time(int(match.group(1)), int(match.group(2)))


def _whole(value: Any, default: int, *, floor: int) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return default
    return number if number >= floor else default


@dataclass(frozen=True)
class AwarenessSettings:
    window_minutes: int
    max_wakes_per_day: int
    max_triage_calls_per_tick: int
    max_triage_calls_per_day: int
    digest_at: time
    quiet_start: time
    quiet_end: time
    important_senders: tuple[str, ...]

    @classmethod
    def parse(cls, raw: Any) -> AwarenessSettings:
        cfg = raw if isinstance(raw, dict) else {}
        raw_quiet = cfg.get("quiet_hours")
        quiet: dict = raw_quiet if isinstance(raw_quiet, dict) else {}
        senders = cfg.get("important_senders")
        return cls(
            window_minutes=_whole(cfg.get("window_minutes"), defaults.WINDOW_MINUTES, floor=0),
            max_wakes_per_day=_whole(cfg.get("max_wakes_per_day"), defaults.MAX_WAKES_PER_DAY, floor=0),
            max_triage_calls_per_tick=_whole(cfg.get("max_triage_calls_per_tick"),
                                             defaults.MAX_TRIAGE_CALLS_PER_TICK, floor=0),
            max_triage_calls_per_day=_whole(cfg.get("max_triage_calls_per_day"),
                                            defaults.MAX_TRIAGE_CALLS_PER_DAY, floor=0),
            digest_at=_clock(cfg.get("digest_at"), defaults.DIGEST_AT),
            quiet_start=_clock(quiet.get("start"), defaults.QUIET_START),
            quiet_end=_clock(quiet.get("end"), defaults.QUIET_END),
            important_senders=tuple(str(s).strip().lower() for s in senders if str(s).strip())
            if isinstance(senders, list) else (),
        )

    def in_quiet_hours(self, now: datetime) -> bool:
        """Whether ``now`` (profile-local) falls in quiet hours; equal start and end = none."""
        clock = now.timetz().replace(tzinfo=None)
        if self.quiet_start == self.quiet_end:
            return False
        if self.quiet_start < self.quiet_end:
            return self.quiet_start <= clock < self.quiet_end
        return clock >= self.quiet_start or clock < self.quiet_end

    def is_important(self, sender_ids: Iterable[str]) -> bool:
        """Exact, case-insensitive match of a parsed sender address or Slack user id; never a substring
        or a display name (a sender writes those themselves)."""
        return bool(set(self.important_senders) & {str(s).lower() for s in sender_ids})

    def digest_schedule(self) -> str:
        """The cron expression of the daily digest job."""
        return f"{self.digest_at.minute} {self.digest_at.hour} * * *"


def awareness_settings() -> AwarenessSettings:
    from hermes_cli.config import load_config_readonly

    return AwarenessSettings.parse((load_config_readonly() or {}).get("awareness"))


def local_day_start(now: datetime) -> datetime:
    """Midnight of ``now``'s local day (``now`` carries the profile's timezone)."""
    return now.replace(hour=0, minute=0, second=0, microsecond=0)
