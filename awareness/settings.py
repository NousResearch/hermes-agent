"""The ``awareness:`` config section, parsed once per call into a frozen value.

Nothing here needs configuring. Quiet hours and the digest time are learned from when the user is
active (``awareness.rhythm``), else 22:00-07:00 and 08:00; the daily wake cap is fixed in code (12).
The keys are still read as undocumented overrides, and every one falls back to its default when
malformed: a typo in config.yaml must never turn the rationing off (an unreadable cap is the default
cap, not "unlimited").
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from datetime import datetime, time
from enum import Enum
from typing import Any, Iterable, Optional

from awareness.rhythm import inferred_digest_at, inferred_quiet_hours
from hermes_cli import config_defaults_awareness as defaults

__all__ = ["EDITABLE_KEYS", "AwarenessSettings", "QuietSource", "awareness_settings", "local_day_start",
           "parse_editable"]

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


class QuietSource(str, Enum):
    """Where the quiet hours came from: the user's ``awareness.quiet_hours``, their activity
    (``awareness.rhythm``), or the 22:00-07:00 default."""

    config = "config"
    activity = "activity"
    default = "default"


def _hour_label(clock: time) -> str:
    hour = clock.hour % 12 or 12
    minutes = f":{clock.minute:02d}" if clock.minute else ""
    return f"{hour}{minutes}{'am' if clock.hour < 12 else 'pm'}"


_QUIET_WHY = {QuietSource.config: "your setting", QuietSource.activity: "from when you're usually active",
              QuietSource.default: "the default; Hermes has not seen enough of your activity yet"}


_DIGEST_WHY = {QuietSource.config: "your setting", QuietSource.activity: "shortly after your day usually starts",
               QuietSource.default: "the default; Hermes has not seen enough of your activity yet"}


@dataclass(frozen=True)
class AwarenessSettings:
    window_minutes: int
    max_wakes_per_day: int
    max_triage_calls_per_tick: int
    max_triage_calls_per_day: int
    digest_at: time
    quiet_start: time
    quiet_end: time
    important_senders: tuple[str, ...]  # undocumented override of the people Hermes derives
    quiet_source: QuietSource = QuietSource.default
    digest_source: QuietSource = QuietSource.default

    @classmethod
    def parse(cls, raw: Any) -> AwarenessSettings:
        cfg = raw if isinstance(raw, dict) else {}
        raw_quiet = cfg.get("quiet_hours")
        quiet: dict = raw_quiet if isinstance(raw_quiet, dict) else {}
        explicit = bool(_HHMM.match(str(quiet.get("start") or "").strip())
                        and _HHMM.match(str(quiet.get("end") or "").strip()))
        senders = cfg.get("important_senders")
        digest_set = bool(_HHMM.match(str(cfg.get("digest_at") or "").strip()))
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
            quiet_source=QuietSource.config if explicit else QuietSource.default,
            digest_source=QuietSource.config if digest_set else QuietSource.default,
        )

    @property
    def quiet_label(self) -> str:
        """``11pm-7am (from when you're usually active)``: what a status line or panel shows."""
        if self.quiet_start == self.quiet_end:
            return f"none ({_QUIET_WHY[self.quiet_source]})"
        return f"{_hour_label(self.quiet_start)}-{_hour_label(self.quiet_end)} ({_QUIET_WHY[self.quiet_source]})"

    @property
    def digest_label(self) -> str:
        """``7:30am (shortly after your day usually starts)``."""
        return f"{_hour_label(self.digest_at)} ({_DIGEST_WHY[self.digest_source]})"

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
    """The section, with quiet hours and the digest time learned from the user's activity (unless an
    override sets them)."""
    from hermes_cli.config import load_config_readonly

    settings = AwarenessSettings.parse((load_config_readonly() or {}).get("awareness"))
    if settings.quiet_source is not QuietSource.config and (quiet := inferred_quiet_hours()) is not None:
        settings = replace(settings, quiet_start=quiet[0], quiet_end=quiet[1], quiet_source=QuietSource.activity)
    if settings.digest_source is not QuietSource.config and (digest := inferred_digest_at()) is not None:
        settings = replace(settings, digest_at=digest, digest_source=QuietSource.activity)
    return settings


def local_day_start(now: datetime) -> datetime:
    """Midnight of ``now``'s local day (``now`` carries the profile's timezone)."""
    return now.replace(hour=0, minute=0, second=0, microsecond=0)


def _hhmm(value: Any) -> Optional[str]:
    match = _HHMM.match(str(value if value is not None else "").strip())
    return f"{int(match.group(1)):02d}:{match.group(2)}" if match else None


def _wake_cap(value: Any) -> Optional[int]:
    text = str(value if value is not None else "").strip()
    return int(text) if text.isdigit() and int(text) <= 1000 else None


# The settings a settings page may change (``config.set``), each with the parser that refuses a value
# the runtime reader would otherwise silently replace by its default.
_EDITABLE = {
    "awareness.max_wakes_per_day": _wake_cap,
    "awareness.digest_at": _hhmm,
    "awareness.quiet_hours.start": _hhmm,
    "awareness.quiet_hours.end": _hhmm,
}
EDITABLE_KEYS = frozenset(_EDITABLE)


def parse_editable(key: str, value: Any) -> Optional[Any]:
    """The value to store for an editable ``awareness.*`` key (``"7:05"`` -> ``"07:05"``), or None
    when it is not one the runtime reader accepts."""
    return _EDITABLE[key](value)
