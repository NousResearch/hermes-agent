"""K-A4 — per-profile availability (cooldown) declared in config and read by the
dispatcher before every spawn.

Shape, declared in the DISPATCHING home's ``config.yaml`` under the ``kanban:``
section (the home whose tick would spawn the worker)::

    kanban:
      availability:
        libry:
          unavailable_until: "2026-12-13T12:00:00Z"   # ISO-8601 instant; naive = UTC
          reason: "nvidia stepfun DEGRADED, falling back"  # optional, short, no secret
          context_cap: 12156                          # optional; measured bootstrap ceiling

Behaviour: a profile whose ``unavailable_until`` is in the future is NOT spawned
this tick — its ``ready``/``review`` cards keep their lane (nothing is claimed, no
worker exists, nothing counts as a failure) with a deduplicated
``profile_unavailable`` task event naming the instant, reason and (when set) the
context cap. A tick AFTER the instant spawns the cards normally. An absent key, a
key with only expired instants, or an unknown profile name leaves the dispatcher's
behaviour exactly as before this schema existed.

FAIL-SAFE, deliberately: an entry the parser cannot fully read (not a mapping,
missing/unparsable ``unavailable_until``, invalid ``context_cap``) is DROPPED with
one warning and its profile dispatches normally — other entries still apply. The
alternative (a half-readable hold gating the board) could strand every card
forever on a typo, which is worse than the un-cooled spawn the hold was meant to
prevent; the cost is visible in the warning, so the operator can fix it.

Riding data: ``context_cap`` is informational only (a measured bootstrap ceiling,
e.g. from the prompt-size forensics surfaced by ``hermes kanban prompt-size``);
it is carried on the diagnostic so the next review of the cooldown sees the
measurement that motivated it. Nothing here consumes it yet.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from datetime import datetime
from datetime import UTC
from typing import Any
from typing import Callable
from typing import Mapping
from typing import Optional

_log = logging.getLogger("hermes_cli.kanban_db")

# Task-event kind the dispatcher writes on a deferred card; also the diagnostic
# kind ``kanban_diagnostics`` reads back (mirrors the ``preflight_refused``
# pair written by :mod:`hermes_cli.kanban_card_preflight`).
PROFILE_UNAVAILABLE_EVENT = "profile_unavailable"


@dataclass(frozen=True)
class ProfileAvailability:
    """One active availability hold: profile, deadline, reason, optional cap."""

    profile: str  # canonical profile name (parse normalizes when it can)
    unavailable_until: float  # epoch seconds
    reason: str  # "" when the operator wrote no reason
    context_cap: Optional[int] = None


def _parse_instant(value: Any) -> Optional[float]:
    """ISO-8601 string → epoch seconds. Naive datetimes are UTC (documented).
    Returns None (entry dropped) for anything that is not a parseable instant —
    durations ("30m") are NOT accepted: an absolute instant is the whole
    contract, and an ambiguous duration would let a typo hold a profile forever.
    """
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"  # fromisoformat pre-3.11 rejected 'Z'
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.timestamp()


def _canonical_profile(name: str) -> str:
    """Canonical form of a profile/config key, or the input when names cannot be
    resolved (fail-safe: the raw key still keys the hold)."""
    try:
        from hermes_cli.profiles import normalize_profile_name
        return normalize_profile_name(name)
    except ValueError:
        return name


def parse_availability(
    raw: Any, *, now: Optional[float] = None,
) -> dict[str, ProfileAvailability]:
    """Config mapping → the CURRENTLY ACTIVE holds, keyed by canonical name.

    Parsed once per dispatcher tick (pure, no I/O). Entries whose instant has
    already passed are dropped without a warning — that is normal churn, not a
    config error. See the module docstring for the fail-safe rule.
    """
    now = time.time() if now is None else now
    if not isinstance(raw, Mapping) or not raw:
        return {}
    holds: dict[str, ProfileAvailability] = {}
    for key, entry in raw.items():
        profile = str(key or "").strip()
        if not profile or not isinstance(entry, Mapping):
            _log.warning(
                "kanban: kanban.availability entry %r is not a mapping — dropped "
                "(that profile dispatches normally; fix the entry to apply the hold)",
                key,
            )
            continue
        until = _parse_instant(entry.get("unavailable_until"))
        if until is None:
            _log.warning(
                "kanban: kanban.availability[%r].unavailable_until is missing or not an "
                "ISO-8601 instant — entry dropped (that profile dispatches normally)",
                profile,
            )
            continue
        if until <= now:
            continue  # expired: no hold, no warning
        context_cap: Optional[int] = None
        cap_raw = entry.get("context_cap")
        if cap_raw is not None:
            try:
                context_cap = int(cap_raw)
            except (TypeError, ValueError):
                _log.warning(
                    "kanban: kanban.availability[%r].context_cap=%r is not an integer — "
                    "entry dropped (that profile dispatches normally)", profile, cap_raw,
                )
                continue
            if context_cap < 1:
                _log.warning(
                    "kanban: kanban.availability[%r].context_cap=%r is not >= 1 — entry "
                    "dropped (that profile dispatches normally)", profile, cap_raw,
                )
                continue
        reason = entry.get("reason")
        holds[_canonical_profile(profile)] = ProfileAvailability(
            profile=profile,
            unavailable_until=until,
            reason="" if reason is None else str(reason).strip(),
            context_cap=context_cap,
        )
    return holds


def hold_for(
    holds: Mapping[str, ProfileAvailability], assignee: Optional[str],
) -> Optional[ProfileAvailability]:
    """Active hold for one card's assignee, else None (spawn normally)."""
    if not holds or not assignee:
        return None
    hit = holds.get(assignee)
    if hit is not None:
        return hit
    return holds.get(_canonical_profile(assignee))


def availability_resolver(
    raw: Any, *, now: Optional[float] = None,
) -> Optional[Callable[[Optional[str]], Optional[ProfileAvailability]]]:
    """Per-tick lookup callable for :func:`parse_availability` output, or None
    when nothing is held — the None lets the dispatcher skip the gate entirely
    (unknown profile / absent config / all-expired behaves exactly as before).
    """
    holds = parse_availability(raw, now=now)
    if not holds:
        return None
    return lambda assignee: hold_for(holds, assignee)


def hold_payload(hold: ProfileAvailability, assignee: str) -> dict:
    """``profile_unavailable`` task-event payload: the card's own assignee (the
    row value, not the canonical config key), the instant, the reason ("" when
    absent) and the optional measured context cap."""
    payload: dict = {
        "assignee": assignee,
        "unavailable_until": int(hold.unavailable_until),
        "reason": hold.reason,
    }
    if hold.context_cap is not None:
        payload["context_cap"] = hold.context_cap
    return payload