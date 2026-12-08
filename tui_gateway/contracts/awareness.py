"""Contracts for awareness: the per-account watch switch and the Awareness status panel.

``awareness.watch.set`` runs the same consent path as ``hermes connectors watch`` and
``awareness.status`` answers from the same counts as ``hermes awareness status``; both bind the
calling profile. The panel's editable settings go through ``config.set`` (``awareness.*`` keys).
"""

from __future__ import annotations

from pydantic import Field

from .base import Result
from .common import ProfileParams
from .registry import method


class AwarenessWatchSetParams(ProfileParams):
    """``account`` is spelled like the CLI's: ``<app>``, ``<app>/<name>``, ``<app>@<connection id>``
    or ``mcp:<server>``."""

    account: str = Field(min_length=1, max_length=200)
    on: bool


class AwarenessWatchSetResult(Result):
    key: str
    label: str
    watching: bool
    changed: bool
    # Consent saved before signing in: the watcher reports itself broken until then.
    warning: str | None = None


method(
    "awareness.watch.set",
    params=AwarenessWatchSetParams,
    result=AwarenessWatchSetResult,
    doc="Turn watching of one account on or off for the scoped profile (the CLI's consent path).",
)


class AwarenessAccountStatus(Result):
    key: str
    label: str
    app: str | None = None
    mcp_server: str | None = None
    connection_id: str | None = None
    seen: int
    queued: int
    triage_calls: int
    # Items handed to triage in the last 24 hours (a call sorts a batch of them).
    triaged: int
    wakes: int
    cap_holds: int
    cost_usd: float
    last_check_at: str | None = None
    last_status: str | None = None
    # The last check that worked (``last_check_at`` is the latest, which may have failed).
    last_ok_at: str | None = None
    paused: bool
    # The open broken-watcher notice's text, while the watcher keeps failing.
    broken: str | None = None


class AwarenessStatusResult(Result):
    """Counts cover the last 24 hours except the ``*_today`` ones (the profile's local day so far,
    the day the wake cap applies to)."""

    accounts: list[AwarenessAccountStatus]
    watchable_apps: list[str]
    wakes_today: int
    max_wakes_per_day: int
    triage_calls: int
    triaged_today: int
    total_cost_usd: float
    cost_today_usd: float
    waiting: int
    in_digest: int
    quiet_start: str
    quiet_end: str
    in_quiet_hours: bool
    digest_at: str
    next_digest_at: str | None = None


method(
    "awareness.status",
    params=ProfileParams,
    result=AwarenessStatusResult,
    doc="The scoped profile's watched accounts, today's wakes against the cap, triage and cost, and settings.",
)
