"""Contracts for awareness: the per-account watch switch and the Awareness status panel.

``awareness.watch.set`` runs the same consent path as ``hermes connectors watch`` and
``awareness.status`` answers from the same counts as ``hermes awareness status``; both bind the
calling profile. The panel's editable settings go through ``config.set`` (``awareness.*`` keys).
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from .base import Result
from .common import ProfileParams
from .registry import method


class AwarenessWatchSetParams(ProfileParams):
    """``account`` is spelled like the CLI's: ``<app>``, ``<app>/<name>``, ``<app>@<connection id>``
    or ``mcp:<server>``."""

    account: str = Field(min_length=1, max_length=200)
    on: bool
    # Off only: remove just the stored grant whose key is ``account`` (e.g. a bare legacy ``gmail``
    # among several accounts), never another watch it would also name. Absent = false.
    exact: bool = False


class AwarenessWatchSetResult(Result):
    key: str
    label: str
    watching: bool
    changed: bool
    # Consent saved before signing in: the watcher reports itself broken until then.
    warning: str | None = None
    # Off only: what the Portal answered the unwatch. withdrawn = gone (or never held); cleanup_pending =
    # the Portal ended the watch, the app's own cleanup is still running (it retries hourly);
    # unconfirmed = not confirmed yet, Hermes keeps asking. None: on, or not a hosted account.
    portal: Literal["withdrawn", "cleanup_pending", "unconfirmed"] | None = None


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
    # Watched, but its watcher job is missing or disabled (not paused): nothing reads it now, so no
    # cadence, coverage or push is reported for it. Absent from older backends.
    inactive: bool = False
    # A legacy (name-keyed) grant only: connection ids of the accounts whose exact stop disqualified it.
    # Non-empty: it reads nothing and moves nowhere (a replacement included) until the user watches
    # again, so it marks no account as watched and is reported ``inactive``. Absent from older backends.
    declined_connections: list[str] = Field(default_factory=list)
    # The open broken-watcher notice's text, while the watcher keeps failing.
    broken: str | None = None
    # feed (its watcher pulls on a schedule) | checkin (no change feed: read a few times a day) | "".
    coverage: str = ""
    # How often its watcher job checks it; None for a check-in account.
    check_every_minutes: int | None = None
    # The newest change received from it, how it came (push | pull), and what triage made of it, in
    # triage's own words. All evidence: unset until it happened.
    last_received: str | None = None
    last_received_via: str | None = None
    last_verdict: str | None = None
    last_reason: str | None = None
    # registered = the Portal accepted the watch but nothing has arrived by push since;
    # delivering = a change really arrived by push after that. None = no push.
    push: str | None = None


class AwarenessPerson(Result):
    name: str
    reason: str
    # awareness.people.REASON_TEXT codes: always | never | reply_hour | reply_hours | one_on_ones |
    # slack | emailed_often | recurring | starred | acted | emailed
    reasons: list[str] = Field(default_factory=list)
    sent: int = 0


class AwarenessStopping(Result):
    """A hosted account the user stopped watching whose unwatch the Portal has not confirmed yet.
    Consent is already withdrawn and Hermes drops anything still pushed for it; it keeps asking."""

    connection_id: str
    app: str | None = None
    state: Literal["unconfirmed"] = "unconfirmed"


class AwarenessStatusResult(Result):
    """Counts cover the last 24 hours except the ``*_today`` ones (the profile's local day so far,
    the day the wake cap applies to)."""

    accounts: list[AwarenessAccountStatus]
    watchable_apps: list[str]
    wakes_today: int
    held_by_cap_today: int  # items the daily wake limit sent to the digest today; the cap itself is not shown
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
    # How the quiet hours in force were decided ("11pm-7am (from when you're usually active)") and from what.
    quiet_label: str = ""
    quiet_source: str = ""
    # When the digest goes out and why ("6:30am (shortly after your day usually starts)"): learned, read-only.
    digest_label: str = ""
    digest_source: str = ""
    triage_model: str = ""  # the model the last triage call ran on; "" before the first
    # Of triaged_today, the items a triage call really gave a verdict (failed calls, reservations and
    # unanswered items excluded); the rest were sorted in code (no model ran).
    triaged_by_model_today: int = 0
    # The model of today's last triage call that returned verdicts; "" until one did.
    sorted_by_model: str = ""
    people: list[AwarenessPerson] = Field(default_factory=list)  # read-only: who Hermes treats as important, and why
    # Stopped hosted watches the Portal has not confirmed removing (never shown as watching).
    stopping: list[AwarenessStopping] = Field(default_factory=list)
    # Why this profile cannot turn a watch on (only main Hermes watches), "" when it can. Stopping always works.
    watch_refusal: str = ""


method(
    "awareness.status",
    params=ProfileParams,
    result=AwarenessStatusResult,
    doc="The scoped profile's watched accounts, today's wakes against the cap, triage and cost, and settings.",
)
