"""``hermes awareness status``: what watching cost in the last 24 hours, per watched account, plus
the people Hermes treats as important (and why) and the quiet hours in force (and where they came from).

Counts come from ``awareness_events`` (one row per tick, triage batch, wake, cap hold and digest, per
account) and the queue; cost is the usage each model call recorded for itself: triage and digest aux
calls in state.db under the awareness session, a wake's turn cost from its own run result. A call
shared by several accounts is split by each account's share of its items.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Optional

from awareness import queue
from awareness.people import PersonStatus, people_status
from awareness.settings import awareness_settings

__all__ = ["AccountStatus", "StatusReport", "status_report"]


@dataclass
class AccountStatus:
    account: str
    seen: int = 0
    filtered: int = 0
    queued: int = 0
    triage_calls: set = field(default_factory=set)
    # Items handed to triage (each call sorts a batch of them).
    triaged: int = 0
    wakes: set = field(default_factory=set)
    cap_holds: int = 0
    over_triage_limit: int = 0
    dropped: int = 0
    notices: int = 0
    cost_usd: float = 0.0
    # Evidence, never setup: only what actually happened is reported (status panels; all optional).
    coverage: str = ""  # feed (pulled on its own schedule) | checkin (read a few times a day) | "" not watched
    last_checked: str = ""  # ISO: the newest tick (feed) or check-in (checkin) that read it
    last_received: str = ""  # ISO: the newest change queued from it
    last_received_via: str = ""  # push | pull: how that change arrived
    last_verdict: str = ""  # what triage made of it: needs_now | digest | ignore ("" not triaged yet)
    last_reason: str = ""  # triage's reason, in its words
    # push: "" none; "registered" the Portal accepted the watch but no change has arrived by push since;
    # "delivering" a change arrived by push after it was registered. Registration alone is not realtime.
    push: str = ""


@dataclass(frozen=True)
class StatusReport:
    accounts: tuple[AccountStatus, ...]
    triage_calls: int
    wakes: int
    wakes_today: int
    # The profile's local day so far (what a "Today" view shows), next to the 24-hour totals.
    triaged_today: int
    cost_today_usd: float
    digest_cost_usd: float
    comeback_cost_usd: float
    total_cost_usd: float
    waiting: int
    in_digest: int
    triage_model: str = ""  # the model the last triage call ran on; "" before the first
    # Of ``triaged_today``, the items a triage call really gave a verdict (the rest were sorted in
    # code, no model), and the model that did it: "" until one did today.
    triaged_by_model_today: int = 0
    sorted_by_model: str = ""
    # Read-only, for "Hermes treats these people as important" and "Quiet hours: 11pm-7am (...)".
    people: tuple[PersonStatus, ...] = ()
    quiet_hours: str = ""  # the label, e.g. "11pm-7am (from when you're usually active)"
    quiet_start: str = ""  # HH:MM
    quiet_end: str = ""
    quiet_source: str = ""  # config | activity | default
    digest_at: str = ""  # the label, e.g. "7:30am (shortly after your day usually starts)"
    held_by_cap_today: int = 0  # items the daily wake limit sent to the digest today (local day)


def _tick(row: AccountStatus, event: dict) -> None:
    row.seen += int(event["items"])
    row.filtered += int(event["filtered"])


def _triage(row: AccountStatus, event: dict) -> None:
    row.triage_calls.add(event["ref"])
    row.triaged += int(event["items"])


def _cap_hold(row: AccountStatus, event: dict) -> None:
    row.cap_holds += int(event["items"])


def _triage_limit(row: AccountStatus, event: dict) -> None:
    row.over_triage_limit += int(event["items"])


def _dropped(row: AccountStatus, event: dict) -> None:
    row.dropped += int(event["items"])


def _notice(row: AccountStatus, event: dict) -> None:
    row.notices += 1


# event kind -> how it counts on its account's row (cost is summed for every kind).
_COUNT = {
    "tick": _tick,
    "triage": _triage,
    "triage_failed": lambda row, event: row.triage_calls.add(event["ref"]),
    "wake": lambda row, event: row.wakes.add(event["ref"]),
    "cap_hold": _cap_hold,
    "triage_limit": _triage_limit,
    "dropped": _dropped,
    "notice": _notice,
}


def _sorted_by_model(today: list[dict]) -> tuple[int, str]:
    """Today's verdicts the model really returned, and the model of the newest call that returned any.

    Read only from the settled-triage events (``EVENT_TRIAGE_DONE``): one per account after each call,
    ``items`` = verdicts actually returned (a partial answer only those, a failed call 0), ``model`` =
    the model that answered. Durable and content-free, so retiring an account's queue rows on unwatch
    never lowers what was sorted; a reservation (``triage``) is never read as sorted."""
    from awareness.pipeline import EVENT_TRIAGE_DONE

    done = [e for e in today if e["kind"] == EVENT_TRIAGE_DONE]
    answered = [e for e in done if int(e["items"]) > 0 and str(e.get("model") or "")]
    return sum(int(e["items"]) for e in done), (str(answered[-1]["model"]) if answered else "")


def _triage_model() -> str:
    """The model the last triage call ran on; before the first one, the model it will run on:
    ``auxiliary.awareness.model``, or the main model when the task is on "auto" (auto means the main
    model for side tasks too). "" when a named provider picks its own default (known once it answers)."""
    last = (queue.read_state(queue.STATE_TRIAGE_MODEL) or ("",))[0]
    if last:
        return last
    from hermes_cli.config import load_config_readonly

    config = load_config_readonly() or {}
    task = (config.get("auxiliary") or {}).get("awareness") or {}
    model = str(task.get("model") or "").strip() if isinstance(task, dict) else ""
    if model and model.lower() != "auto":
        return model
    if isinstance(task, dict) and str(task.get("provider") or "auto").strip().lower() not in ("", "auto", "main"):
        return ""
    main = config.get("model")
    return str((main.get("default") or main.get("model") or "") if isinstance(main, dict) else (main or ""))


def _evidence(rows: dict[str, AccountStatus], watched: dict) -> None:
    from awareness.checkin import checkin_accounts
    from awareness.push import mirrored_since

    from awareness.pull import last_read

    checkin = {a.key for a in checkin_accounts()}
    evidence = queue.latest_evidence()
    for key, row in rows.items():
        seen = evidence.get(key, {})
        if key in watched:
            row.coverage = "checkin" if key in checkin else "feed"
        # A read of THIS account that worked (its watcher's, a check-in's, a wake's), never the time a
        # check-in merely started; a feed account's last successful tick counts too.
        read_ok = last_read(key)
        tick = "" if key in checkin else seen.get("checked_at", "")
        row.last_checked = (read_ok if _after(read_ok, tick) else tick) if read_ok and tick else (read_ok or tick)
        row.last_received = seen.get("received_at", "")
        row.last_received_via = seen.get("source", "")
        row.last_verdict, row.last_reason = seen.get("verdict", ""), seen.get("reason", "")
        since = mirrored_since(watched[key]) if key in watched else None
        if since is not None:
            pushed = seen.get("pushed_at", "")
            row.push = "delivering" if pushed and _after(pushed, since) else "registered"


def _after(a: str, b: str) -> bool:
    return datetime.fromisoformat(a) >= datetime.fromisoformat(b)


def status_report(*, now: Optional[datetime] = None) -> StatusReport:
    from awareness.consent import watched_accounts
    from awareness.settings import local_day_start
    from hermes_time import now as _hermes_now

    now = now or _hermes_now()
    since = (now - timedelta(hours=24)).isoformat()
    rows: dict[str, AccountStatus] = {a.key: AccountStatus(a.key) for a in watched_accounts()}
    events = queue.events_since(since)
    digest_cost = comeback_cost = other_cost = 0.0
    for event in events:
        kind, account = event["kind"], event["account"]
        if not account:
            cost = float(event["cost_usd"] or 0.0)
            digest_cost += cost if kind == "digest" else 0.0
            comeback_cost += cost if kind == "comeback_cost" else 0.0
            other_cost += cost if kind not in ("digest", "comeback_cost") else 0.0  # e.g. a check-in's turn
            continue
        row = rows.setdefault(account, AccountStatus(account))
        row.cost_usd += float(event["cost_usd"] or 0.0)
        count = _COUNT.get(kind)
        if count is not None:
            count(row, event)
    for account, n in queue.count_changes_since(since).items():
        rows.setdefault(account, AccountStatus(account)).queued = n
    for row in rows.values():
        row.queued += row.dropped  # queued counts what arrived; dropped says how much was not kept
    _evidence(rows, {a.key: a for a in watched_accounts()})
    day = local_day_start(now).isoformat()
    today = queue.events_since(day)
    wakes_today = len({e["ref"] for e in today if e["kind"] == "wake"})
    by_model, sorted_by = _sorted_by_model(today)
    accounts = tuple(sorted(rows.values(), key=lambda r: r.account))
    settings = awareness_settings()
    calls = set().union(*(r.triage_calls for r in accounts))
    wakes = set().union(*(r.wakes for r in accounts))
    return StatusReport(
        accounts=accounts, triage_calls=len(calls), wakes=len(wakes), wakes_today=wakes_today,
        # Sorted: a real triage verdict (never a reservation or a failed call), or in code before it
        # (clear machine mail, awareness.filters.automated_mail).
        triaged_today=by_model + sum(int(e["items"]) for e in today if e["kind"] == queue.EVENT_SORTED_IN_CODE),
        cost_today_usd=sum(float(e["cost_usd"] or 0.0) for e in today),
        digest_cost_usd=digest_cost, comeback_cost_usd=comeback_cost,
        total_cost_usd=digest_cost + comeback_cost + other_cost + sum(r.cost_usd for r in accounts),
        waiting=len(queue.list_in_states(queue.ChangeState.new, queue.ChangeState.drained, queue.ChangeState.wake)),
        in_digest=len(queue.list_in_states(queue.ChangeState.digest)),
        triage_model=_triage_model(),
        triaged_by_model_today=by_model, sorted_by_model=sorted_by,
        people=tuple(people_status()), quiet_hours=settings.quiet_label, quiet_start=f"{settings.quiet_start:%H:%M}",
        quiet_end=f"{settings.quiet_end:%H:%M}", quiet_source=settings.quiet_source.value,
        digest_at=settings.digest_label,
        held_by_cap_today=sum(int(e["items"]) for e in today if e["kind"] == "cap_hold"))
