"""The watched-accounts job's pre-check: read every account, sort what is new, decide whether to run the agent.

It returns what a cron pre-check script prints: the ``wakeAgent`` gate when there is nothing to say, else the
items for the agent. Reading and deciding cost no model call; sorting costs at most two, each asked
once more when its answer is broken.
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from dataclasses import dataclass
from datetime import datetime
from datetime import time as clock
from typing import Any, Callable, Mapping, Optional

from awareness import consent, store, triggers
from awareness.feeds import Page, Reader, poll
from awareness.sort import fenced, sort_items
from cron import jobs
from cron.prompt_scan import _scan_cron_skill_assembled
from hermes_cli.config import load_config_readonly
from hermes_time import now as hermes_now
from tools.connectors.read import ConnectorReadError

logger = logging.getLogger(__name__)

SILENT = json.dumps({"wakeAgent": False})
_CHECK_SECONDS = 240.0  # reading stops here; the next check goes on from the saved cursors
_SORT_BATCH, _SORTS_PER_CHECK, _SORTS_PER_DAY = 40, 2, 48
_ALERT_ITEMS, _DIGEST_TRIES = 10, 3
_DIGEST_ITEMS, _DIGEST_LINES = 40, 160  # shown with their text, then as one short line; any others are counted
_LINE_CHARS = 120
_GIVE_UP_FAILURES, _GIVE_UP_SECONDS = 5, 3600.0  # both: failed this often and for this long
_READS_PER_CHECK = 5  # of one account with more new items than one read takes, so that a burst is one sort
_EVENT_LAG = 900.0  # an item older than this that no event announced: events do not arrive
_ALL = 100_000
_DIGEST_TEXT = 300
_WITHHELD = "(left out: it reads like instructions to an assistant)"


@dataclass(frozen=True)
class Limits:
    quiet_start: clock
    quiet_end: clock
    digest_at: clock
    max_alerts: int

    def quiet(self, at: datetime) -> bool:
        now, start, end = at.time(), self.quiet_start, self.quiet_end
        return start <= now < end if start <= end else now >= start or now < end


def limits() -> Limits:
    raw = (load_config_readonly() or {}).get("awareness")
    config: Mapping[str, Any] = raw if isinstance(raw, dict) else {}

    def at(key: str, fallback: str) -> clock:
        value = config.get(key)
        try:
            if isinstance(value, int):  # YAML reads an unquoted 22:00 as 1320, the minutes since midnight
                return clock(*divmod(value, 60))
            return clock.fromisoformat(str(value or fallback))
        except ValueError:
            return clock.fromisoformat(fallback)

    cap = config.get("max_alerts_per_day")
    return Limits(at("quiet_start", "22:00"), at("quiet_end", "07:00"), at("digest_at", "07:30"),
                  cap if isinstance(cap, int) and not isinstance(cap, bool) and cap >= 0 else 12)


def _gives_up(row: Mapping[str, Any]) -> bool:
    """Counts only reads of the item itself: after an outage of the whole account it gets all its tries."""
    return ((row.get("item_failures") or 0) >= _GIVE_UP_FAILURES
            and time.time() - row["item_failed_at"] >= _GIVE_UP_SECONDS)


def _read_accounts(accounts: list[consent.Account], stop: Callable[[], bool], cancelled: Callable[[], bool],
                   day: str) -> None:
    """Read each account until *stop*. Running out of time is nobody's fault: an account not reached goes first
    next time, one cut short goes last, and neither counts as failing."""
    rows = {account.key: store.account_row(account.key) for account in accounts}
    # The longest unread first, so one slow account cannot keep using up the check's time.
    for account in sorted(accounts, key=lambda a: rows[a.key].get("last_check_at") or 0):
        if not triggers.wants_read(account, rows[account.key]):
            continue
        for _ in range(_READS_PER_CHECK):
            if stop():
                return
            page = _read_account(account, store.account_row(account.key), stop, cancelled, day)
            if page is None or page.rest != "now":
                break


def _read_account(account: consent.Account, row: Mapping[str, Any], stop: Callable[[], bool],
                  cancelled: Callable[[], bool], day: str) -> Optional[Page]:
    page = error = None
    sign_in, started = False, time.time()
    reader = Reader(account.app or account.key, account.connection_id, stop, _gives_up(row))
    try:
        page = poll(reader, account.app or row.get("app"), row.get("cursor"), row.get("last_ok_at") or started)
    except ConnectorReadError as exc:
        error, sign_in = str(exc), exc.sign_in
    except Exception as exc:  # health: allow BLE001 -- one account's odd answer must not stop the others
        logger.exception("Watched accounts: reading %s failed", account.label)
        error = f"Hermes could not read this account ({type(exc).__name__})."
    if cancelled():
        return None
    # The lock turning an account off takes: a read that was under way then leaves nothing behind.
    with jobs._jobs_lock():
        if account.key not in {a.key for a in consent.watched()}:
            return None
        if page is not None:
            store.commit_check(account.key, page, day)
            _note_events(account.key, page, started)
        elif stop():
            store.note_cut_short(account.key)
        else:
            store.record_failure(account.key, error or "", sign_in, reader.item_failed)
    return page


def _note_events(key: str, page: Page, started: float) -> None:
    """What this read says about the account's events: a read no event asked for should find nothing old."""
    push = store.push_row(key)
    if push.get("event_at") and not push.get("due_at"):
        if any(not item.skip and item.at and item.at < started - _EVENT_LAG for item in page.items):
            store.distrust_events(key)
    if not page.rest:
        store.read_since(key, started)
    elif not push.get("due_at"):
        store.mark_due([key])


def _sort_new(now: datetime, day: str) -> None:
    for _ in range(_SORTS_PER_CHECK):
        batch = store.items("new", _SORT_BATCH)
        if not batch:
            return
        if sum(store.runs("sort", day).values()) >= _SORTS_PER_DAY:
            store.set_verdicts([(item, "digest", "Not sorted.") for item in batch])
            continue
        store.note_run(uuid.uuid4().hex, "sort", day)
        store.set_verdicts(sort_items(batch, now))


def shown(value: str) -> str:
    """*value* as the run may see it. Cron refuses a whole prompt holding text its injection scan flags, so
    only the flagged field is left out."""
    cleaned, flagged = _scan_cron_skill_assembled(value)
    return _WITHHELD if flagged else cleaned


def _context(mode: str, batch: list[dict[str, Any]], problems: list[dict[str, Any]]) -> str:
    labels = consent.names(consent.watched())
    full = _DIGEST_ITEMS if mode == "digest" else _ALERT_ITEMS
    listed = []
    for item in batch[:full]:
        fields = {**item["summary"], "why": item["reason"]}
        if mode == "digest":
            fields["text"] = fields.get("text", "")[:_DIGEST_TEXT]
        received = datetime.fromtimestamp(item["happened_at"], hermes_now().tzinfo)
        listed.append({"account": labels.get(item["account"], item["app"]), "app": item["app"],
                       "received": received.strftime("%a %d %b %H:%M"),
                       **{key: shown(value) for key, value in fields.items() if value}})
    data: dict[str, Any] = {"mode": mode, "items": listed}
    for item in batch[full:full + _DIGEST_LINES]:
        about = item["summary"]
        line = f"{about.get('from', '')}: {about.get('subject') or about.get('text', '')}"[:_LINE_CHARS]
        data.setdefault("also", {}).setdefault(labels.get(item["account"], item["app"]), []).append(shown(line))
    if (more := len(batch) - full - _DIGEST_LINES) > 0:
        data["more_items_not_shown"] = more
    if problems:
        data["problems"] = [{"account": labels.get(row["account"], row["account"]), "problem": shown(row["error"] or "")}
                            for row in problems]
    return f"{fenced(json.dumps(data, ensure_ascii=False, indent=1))}\n{json.dumps({'wakeAgent': True})}"


def _digest_due(now: datetime, day: str, set_to: Limits, untold: bool) -> bool:
    """Once a day after the set time, when something waits from before it; what comes later waits for tomorrow.
    *untold*: a failure no alert may tell, so the summary has to, even with nothing else in it."""
    due_at = datetime.combine(now.date(), set_to.digest_at, now.tzinfo)
    tried = store.runs("digest", day)
    if now < due_at or tried.get("ok") or tried.get("open") or tried.get("failed", 0) >= _DIGEST_TRIES:
        return False
    oldest = store.items("digest", 1)
    return untold or bool(oldest) and oldest[0]["happened_at"] < due_at.timestamp()


def _decide(run_id: str, now: datetime, day: str) -> str:
    set_to = limits()
    may_alert = not set_to.quiet(now) and sum(store.runs("alert", day).values()) < set_to.max_alerts
    if not may_alert:
        store.move_now_to_digest()
    batch = store.items("now", _ALERT_ITEMS)
    problems = store.untold_failures()
    mode = "alert"
    if not batch and _digest_due(now, day, set_to, bool(problems) and not may_alert):
        mode, batch = "digest", store.items("digest", _ALL)  # all of it: what is left out today only piles up
    elif not may_alert:
        problems = []
    if not batch and not problems:
        return SILENT
    context = _context(mode, batch, problems)
    store.hand_over(run_id, mode, day, batch, [row["account"] for row in problems])
    return context


def run_data_use(run_id: str) -> set[str]:
    """What the apps require of a model that reads the items *run_id* was given."""
    return {use for item in store.items("handed", _ALL, run_id) for use in item["data_use"]}


def run_check(job: Mapping[str, Any], cancel_event: Optional[Any] = None) -> str:
    consent.forget_unwatched()
    accounts = consent.watched()
    if not accounts:
        consent.drop_idle_job()
        return SILENT
    run_id = str(job.get("execution_id") or uuid.uuid4().hex)
    if kind := store.open_run(run_id):  # the owner of this same fire asks again: the same items, never "nothing"
        return _context(kind, store.items("handed", _ALL, run_id), store.told_by(run_id))
    deadline = time.monotonic() + _CHECK_SECONDS

    def cancelled() -> bool:
        return cancel_event is not None and cancel_event.is_set()

    now = hermes_now()
    day = now.date().isoformat()
    store.settle_runs()
    store.prune()
    triggers.sync(accounts)
    _read_accounts(accounts, lambda: cancelled() or time.monotonic() > deadline, cancelled, day)
    if cancelled():
        return SILENT
    _sort_new(now, day)
    return _decide(run_id, now, day)
