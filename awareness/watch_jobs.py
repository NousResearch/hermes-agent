"""Watchers as cron jobs: one built-in ``no_agent`` job per watched account.

The job is an ordinary entry in the profile's jobs.json (listed by ``hermes cron list`` and
Scheduled Jobs, paused and removed like any job), every 5 minutes, delivering locally. Its
``script`` is the reserved built-in name ``hermes-builtin:awareness-watch:<account>``, which the
cron script runner dispatches in process (``cron.builtin_jobs``) under the job's profile scope
instead of spawning a file.

A tick that cannot read the account fails the run with a stable text, so the scheduler's incident
path records one incident per cause and withholds repeats inside ``cron.failure_repeat_alert_hours``:
one "this watcher is broken" notice, never one per tick, and never a model wake.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from awareness.accounts import AccountGone, resolve_for_tick
from awareness.consent import WatchAccount, watched_accounts
from cron.builtin_jobs import builtin_script

__all__ = ["WATCH_RUNNER", "WATCH_SCHEDULE", "ensure_watcher_job", "remove_watcher_job",
           "run_watch_job", "watcher_job"]

logger = logging.getLogger(__name__)

WATCH_RUNNER = "awareness-watch"
WATCH_SCHEDULE = "every 5m"

_BROKEN = {
    "not_signed_in": "Watcher for {key} is broken: Hermes cannot sign in to this account. {detail}",
    "refused": "Watcher for {key} is broken: {detail}",
    "failed": "Watcher for {key} could not read its changes: {detail}",
}


def watcher_job(account: WatchAccount) -> Optional[dict[str, Any]]:
    from cron.jobs import list_jobs

    script = builtin_script(WATCH_RUNNER, account.key)
    return next((job for job in list_jobs(include_disabled=True) if job.get("script") == script), None)


def _stored(account: WatchAccount) -> WatchAccount:
    """The watched entry ``account`` names: itself, or the id-keyed entry carrying its label."""
    watched = watched_accounts()
    return next((a for a in watched if a.key == account.key), None) or next(
        (a for a in watched if account.app is not None and a.label == account.label), account)


def ensure_watcher_job(account: WatchAccount) -> dict[str, Any]:
    """The account's watcher job, created when missing (an existing one keeps its pause state)."""
    from cron.jobs import create_job

    from awareness.pipeline import ensure_pipeline_jobs

    ensure_pipeline_jobs()
    existing = watcher_job(account)
    if existing is not None:
        return existing
    return create_job(prompt=None, schedule=WATCH_SCHEDULE, name=f"Watch {account.label}",
                      script=builtin_script(WATCH_RUNNER, account.key), no_agent=True, deliver="local")


def remove_watcher_job(account: WatchAccount) -> bool:
    """Call BEFORE :func:`set_watching` turns it off, so the stored id-keyed entry is still found."""
    from cron.jobs import remove_job

    from awareness.pipeline import remove_pipeline_jobs

    from awareness.queue import retire_account

    account = _stored(account)
    retire_account(account.key)
    job = watcher_job(account)
    removed = bool(job) and remove_job(job["id"])
    if not watched_accounts():
        remove_pipeline_jobs()
    return removed


def run_watch_job(job: dict[str, Any], argument: str) -> tuple[bool, str]:
    """The built-in runner: ``(ok, output)`` like a script run. Empty output = a silent tick."""
    from awareness.pull import WatcherBroken, run_watch_tick

    try:
        account = WatchAccount.parse(argument)
    except ValueError as exc:
        return False, f"Watcher job has an unreadable account: {exc}"
    if account.key not in {a.key for a in watched_accounts()}:
        # Consent was withdrawn by hand-editing config; reading anyway would ignore the user's no.
        logger.info("Watcher %s: account is no longer watched, skipping", account.key)
        return True, ""
    try:
        account = _resolved(job, account)
        run_watch_tick(account)
    except (WatcherBroken, AccountGone) as exc:
        return False, _BROKEN[exc.failure.value].format(key=account.label, detail=str(exc)).strip()
    return True, ""


def _resolved(job: dict[str, Any], account: WatchAccount) -> WatchAccount:
    """The account keyed by its connection id and named as it is now. A legacy name-keyed entry is
    re-keyed on this read: its consent entry, queue rows, cursor and this job move to the id."""
    from cron.jobs import update_job

    from awareness.consent import rekey
    from awareness.queue import rekey_account

    resolved, store = resolve_for_tick(account)
    if store is None:
        return resolved
    rekey(account, store)
    if store.key != account.key:
        rekey_account(account.key, store.key)
        update_job(job["id"], {"script": builtin_script(WATCH_RUNNER, store.key), "name": f"Watch {store.label}"})
        logger.info("Watcher %s: keyed by its connection id as %s", account.key, store.key)
    return resolved
