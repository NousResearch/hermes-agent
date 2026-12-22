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
from awareness.consent import WatchAccount, watch_change_lock, watched_accounts
from awareness.push import (UNCONFIRMED, WITHDRAWN, cancel_withdrawal, ensure_mirrored, forget_mirror, ingest_events,
                            mirror_watch, outstanding, owe_withdrawal, retry_withdrawals, withdraw_owed)
from cron.builtin_jobs import builtin_script

__all__ = ["WATCH_RUNNER", "WATCH_SCHEDULE", "ensure_watcher_job", "remove_all_jobs", "run_watch_job",
           "start_watching", "stop_watching", "watcher_job"]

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


def _stored(account: WatchAccount) -> Optional[WatchAccount]:
    """The watched entry ``account`` names, or None. ``gmail/work`` names an id-keyed
    ``gmail/work@conn_1``; app-only ``gmail`` names the app's only watched account; an id-keyed
    account names a name-keyed entry with its label (saved before signing in), the same watch."""
    watched = watched_accounts()
    exact = next((a for a in watched if a.key == account.key), None)
    if exact is not None or account.app is None:
        return exact
    same_app = [a for a in watched if a.app == account.app]
    if account.connection_id is None:
        same = [a for a in same_app if a.label == account.label]
        if len(same) == 1:
            return same[0]
        return same_app[0] if account.account is None and len(same_app) == 1 else None
    legacy = [a for a in same_app if a.connection_id is None and a.label in (account.label, account.app)]
    return legacy[0] if len(legacy) == 1 else None


def _move(old: WatchAccount, new: WatchAccount) -> None:
    """Move a watch from key ``old`` to ``new``: rows, then the job, then consent. Each step is
    idempotent and the order is recoverable: a run interrupted part way is finished by the next
    tick, which finds the watch under either key through :func:`_stored`.

    All three under ``watch_change_lock`` (local writes only, never a network call): a run that checks
    its watch under that lock (the people rebuild) sees the move whole or not at all, never rows
    already moved while consent still names ``old``."""
    from cron.jobs import remove_job, update_job

    from awareness import consent, queue

    with watch_change_lock():
        if new.key != old.key:
            queue.rekey_account(old.key, new.key)
            job = watcher_job(old)
            if job is not None:
                if watcher_job(new) is None:
                    update_job(job["id"], {"script": builtin_script(WATCH_RUNNER, new.key),
                                           "name": f"Watch {new.label}"})
                else:
                    remove_job(job["id"])  # both exist (watched twice): keep one
        consent.rekey(old, new)


def ensure_watcher_job(account: WatchAccount) -> dict[str, Any]:
    """The account's watcher job, created when missing (an existing one keeps its pause state)."""
    from cron.jobs import create_job

    from awareness.pipeline import ensure_pipeline_jobs, single_job

    with watch_change_lock():  # checked and created as one step: concurrent opt-ins never make two
        ensure_pipeline_jobs()
        existing = single_job(builtin_script(WATCH_RUNNER, account.key))
        if existing is not None:
            return existing
        return create_job(prompt=None, schedule=WATCH_SCHEDULE, name=f"Watch {account.label}",
                          script=builtin_script(WATCH_RUNNER, account.key), no_agent=True, deliver="local")


def start_watching(account: WatchAccount) -> tuple[dict[str, Any], Optional[str]]:
    """Consent plus the watcher job, and the Portal's event push when it has it: ``(job, push)``,
    ``push`` being how the gateway delivers (``webhook``/``poll``) or None (pulling only). A watch
    saved under the account's name before signing in is moved to the connection id, never doubled."""
    from awareness.consent import set_watching

    stored = _stored(account)
    if stored is not None and stored.key != account.key and account.connection_id:
        _move(stored, account)
    elif stored is not None:
        account = stored
    for replaced in _replaced_by(account):
        # Exactly that entry: by label it would also match the account being watched (same name).
        stop_watching(replaced, exact=True)  # the user chose the new connection under this name; the gone one stops
    from awareness.comeback import seed_last_seen

    # Consent and its local jobs as one step under the lock every process of the profile takes: two
    # opt-ins at once (the same account or two) never both find a shared job missing and each create it,
    # and a stop's cleanup sees the watch and its jobs together or not at all. The Portal request
    # (``mirror_watch``) stays outside the lock; it saves its own intent under it.
    with watch_change_lock():
        seed_last_seen()  # First use opens the profile databases; only one opt-in may initialize them.
        set_watching(account, True)
        cancel_withdrawal(account)  # watched again before the Portal confirmed the stop: the new choice wins
        job = ensure_watcher_job(account)
    return job, mirror_watch(account, True)


def _replaced_by(account: WatchAccount) -> list[WatchAccount]:
    """Watched entries the user's explicit new watch replaces: same app and name, another connection
    that the Portal no longer lists as active (reconnected). Never one that is still connected."""
    if account.app is None or not account.connection_id or account.account is None:
        return []
    others = [a for a in watched_accounts() if a.app == account.app and a.account == account.account
              and a.connection_id and a.connection_id != account.connection_id]
    if not others:
        return []
    from awareness.accounts import AccountGone, active_connection_ids

    try:
        active = active_connection_ids(account.app)
    except AccountGone:
        return []
    return [a for a in others if a.connection_id not in active]


def stop_watching(account: WatchAccount, *, report: bool = False, exact: bool = False) -> Any:
    """Withdraw consent, drop the account's pending work and its job, and the shared awareness jobs
    when it was the last watched account; True when anything changed. ``exact`` removes only the
    stored grant whose key is ``account.key`` (never one it would merely name): every internal stop
    uses it; only the user's own word is expanded by label. With ``report``: ``(changed, what the
    Portal answered)`` (``awareness.push.withdraw_owed``; with several entries withdrawn, the least
    settled answer).

    A plain "no" can withdraw several entries (``set_watching`` also matches by label: a legacy
    ``gmail`` beside ``gmail@conn_1``, two connections sharing a name); each one it actually removed,
    read from the watch list before and after under the lock, ends its watch, owes its unwatch, and has
    its state and job cleaned up, unless that exact key was watched again meanwhile."""
    from cron.jobs import remove_job

    from awareness.consent import set_watching
    from awareness.pipeline import ensure_retry_job, owned_jobs, remove_pipeline_jobs
    from awareness.push import CLEANUP_PENDING
    from awareness.queue import end_watch_generation, retire_account

    with watch_change_lock():
        account = (next((a for a in watched_accounts() if a.key == account.key), None) if exact
                   else _stored(account)) or account
        before = watched_accounts()
        # The user's "no" first, then the unwatch it owes the Portal, both under the lock that
        # retry_withdrawals reads them under: a retry can never find it watched and drop the unwatch.
        # Passed only when asked: callers (and stand-ins) of the plain stop keep their signature.
        changed = set_watching(account, False, exact=True) if exact else set_watching(account, False)
        kept = {a.key for a in watched_accounts()}
        stopped = [a for a in before if a.key not in kept] or [account]
        owed = [a for a in stopped if owe_withdrawal(a)]
        if changed:  # with the "no", before the Portal is asked: a watch begun before it keeps nothing
            for gone in stopped:
                end_watch_generation(gone.key)
    answers = {withdraw_owed(a) for a in owed}
    portal = next((s for s in (UNCONFIRMED, CLEANUP_PENDING) if s in answers), WITHDRAWN)
    removed = cleaned = False
    # The local cleanup under the same owner as the choice, rechecked after the Portal answered: a watch
    # turned back on meanwhile owns its mirror state, cursor and job, and this stop removes none of them.
    # Checked by exact key: a grant the user added meanwhile that would merely name a removed entry (a
    # new ``gmail@conn_4`` for a stopped bare ``gmail``) is another watch and keeps none of its state.
    with watch_change_lock():
        held = {a.key for a in watched_accounts()}
        for gone in stopped:
            if gone.key in held:
                continue
            cleaned = True
            forget_mirror(gone.key)
            retire_account(gone.key)  # its cursor too: watching it again starts from a fresh baseline
            for job in owned_jobs(builtin_script(WATCH_RUNNER, gone.key)):  # every copy, never only the first
                removed = bool(remove_job(job["id"])) or removed
        if cleaned:
            if not watched_accounts() and not outstanding():
                remove_pipeline_jobs()  # else the Awareness tick keeps retrying until the Portal settles
            elif portal == UNCONFIRMED:
                ensure_retry_job()  # the unwatch is retried even if a concurrent stop removed the jobs
    return (bool(changed or removed), portal) if report else bool(changed or removed)


def remove_all_jobs() -> None:
    """Every awareness job of this profile: the watchers and the shared tick and digest."""
    from cron.jobs import list_jobs, remove_job

    from awareness.pipeline import remove_pipeline_jobs

    prefix = builtin_script(WATCH_RUNNER, "")
    for job in list_jobs(include_disabled=True):
        if str(job.get("script") or "").startswith(prefix):
            remove_job(job["id"])
    remove_pipeline_jobs()


def run_watch_job(job: dict[str, Any], argument: str) -> tuple[bool, str]:
    """The built-in runner: ``(ok, output)`` like a script run. Empty output = a silent tick."""
    from awareness.checkin import NO_FEED
    from awareness.pull import NoFeed, WatcherBroken, run_watch_tick
    from awareness.queue import delete_state, write_state
    from awareness.watchers import DEFINITIONS
    from hermes_time import now as _hermes_now

    try:
        account = WatchAccount.parse(argument)
    except ValueError as exc:
        return False, f"Watcher job has an unreadable account: {exc}"
    stored = _stored(account)
    if stored is None:
        # Consent was withdrawn by hand-editing config; reading anyway would ignore the user's no.
        logger.info("Watcher %s: account is no longer watched, skipping", account.key)
        return True, ""
    if stored.key != account.key:
        # Finish a move a crash interrupted, toward the connection id whichever side already has it.
        if account.connection_id and not stored.connection_id:
            _move(stored, account)
        else:
            _move(account, stored)
            account = stored
    else:
        account = stored  # the consent entry carries the account's name; the job's key alone does not
    try:
        # Resolved like every read (on for this agent, its own connection, a name that reaches only it),
        # also for an account with no feed: a removed or replaced one is reported, never covered silently.
        account = _resolved(job, account)
        if account.app is not None and account.app not in DEFINITIONS:
            return True, ""  # no change feed to pull: the check-in covers it (awareness.checkin)
        retry_withdrawals()  # an unwatch the Portal has not confirmed yet
        if not _move_deferred(account):  # the Portal is offered the watch under its own key, after the move
            ensure_mirrored(account)  # event push switched on since, or a watch the Portal never took
        ingest_events(running_watches())  # pushed changes first (a long-poll), then the pull catches anything else
        from awareness.pull import current_watch
        from awareness.queue import watch_generation

        generation = watch_generation(account.key)  # before the feed is looked up: a stop meanwhile keeps nothing
        try:
            run_watch_tick(account)
        except NoFeed:
            with current_watch(account.key, generation) as current:
                if current:
                    write_state(NO_FEED + account.key, _hermes_now().isoformat())  # the check-in covers it
            return True, ""
        with current_watch(account.key, generation) as current:
            if current:
                delete_state(NO_FEED + account.key)
    except (WatcherBroken, AccountGone) as exc:
        return False, _BROKEN[exc.failure.value].format(key=account.label, detail=str(exc)).strip()
    return True, ""


def stopped_watches() -> frozenset[str]:
    """The watched accounts whose watcher job exists but is disabled or paused."""
    from cron.jobs import list_jobs

    scripts = {builtin_script(WATCH_RUNNER, a.key): a.key for a in watched_accounts()}
    return frozenset(scripts[job["script"]] for job in list_jobs(include_disabled=True)
                     if job.get("script") in scripts and not (job.get("enabled", True) and job.get("state") != "paused"))


def running_watches() -> frozenset[str]:
    """The watched accounts whose watcher job exists and is neither disabled nor paused."""
    from cron.jobs import list_jobs

    scripts = {builtin_script(WATCH_RUNNER, a.key): a.key for a in watched_accounts()}
    return frozenset(scripts[job["script"]] for job in list_jobs(include_disabled=True)
                     if job.get("script") in scripts and job.get("enabled", True) and job.get("state") != "paused")


def _move_deferred(account: WatchAccount) -> bool:
    """A name-keyed watch pinned to its connection while its move waits (:func:`_resolved`)."""
    return bool(account.connection_id) and account.key != f"{account.app}@{account.connection_id}"


def _resolved(job: dict[str, Any], account: WatchAccount) -> WatchAccount:
    """The account keyed by its connection id and named as it is now. A name-keyed entry is re-keyed
    on this read (rows, job, consent), but not while a triage or wake holds its rows under the old
    key: those runs write their results back by key, so the move waits for a later tick."""
    from awareness.queue import has_rows_in_flight

    resolved, store = resolve_for_tick(account)
    if store is None:
        return resolved
    if store.key != account.key and has_rows_in_flight(account.key):
        # Rows stay under the old key until the move, but the reads are pinned to the connection the
        # name resolved to and confirmed after (``accounts.confirm_addressed``), like any watched one.
        return WatchAccount(key=account.key, app=account.app, account=resolved.account,
                            connection_id=resolved.connection_id)
    _move(account, store)
    if store.key != account.key:
        # Saved before its id was known, or reconnected under a new id: the gateway can push it now.
        forget_mirror(account.key)
        mirror_watch(store, True)
    logger.info("Watcher %s: watched as %s", account.key, store.entry)
    return resolved
