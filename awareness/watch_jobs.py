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
from awareness.queue import delete_state, read_state, state_keys, write_state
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


def _held(key: str) -> bool:
    return any(a.key == key for a in watched_accounts())


# The user's "off" for one account, kept on each separate legacy (name-keyed) grant that names it:
# ``watch_declined:<legacy key>><stopped key>``. An exact stop of an id-keyed account writes it for
# every held legacy grant of the app that names it by any name it was watched under (the bare app, its
# label now, or an earlier one: ``_NAMES``). The record disqualifies that legacy grant from every
# automatic move, into the stopped account or any replacement (a reconnect under the same name gets a
# new connection id): only the user's explicit watch consents again. It outlives the stop's cleanup.
# A watch of the stopped account, or of whatever the legacy grant names, clears it; stopping the
# legacy grant clears its own. Legacy grants naming other accounts are untouched.
_DECLINED = "watch_declined:"
# Every label a watched account had under Hermes (a rename, or the name it was saved by before its
# connection id was known): an older legacy grant may still name it so.
_NAMES = "watch_names:"


def _declined_key(legacy: str, destination: str) -> str:
    return f"{_DECLINED}{legacy}>{destination}"


def _names_of(account: WatchAccount) -> set[str]:
    import json

    saved = read_state(_NAMES + account.key)
    earlier = json.loads(saved[0]) if saved else []
    return {account.label, *(name for name in earlier if isinstance(name, str))}


def _remember_name(key: str, label: str) -> None:
    import json

    saved = read_state(_NAMES + key)
    names = json.loads(saved[0]) if saved else []
    if label not in names:
        write_state(_NAMES + key, json.dumps([*names, label]))


def _legacy_naming(destination: WatchAccount) -> list[WatchAccount]:
    """The held legacy grants that name ``destination`` (an id-keyed hosted account), by the bare app
    or any name the account was watched under."""
    if not destination.connection_id or destination.app is None:
        return []
    names = _names_of(destination) | {destination.app}
    return [a for a in watched_accounts() if a.app == destination.app and a.connection_id is None
            and a.label in names]


def declined_destinations(legacy: WatchAccount) -> list[str]:
    """The keys of the stopped accounts that disqualified ``legacy``; non-empty = it moves nowhere and
    reads nothing until the user watches again."""
    prefix = f"{_DECLINED}{legacy.key}>"
    return [key[len(prefix):] for key in state_keys(prefix)]


def stands_aside(legacy_key: str) -> bool:
    """Whether the legacy grant ``legacy_key`` is disqualified by an exact stop (reads nothing)."""
    return bool(state_keys(f"{_DECLINED}{legacy_key}>"))


def _forget_declined(*, legacy: Optional[str] = None, destination: Optional[str] = None) -> None:
    for key in state_keys(_DECLINED):
        held, _, dest = key[len(_DECLINED):].partition(">")
        if held == legacy or dest == destination:
            delete_state(key)


def _movable(old: WatchAccount, new: WatchAccount) -> bool:
    """The one rule every move obeys, read under the watch-change lock: a move carries ONE watch the
    user holds now. Neither key may be marked stopping (the user's "no" to it stands until its stop's
    cleanup or a new watch of it), and the grant must be held by exactly one side: the source (a move
    starting, or one interrupted before its consent step) or the destination (one interrupted after
    it). Neither: the grant was withdrawn, maybe while the account was being looked up. Both: two
    separate grants, never merged by a move. And never from a legacy grant an exact stop disqualified
    (``_DECLINED``), into the stopped account or any replacement of it."""
    if any(read_state(_STOPPING + key) is not None for key in {old.key, new.key}):
        return False
    if stands_aside(old.key):
        return False  # the user turned off what it names: only an explicit watch consents again
    if old.key == new.key:
        return _held(old.key)
    return _held(old.key) != _held(new.key)


def _move(old: WatchAccount, new: WatchAccount) -> bool:
    """Move a watch from key ``old`` to ``new``: rows, then the job, then consent; False (nothing
    touched) when :func:`_movable` refuses it. Checked and done under the watch-change lock, so no
    stop or watch lands between the check and the move. Each step is idempotent and the order is
    recoverable: a run interrupted part way is finished by the next tick, which finds the watch under
    either key through :func:`_stored`."""
    with watch_change_lock():
        if not _movable(old, new):
            logger.info("Watch move %s -> %s refused: no single held grant to carry", old.key, new.key)
            return False
        _move_unchecked(old, new)
    return True


def _move_unchecked(old: WatchAccount, new: WatchAccount) -> None:
    from cron.jobs import remove_job, update_job

    from awareness.consent import rekey
    from awareness.queue import rekey_account

    if new.key != old.key:
        rekey_account(old.key, new.key)
        job = watcher_job(old)
        if job is not None:
            if watcher_job(new) is None:
                update_job(job["id"], {"script": builtin_script(WATCH_RUNNER, new.key), "name": f"Watch {new.label}"})
            else:
                remove_job(job["id"])  # both exist (watched twice): keep one
    if new.connection_id and old.label != new.label:
        _remember_name(new.key, old.label)  # renamed, or saved by a name: an older legacy grant may use it
    rekey(old, new)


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


# Written with the user's "no" and cleared by that stop's local cleanup (or a new watch of the key):
# while it stands, a job of that key never carries an interrupted move (``run_watch_job``). The stop
# withdraws consent, then asks the Portal outside the lock, and only then removes the job; a tick in
# between would otherwise read a label-matched legacy grant as the move's old side and re-key it into
# the stopped key, undoing the stop.
_STOPPING = "watch_stopping:"


def start_watching(account: WatchAccount) -> tuple[dict[str, Any], Optional[str]]:
    """Consent plus the watcher job, and the Portal's event push when it has it: ``(job, push)``,
    ``push`` being how the gateway delivers (``webhook``/``poll``) or None (pulling only). A watch
    saved under the account's name before signing in is moved to the connection id, never doubled."""
    from awareness.consent import set_watching

    with watch_change_lock():
        stored = _stored(account)
        if stored is not None and stored.key != account.key and account.connection_id:
            # The user's new choice of this key ends any earlier stop of it, in the same lock as the
            # move it starts (a stop that died before its cleanup left its mark; a move into this key
            # interrupted below must still be finished by the next tick). Never earlier: until this
            # lock the key's stop, still asking the Portal, owns it.
            delete_state(_STOPPING + account.key)
            # The user's explicit watch is the reconsent: the legacy grant it resolves to, and any
            # record naming this account, no longer stand aside.
            _forget_declined(destination=account.key, legacy=stored.key)
            _move(stored, account)
        elif stored is not None:
            account = stored
    for replaced in _replaced_by(account):
        # Exactly that entry: by label it would also match the account being watched (same name).
        stop_watching(replaced, exact=True)  # the user chose the new connection under this name; the gone one stops
    with watch_change_lock():
        set_watching(account, True)
        cancel_withdrawal(account)  # watched again before the Portal confirmed the stop: the new choice wins
        delete_state(_STOPPING + account.key)
        _forget_declined(destination=account.key, legacy=account.key)  # the user's watch is its reconsent
    from awareness.comeback import seed_last_seen

    seed_last_seen()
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
    from awareness.pipeline import ensure_retry_job, remove_pipeline_jobs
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
        if changed:
            for gone in stopped:
                write_state(_STOPPING + gone.key, "1")
                for legacy in _legacy_naming(gone):  # still held beside it: never moved into it later
                    write_state(_declined_key(legacy.key, gone.key), "1")
        owed = [a for a in stopped if owe_withdrawal(a)]
        if changed:  # with the "no", before the Portal is asked: a watch begun before it keeps nothing
            for gone in stopped:
                end_watch_generation(gone.key)
    answers = {withdraw_owed(a) for a in owed}
    portal = next((s for s in (UNCONFIRMED, CLEANUP_PENDING) if s in answers), WITHDRAWN)
    removed = cleaned = False
    # The local cleanup under the same owner as the choice, rechecked after the Portal answered: a watch
    # turned back on meanwhile owns its mirror state, cursor and job, and this stop removes none of them.
    # Checked by exact key (plain and exact stops alike): a grant that merely names a removed entry (a
    # new ``gmail@conn_4`` for a stopped bare ``gmail``, or the grant surviving an exact stop) is another
    # watch; sparing the removed key's job for it would leave an orphan whose next run moves this key's
    # cursor and rows onto that grant (``run_watch_job`` → ``_move``).
    with watch_change_lock():
        held = {a.key for a in watched_accounts()}
        for gone in stopped:
            if gone.key in held:
                continue
            cleaned = True
            forget_mirror(gone.key)
            retire_account(gone.key)  # its cursor too: watching it again starts from a fresh baseline
            job = watcher_job(gone)
            removed = (bool(job) and remove_job(job["id"])) or removed
            delete_state(_STOPPING + gone.key)  # its job is gone: nothing left to carry a move
            _forget_declined(legacy=gone.key)  # a stopped legacy grant has nothing left to refuse
            delete_state(_NAMES + gone.key)  # its names were for this stop's records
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


def _orphan_of(stored: WatchAccount, account: WatchAccount) -> bool:
    """True when the job for ``account`` (a key no grant holds) is not the carrier of ``stored``'s
    watch, so it must not finish a move into it. A move (``_move``) shifts the job before consent and
    leaves the stored grant without a job of its own; a stored grant that HAS its own watcher job is
    a separate watch (a bare legacy ``gmail`` beside ``gmail@conn_1``), and which of them owns this
    key's cursor and rows is unknowable. Refused: nothing moves and nothing of either key's state is
    deleted (mid-move, those rows may already be the grant's); only this duplicate job goes, and the
    grant's own watcher, or the old key's job finishing its move, carries on. Also True (skip this
    tick, touch nothing) when ``account`` was watched again meanwhile: the next tick runs it as itself."""
    from cron.jobs import remove_job

    with watch_change_lock():
        if any(a.key == account.key for a in watched_accounts()):
            return True
        if watcher_job(stored) is None:
            return False
        orphan = watcher_job(account)
        if orphan is not None:
            remove_job(orphan["id"])
    logger.warning("Watcher %s: %s has its own watcher; this job owns no watch and was removed, "
                   "moving nothing", account.key, stored.key)
    return True


def run_watch_job(job: dict[str, Any], argument: str) -> tuple[bool, str]:
    """The built-in runner: ``(ok, output)`` like a script run. Empty output = a silent tick."""
    from awareness.checkin import NO_FEED
    from awareness.pull import NoFeed, WatcherBroken, run_watch_tick
    from awareness.watchers import DEFINITIONS
    from hermes_time import now as _hermes_now

    try:
        account = WatchAccount.parse(argument)
    except ValueError as exc:
        return False, f"Watcher job has an unreadable account: {exc}"
    # Read and acted on under the lock every consent change holds: a stop or watch landing meanwhile is
    # seen, never a snapshot taken before it.
    with watch_change_lock():
        stored = _stored(account)
        if stored is None:
            # Consent was withdrawn by hand-editing config; reading anyway would ignore the user's no.
            logger.info("Watcher %s: account is no longer watched, skipping", account.key)
            return True, ""
        if stored.key != account.key:
            if read_state(_STOPPING + account.key) is not None:
                # The user stopped this key; its stop has not removed this job yet. Not a move.
                logger.info("Watcher %s: being stopped, skipping (never a move into %s)", account.key, stored.key)
                return True, ""
            if _orphan_of(stored, account):
                return True, ""
            # Finish a move a crash interrupted, toward the connection id whichever side already has it.
            if account.connection_id and not stored.connection_id:
                if not _move(stored, account):
                    return True, ""
            else:
                if not _move(account, stored):
                    return True, ""
                account = stored
        else:
            account = stored  # the consent entry carries the account's name; the job's key alone does not
    try:
        # Resolved like every read (on for this agent, its own connection, a name that reaches only it),
        # also for an account with no feed: a removed or replaced one is reported, never covered silently.
        current = _resolved(job, account)
        if current is None:
            return True, ""
        account = current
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
    """The watched accounts whose watcher job exists and is neither disabled nor paused, and that may
    read: never a legacy grant an exact stop disqualified (``stands_aside``), which reads nothing, so
    nothing downstream (people rebuild, check-ins, push, the read tool) waits on or retries for it."""
    from cron.jobs import list_jobs

    scripts = {builtin_script(WATCH_RUNNER, a.key): a.key for a in watched_accounts()
               if not stands_aside(a.key)}
    return frozenset(scripts[job["script"]] for job in list_jobs(include_disabled=True)
                     if job.get("script") in scripts and job.get("enabled", True) and job.get("state") != "paused")


def _move_deferred(account: WatchAccount) -> bool:
    """A name-keyed watch pinned to its connection while its move waits (:func:`_resolved`)."""
    return bool(account.connection_id) and account.key != f"{account.app}@{account.connection_id}"


def _resolved(job: dict[str, Any], account: WatchAccount) -> Optional[WatchAccount]:
    """The account keyed by its connection id and named as it is now, or None when the user stopped it
    while it was being resolved (nothing is read then). A name-keyed entry is re-keyed on this read
    (rows, job, consent), but not while a triage or wake holds its rows under the old key: those runs
    write their results back by key, so the move waits for a later tick.

    The resolve asks the Portal, so it runs outside the watch-change lock; the move does not. Under the
    lock the exact grant is checked again first: a stop that landed during the resolve withdrew it (or
    is still finishing: its stopping mark stands), and moving its rows and job then would leave them
    under a key no grant holds, and offer the Portal a watch the user just ended."""
    from awareness.queue import has_rows_in_flight

    if stands_aside(account.key):
        # Disqualified by an exact stop: it reads nothing and moves nowhere, so the Portal is not asked.
        logger.info("Watcher %s: stands aside for an account turned off, reading nothing", account.key)
        return None
    resolved, store = resolve_for_tick(account)
    with watch_change_lock():
        # Also with nothing to move: a stop that finished during the lookup is never lost to a read,
        # nor an exact stop that disqualified this legacy grant meanwhile.
        if (not _held(account.key) or read_state(_STOPPING + account.key) is not None
                or stands_aside(account.key)):
            logger.info("Watcher %s: stopped while it was resolved, skipping", account.key)
            return None
        if store is None:
            return resolved
        if not _movable(account, store):
            # Into a key being stopped or turned off, or onto a separate grant of the same account:
            # nothing moves and this watcher reads nothing, rows in flight or not (deferring would read
            # the destination's account under this key).
            logger.info("Watcher %s: not moved into %s, reading nothing", account.key, store.key)
            return None
        if store.key != account.key and has_rows_in_flight(account.key):
            # Rows stay under the old key until the move, but the reads are pinned to the connection the
            # name resolved to and confirmed after (``accounts.confirm_addressed``), like any watched one.
            return WatchAccount(key=account.key, app=account.app, account=resolved.account,
                                connection_id=resolved.connection_id)
        if not _move(account, store):
            return None
    if store.key != account.key:
        # Saved before its id was known, or reconnected under a new id: the gateway can push it now.
        forget_mirror(account.key)
        mirror_watch(store, True)
    logger.info("Watcher %s: watched as %s", account.key, store.entry)
    return resolved
