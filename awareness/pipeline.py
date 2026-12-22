"""The two built-in awareness jobs: the tick that triages and rations, and the daily digest.

Both are ``no_agent`` jobs dispatched in process by ``cron.builtin_jobs`` (no model runs unless the
code below asks for one), created when the first account is watched and removed with the last:

- ``Awareness`` (every 5 minutes): tell the user about broken watchers once, triage the queue in
  batches (one aux call per batch, once a batch is full or its oldest change waited the wake window), then let ``rationing.plan_wake`` decide whether the awareness
  session wakes. No change ever starts a turn by itself: only a needs_now verdict, past its window,
  inside the daily cap and outside quiet hours does.
- ``Awareness digest`` (daily, shortly after the user's day usually starts): one aux-composed message from everything
  that waited.

What they say is posted into main Hermes's one ongoing chat as its own messages, each indexed as an
Inbox row (awareness.session.post_to_main_chat), or is the job's output for a home channel (the job's
``deliver``; kept until its send is known, awareness.posts.home_output), never anywhere else. Only the default profile runs them. Every step is counted in
``awareness_events``.
"""

from __future__ import annotations

import contextvars
import json
import logging
import threading
import uuid
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from typing import Any, Callable, Iterator, Optional, Sequence

from awareness import people, queue
from awareness.choices import footer, without_footer
from awareness.consent import watch_change_lock
from awareness.people_signals import refresh as refresh_people
from awareness.posts import Home, Post, enqueue_in, home_output, waiting_count
from awareness.posts import flush as flush_waiting
from awareness.queue import ChangeState, Held, QueuedChange, StateChange, Verdict
from awareness.session import Target
from bots.roster_probe import is_main_profile
from cron.builtin_jobs import builtin_script, check_run
from hermes_constants import get_hermes_home
from hermes_time import now as _hermes_now

__all__ = ["DIGEST_RUNNER", "TICK_RUNNER", "ensure_pipeline_jobs", "ensure_retry_job", "remove_pipeline_jobs",
           "run_awareness_tick", "run_checkin_job", "run_digest", "run_digest_job", "run_tick_job"]

logger = logging.getLogger(__name__)

TICK_RUNNER = "awareness-tick"
DIGEST_RUNNER = "awareness-digest"
TICK_SCHEDULE = "every 5m"
_BATCH = 50
_STATE_FOR = {Verdict.needs_now: ChangeState.wake, Verdict.digest: ChangeState.digest,
              Verdict.ignore: ChangeState.ignored}


@contextmanager
def _billed_to(store: Any, session_id: str) -> Iterator[None]:
    """Record the aux calls made inside against the awareness session (state.db usage rows)."""
    from agent.aux_accounting import reset_accounting_context, set_accounting_context

    token = set_accounting_context(store, session_id, persistence=store)
    try:
        yield
    finally:
        reset_accounting_context(token)


@dataclass
class _Cost:
    usd: float = 0.0


# The tick and the digest are separate jobs the scheduler may run at once; their cost is read as the
# change in the session's recorded aux total, so two measured calls on one profile's store never
# overlap. One lock per store: profiles served by the same process never wait on each other.
_MEASURE_LOCKS: dict[str, threading.Lock] = {}
_MEASURE_LOCKS_GUARD = threading.Lock()


def _measure_lock(store: Any) -> threading.Lock:
    key = str(getattr(getattr(store, "scope", None), "hermes_home_key", "") or id(store))
    with _MEASURE_LOCKS_GUARD:
        return _MEASURE_LOCKS.setdefault(key, threading.Lock())


def _delivery_lock(store: Any):
    """Held while anything writes to the awareness session (a wake's turn, its reply and the choices
    line under it, a tick's notices, the digest, a check-in): the session's one owner across processes
    (``awareness.session.session_owner``); cron runs these jobs in parallel."""
    from awareness.session import session_owner

    return session_owner()


@contextmanager
def _measured(store: Any, session_id: str) -> Iterator[_Cost]:
    """Run aux calls billed to the awareness session; ``usd`` is their recorded cost afterwards."""
    from awareness.session import aux_cost

    cost = _Cost()
    with _measure_lock(store):
        before = aux_cost(store, session_id)
        with _billed_to(store, session_id):
            yield cost
        cost.usd = max(0.0, aux_cost(store, session_id) - before)


def _per_account(items: Sequence[QueuedChange]) -> Counter:
    return Counter(item.account for item in items)


def _record_split(kind: str, items: Sequence[QueuedChange], cost: float, ref: str) -> None:
    """One event row per account; a shared call's cost is split by each account's share of items."""
    counts = _per_account(items)
    total = sum(counts.values()) or 1
    for account, n in counts.items():
        queue.record_event(kind, account=account, items=n, cost_usd=cost * n / total, ref=ref)


# One per account after each triage call: verdicts actually received, and the model that gave them.
EVENT_TRIAGE_DONE = "triage_done"
_TRIAGE_KINDS = ("triage", "triage_failed", "comeback_call")  # every aux call the daily triage limit covers


def _reserve_call(kind: str, items: Sequence[QueuedChange], ref: str, now: datetime) -> bool:
    """Count one aux call against the day's ``max_triage_calls_per_day`` before it runs, atomically
    with the check (the tick's triage and a user's come-back note spend the same limit)."""
    from awareness.settings import awareness_settings, local_day_start

    rows = [(kind, account, n) for account, n in _per_account(items).items()] or [(kind, "", len(items))]
    return queue.reserve_call(rows, ref, counted_kinds=_TRIAGE_KINDS,
                              limit=awareness_settings().max_triage_calls_per_day,
                              since_iso=local_day_start(now).isoformat())


def _triage_calls_today(now: datetime) -> int:
    from awareness.settings import local_day_start

    return len({e["ref"] for e in queue.events_since(local_day_start(now).isoformat()) if e["kind"] in _TRIAGE_KINDS})


def _triage_due(now: datetime, wait: timedelta) -> bool:
    """A batch is worth a call once it is full or its oldest row has waited ``wait`` (the wake window):
    a trickle of mail is sorted once per window instead of once per tick, and nothing that waited is
    later for it, since the wake window counts from when a row was queued."""
    count, oldest = queue.waiting_for_triage()
    return count >= _BATCH or (oldest is not None and now - datetime.fromisoformat(oldest) >= wait)


def _triage_all(store: Any, session_id: str, now: datetime) -> None:
    """Triage up to the tick's and the day's call budget; whatever is left goes to the digest unsorted,
    so the number of paid triage calls never depends on how much mail arrives."""
    from awareness.settings import awareness_settings
    from awareness.triage import triage_batch

    settings = awareness_settings()
    budget, wait, limited = settings.max_triage_calls_per_tick, timedelta(minutes=settings.window_minutes), False
    while _triage_due(now, wait):
        if budget == 0:
            limited = True
            break
        batch = queue.take_for_triage(limit=_BATCH)
        if not batch:
            break  # what waits is held by another run's triage (its lease), never taken twice
        budget -= 1
        try:
            check_run()
        except BaseException:
            queue.release_for_triage(batch)  # stopped before the call: the next run takes them at once
            raise
        ref = uuid.uuid4().hex[:12]
        # Reserved before the call: a call that is cut off still counts against the tick's and the
        # day's limit, so a stopped run can never buy the same batch again for free. The day's limit
        # is checked in the same transaction, never from a number read at the start of the tick.
        if not _reserve_call("triage", batch, ref, now):
            queue.release_for_triage(batch)  # not sorted: held for the digest below like the rest
            limited = True
            break
        with _measured(store, session_id) as measured:
            result = triage_batch(batch, now=now)
        if result.model:
            queue.write_state(queue.STATE_TRIAGE_MODEL, result.model)
        changes = []
        for index, item in enumerate(batch):
            if result.ok and index in result.verdicts:
                verdict, reason = result.verdicts[index]
                changes.append(StateChange(item.account, item.item_id, _state_for(item, verdict), verdict, reason))
            elif result.ok:
                changes.append(StateChange(item.account, item.item_id, ChangeState.digest, Verdict.digest,
                                           "", Held.unanswered))
            else:
                changes.append(StateChange(item.account, item.item_id, ChangeState.digest, Verdict.digest,
                                           "Triage was unavailable.", Held.triage_unavailable))
        # The paid result is saved even when the run was stopped meanwhile; the stop takes effect next.
        queue.set_states(changes, triaged=True)
        _record_split("triage_cost", batch, measured.usd, ref)
        _record_done(batch, result, ref)
    if not limited:
        return
    over = queue.hold_untriaged(Held.triage_limit, "Not sorted: the triage limit was reached.")
    for account, n in over.items():
        queue.record_event("triage_limit", account=account, items=n)


def _record_done(batch: Sequence[QueuedChange], result: Any, ref: str) -> None:
    """After the call (``triage`` was reserved before it): per account, a ``triage_done`` event whose
    ``items`` are the verdicts the model actually gave (a partial answer counts only what it answered;
    a failed call 0) and whose ``model`` is the model that answered ("" when none did)."""
    answered = Counter(item.account for index, item in enumerate(batch) if result.ok and index in result.verdicts)
    for account in _per_account(batch):
        queue.record_event(EVENT_TRIAGE_DONE, account=account, items=answered.get(account, 0), ref=ref,
                           model=str(result.model or "") if result.ok else "")


def _state_for(item: QueuedChange, verdict: Verdict) -> ChangeState:
    """Where triage's verdict sends ``item``. A mail pretending to be one of the people who matter is
    never dropped unseen, whatever triage said: the digest lists it with its warning, so the user
    learns someone is posing as that person."""
    from awareness.senders import show_sender

    if verdict is Verdict.ignore and show_sender(item).pretends_to_be:
        return ChangeState.digest
    return _STATE_FOR[verdict]


def _wakes_today(now: datetime) -> int:
    from awareness.settings import local_day_start

    return len({e["ref"] for e in queue.events_since(local_day_start(now).isoformat()) if e["kind"] == "wake"})


def _ration_and_wake(store: Any, session_id: str, now: datetime) -> Optional[Post]:
    """The wake's message to deliver (None: no wake, or the session stayed silent)."""
    from awareness.rationing import plan_wake
    from awareness.settings import awareness_settings
    from awareness.wake import run_wake

    plan = plan_wake(queue.list_in_states(ChangeState.wake), now=now, settings=awareness_settings(),
                     wakes_today=_wakes_today(now), people=people.view())
    if plan.muted:
        queue.set_states([StateChange(i.account, i.item_id, ChangeState.digest, held=Held.muted) for i in plan.muted])
    if plan.held_by_cap:
        queue.set_states([StateChange(i.account, i.item_id, ChangeState.digest, held=Held.cap)
                          for i in plan.held_by_cap])
        _record_split("cap_hold", plan.held_by_cap, 0.0, "")
    if not plan.wake:
        return None
    check_run()
    # Marked first: a wake that crashes must not be retried every tick (each retry is a paid turn).
    queue.set_states([StateChange(i.account, i.item_id, ChangeState.woken) for i in plan.wake])
    wake_id = uuid.uuid4().hex[:12]
    try:
        # Counted before the turn (as triage reserves its call): a process that dies mid-turn has still
        # spent a wake, so the daily cap holds.
        _record_split("wake", plan.wake, 0.0, wake_id)
        result = run_wake(store, session_id, plan.wake)
        _record_split("wake_cost", plan.wake, result.cost_usd, wake_id)
        for proposal in result.proposals:
            queue.record_event("proposal", ref=proposal[:300])
        if result.silent:
            return None
        # Who it was about: their reaction (or silence) is learned; the reply offers the two choices.
        about = people.wake_people(plan.wake)
        people.record_wake(wake_id, about, now)
        choices = footer(about)
        if choices:  # under the reply, in the wake's own turn (the Inbox shows it there)
            from awareness.session import append_to_turn, session_tip

            append_to_turn(store, session_tip(store), choices)
        from cron.inbox_messages import headline_of

        text = "\n\n".join(part for part in (without_footer(result.reply), choices) if part)
        return _WakePost(text, result.headline or headline_of(result.reply.split("\n", 1)[0]),
                         _source_of(plan.wake), items=tuple(plan.wake))
    except BaseException:  # a stopped run (BuiltinStopped) too
        _alert_failed(plan.wake)
        raise


@dataclass(frozen=True)
class _WakePost(Post):
    """A wake's message with the items it is about: until it is kept for delivery (queued for the chat
    or the home channel) a failure returns them to the digest."""

    items: tuple[QueuedChange, ...] = ()


def _alert_failed(items: Sequence[QueuedChange]) -> None:
    """Back to the digest keeping triage's needs_now verdict and no held reason: the digest reads that
    as "its alert failed" and lists the items under Needs you (awareness.digest.alert_failed). The
    wake already counted stays counted, and no paid turn is repeated."""
    if items:
        queue.set_states([StateChange(i.account, i.item_id, ChangeState.digest) for i in items])


_APP_NAMES = {"gmail": "Gmail", "googlecalendar": "Google Calendar", "outlook": "Outlook", "slack": "Slack"}


def _source_of(items: Sequence[QueuedChange]) -> str:
    """The Inbox row's source line, like a mail client's: the apps the message is about ("From Gmail")."""
    names = sorted({_APP_NAMES.get(i.app.lower(), i.app.capitalize()) for i in items if i.app})
    return "From " + ", ".join(names[:3]) + (f" +{len(names) - 3}" if len(names) > 3 else "") if names else "From your watches"


def _save_notes(store: Any, notes: Sequence[str]) -> None:
    """Messages Hermes composed without the main model (notices, the digest) join the awareness
    session first, wherever they are delivered, so later wakes see what was already said."""
    from awareness.session import append_note, session_tip

    tip = session_tip(store)
    for note in notes:
        append_note(store, tip, note)


def flush_posts(store: Any, posts: Sequence[Post] = ()) -> None:
    """Post what waits, then ``posts``, into main Hermes's chat, stopping at the first the owner
    refuses (the rest keep their order, durably, for the next tick or the gateway's drain)."""
    from awareness.session import post_to_main_chat

    flush_waiting(lambda post, post_id: post_to_main_chat(store, post.text, headline=post.headline, source=post.source,
                                                          post_id=post_id),
                  posts)


def drain_waiting_posts() -> None:
    """The gateway's drain (``gateway.session_cron``), under the profile's scope: post what waits.
    A managed gateway runs every job in a worker process, which cannot reach the chat's owner; the
    owner's process empties the queue here. Main Hermes only; nothing to do costs one count."""
    from awareness.session import open_store

    if not is_main_profile(get_hermes_home()) or not waiting_count():
        return
    store = open_store()
    try:
        flush_posts(store)
    finally:
        store.close()


def run_awareness_tick(*, now: Optional[datetime] = None, job: Optional[dict] = None) -> str:
    """One tick; returns the job output (empty = nothing for the scheduler to deliver)."""
    from awareness import notices
    from awareness.notices import (due_coverage_gaps, due_watcher_notices, gap_notice_headline, gap_notice_text,
                                   notice_headline, notice_text)
    from awareness.session import ensure_session, open_store, resolve_target

    if not main_profile_watches():
        return ""
    now = now or _hermes_now()
    store = open_store()
    try:
        session_id = ensure_session(store)
        refresh_people(store, now)
        _triage_all(store, session_id, now)
        # Where it goes is known before a wake consumes anything: a failure finding it loses nothing.
        home = _home_of(_route(job, resolve_target(store)))
        post: Optional[Post] = None
        kept = False
        try:
            with _delivery_lock(store):
                post = _ration_and_wake(store, session_id, now)
                broken = due_watcher_notices()
                gaps = due_coverage_gaps()
                notes = [Post(notice_text(broken), notice_headline(broken), "Watching")] if broken else []
                if gaps:
                    notes.append(Post(gap_notice_text(gaps), gap_notice_headline(gaps), "Watching"))
                posts = [p for p in (*notes, *([post] if post else [])) if p.text]
                # The notices are told in the same commit that keeps them, for the chat or the home channel
                # (from there a later run or the gateway's drain sends them, so a failed send never
                # composes them again).
                with queue.transaction() as conn:
                    enqueue_in(conn, posts, home)
                    notices.acknowledge_in(conn, broken, gaps)
                    _save_notes(store, [note.text for note in notes])
                kept = True
            return _deliver(store, job, home)
        except BaseException:
            if not kept:
                _alert_failed(getattr(post, "items", ()))
            raise
    finally:
        store.close()


def _instant(stamp: str) -> datetime:
    return datetime.fromisoformat(stamp)


def _digest_cutoff(event: dict) -> str:
    """A digest event's proposal cutoff (its ref), or its own time for a ref that is not a timestamp."""
    try:
        _instant(str(event["ref"]))
    except ValueError:
        return str(event["at"])
    return str(event["ref"])


def run_digest(*, now: Optional[datetime] = None, job: Optional[dict] = None) -> str:
    from awareness.digest import DigestInput, compose_digest, proposals_from
    from awareness.notices import open_watcher_incidents
    from awareness.session import ensure_session, open_store, resolve_target

    if not main_profile_watches():
        return ""
    now = now or _hermes_now()
    store = open_store()
    try:
        session_id = ensure_session(store)
        # Each digest covers proposals up to the cutoff captured before reading them (kept in its event's
        # ref), so one written while this digest is composed lands in the next digest, never in none.
        cutoff = _hermes_now().isoformat()
        month = queue.events_since((now - timedelta(days=30)).isoformat())
        last = max((_digest_cutoff(e) for e in month if e["kind"] == "digest"),
                   default=(now - timedelta(days=30)).isoformat(), key=_instant)
        items = tuple(queue.list_in_states(ChangeState.digest))
        window = [e for e in queue.events_since(last) if _instant(e["at"]) < _instant(cutoff)]
        data = DigestInput(items=items, broken=tuple(open_watcher_incidents()), proposals=proposals_from(window))
        if data.empty:
            return ""
        # Where it goes is known before anything is spent or consumed.
        home = _home_of(_route(job, resolve_target(store)))
        check_run()
        with _measured(store, session_id) as cost:
            text, _composed = compose_digest(data)
        check_run()
        with _delivery_lock(store):
            check_run()  # cancelled while a wake held the session: save and consume nothing
            _save_notes(store, [text])
        post = Post(text, _digest_headline(items), "Daily digest")
        # Its inputs are consumed in the same transaction that keeps the message for the chat or the
        # home channel: a crash before it consumes nothing; after it the message waits durably.
        with queue.transaction() as conn:
            queue.write_state_in(conn, queue.STATE_LAST_DIGEST, text)  # the come-back note reuses it
            queue.set_states_in(conn, [StateChange(i.account, i.item_id, ChangeState.digested) for i in items])
            queue.record_event_in(conn, "digest", items=len(items), cost_usd=cost.usd, ref=cutoff)
            enqueue_in(conn, [post], home)
        return _deliver(store, job, home)
    finally:
        store.close()


def _digest_headline(items: Sequence[QueuedChange]) -> str:
    return f"Your digest: {len(items)} thing{'s' if len(items) != 1 else ''} waiting" if items else "Your digest"


def main_profile_watches() -> bool:
    """Awareness runs in the default profile only (awareness.consent.main_profile_refusal). A named
    profile whose jobs still exist from before removes them here, once, and does nothing else."""
    from awareness.consent import main_profile_refusal

    refusal = main_profile_refusal()
    if refusal is None:
        return True
    from awareness.watch_jobs import remove_all_jobs

    remove_all_jobs()
    logger.info("awareness: %s", refusal)
    return False


COMEBACK_TIMEOUT_S = 10.0  # the user's turn waits on it: past this, the note is rendered in code


def compose_comeback(items: Sequence[QueuedChange], *, now: datetime) -> str:
    """A short summary of ``items`` (waiting for the digest) for the user coming back: one aux call,
    billed to the awareness session and counted against ``max_triage_calls_per_day``, at most
    ``COMEBACK_TIMEOUT_S``; the plain rendering when the day's calls are spent or the call fails.
    The items stay for the digest."""
    from awareness.digest import DigestInput, compose_digest, render_plain
    from awareness.notices import open_watcher_incidents
    from awareness.session import ensure_session, open_store
    from awareness.settings import awareness_settings

    data = DigestInput(items=tuple(items), broken=tuple(open_watcher_incidents()), proposals=())
    if not _reserve_call("comeback_call", (), uuid.uuid4().hex[:12], now):  # counted before it runs
        return render_plain(data)

    def compose(cancel: threading.Event) -> str:
        from agent.auxiliary_client import aux_interrupt_protection

        store = open_store()
        try:
            session_id = ensure_session(store)
            with _measured(store, session_id) as cost, aux_interrupt_protection(True, cancel_event=cancel):
                text, _composed = compose_digest(data, timeout=COMEBACK_TIMEOUT_S)
            queue.record_event("comeback_cost", items=len(items), cost_usd=cost.usd)
            return text
        finally:
            store.close()

    text = _within(COMEBACK_TIMEOUT_S, compose)
    return text if text is not None else render_plain(data)


def _within(seconds: float, work: Callable[[threading.Event], str]) -> Optional[str]:
    """``work``'s result if it finishes within ``seconds`` of wall time, else None. The deadline is
    the whole call, retries and fallback providers included: past it the cancel event is set, which
    the aux client honours as an explicit host cancel (no further attempt or fallback)."""
    cancel, box = threading.Event(), {}

    def run() -> None:
        try:
            box["text"] = work(cancel)
        except BaseException:  # health: allow BLE001 -- a cancelled or failed call leaves the code rendering
            logger.debug("awareness: come-back summary did not finish", exc_info=True)

    # copy_context: the worker keeps the turn's profile scope (and anything else bound to it).
    worker = threading.Thread(target=contextvars.copy_context().run, args=(run,), name="awareness-comeback", daemon=True)
    worker.start()
    worker.join(seconds)
    if worker.is_alive():
        cancel.set()
        logger.info("awareness: come-back summary took over %.0f s; using the plain list", seconds)
        return None
    return box.get("text")


def run_tick_job(job: dict, _argument: str) -> tuple[bool, str]:
    from awareness.consent import watched_accounts
    from awareness.push import _retire_if_settled, outstanding, retry_withdrawals

    if outstanding():
        retry_withdrawals()
        if not watched_accounts():
            # Kept only to settle a watch request or an unwatch: retired once both settled, the check
            # and the removal one step under the consent lock (a watch turned on meanwhile keeps them).
            _retire_if_settled()
            return True, ""
    sync_digest_schedule()
    return True, run_awareness_tick(job=job)


def sync_digest_schedule() -> Optional[dict]:
    """Move the digest job to the digest time in force (learned from when the user's day starts, or an
    ``awareness.digest_at`` override) when it changed: the same job is
    rescheduled (keeping its pause state and history), never a second one created. Returns the
    updated job, or None when nothing changed."""
    from awareness.settings import awareness_settings
    from cron.jobs import update_job

    job = _job(DIGEST_RUNNER)
    wanted = awareness_settings().digest_schedule()
    if job is None or (job.get("schedule") or {}).get("expr") == wanted:
        return None
    logger.info("awareness: digest moves to %s", wanted)
    return update_job(job["id"], {"schedule": wanted})


def run_digest_job(job: dict, _argument: str) -> tuple[bool, str]:
    return True, run_digest(job=job)


def run_checkin_job(job: dict, _argument: str) -> tuple[bool, str]:
    """The check-in (awareness.checkin): accounts with no change feed, read a few times a day."""
    from awareness.checkin import run_checkin
    from awareness.session import ensure_session, open_store, resolve_target

    if not main_profile_watches():
        return True, ""
    store = open_store()
    try:
        session_id = ensure_session(store)
        # Where it goes is known before the check-in consumes its accounts' coverage.
        home = _home_of(_route(job, resolve_target(store)))
        with _delivery_lock(store):
            run_checkin(store, session_id, now=_hermes_now(), home=home)
        return True, _deliver(store, job, home)  # what waits, this check-in's post (kept by run_checkin) included
    finally:
        store.close()


def _home_of(target: Target) -> Optional[Home]:
    """The home channel ``target`` is, as a post is kept for it: the ``deliver`` value and the exact
    chat it resolves to now (None: main Hermes's chat)."""
    from cron.scheduler_delivery import _resolve_single_delivery_target

    if target.chat:
        return None
    deliver = str(target.platform)
    chat = _resolve_single_delivery_target({}, deliver)
    return Home(deliver, json.dumps([chat.get("platform"), chat.get("chat_id"), chat.get("thread_id")]) if chat else "")


def _deliver(store: Any, job: Optional[dict], home: Optional[Home]) -> str:
    """Post what waits for the chat, then return what this run hands the scheduler for a home channel
    (``awareness.posts.home_output``), pointing this run's dispatched ``deliver`` at the exact chat
    those posts were meant for: its ``deliver`` value while that still resolves there, else the chat
    itself. The saved job keeps the destination in force (``_route``)."""
    if home is None:
        flush_posts(store)
    check_run()  # A stopped worker cannot hand any claimed text back to the scheduler.
    text, channel = home_output(job, home)
    if text and job is not None and channel is not None:
        job["deliver"] = channel.deliver
        if channel.route and channel != _home_of(Target(channel.deliver)):
            job["deliver"] = ":".join(str(part) for part in json.loads(channel.route) if part not in (None, ""))
    return text


def _route(job: Optional[dict], target: Target) -> Target:
    """Point the firing job's delivery at ``target``, resolved now (Bot Chat, Inbox, else the first
    home channel), not when the job was created: the scheduler delivers this run's output through the
    dispatched job record, and the saved job follows so every surface shows the real destination."""
    from cron.jobs import update_job

    deliver = _deliver_for(target)
    if job is not None and job.get("deliver") != deliver:
        job["deliver"] = deliver
        update_job(job["id"], {"deliver": deliver})
    return target


def _job(runner: str) -> Optional[dict]:
    jobs = owned_jobs(builtin_script(runner, ""))
    return jobs[0] if jobs else None


def owned_jobs(script: str) -> list[dict]:
    """Every job running exactly the built-in ``script``, oldest first. Only Hermes creates these (the
    reserved ``hermes-builtin:`` name), so they are this feature's own jobs, never a user's."""
    from cron.jobs import list_jobs

    return [job for job in list_jobs(include_disabled=True) if job.get("script") == script]


def single_job(script: str) -> Optional[dict]:
    """The one job running ``script``: the oldest, which every reader already treats as the job (it keeps
    its pause state and history). Extra copies, left by two opt-ins that raced before job creation was
    under ``watch_change_lock``, are removed: each would run the same read or send the same paid digest.
    Call under that lock."""
    from cron.jobs import remove_job

    jobs = owned_jobs(script)
    for job in jobs[1:]:
        remove_job(job["id"])
    return jobs[0] if jobs else None


def _deliver_value() -> str:
    from awareness.session import open_store, resolve_target

    store = open_store()
    try:
        target = resolve_target(store)
    finally:
        store.close()
    return _deliver_for(target)


def _deliver_for(target: Target) -> str:
    """The job's ``deliver``: only a home channel is the scheduler's to post; the Inbox and Bot Chat
    are written by the tick itself (``_deliver``)."""
    return "local" if target.chat else str(target.platform)


def ensure_pipeline_jobs() -> None:
    """Create the tick and digest jobs when missing; an existing job keeps its pause state."""
    from awareness.settings import awareness_settings
    from cron.jobs import create_job

    deliver = _deliver_value()
    from awareness.checkin import CHECKIN_RUNNER, CHECKIN_SCHEDULE

    specs = ((TICK_RUNNER, "Awareness", TICK_SCHEDULE),
             (DIGEST_RUNNER, "Awareness digest", awareness_settings().digest_schedule()),
             (CHECKIN_RUNNER, "Awareness check-in", CHECKIN_SCHEDULE))
    # Checked and created under the consent lock (every process of the profile): two opt-ins at once
    # never both find a job missing and each create it.
    with watch_change_lock():
        for runner, name, schedule in specs:
            if single_job(builtin_script(runner, "")) is None:
                create_job(prompt=None, schedule=schedule, name=name, script=builtin_script(runner, ""),
                           no_agent=True, deliver=deliver)


def ensure_retry_job() -> None:
    """The Awareness tick alone, created when missing: after the last watch stopped it is what retries
    a watch request or an unwatch the Portal has not settled (``run_tick_job``), then removes itself."""
    from cron.jobs import create_job

    with watch_change_lock():
        if single_job(builtin_script(TICK_RUNNER, "")) is None:
            create_job(prompt=None, schedule=TICK_SCHEDULE, name="Awareness",
                       script=builtin_script(TICK_RUNNER, ""), no_agent=True, deliver=_deliver_value())


def remove_pipeline_jobs() -> None:
    from cron.jobs import remove_job

    from awareness.checkin import CHECKIN_RUNNER

    with watch_change_lock():
        for runner in (TICK_RUNNER, DIGEST_RUNNER, CHECKIN_RUNNER):
            for job in owned_jobs(builtin_script(runner, "")):  # every copy, never only the first
                remove_job(job["id"])
