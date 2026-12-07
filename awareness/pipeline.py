"""The two built-in awareness jobs: the tick that triages and rations, and the daily digest.

Both are ``no_agent`` jobs dispatched in process by ``cron.builtin_jobs`` (no model runs unless the
code below asks for one), created when the first account is watched and removed with the last:

- ``Awareness`` (every 5 minutes): tell the user about broken watchers once, triage the queue in
  batches (one aux call per batch), then let ``rationing.plan_wake`` decide whether the awareness
  session wakes. No change ever starts a turn by itself: only a needs_now verdict, past its window,
  inside the daily cap and outside quiet hours does.
- ``Awareness digest`` (daily at ``awareness.digest_at``): one aux-composed message from everything
  that waited.

What they say goes to the awareness session's Inbox item, or the job's output for a home channel
(the job's ``deliver``), never anywhere else. Every step is counted in ``awareness_events``.
"""

from __future__ import annotations

import logging
import uuid
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timedelta
from typing import Any, Iterator, Optional, Sequence

from awareness import queue
from awareness.queue import ChangeState, Held, QueuedChange, StateChange, Verdict
from awareness.session import Target
from cron.builtin_jobs import builtin_script, check_run
from hermes_time import now as _hermes_now

__all__ = ["DIGEST_RUNNER", "TICK_RUNNER", "ensure_pipeline_jobs", "remove_pipeline_jobs",
           "run_awareness_tick", "run_digest", "run_digest_job", "run_tick_job"]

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


def _per_account(items: Sequence[QueuedChange]) -> Counter:
    return Counter(item.account for item in items)


def _record_split(kind: str, items: Sequence[QueuedChange], cost: float, ref: str) -> None:
    """One event row per account; a shared call's cost is split by each account's share of items."""
    counts = _per_account(items)
    total = sum(counts.values()) or 1
    for account, n in counts.items():
        queue.record_event(kind, account=account, items=n, cost_usd=cost * n / total, ref=ref)


_TRIAGE_KINDS = ("triage", "triage_failed")


def _triage_calls_today(now: datetime) -> int:
    from awareness.settings import local_day_start

    return len({e["ref"] for e in queue.events_since(local_day_start(now).isoformat()) if e["kind"] in _TRIAGE_KINDS})


def _triage_all(store: Any, session_id: str, now: datetime) -> None:
    """Triage up to the tick's and the day's call budget; whatever is left goes to the digest unsorted,
    so the number of paid triage calls never depends on how much mail arrives."""
    from awareness.session import aux_cost
    from awareness.settings import awareness_settings
    from awareness.triage import triage_batch

    settings = awareness_settings()
    budget = min(settings.max_triage_calls_per_tick, settings.max_triage_calls_per_day - _triage_calls_today(now))
    while budget > 0 and (batch := queue.take_for_triage(limit=_BATCH)):
        budget -= 1
        check_run()
        before = aux_cost(store, session_id)
        with _billed_to(store, session_id):
            result = triage_batch(batch)
        cost = max(0.0, aux_cost(store, session_id) - before)
        changes = []
        for index, item in enumerate(batch):
            if result.ok:
                verdict, reason = result.verdict(index)
                changes.append(StateChange(item.account, item.item_id, _STATE_FOR[verdict], verdict, reason))
            else:
                changes.append(StateChange(item.account, item.item_id, ChangeState.digest, Verdict.digest,
                                           "Triage was unavailable.", Held.triage_unavailable))
        check_run()
        queue.set_states(changes, triaged=True)
        _record_split("triage" if result.ok else "triage_failed", batch, cost, uuid.uuid4().hex[:12])
    over = queue.hold_untriaged(Held.triage_limit, "Not sorted: the triage limit was reached.")
    for account, n in over.items():
        queue.record_event("triage_limit", account=account, items=n)


def _wakes_today(now: datetime) -> int:
    from awareness.settings import local_day_start

    return len({e["ref"] for e in queue.events_since(local_day_start(now).isoformat()) if e["kind"] == "wake"})


def _ration_and_wake(store: Any, session_id: str, now: datetime) -> Optional[str]:
    """The wake's reply to deliver (None: no wake, or the session stayed silent)."""
    from awareness.rationing import plan_wake
    from awareness.settings import awareness_settings
    from awareness.wake import run_wake

    plan = plan_wake(queue.list_in_states(ChangeState.wake), now=now, settings=awareness_settings(),
                     wakes_today=_wakes_today(now))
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
        result = run_wake(store, session_id, plan.wake)
    except Exception:
        _record_split("wake", plan.wake, 0.0, wake_id)
        queue.set_states([StateChange(i.account, i.item_id, ChangeState.digest) for i in plan.wake])
        raise
    _record_split("wake", plan.wake, result.cost_usd, wake_id)
    for proposal in result.proposals:
        queue.record_event("proposal", ref=proposal[:300])
    return None if result.silent else result.reply


def _deliver(store: Any, session_id: str, target: Target, reply: Optional[str], notes: Sequence[str]) -> str:
    """Inbox: notes join the session, which is filed unread; the job output stays empty. A home
    channel: the text is the job's output, which the scheduler delivers."""
    from awareness.session import append_note, file_to_inbox, session_tip

    text = "\n\n".join([*notes, *([reply] if reply else [])]).strip()
    if not text:
        return ""
    if not target.inbox:
        return text
    tip = session_tip(store)
    for note in notes:
        append_note(store, tip, note)
    file_to_inbox(store, tip, text)
    return ""


def run_awareness_tick(*, now: Optional[datetime] = None) -> str:
    """One tick; returns the job output (empty = nothing for the scheduler to deliver)."""
    from awareness.notices import due_watcher_notices, mark_told, notice_text
    from awareness.session import ensure_session, open_store, resolve_target

    now = now or _hermes_now()
    store = open_store()
    try:
        session_id = ensure_session(store)
        broken = due_watcher_notices()
        _triage_all(store, session_id, now)
        reply = _ration_and_wake(store, session_id, now)
        target = resolve_target(store)
        notes = [notice_text(broken)] if broken else []
        output = _deliver(store, session_id, target, reply, notes)
        if broken:
            mark_told(broken)
            for incident in broken:
                queue.record_event("notice", account=incident.account, ref=incident.incident_id)
        return output
    finally:
        store.close()


def run_digest(*, now: Optional[datetime] = None) -> str:
    from awareness.digest import DigestInput, compose_digest, proposals_from
    from awareness.notices import open_watcher_incidents
    from awareness.session import aux_cost, ensure_session, open_store, resolve_target

    now = now or _hermes_now()
    store = open_store()
    try:
        session_id = ensure_session(store)
        last = max((e["at"] for e in queue.events_since((now - timedelta(days=30)).isoformat())
                    if e["kind"] == "digest"), default=(now - timedelta(days=30)).isoformat())
        items = tuple(queue.list_in_states(ChangeState.digest))
        data = DigestInput(items=items, broken=tuple(open_watcher_incidents()),
                           proposals=proposals_from(queue.events_since(last)))
        if data.empty:
            return ""
        before = aux_cost(store, session_id)
        check_run()
        with _billed_to(store, session_id):
            text, _composed = compose_digest(data)
        check_run()
        cost = max(0.0, aux_cost(store, session_id) - before)
        queue.set_states([StateChange(i.account, i.item_id, ChangeState.digested) for i in items])
        queue.record_event("digest", items=len(items), cost_usd=cost, ref=str(data.held_by_cap))
        target = resolve_target(store)
        if target.inbox:
            from awareness.session import append_note, file_to_inbox, session_tip
            tip = session_tip(store)
            append_note(store, tip, text)
            file_to_inbox(store, tip, text)
            return ""
        return text
    finally:
        store.close()


def run_tick_job(job: dict, _argument: str) -> tuple[bool, str]:
    return True, run_awareness_tick()


def run_digest_job(job: dict, _argument: str) -> tuple[bool, str]:
    return True, run_digest()


def _job(runner: str) -> Optional[dict]:
    from cron.jobs import list_jobs

    script = builtin_script(runner, "")
    return next((job for job in list_jobs(include_disabled=True) if job.get("script") == script), None)


def _deliver_value() -> str:
    from awareness.session import open_store, resolve_target

    store = open_store()
    try:
        target = resolve_target(store)
    finally:
        store.close()
    return "local" if target.inbox else str(target.platform)


def ensure_pipeline_jobs() -> None:
    """Create the tick and digest jobs when missing; an existing job keeps its pause state."""
    from awareness.settings import awareness_settings
    from cron.jobs import create_job

    deliver = _deliver_value()
    specs = ((TICK_RUNNER, "Awareness", TICK_SCHEDULE),
             (DIGEST_RUNNER, "Awareness digest", awareness_settings().digest_schedule()))
    for runner, name, schedule in specs:
        if _job(runner) is None:
            create_job(prompt=None, schedule=schedule, name=name, script=builtin_script(runner, ""),
                       no_agent=True, deliver=deliver)


def remove_pipeline_jobs() -> None:
    from cron.jobs import remove_job

    for runner in (TICK_RUNNER, DIGEST_RUNNER):
        job = _job(runner)
        if job is not None:
            remove_job(job["id"])
