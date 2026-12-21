"""Plugin hooks on a cron run, fired for every job type (agent and ``no_agent`` script jobs).

- ``pre_cron_delivery`` (decision, fail-open): at the scheduler's single send point, after the
  ``[SILENT]`` and fire-claim checks and before the notice goes to the durable queue or a direct
  send. A plugin may allow it, replace the text, or hold it (nothing is sent; the run's saved
  output records which plugin held it and why). Failure notices never reach it: every failed run
  opens a cron incident, and a plugin must not be able to silence a broken check.
- ``on_cron_run_finished`` (observer, fail-open): once the run's terminal execution record is
  written, with its outcome and what happened to its notice.

Both run inside the firing span ``_run_one_job_body`` sets up, so under the job's own profile
scope, and each callback is bounded by ``plugins.hook_callback_timeout``.
"""
from __future__ import annotations

import importlib
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

# Module, not name: cron_health imports cron.jobs, so importing it first runs cron/__init__,
# which loads this module while cron_health is still initializing.
from agent.monitoring import cron_health
from cron.delivery_outcome import reported_outcomes
from cron.executions import get_execution
from cron.scheduler_delivery import _resolve_delivery_targets
from hermes_constants import get_hermes_home, profile_name_for_home

logger = logging.getLogger(__name__)

PRE_CRON_DELIVERY = "pre_cron_delivery"
CRON_RUN_FINISHED = "on_cron_run_finished"

# Reported delivery outcome (``delivery_outcome.reported_outcomes``) -> the ``delivered`` value
# plugins read. The ledger stores a send cut off mid-flight as ``failed``; the reported outcome
# restores ``unknown`` (it may have arrived) or ``unverified`` (queue unreadable), and neither
# may read as a definite failure a plugin would resend.
_DELIVERED_BY_OUTCOME = {
    "delivered": "yes", "failed": "failed", "queued": "unknown", "unknown": "unknown",
    "unverified": "unknown", "held": "no", "suppressed": "no", "suppressed_acked": "no",
    "not_configured": "no",
}
_FAILED_STATUSES = frozenset({"failed", "cancelled"})
_JOURNAL_HOLD = "delivery_hold"  # admission-journal key: this execution's recorded hold


@dataclass(frozen=True)
class _Hold:
    plugin: str
    reason: str


def prepare() -> None:
    """Load the hook path and this profile's plugins before the run body: a hook fired after it
    must not import from a tree an in-place ``hermes update`` replaced meanwhile, and a script job
    builds no agent that would discover plugins for it."""
    importlib.import_module("hermes_cli.lifecycle")  # fired through after the body
    from hermes_cli.plugins import discover_plugins

    try:
        discover_plugins()
    except Exception:  # health: allow BLE001 -- a broken plugin tree must not fail the run; its hooks just do not fire
        logger.warning("Cron plugin discovery failed; cron run hooks will not fire", exc_info=True)


def _targets(job: dict, *, for_failure: bool) -> list[dict[str, Any]]:
    """Where the notice goes, as plain ``{platform, chat_id, thread_id}`` dicts (``[]`` for local)."""
    try:
        resolved = _resolve_delivery_targets(job, for_failure=for_failure) or []
    except Exception:  # health: allow BLE001 -- target listing is informational; a resolver error is reported by the send itself
        logger.debug("Job '%s': delivery targets unresolved for plugin hooks", job.get("id"), exc_info=True)
        return []
    return [{"platform": t.get("platform"), "chat_id": t.get("chat_id"), "thread_id": t.get("thread_id")}
            for t in resolved]


def _profile() -> Optional[str]:
    return profile_name_for_home(get_hermes_home())


def _decide(payload: dict[str, Any], job_id: str) -> str | _Hold:
    """Run the callbacks in registration order: the first ``hold`` ends the chain; a ``replace``
    becomes the ``text`` every later callback sees; anything else allows."""
    from hermes_cli.plugins import iter_hook_results_by_plugin

    for plugin, result in iter_hook_results_by_plugin(PRE_CRON_DELIVERY, payload):
        action = result.get("action") if isinstance(result, dict) else None
        if action == "hold":
            return _Hold(plugin or "unknown", str(result.get("reason") or "").strip() or "no reason given")
        if action == "replace":
            replacement = result.get("text")
            if isinstance(replacement, str) and replacement.strip():
                payload["text"] = replacement
        elif action not in (None, "allow"):
            logger.warning("Job '%s': plugin %s returned an unknown pre_cron_delivery action %r; allowing",
                           job_id, plugin, action)
    return payload["text"]


def _record_hold(job: dict, output_file: Optional[Path], hold: _Hold) -> None:
    logger.info("Job '%s': delivery held by plugin %s: %s", job["id"], hold.plugin, hold.reason)
    if output_file is None:
        return
    try:
        with open(output_file, "a", encoding="utf-8") as fh:
            fh.write(f"\n\n## Delivery held\n\nPlugin `{hold.plugin}` held this run's notice: {hold.reason}\n")
    except OSError:
        logger.warning("Job '%s': could not record the delivery hold in %s", job["id"], output_file, exc_info=True)


def _admission_journal(job: dict) -> Optional[Path]:
    """The fire's admission journal: it outlives a failed terminal ledger write (receipt recovery
    retries from it), so a decision recorded there is seen by every retry of this execution."""
    execution_id = job.get("execution_id")
    if not execution_id:
        return None
    from cron.scheduler_authority import journal_path

    return journal_path(job["id"], execution_id)


def _recorded_hold(job: dict) -> Optional[_Hold]:
    journal = _admission_journal(job)
    if journal is None:
        return None
    try:
        held = json.loads(journal.read_text(encoding="utf-8-sig")).get(_JOURNAL_HOLD)
    except FileNotFoundError:
        return None
    except (OSError, ValueError, AttributeError):
        logger.warning("Job '%s': admission journal unreadable for the delivery hold", job["id"], exc_info=True)
        return None
    if isinstance(held, dict) and held.get("plugin"):
        return _Hold(str(held["plugin"]), str(held.get("reason") or "no reason given"))
    return None


def _persist_hold(job: dict, hold: _Hold) -> None:
    """Record ``hold`` on the fire's journal before terminal bookkeeping: a retry after a failed
    ledger write must replay this hold, not ask the plugins again (one may now allow it)."""
    journal = _admission_journal(job)
    if journal is None:
        return
    from utils import atomic_json_write

    try:
        record = json.loads(journal.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return  # no journal (script job): nothing retries this execution's delivery
    record[_JOURNAL_HOLD] = {"plugin": hold.plugin, "reason": hold.reason}
    atomic_json_write(journal, record, mode=0o600, fsync_dir=True)


def pre_cron_delivery(d, content: str, output_file: Optional[Path]) -> Optional[str]:
    """The text to send for run ``d`` (a ``_RunDelivery``), or ``None`` when a plugin held it.

    A failure notice is returned untouched without calling any plugin. A callback that raises or
    times out counts as allowing. A hold is decided once per execution: a retry of the same
    execution (receipt recovery) replays the recorded hold without calling any plugin."""
    job = d.job
    if not d.success:
        return content
    if (recorded := _recorded_hold(job)) is not None:
        _apply_hold(d, output_file, recorded)
        return None
    try:
        from hermes_cli.plugins import has_hook

        if not has_hook(PRE_CRON_DELIVERY):
            return content
        decision = _decide({
            "job_id": job["id"], "job_name": job.get("name") or job["id"],
            "execution_id": job.get("execution_id"), "profile": _profile(),
            "no_agent": bool(job.get("no_agent")), "outcome": "ok", "text": content,
            "targets": _targets(job, for_failure=False)}, job["id"])
    except Exception:  # health: allow BLE001 -- fail-open decision seam: a broken plugin layer sends the notice unchanged
        logger.warning("Job '%s': pre_cron_delivery failed; sending the notice unchanged", job["id"], exc_info=True)
        return content
    if isinstance(decision, _Hold):
        try:
            _persist_hold(job, decision)
        except OSError:
            # This attempt still holds; only a retry after a failed ledger write could ask again.
            logger.warning("Job '%s': could not record the delivery hold on its journal", job["id"], exc_info=True)
        _apply_hold(d, output_file, decision)
        return None
    return decision


def _apply_hold(d, output_file: Optional[Path], hold: _Hold) -> None:
    # The ordinary no-send state, so bookkeeping treats it like any notice that was not sent
    # (silent tick, stale queue marker cleared); ``held_by`` keeps the reason apart.
    d.should_deliver = False
    d.held_by = hold.plugin
    _record_hold(d.job, output_file, hold)


def _outcome(record: dict, d) -> tuple[str, Optional[str]]:
    """``(outcome, error_class)`` of a finished run; the class is the closed label set cron health
    metrics use, never raw error text."""
    status = record.get("status")
    if status in _FAILED_STATUSES:
        if status == "cancelled":
            return "failed", "cancelled"
        return "failed", cron_health.classify_cron_error(record.get("error"))
    if d is not None and d.success and not d.should_deliver and not d.held_by:
        return "silent", None
    return "ok", None


def cron_run_finished(job: dict, execution_id: Optional[str], d) -> None:
    """Fire ``on_cron_run_finished`` once for a run that started and whose result is settled;
    never raises. A row with no ``started_at`` never ran here (a spent one-shot, a claim lost
    before start). An ``unknown`` row is not settled: receipt recovery reports it when it books
    the real result, so the event never fires twice for one execution.

    ``d`` is the run's ``_RunDelivery``, or ``None`` when the run raised before composing a notice.

    Called from the run body's ``finally``: while a ``KeyboardInterrupt`` / ``SystemExit`` is in
    flight the process is shutting down, so no plugin callback (each bounded only by
    ``plugins.hook_callback_timeout``) may hold that up. Any other in-flight exception, a task's
    ``asyncio.CancelledError`` included, still reports the run it booked."""
    if not execution_id or isinstance(sys.exc_info()[1], (KeyboardInterrupt, SystemExit)):
        return
    try:
        from hermes_cli.lifecycle import has_hook, invoke_hook

        if not has_hook(CRON_RUN_FINISHED):
            return
        record = get_execution(execution_id)
        if (not record or not record.get("started_at") or not record.get("finished_at")
                or record.get("status") == "unknown"):
            return
        outcome, error_class = _outcome(record, d)
        for_failure = outcome == "failed"
        reported = reported_outcomes([{"id": execution_id, "delivery_outcome": record.get("delivery_outcome")}])
        invoke_hook(
            CRON_RUN_FINISHED, job_id=job["id"], job_name=job.get("name") or job["id"],
            execution_id=execution_id, profile=_profile(), no_agent=bool(job.get("no_agent")),
            started_at=record.get("started_at"), ended_at=record.get("finished_at"),
            outcome=outcome, error_class=error_class,
            delivered=_DELIVERED_BY_OUTCOME.get(reported[execution_id] or "", "no"),
            held_by=getattr(d, "held_by", None), targets=_targets(job, for_failure=for_failure))
    except Exception:  # health: allow BLE001 -- observer seam: a broken plugin or ledger read must never change the run's recorded result
        logger.warning("Job '%s': on_cron_run_finished hook failed", job.get("id"), exc_info=True)
