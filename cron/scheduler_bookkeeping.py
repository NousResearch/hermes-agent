"""Terminal bookkeeping phases shared by scheduler execution paths."""

import os
import threading
from typing import Optional

EMPTY_RESPONSE_ERROR = "Agent completed but produced empty response (model error, timeout, or misconfiguration)"


def fail_empty_response(d, final_response):
    """A "successful" run with a blank answer is a soft failure (never ``ok``): the ordinary tail and
    receipt recovery both book it, so a recovered whitespace answer cannot turn the job green."""
    if d.success and not str(final_response or "").strip():
        d.success = False
        d.error = EMPTY_RESPONSE_ERROR


def finish_interrupted_run(job, execution_id, delivery_error):
    """Shutdown already advanced this run; update a failed notice without spending another fire."""
    from cron import scheduler
    logger = scheduler.logger
    if delivery_error:
        try:
            from cron.jobs import update_job
            from cron.jobs_error_text import sanitize_persisted_error
            update_job(job['id'], {'last_delivery_error': sanitize_persisted_error(delivery_error)})
        except Exception as exc:
            logger.debug('Failed recording delivery_error for interrupted job %s: %s', job['id'], exc, exc_info=True)
    scheduler.finish_execution(execution_id, success=False,
                               error='Interrupted by gateway shutdown before terminal completion.')


def _classify_delivery_outcome(
    *, delivery_error, should_deliver: bool, unresolved_origin: bool,
    normalized_deliver: str, incident_acked: bool, success: bool,
    delivery_queued=None, notification_suppressed: bool = False,
) -> str:
    if delivery_error:
        return "failed"
    if should_deliver and delivery_queued:
        return "queued"
    if notification_suppressed:
        return "suppressed"
    if should_deliver and unresolved_origin:
        return "not_configured"
    if should_deliver and normalized_deliver != "local":
        return "delivered"
    if incident_acked and not success:
        # Failure ping withheld for a known signature: operator acked it, or it was already
        # alerted inside the reminder cooldown (vs. plain "suppressed").
        return "suppressed_acked"
    return "suppressed"


def _bot_chat_notice_durably_queued(job) -> bool:
    """True when this run's failure notice left the process held by the Bot Chat lane.

    Two dispositions qualify, and both are written into ``job["_bot_chat_delivery_receipts"]`` with
    status ``queued``: the target profile's authority committed a receipt (``queued``/``claimed``,
    ``cron.scheduler_delivery._deliver_to_bot_chat``), or the hand-off was parked for a later tick
    because the target's gateway was down or busy — ``cron.bot_chat_legacy.park`` records the same
    ``queued`` receipt (``cron/bot_chat_legacy.py:112-114``) and ``drain_legacy_pending`` admits it
    once the target clears. Either way only the target itself can still lose the notice.

    Inline versus worker lane, and why this is not "delivery": a no-agent fire delivers its notice
    inline and never enters ``cron.delivery_queue``, so nothing will ever book that send later and
    the durable queueing IS the alert — the rule
    ``cron.delivery_outcome._due_delivery_incident`` already applies to lane-keyed incidents
    ('alerted means a notice was queued: it is stamped then'). A managed external worker with a
    lane that also names a non-Bot-Chat target hands the WHOLE notice to
    ``cron.scheduler_delivery._deliver_result``'s ``enqueue_worker_delivery`` branch, so the worker
    records no receipt at all; that send is booked by the gateway drain on the real send
    (``cron.scheduler.drain_delivery_queue``), which applies this same helper to the drained job.
    A plain ``cron.delivery_queue`` admission is still never an alert on its own: a queue row can
    be fenced, retried or dropped by a replacement gateway, unlike a committed receipt or parked
    record (pinned by ``TestOutcomeBookkeeping.test_fd_explicit_target_failure_records_delivered``).

    Incident-wide trade-off (accepted with the owner, #177019 review 2026-12-31): a mixed lane such
    as ``failure_deliver: bot-chat,slack:alerts`` whose other destination refuses books the incident
    alerted on the strength of the Bot Chat receipt, so the cooldown also withholds the retry to the
    REFUSING destination until ``cron.failure_repeat_alert_hours`` elapses. Chosen over per-target
    bookkeeping: the owner really was told, and the ledger still records the refusal as ``failed``.
    Without this the repeat gate never engages on these lanes and a frequently failing job floods
    its owner's chat every run (t_0ae4b6db)."""
    receipts = job.get("_bot_chat_delivery_receipts") or {}
    return any(receipt.get("status") in ("queued", "claimed") for receipt in receipts.values())


def finish_completed_run(d, fire_owner: Optional[str], execution_id: str, *, recovered=False,
                         adapters=None, loop=None) -> bool:
    """mark_job_run (owner-fenced) + execution ledger row for a run that reached delivery.

    ``d`` is the scheduler's ``_RunDelivery``. Store and ledger writers are read off the
    ``cron.scheduler`` facade, which is where tests and the receipt-recovery path patch them."""
    from cron import scheduler
    job = d.job
    if not d.should_deliver and job.get("last_delivery_queued"):
        from cron.jobs import update_job
        update_job(job["id"], {"last_delivery_queued": None})
        job["last_delivery_queued"] = None
    mark_kwargs: dict = {"delivery_error": d.delivery_error}
    from cron.scheduler_authority import journal_path
    journal = journal_path(job['id'], execution_id)
    if not job.get('no_agent'):
        mark_kwargs['execution_id'] = execution_id
    if not d.success and job.pop("_model_unreachable", False):
        # Never-reached-the-model failure: schedule the Cowork-style bounded re-run
        # (cron/unreachable_retry.py) inside the same fenced store write.
        mark_kwargs["model_unreachable"] = True
    if not d.success and job.pop("_session_storage_busy", False):
        # Locked session store before any tool ran (#138160): same bounded
        # re-run machinery, shorter ladder, same fenced store write.
        mark_kwargs["storage_busy"] = True
    from cron.unreachable_retry import is_retry_run
    if is_retry_run(job):
        # A re-run of an occurrence that already counted: must not spend another repeat slot.
        mark_kwargs["ladder_rung"] = True
    _hold_s = job.pop("_quota_hold_seconds", None)
    if not d.success and _hold_s:
        # Provider window closed for a known duration: park past it (cron/quota_hold.py, #89376).
        mark_kwargs["quota_hold_seconds"] = _hold_s
        mark_kwargs["recover_consumed_fire"] = bool(job.get("_scheduled_instant"))
    if d.success and not d.delivery_error and d.should_deliver and job.get("last_delivery_queued"):
        mark_kwargs["status"] = "delivery_queued"
    if fire_owner is not None:
        mark_kwargs["expected_fire_owner"] = fire_owner
    # A successful run with nothing to deliver is a silent tick ([SILENT], no_change, an
    # empty/gated script); the desktop tray must not announce it as a result.
    mark_kwargs["silent"] = bool(d.success and not d.should_deliver)
    if d.blocked_config:
        mark_kwargs["status"] = "blocked_config"
    # A run that removed its own record has nothing left to mark; the delivery above is its result.
    marked = scheduler.self_removal_delivery_allowed(job["id"]) or scheduler.mark_job_run(
        job["id"], d.success, d.error, **mark_kwargs)
    if fire_owner is not None and not marked:
        scheduler.finish_execution(
            execution_id, success=False,
            error="Fire claim ownership lost before terminal completion.")
        return True
    delivery_outcome = _classify_delivery_outcome(
        delivery_error=d.delivery_error,
        delivery_queued=job.get("last_delivery_queued"),
        notification_suppressed=bool(job.get("_notification_all_targets_suppressed")),
        should_deliver=d.should_deliver,
        unresolved_origin=d.unresolved_origin,
        # Read the lane the notice was actually routed through (failure_deliver on failure).
        normalized_deliver=scheduler._normalize_deliver_value(
            scheduler._delivery_lane_value(job, for_failure=not d.success)),
        incident_acked=d.incident_acked,
        success=d.success,
    )
    from cron.delivery_outcome import record_delivery_result, settle_quietly, settled_outcome
    if d.delivery_error or delivery_outcome == "delivered":
        # Only the direct send path sets delivery_error here; queued sends report from the drain.
        # A gateway-hosted run (live adapters) or a managed external worker leaves its notice to
        # the gateway drain: only that lane reaches relay-fronted platforms.
        external_worker = bool(os.environ.get("_HERMES_CRON_EXTERNAL_WORKER"))
        record_delivery_result(
            job, execution_id, d.delivery_error, for_failure=not d.success,
            direct=adapters is None and not external_worker)
    if delivery_outcome == "queued":
        # A drain that already finished this send (cron/delivery_outcome.py) is the real outcome.
        delivery_outcome = settled_outcome(execution_id) or "queued"
    if not d.success and d.failure_incident_id and (
            delivery_outcome in ("delivered", "not_configured")
            # Or the notice is durably held by the Bot Chat lane — a committed receipt or a parked
            # record — where no drain will ever book it later: the durable queueing IS the alert.
            # Incident-wide on purpose: a mixed lane whose other destination refused (outcome
            # ``failed``) still told the owner, and the cooldown then withholds that destination's
            # retry too (see the helper docstring). #172527's zero-target exclusion, if it lands,
            # narrows the first clause only and must stay alongside this one.
            or _bot_chat_notice_durably_queued(job)):
        # Failure ping left the process (or had a configured target): mark the incident alerted.
        scheduler._mark_incident_alerted(d.failure_incident_id)
    from functools import partial
    from cron.executions import FIRER_FINISHED_STATES, get_execution, recover_receipted_execution
    finish = partial(recover_receipted_execution, job_id=job['id']) if recovered else scheduler.finish_execution
    finished = finish(
        execution_id, success=d.success, error=d.error, delivery_outcome=delivery_outcome)
    if recovered and finished is None:
        current = get_execution(execution_id)
        # A live foreign firer still owns this row. Keep its only recovery link until settlement.
        # Legacy direct calls may have no execution row; an already-finished row is also safe.
        if current is not None and current['status'] not in FIRER_FINISHED_STATES:
            return False
    if job.get("last_delivery_queued"):
        # A drain that settled before this run's own bookkeeping landed found nothing to fence on.
        settle_quietly(job["id"], execution_id)
    journal.unlink(missing_ok=True)
    return True


class _FinalizationLatch:
    """State shared by every proxy over one run's store: the timeout latch, the calls still in
    flight, and the finish queued behind a call that timed out."""

    def __init__(self):
        self.lock = threading.Lock()
        self.disabled = False
        self.in_flight = 0
        self.after_settle: list = []


class _BoundedCronSessionDB:
    """Proxy store cleanup calls through the cron cleanup timeout; after the first failure or
    timeout all later calls fail immediately (a damaged connection leaks at most one worker).
    Proxies made with ``beside`` share that latch."""

    def __init__(self, session_db, job_id: str, latch: Optional[_FinalizationLatch] = None):
        self._session_db = session_db
        self._job_id = job_id
        self._latch = latch if latch is not None else _FinalizationLatch()

    def beside(self, target):
        """A proxy over ``target`` under the same timeout and latch."""
        return _BoundedCronSessionDB(target, self._job_id, self._latch)

    def defer_until_settled(self, finish) -> bool:
        """After a timeout, run ``finish`` once the abandoned call returns, off the caller's thread.

        A second writer started while the timed-out one still holds the store would race it (the
        agent's own ``agent_close`` end landed first, #138160 review). False when nothing timed out.
        """
        latch = self._latch
        with latch.lock:
            if not latch.disabled:
                return False
            if latch.in_flight:
                latch.after_settle.append(finish)
                return True
        from agent.memory_provider import spawn_context_thread

        spawn_context_thread(finish, name=f"cron-finalize-{self._job_id}").start()
        return True

    def _settle(self) -> None:
        latch = self._latch
        with latch.lock:
            latch.in_flight -= 1
            ready = latch.disabled and not latch.in_flight
            pending, latch.after_settle = (latch.after_settle, []) if ready else ([], latch.after_settle)
        for finish in pending:
            finish()

    def __getattr__(self, name):
        target = getattr(self._session_db, name)
        if not callable(target):
            return target

        def _bounded(*args, **kwargs):
            latch = self._latch
            with latch.lock:
                if latch.disabled:
                    raise RuntimeError("session finalization disabled after prior cleanup failure")
                # Counted on the caller's thread, so a timeout before the worker starts still waits.
                latch.in_flight += 1

            result = {}

            def _call():
                try:
                    result["value"] = target(*args, **kwargs)
                except BaseException as exc:
                    result["error"] = exc
                    raise
                finally:
                    self._settle()

            from cron import scheduler
            ok = scheduler._run_cron_cleanup_with_timeout(
                _call, job_id=self._job_id, label=f"session finalization ({name})")
            if not ok:
                error = result.get("error")
                if error is not None:
                    raise error
                # No error yet not complete == timeout: disable so later steps fail fast.
                with latch.lock:
                    latch.disabled = True
                raise TimeoutError(f"session finalization method {name} timed out")
            return result.get("value")

        return _bounded


def end_and_release_cron_session(sessions, store, agent, job_id, session_id, workdir) -> None:
    """Classify, stamp, end and close one finalized cron session row (the scheduler is its owner)."""
    from cron import scheduler
    logger = scheduler.logger
    # Book cron_complete only when the last row is a real assistant reply ([SILENT] counts). Only a
    # POSITIVELY recognized bad status downgrades (keep tuple in sync with
    # lifecycle_statuses); unknown values / probe failures fail OPEN (#93820).
    end_reason = "cron_complete"
    try:
        status = sessions.lifecycle_statuses([session_id]).get(session_id)
        lifecycle = status.value if status is not None else None
        if lifecycle in ("interrupted", "error", "empty"):
            end_reason = "cron_incomplete_no_output"
            logger.warning(
                "Job '%s': session ended without a final assistant "
                "message (lifecycle=%s) — booking run as %s",
                job_id, lifecycle, end_reason)
    except (Exception, KeyboardInterrupt) as e:
        logger.debug("Job '%s': session lifecycle classification failed: %s", job_id, e, exc_info=True)
    # Stamp the job's workdir on the row BEFORE end_session (title-write ordering, #50536): the
    # sidebar groups by cwd prefix and nothing else writes a cron row's cwd (#108205).
    if workdir:
        try:
            sessions.update_cwd(session_id, workdir)
        except (Exception, KeyboardInterrupt) as e:
            logger.debug("Job '%s': failed to stamp workdir on session row: %s", job_id, e, exc_info=True)
    try:
        sessions.end(session_id, end_reason)
        # The scheduler owns cron-session finalization. AIAgent.close() also finalizes owned session rows by
        # default; once the run's handle is closed, that second end would reach the just-closed
        # store (#94736). The reason is durably booked, so disarm only the agent's
        # redundant row-finalization; its resource teardown still runs in _teardown_cron_agent.
        if agent is not None:
            agent._end_session_on_close = False
    except (Exception, KeyboardInterrupt) as e:
        logger.debug("Job '%s': failed to end session: %s", job_id, e, exc_info=True)
    try:
        store.close()
    except (Exception, KeyboardInterrupt) as e:
        logger.debug("Job '%s': failed to close SQLite session store: %s", job_id, e, exc_info=True)
