"""In-process tick admission and dispatch; job execution stays in scheduler.py."""

import concurrent.futures
import contextlib
import logging
import time
from typing import Optional

from cron import store_health
from cron.constants import is_recurring

logger = logging.getLogger("cron.scheduler")

# Paused-overdue alert pass: default 48h == 2880 laps of the 60s ticker
# (TICKER_INTERVAL_SECONDS); HERMES_CRON_PAUSED_OVERDUE_HOURS overrides, <= 0 disables.
_PAUSED_OVERDUE_DEFAULT_HOURS = 48.0
_PAUSED_OVERDUE_ENV = "HERMES_CRON_PAUSED_OVERDUE_HOURS"

# Log the yield at most once per episode (reset when the skew changes) to avoid per-interval spam.
_YIELD_LOG_INTERVAL_SECONDS = 3600.0
_last_yield_log: dict[str, object] = {}


def _log_tick_yield_once(reason: str) -> None:
    """Log the yield at error level once per episode (skew signature)."""
    global _last_yield_log
    now = time.monotonic()
    last_reason = _last_yield_log.get("reason")
    last_at = _last_yield_log.get("at", 0.0)
    if last_reason != reason or (now - float(last_at)) >= _YIELD_LOG_INTERVAL_SECONDS:
        logger.error(
            "Cron tick yielded: this process is running stale code (%s) and a "
            "fresher gateway owns the runtime lock — jobs will fire from that "
            "process. Restart this one to reclaim its ticks.",
            reason)
    _last_yield_log = {"reason": reason, "at": now}


def tick(verbose=True, adapters=None, loop=None, sync=True, *, can_dispatch=None,
         headless: bool = False):
    from hermes_cli.backend_retirement import retirement
    from hermes_cli.profiles_run_elsewhere import run_elsewhere_for_home
    from hermes_constants import get_hermes_home

    # A plugin runs this profile's backend elsewhere, and that backend ticks this store: leave the
    # lock, the due scan and every job (``no_agent`` scripts build no agent) to it. Checked here
    # because every in-process ticker ends in this call, whatever gate its caller applied.
    if run_elsewhere_for_home(get_hermes_home()) is not None:
        return 0

    # Hold admission through the entire scan/advance/submit handoff. A predicate alone races
    # prepare after the check but before a due job enters the running-job ledger.
    with retirement.work() as admitted:
        if not admitted:
            return 0
        return _tick_admitted(verbose, adapters, loop, sync, can_dispatch=can_dispatch,
                              headless=headless)


def _acquire_tick_lock_or_degrade(_sched):
    """The tick lock fd, or None when this tick must not run: another ticker holds the lock, or
    the store cannot be written (read-only/full/denied: the lock file cannot even be created), in
    which case the store is marked degraded and the MCP orphan sweep still runs."""
    lock_dir, lock_file = _sched._get_lock_paths()
    _sched._ensure_cron_dir(lock_dir)
    try:
        return _sched._acquire_tick_lock(lock_file)
    except OSError as exc:
        if exc.errno not in store_health.UNWRITABLE_ERRNOS:
            raise  # EMFILE/ENFILE etc. stay a FAILED tick (#87644)
        store_health.note_unwritable(exc, "tick lock unavailable", "lock", cron_dir=lock_dir)
        _sched._sweep_mcp_orphans()
        return None


def _advance_or_drop_recurring(_sched, due_jobs: list) -> list:
    """Persist the recurring jobs' advance before any runs; when the store refuses it, drop them
    (no durable advance -> a crash mid-run would re-fire them, so skipping is the at-most-once
    side). One-shots still go through their own fire claim."""
    try:
        _sched.advance_next_runs([job["id"] for job in due_jobs])
        return due_jobs
    except OSError as exc:
        skipped = [j for j in due_jobs if is_recurring(j)]
        store_health.note_unwritable(exc, f"skipped {len(skipped)} recurring job(s)", "advance", skipped)
        return [j for j in due_jobs if not is_recurring(j)]


def _paused_overdue_threshold_hours() -> Optional[float]:
    """Threshold in hours for the paused-overdue pass; None disables it.

    Reads the profile-scoped ``HERMES_CRON_*`` knob (same convention as
    ``HERMES_CRON_TIMEOUT``); unset falls back to 48h, a non-numeric value warns and falls
    back, ``<= 0`` disables the pass.
    """
    from cron.env_settings import cron_env_setting

    raw = (cron_env_setting(_PAUSED_OVERDUE_ENV, "") or "").strip()
    if not raw:
        return _PAUSED_OVERDUE_DEFAULT_HOURS
    try:
        hours = float(raw)
    except ValueError:
        logger.warning("%s=%r is not a number; falling back to the %gh default",
                       _PAUSED_OVERDUE_ENV, raw, _PAUSED_OVERDUE_DEFAULT_HOURS)
        return _PAUSED_OVERDUE_DEFAULT_HOURS
    return None if hours <= 0 else hours


def _alert_overdue_paused_jobs() -> None:
    """One overdue alert per pause episode for parked no-agent recurring jobs.

    A paused job never enters the due scan (``is_job_runnable`` gates it), so a no-agent
    lane — whose healthy outcome is silence — cannot self-report and a parked one looks
    identical to an idle one (83573a5a2d0b0ebb: a watch lane sat paused 3 days while its
    inbound backlog accumulated unseen). Dedupe rides the job record:
    ``paused_overdue_alerted_at`` is stamped BEFORE sending (at-most-once) and is superseded
    by any newer ``paused_at``, so each episode re-arms with no clear-on-resume door.
    """
    from cron import jobs as _jobs
    from cron.scheduler_delivery import _deliver_result

    threshold_hours = _paused_overdue_threshold_hours()
    if threshold_hours is None:
        return
    now = _jobs._hermes_now()
    threshold_seconds = threshold_hours * 3600.0
    for job in _jobs.load_jobs():
        if not job.get("no_agent") or not is_recurring(job) or not _jobs._has_pause_marker(job):
            continue
        paused_at = _jobs._parse_aware(job.get("paused_at"))
        if paused_at is None:
            continue  # state-only marker: nothing to age yet
        paused_seconds = _jobs._elapsed_seconds(now, paused_at)
        if paused_seconds < threshold_seconds:
            continue
        paused_hours = paused_seconds / 3600.0
        marker = _jobs._parse_aware(job.get("paused_overdue_alerted_at"))
        if marker is not None and not _jobs._instant_before(marker, paused_at):
            continue  # this episode already alerted (aware instants, never lexical ISO)
        name = job.get("name") or job["id"]
        reason = (job.get("paused_reason") or "").strip() or "manual pause with no reason recorded"
        text = (
            f"Cron job '{name}' ({job['id']}) has been paused for {paused_hours:.1f}h "
            f"(paused_at {job.get('paused_at')}; threshold {threshold_hours:.0f}h). "
            f"Paused is not green: this no-agent lane is not running. Reason on file: {reason}"
        )
        try:
            _jobs.update_job(job["id"], {"paused_overdue_alerted_at": now.isoformat()})
        except Exception as exc:
            logger.warning("Job '%s': cannot stamp paused-overdue marker: %s", name, exc)
            continue
        logger.warning("Paused-overdue: job '%s' parked %.1fh (paused_at %s; reason: %s)",
                       name, paused_hours, job.get("paused_at"), reason)
        try:
            error = _deliver_result(job, text)
        except Exception as exc:
            logger.warning("Job '%s': paused-overdue alert delivery raised: %s", name, exc)
            continue
        if error:
            logger.warning("Job '%s': paused-overdue alert delivery failed: %s", name, error)


def _pre_dispatch_housekeeping(_sched, headless: bool) -> None:
    """Admission reconcile, legacy upgrade drain and dead-owner reap, run under the tick lock
    before due jobs are read."""
    from cron.scheduler_authority import reconcile_pending
    if headless:
        reconcile_pending(allow_connect=False)
    else:
        reconcile_pending()
    # Upgrade drain for the retired CLI lane's records: never let it stop due jobs below.
    try:
        from cron.bot_chat_legacy import drain_legacy_pending
        drain_legacy_pending()
    except Exception as _legacy_exc:
        _sched.logger.warning("Legacy Bot Chat pending drain failed: %s", _legacy_exc, exc_info=True)
    # Paused jobs never reach the due scan, so their overdue check must ride the tick itself.
    try:
        _alert_overdue_paused_jobs()
    except Exception as _paused_exc:
        _sched.logger.warning("Paused-overdue alert pass failed: %s", _paused_exc, exc_info=True)
    _sched._maybe_reap_dead_owners()


def _tick_admitted(
    verbose: bool = True, adapters=None, loop=None, sync: bool = True, *, can_dispatch=None,
    headless: bool = False):
    """Check and run all due jobs. File-locked so only one tick runs at a time (gateway ticker vs
    standalone daemon / manual tick). ``can_dispatch``: optional gate; false leaves due jobs for the
    next allowed tick. ``headless``: the tick runs outside any gateway (system crontab, ``hermes
    cron tick``) and must refuse agent jobs rather than spawn one. Returns the number of jobs
    executed (0 if another tick holds the lock)."""
    from cron import scheduler as _sched

    # Stale-code yield gate — BEFORE the lock race. A process whose checkout was updated under it
    # serves mixed sys.modules (jobs die on ImportErrors); if a fresher gateway holds the runtime
    # lock, ITS ticker dispatches. With no fresh holder (desktop-standalone) the tick proceeds.
    _skew = _sched._should_yield_tick_to_fresh_gateway()
    if _skew is not None:
        _log_tick_yield_once(f"boot={_skew[0]} disk={_skew[1]}")
        raise _sched.CronTickYielded(_skew[0], _skew[1])

    lock_fd = _acquire_tick_lock_or_degrade(_sched)
    if lock_fd is None:
        return 0

    try:
        # `hermes pause` ESTOP: skip dispatch, never touch in-flight runs; check_paused logs once.
        with contextlib.suppress(ImportError):
            from agent.estop import check_paused as _estop_check_paused
            if _estop_check_paused("cron", _sched.logger):
                return 0

        if can_dispatch is not None and not can_dispatch():
            _sched.logger.debug("Cron dispatch paused while gateway drains existing work")
            return 0

        _pre_dispatch_housekeeping(_sched, headless)
        # Periodic worktree GC (6h, threaded) — the only sweep gateway-only boxes get.
        try:
            _sched._maybe_run_worktree_maintenance()
        except Exception as _wt_exc:
            _sched.logger.debug("Worktree maintenance dispatch failed: %s", _wt_exc)

        due_jobs = _sched.get_due_jobs()
        _sched._sweep_stale_inflight_for_tick(due_jobs)
        if headless:
            from cron.scheduler_gateway_gate import refuse_agent_jobs_without_gateway
            due_jobs = refuse_agent_jobs_without_gateway(due_jobs)

        if not due_jobs:
            # Idle tick: skip config load + pool setup, but still reap crashed jobs' MCP orphans.
            if verbose:
                # Idle tick: skip config load + pool partitioning entirely (#33612 — the gateway ticker
                # calls tick(verbose=False) every 60s, so idle ticks previously fell through to
                # load_config()). Still run the post-tick MCP orphan sweep: main intentionally sweeps on
                # idle ticks so orphaned stdio children from crashed jobs are reaped even when nothing is
                # due.
                _sched.logger.info("%s - No jobs due", _sched._hermes_now().strftime('%H:%M:%S'))
            store_health.recheck_idle()
            _sched._sweep_mcp_orphans()
            return 0

        if store_health.dispatch_blocked(due_jobs):
            # Known-unwritable store, re-probed at most once a minute: every advance/claim would
            # fail, so skip them (the skip is recorded) and keep the tick's housekeeping alive.
            _sched._sweep_mcp_orphans()
            return 0

        if verbose:
            _sched.logger.info("%s - %s job(s) due", _sched._hermes_now().strftime('%H:%M:%S'), len(due_jobs))

        # Advance next_run_at for recurring jobs FIRST, under the lock, before any execution
        # (at-most-once). Re-advancing running jobs keeps the grace window alive; mark_job_run
        # overwrites it on completion. Composes with the claim-time advance in claim_job_for_fire.
        due_jobs = _advance_or_drop_recurring(_sched, due_jobs)
        if not due_jobs:
            _sched._sweep_mcp_orphans()
            return 0

        _max_workers = _sched._resolve_max_parallel_workers()
        if verbose:
            _sched.logger.info(
                "Running %d job(s) in parallel (max_workers=%s)",
                len(due_jobs),
                _max_workers if _max_workers else "unbounded")

        def _process_job(job: dict) -> bool:
            return _sched._process_due_job(job, adapters, loop, verbose)

        # Persistent pool, non-blocking dispatch. Already-running jobs are skipped; mark_job_run
        # re-arms next_run_at on completion, so no catch-up queue is needed.
        _results: list = []
        _all_futures: list = []
        pool = _sched._get_parallel_pool(_max_workers)
        for job in due_jobs:
            fut = _sched._submit_with_guard(job, pool, _process_job)
            if fut is None:
                continue
            _all_futures.append(fut)
            if not sync:
                _results.append(True)  # optimistically counted

        if sync:
            for f in concurrent.futures.as_completed(_all_futures):
                try:
                    _results.append(f.result())
                except Exception as exc:
                    _sched.logger.error("Cron job future failed: %s", exc)
                    _results.append(False)
            _sched._sweep_mcp_orphans()
            return sum(_results)

        _sched._sweep_mcp_orphans_when_all_done(_all_futures)
        return sum(_results)
    finally:
        _sched._release_tick_lock(lock_fd)
