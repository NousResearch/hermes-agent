"""CronScheduler provider interface (Axis B — the trigger). EXPERIMENTAL: shape MAY change until a
second provider validates it; growth MUST be additive (optional method with a default), never a
changed start() signature or new abstractmethod. Providers decide only *when* a job fires —
execution + delivery stay in cron.scheduler.run_job / _deliver_result; never reimplement them.
"""
from __future__ import annotations

import contextlib
import inspect
import logging
import threading
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Cap for exponential tick backoff during fd exhaustion (interval doubled per failure).
_EMFILE_BACKOFF_MAX_SECONDS = 15 * 60
DEFAULT_MISFIRE_GRACE_MINUTES = 10


# Cap for the exponential tick backoff applied while consecutive ticks fail with fd exhaustion
# (EMFILE/ENFILE, #87644). Base is the tick interval (60s by default); each consecutive EMFILE failure
# doubles the wait, capped here so a still-alive-but-exhausted gateway never sleeps longer than this between
# recovery attempts.
def _backoff_wait_seconds(interval: float, consecutive_failures: int) -> float:
    """Plain ``interval`` while healthy; doubles per fd-exhaustion failure, capped.

    Exponential tick backoff shared by both ticker loops (#87644).
    """
    if consecutive_failures <= 0:
        return interval
    return min(interval * (2 **(consecutive_failures - 1)), _EMFILE_BACKOFF_MAX_SECONDS)


def _note_tick_failure(exc: BaseException, consecutive_failures: int) -> int:
    """On fd exhaustion: reclaim fds and bump the backoff counter; any other failure resets it —
    backoff is reserved for the EMFILE storm.

    Shared by both ticker loops (#87644): on fd exhaustion, attempt reclamation (gc.collect + raise the soft
    nofile limit) so the NEXT tick can succeed, and bump the counter so ``_backoff_wait_seconds`` backs off
    exponentially while the process has no chance of making progress.
    """
    from cron.scheduler import _is_fd_exhaustion, _reclaim_fds_best_effort

    if _is_fd_exhaustion(exc):
        _reclaim_fds_best_effort()
        return consecutive_failures + 1
    return 0


def _guarded_store_write(action, description, *args, **kwargs):
    """Run a ticker status-marker write so a failing store never ends the ticker thread.

    The gateway runs the provider on an unsupervised daemon thread: one escaping exception
    there stops cron silently while the gateway keeps serving (#111010). Heartbeat/error
    markers are diagnostics for ``hermes cron status`` — losing one write to a broken store
    must degrade to a logged warning, not thread death.
    """
    try:
        action(*args, **kwargs)
    except BaseException as e:
        logger.warning("Cron %s write failed: %s", description, e, exc_info=True)


def _profile_entry(entry) -> tuple:
    """Normalize a ``profile_homes`` entry (``(name, home)`` tuple or bare home) to ``(name,
    home)``."""
    return entry if isinstance(entry, tuple) else (None, entry)


def _existing_profile_homes(profile_homes: list) -> list:
    """Drop homes no longer on disk: ticking/heartbeating a deleted home would recreate its
    ``cron/`` workspace and silently resurrect the profile.

    Ticking or heartbeating a deleted home recreates its ``cron/`` workspace (``record_ticker_heartbeat`` ->
    ``ensure_dirs`` -> ``mkdir(parents=True)``) on every 60s cycle, so the "deleted" profile silently comes
    back on disk and in ``hermes profile list`` (#47368). Filtering on directory existence leaves a deleted
    profile's home untouched, which is the correct invariant: a home that does not exist cannot hold jobs to
    fire.
    """
    if callable(profile_homes):
        # Live enumerator (multiplex gateway): a profile created after startup is ticked without a
        # restart; a raising enumerator keeps this cycle at zero homes rather than killing the ticker.
        try:
            profile_homes = list(profile_homes())
        except Exception:
            logger.warning("cron profile enumeration failed; skipping this cycle", exc_info=True)
            return []
    return [entry for entry in profile_homes if Path(_profile_entry(entry)[1]).is_dir()]


def routed_profile_fire(home=None) -> bool:
    """True when a fire runs for a profile OTHER than the process's own.

    Derived from the fire's home itself (``home``, else the task's active ``get_hermes_home()``), never from
    a marker one entry point sets: the desktop ticker (``_profile_cron_scope``), the dashboard's
    manual Run now (``hermes_cli.web_server_cron._cron_store_scope``) and any other caller that
    binds a HERMES_HOME override for a sibling profile all reach ``run_one_job`` the same way, and a
    marker set only in the ticker left the manual path with the original cross-profile leak.

    The desktop backend fires every local profile from one process without setting the
    process-global multiplex flag, so every isolation keyed on ``is_multiplex_active()`` was inert
    for those fires: a sibling profile's ``.env`` landed in the shared ``os.environ`` with
    ``override=True`` and a scope miss read the launch profile's credentials (#107692).
    ``cron.scheduler._install_fire_secret_scope`` turns this into multiplex semantics for exactly
    the span the profile's secret scope covers, and the restart-safe handoff marks the worker
    payload with it. The launch identity is ``get_routing_process_hermes_home()`` (gateway/AGENTS.md
    "One launch-home identity")."""
    from hermes_constants import get_hermes_home, get_routing_process_hermes_home, hermes_home_key

    target = home if home is not None else get_hermes_home()
    return hermes_home_key(target) != hermes_home_key(get_routing_process_hermes_home())


@contextlib.contextmanager
def _profile_cron_scope(home):
    """Scope the calling thread to one profile's home + cron store for the block."""
    from cron.jobs import use_cron_store
    from hermes_constants import set_hermes_home_override, reset_hermes_home_override

    # Record per-profile heartbeat after each tick cycle. Distinguish a COMPLETED cycle (``_tick_error``
    # unset) — where each profile's beat reflects its own outcome, so a yielding profile does not darken
    # healthy siblings — from an aborted one (exception), where no profile completed and all beats are
    # unsuccessful (#32612).
    home_token = set_hermes_home_override(str(home))
    try:
        with use_cron_store(home):
            yield
    finally:
        reset_hermes_home_override(home_token)


class CronScheduler(ABC):
    """Decides WHEN a due cron job fires. Only ``name`` + ``start`` are required; keep every other
    hook NON-abstract with a safe default (``test_abc_growth_stays_additive``)."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Short identifier, e.g. 'builtin', 'chronos'."""

    def is_available(self) -> bool:
        """Whether this provider can run here. MUST NOT make network calls; False → built-in."""
        return True

    @abstractmethod
    def start(
        self, stop_event: threading.Event, *, adapters: Any = None, loop: Any = None,
        interval: int = 60,
    ) -> None:
        """Begin firing due jobs. Built-in BLOCKS until stop_event is set (run in a daemon thread);
        an external provider may return immediately but must still honor stop_event."""

    def stop(self) -> None:
        """Optional eager teardown; stop_event is the primary signal."""
        return

    # Optional hooks for external providers — default-safe; keep NON-abstract.

    def on_jobs_changed(self) -> None:
        """After a successful store mutation; external providers reconcile. Built-in: no-op."""
        return

    def register_job(self, job: dict[str, Any]) -> None:
        """Register the external trigger for a newly persisted job (must complete before callers
        report it as scheduled). Built-in: no-op."""
        return

    def unregister_job(self, job_id: str) -> None:
        """Cancel any external trigger armed for *job_id*; idempotent. Built-in: no-op."""
        return

    def verify_fire(self, token: str) -> dict[str, Any] | None:
        """Claims of a valid inbound fire token, else None. Callers MUST refuse the fire on None and
        call this off the event loop (verifying may fetch signing keys). Built-in: accepts nothing,
        it has no external caller."""
        return None

    def recover_interrupted(self) -> int:
        """Run profile-local attempt recovery for every provider lifecycle.

        Two stores must be reconciled, not one:

        1. ``executions`` (the attempt ledger) — abandoned ``claimed``/``running``
           rows become ``unknown``.
        2. ``jobs.json`` (what ``hermes cron`` and any status
           dashboard actually READ) — the job's ``last_run_at``/``last_status``.

        🔴 Only (1) was reconciled before 2026-08-08, which left a silent
        stale-ledger class. A ``no_agent`` script runs with
        ``start_new_session=True``, so when the gateway is SIGKILLed mid-drain the
        SCRIPT SURVIVES as an orphan and runs to completion — but the process that
        would have called ``mark_job_run`` is gone. Nothing ever writes the
        outcome, so ``jobs.json`` keeps whatever it had from the PREVIOUS run,
        potentially forever.

        Observed in practice: two script jobs completed and left real artifacts on
        disk, yet ``hermes cron list`` showed a 36h-stale ``last_run_at`` for both
        because the gateway died mid-run in each window.

        Recording the attempt as ``interrupted`` is deliberately honest rather than
        optimistic: the orphan's exit status is genuinely unknowable from here (the
        waiter died with it), so this records THAT — it does not claim success. The
        value is that the timestamp advances, so the row stops masquerading as "this
        job has not run since <two days ago>" when in fact it ran and we simply
        could not observe the result.
        """
        from cron.executions import recover_interrupted_executions

        recovered = recover_interrupted_executions()
        if recovered:
            try:
                self._reconcile_jobs_after_recovery()
            except Exception:  # never let bookkeeping break scheduler startup
                import logging
                logging.getLogger("cron.scheduler_provider").warning(
                    "jobs.json reconciliation after execution recovery failed",
                    exc_info=True,
                )
        return recovered

    @staticmethod
    def _reconcile_jobs_after_recovery() -> int:
        """Advance ``last_run_at`` for jobs whose newest attempt died unobserved.

        Only touches a job when its MOST RECENT execution is the ``unknown`` one
        just recovered AND the job's ``last_run_at`` predates that attempt — so a
        job that already recorded its own outcome (the normal path) is never
        clobbered, and neither is a job that has since run again.
        """
        from cron.executions import list_executions
        from cron.jobs import load_jobs, mark_job_run

        seen: set = set()
        reconciled = 0
        for row in list_executions(limit=200):
            job_id = row.get("job_id")
            if not job_id or job_id in seen:
                continue
            seen.add(job_id)  # newest-first, so the first row IS the newest attempt
            if row.get("status") != "unknown":
                continue
            claimed_at = row.get("claimed_at") or ""
            job = next((j for j in load_jobs() if j.get("id") == job_id), None)
            if job is None:
                continue
            last_run = job.get("last_run_at") or ""
            if last_run >= claimed_at:
                continue  # the job already recorded this run (or a newer one)
            mark_job_run(
                job_id, False,
                "Interrupted: the scheduler process exited before this run's "
                "outcome could be recorded. The script may have completed "
                "(a no_agent script outlives the gateway) — check its own log "
                "or output artifacts before assuming it failed.",
            )
            reconciled += 1
        if reconciled:
            import logging
            logging.getLogger("cron.scheduler_provider").warning(
                "Reconciled %d cron job(s) in jobs.json whose run outcome was "
                "lost to a scheduler restart", reconciled,
            )
        return reconciled

    @property
    def supports_force_fire(self) -> bool:
        """Whether ``fire_due`` accepts ``force`` (signature-detected for older providers)."""
        return provider_supports_force_fire(self)

    def fire_due(
        self, job_id: str, *, adapters: Any = None, loop: Any = None, force: bool = False,
        manual: bool = False,
    ) -> bool:
        """Run one job NOW (inbound fire webhook entry). Store CAS claim (multi-machine
        at-most-once) then shared ``run_one_job``. True if THIS caller claimed and processed the
        attempt (even if the job failed); False if the claim was lost or the job is gone.
        ``manual`` marks an off-tick run-now (dashboard trigger): the claim must not stamp
        ``next_run_at`` as the occurrence, or that slot is skipped when it arrives. Webhook and
        misfire fires arriving at/after the due instant run that slot and keep the stamp; a fire
        arriving BEFORE the stored instant is off-tick like ``manual`` and stays occurrence-free
        (it cannot be the tick that owns a future slot)."""
        claimed_job = self.claim_fire(job_id, force=force, manual=manual)
        if claimed_job is None:
            return False
        return self.fire_claimed(claimed_job, adapters=adapters, loop=loop)

    def claim_fire(
        self, job_id: str, *, force: bool = False, manual: bool = False, occurrence: str | None = None,
    ) -> dict | None:
        """Durably claim one fire + create its audit attempt. Transports call this synchronously
        before acknowledging, then pass the exact snapshot to ``fire_claimed`` off-thread. Nothing
        is claimed for a profile a plugin runs elsewhere (``hermes_cli.profiles_run_elsewhere``).
        ``occurrence``: the slot an external caller says this fire is for (NAS ``fire_at``), so a
        redelivery of a slot a run already took is refused (``redelivered_occurrence_taken``)."""
        from cron.executions import create_execution, finish_execution, set_execution_occurrence
        from cron.jobs import claim_job_for_fire
        from hermes_cli.profiles_run_elsewhere import run_elsewhere_for_home
        from hermes_constants import get_hermes_home

        if run_elsewhere_for_home(get_hermes_home()) is not None:
            return None

        execution = create_execution(job_id, source=self.name)
        claim_kwargs = {"return_job": True}
        if force:
            claim_kwargs["force"] = True
        if manual:
            claim_kwargs["manual"] = True
        if occurrence:
            claim_kwargs["occurrence"] = occurrence
        try:
            claimed_job = claim_job_for_fire(job_id, **claim_kwargs)
            if isinstance(claimed_job, dict):
                set_execution_occurrence(execution["id"], claimed_job.get("_scheduled_instant"))
        except BaseException as exc:
            finish_execution(
                execution["id"], success=False,
                error=f"Fire claim failed before dispatch: {type(exc).__name__}: {exc}",
            )
            raise
        if not isinstance(claimed_job, dict):
            finish_execution(execution["id"], success=False, error="Fire claim was not acquired")
            return None
        claimed_job["execution_id"] = execution["id"]
        return claimed_job

    def fire_claimed(
        self, claimed_job: dict, *, adapters: Any = None, loop: Any = None,
        cancel_event: Any = None,
    ) -> bool:
        """Run an exact ``claim_fire`` snapshot; ``cancel_event`` lets the transport stop it
        cooperatively (e.g. dashboard lifespan drain)."""
        from cron.scheduler import run_one_job

        run_one_job(claimed_job, adapters=adapters, loop=loop, cancel_event=cancel_event)
        return True

    def reconcile(self) -> None:
        """Converge the external registry toward jobs.json (desired state). Built-in: no-op."""
        return


def provider_supports_force_fire(provider: Any) -> bool:
    """Return whether a provider can safely receive ``fire_due(force=...)`` (signature-detected)."""
    return provider_fire_due_accepts(provider, "force")


def provider_fire_due_accepts(provider: Any, name: str) -> bool:
    """Whether ``provider.fire_due`` takes keyword ``name`` (third-party providers may predate it)."""
    try:
        parameters = inspect.signature(provider.fire_due).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(
        p.kind is inspect.Parameter.VAR_KEYWORD
        or (
            p.name == name
            and p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        )
        for p in parameters
    )


def provider_claim_fire_kwargs(provider: Any, *, occurrence: Any) -> dict[str, Any]:
    """``claim_fire`` keywords for an external fire naming *occurrence*: dropped for a provider whose
    ``claim_fire`` predates the keyword (it then dedupes on its claim alone, as before)."""
    if not isinstance(occurrence, str) or not occurrence:
        return {}
    try:
        parameters = inspect.signature(provider.claim_fire).parameters.values()
    except (TypeError, ValueError):
        return {}
    accepts = any(p.kind is inspect.Parameter.VAR_KEYWORD or (
        p.name == "occurrence" and p.kind is not inspect.Parameter.POSITIONAL_ONLY) for p in parameters)
    return {"occurrence": occurrence} if accepts else {}


def provider_supports_split_fire(provider: Any) -> bool:
    """Whether a provider implements the two-phase fire contract. A legacy provider overriding only
    ``fire_due`` must keep being driven through it — routing around the override would drop its
    custom claim/re-arm/telemetry behavior."""
    cls = type(provider)

    def overrides(name: str) -> bool:
        impl = getattr(cls, name, None)
        return impl is not None and impl is not getattr(CronScheduler, name)

    if overrides("claim_fire") or overrides("fire_claimed"):
        return True
    return not overrides("fire_due")


def profile_delivery_adapters(
    profile_name: str | None, *, adapters: Any, default_profile: str | None, profile_adapters: Any,
    profile_bot_platforms: Any,
) -> Any:
    """The adapters a run for *profile_name* delivers through (call it under that profile's scope):
    the launch profile's (``None`` or *default_profile*) are *adapters*; any other profile uses its
    OWN, never the launch profile's (wrong bot). On a platform it has no bot on, a profile may ride
    the launch adapters only for targets an exact enabled route maps to it; else delivery fails closed."""
    from cron.scheduler_preflight import cron_delivery_adapters

    if profile_name is None or profile_name == default_profile:
        return adapters
    if profile_adapters is None:
        own: Any = {}
    else:
        def own() -> Any:
            return profile_adapters.get(profile_name)
    if profile_bot_platforms is None:
        owned: Any = None
    else:
        def owned() -> Any:
            return profile_bot_platforms.get(profile_name)
    return cron_delivery_adapters(own, owned, adapters)


def _misfire_grace_minutes() -> float:
    """``cron.misfire_grace_minutes`` from config; non-positive disables the catch-up sweep."""
    try:
        from hermes_cli.config import cfg_get, load_config

        config = load_config()
        return float(
            cfg_get(config, "cron", "misfire_grace_minutes", default=DEFAULT_MISFIRE_GRACE_MINUTES)
        )
    except Exception:
        return float(DEFAULT_MISFIRE_GRACE_MINUTES)


def fire_overdue_jobs(
    provider: CronScheduler, *, adapters: Any = None, loop: Any = None, now: Any = None,
) -> int:
    """Misfire backstop (gateway housekeeping loop): fire jobs whose external HTTP fire never
    arrived, else ``next_run_at`` stays parked in the past forever. No-op for the built-in (its tick
    loop self-heals). Routes through the provider's own two-phase path so re-arm logic runs and a
    concurrent late external retry is de-duplicated by the store CAS; waits out
    ``cron.misfire_grace_minutes`` so the external retry gets first right. Returns jobs dispatched.
    """
    # `hermes pause` ESTOP: skip the sweep entirely. No state to unwind — the
    # next housekeeping pass after `hermes resume` catches overdue work up
    # through the existing claim_fire path. Distinct component name from the
    # ticker's "cron" so the log-once mechanism fires independently.
    with contextlib.suppress(ImportError):
        from agent.estop import check_paused as _estop_check_paused
        if _estop_check_paused("cron-misfire", logger):
            return 0

    from datetime import datetime

    if isinstance(provider, InProcessCronScheduler):
        return 0

    grace_minutes = _misfire_grace_minutes()
    if grace_minutes <= 0:
        return 0

    from cron.jobs import (
        ONESHOT_GRACE_SECONDS, _elapsed_seconds, _ensure_aware, _hermes_now,
        is_job_runnable, load_jobs,
    )

    if now is None:
        now = _hermes_now()

    fired = 0
    for job in load_jobs():
        if not is_job_runnable(job):
            continue
        next_run_at = job.get("next_run_at")
        if not next_run_at:
            continue
        try:
            due_dt = _ensure_aware(datetime.fromisoformat(next_run_at))
        except (ValueError, TypeError):
            continue
        overdue_seconds = _elapsed_seconds(now, due_dt)
        if overdue_seconds < grace_minutes * 60:
            continue
        job_id = str(job.get("id") or "")
        # One-shots past ONESHOT_GRACE_SECONDS "will never fire"; don't resurrect them hours late.
        # One-shot jobs share the module-wide policy: more than ONESHOT_GRACE_SECONDS past their run time
        # means "will never fire" (create/update/resume/recovery and, since #89571, the due-scan all enforce
        # it). The misfire backstop must not resurrect them hours late after downtime — that's #93526.
        schedule = job.get("schedule") or {}
        if str(schedule.get("kind") or "") == "once" and overdue_seconds > ONESHOT_GRACE_SECONDS:
            logger.warning(
                "Misfire catch-up: one-shot job %s (%s) was due %s "
                "(%.0f min overdue) — outside the %ss one-shot grace "
                "window, not firing.",
                job_id,
                job.get("name") or "unnamed",
                next_run_at,
                overdue_seconds / 60,
                ONESHOT_GRACE_SECONDS,
            )
            continue
        logger.warning(
            "Misfire catch-up: job %s (%s) was due %s (%.0f min overdue) and "
            "no external fire arrived — firing locally.",
            job_id,
            job.get("name") or "unnamed",
            next_run_at,
            overdue_seconds / 60,
        )
        try:
            # Claim synchronously (CAS loss = external retry beat us), run off-thread: never block.
            claimed = provider.claim_fire(job_id)
            if claimed is None:
                continue
            threading.Thread(
                target=provider.fire_claimed, args=(claimed,),
                kwargs={"adapters": adapters, "loop": loop}, daemon=True,
                name=f"cron-misfire-{job_id[:12]}",
            ).start()
            fired += 1
        except Exception as exc:
            logger.warning(
                "Misfire catch-up failed for job %s: %s: %s",
                job_id, type(exc).__name__, exc,
            )
    return fired


def resolve_cron_scheduler() -> CronScheduler:
    """Resolve ``cron.provider``; missing/failing/unavailable providers fall back to the built-in
    with a warning — cron must never be left without a trigger."""
    name = ""
    try:
        from hermes_cli.config import cfg_get, load_config
        name = (cfg_get(load_config(), "cron", "provider", default="") or "").strip()
    except Exception:
        pass

    if not name or name in ("builtin", "in-process", "inprocess"):
        return InProcessCronScheduler()

    try:
        from plugins.cron_providers import load_cron_scheduler
        provider = load_cron_scheduler(name)
        if provider is None:
            logger.warning("cron.provider '%s' not found; using built-in ticker", name)
            return InProcessCronScheduler()
        if not provider.is_available():
            logger.warning("cron.provider '%s' not available; using built-in ticker", name)
            return InProcessCronScheduler()
        logger.info("Using cron scheduler provider: %s", provider.name)
        return provider
    except Exception as e:
        logger.warning("Failed to load cron.provider '%s' (%s); using built-in ticker", name, e)
        return InProcessCronScheduler()


def scheduler_for_profile_mode(
    provider: CronScheduler, *, multiplex_profiles: bool
) -> CronScheduler:
    """External providers own one unscoped remote registry and cannot reconcile several profile
    stores: fail closed to the built-in multiplex ticker until the API carries profile identity."""
    if not multiplex_profiles or isinstance(provider, InProcessCronScheduler):
        return provider
    # No log here: every job mutation and cron status asks this; gateway start logs the fallback once.
    return InProcessCronScheduler()


def cron_registry_profile_count(ticked=()) -> int:
    """How many profiles one external provider's registry would hold: the *ticked* ones and the active
    one, plus the profiles a plugin runs elsewhere, which are not ticked here but whose backend may arm
    its jobs in that registry. By name, as a union: a standalone launch profile is ticked but not
    listed, a marked default the reverse. Standalone and parked profiles count too, so every process on
    the host gets the same answer: a standalone sibling's gateway counting two would otherwise disarm
    the triggers of a default gateway counting one and still running the external provider."""
    from hermes_cli.profiles import get_active_profile_name, profiles_to_serve
    try:
        listed = profiles_to_serve(multiplex=True, include_standalone=True, include_parked=True,
                                   include_run_elsewhere=True)
    except OSError:
        listed = []
    return len({name for name, _home in [*ticked, *listed, (get_active_profile_name() or "default", None)]})


def effective_cron_scheduler(provider: CronScheduler | None = None, *, ticked=()) -> CronScheduler:
    """The scheduler this host's gateway runs: *provider* (default ``resolve_cron_scheduler()``), or the
    built-in ticker once more than one profile shares the external registry. Arming, reconciling and
    fire admission all ask this, in any process, so a host never arms triggers its gateway rejects."""
    provider = provider or resolve_cron_scheduler()
    if isinstance(provider, InProcessCronScheduler):
        return provider
    return scheduler_for_profile_mode(provider, multiplex_profiles=cron_registry_profile_count(ticked) > 1)


def disarm_external_schedules(provider: CronScheduler, homes) -> None:
    """Cancel *provider*'s triggers for every job in *homes*' stores, armed before the host fell back
    to the built-in ticker (which now fires them). Best-effort and idempotent: one failure never stops
    the rest."""
    from cron.jobs import load_jobs
    from tui_gateway.launch_profile_policy import launch_body, launch_profile_scope_if_multiplexed
    job_ids: set[str] = set()
    for name, home in homes:
        try:
            with _profile_cron_scope(home):
                job_ids.update(str(job["id"]) for job in load_jobs() if job.get("id"))
        except Exception:
            logger.warning("cron: could not read profile %s's jobs to disarm them", name, exc_info=True)
    failed = 0
    # A bare thread has no scope, and under multiplex an unscoped secret read fails closed. The provider
    # was resolved from the launch profile's config, so its cancels use that profile's credentials;
    # ``launch_body`` covers a gateway that starts multiplexing while the cancels run.
    with launch_body(), launch_profile_scope_if_multiplexed():
        for job_id in job_ids:
            try:
                provider.unregister_job(job_id)
            except Exception:
                failed += 1
                logger.debug("cron.provider '%s' failed to disarm %s", provider.name, job_id, exc_info=True)
    logger.info("cron.provider '%s': disarmed %d of %d job trigger(s); the built-in ticker fires them",
                provider.name, len(job_ids) - failed, len(job_ids))


class InProcessCronScheduler(CronScheduler):
    """Default in-process 60s ticker; ``start()`` blocks until ``stop_event``. ``can_dispatch`` is
    an optional drain gate; skipped ticks leave due jobs intact for the next allowed tick."""

    @property
    def name(self) -> str:
        return "builtin"

    def start(
        self, stop_event, *, adapters=None, loop=None, interval=60, can_dispatch=None,
        profile_homes=None, profile_adapters=None, default_profile=None, profile_gate=None,
        profile_bot_platforms=None,
    ):
        from cron.scheduler import CronTickYielded
        from cron.scheduler import tick as cron_tick
        from cron.jobs import clear_ticker_error, record_ticker_error, record_ticker_heartbeat
        from cron.scheduler_ownership import register_ticked_homes
        from hermes_constants import get_process_hermes_home
        from cron.dispatch_hold import note_dispatching, note_held

        logger.info("In-process cron scheduler started (interval=%ds)", interval)

        # Multiplex: tick EACH profile's store every cycle, heartbeats/recovery scoped per profile.
        # ── Multiplex profiles ──────────────────────────────────────────── When profile_homes is set
        # (multiplex_profiles on), tick EACH profile's cron store on every tick cycle so secondary-profile
        # jobs actually fire instead of languishing in a store no ticker owns (#69377). Without this, only
        # the process-global HERMES_HOME (the default profile) is ticked. Heartbeats and recovery are also
        # scoped per profile so `hermes cron status` reflects liveness for every profile independently.
        if profile_homes is not None and (callable(profile_homes) or profile_homes):
            self._start_multiplex(
                stop_event, profile_homes=profile_homes, adapters=adapters, loop=loop,
                interval=interval, can_dispatch=can_dispatch, profile_adapters=profile_adapters,
                default_profile=default_profile, profile_gate=profile_gate,
                profile_bot_platforms=profile_bot_platforms,
            )
            return

        # Single-profile ticker: the launch home is the only home this process owns cron for.
        register_ticked_homes([get_process_hermes_home()])

        # Startup recovery and the initial heartbeat run before the guarded loop; a broken
        # store here must not take the whole ticker thread down (#111010) — the loop's own
        # per-tick handling logs, persists the reason and keeps the thread alive.
        try:
            recovered = self.recover_interrupted()
            if recovered:
                logger.warning(
                    "Marked %d interrupted cron execution(s) unknown after restart", recovered
                )
            # Heartbeat before the first sleep so `hermes cron status` sees a live ticker
            # immediately.
            record_ticker_heartbeat()
        except BaseException as e:
            logger.error("Cron startup recovery error: %s", e, exc_info=True)
            _guarded_store_write(
                record_ticker_error, "startup error", f"{type(e).__name__}: {e}"
            )
        # EMFILE backoff: don't hammer the store while fds are exhausted; a clean tick resets it.
        consecutive_failures = 0
        next_tick = time.monotonic()
        while not stop_event.is_set():
            ok = False
            try:
                if can_dispatch is not None and not can_dispatch():
                    logger.debug("Cron dispatch paused while gateway drains existing work")
                    note_held()
                else:
                    note_dispatching()
                    cron_tick(
                        verbose=False, adapters=adapters, loop=loop, sync=False,
                        can_dispatch=can_dispatch,
                    )
                ok = True
            except BaseException as e:
                # BaseException, not Exception: a SystemExit must not silently kill the ticker;
                # KeyboardInterrupt is caught on purpose — shutdown is driven by stop_event.
                # Catch BaseException (not just Exception) so a SystemExit from a misbehaving provider SDK /
                # agent retry path does not kill the ticker thread silently (#32612). KeyboardInterrupt is
                # intentionally caught here too — gateway shutdown is driven by stop_event (set by the main
                # thread's signal handler), not by an exception in this daemon thread, so swallowing it and
                # re-checking stop_event keeps shutdown clean.
                if isinstance(e, CronTickYielded):
                    # Expected while a fresh gateway owns the lock; still recorded for status.
                    logger.info("Cron tick yielded: %s", e)
                else:
                    logger.error("Cron tick error: %s", e, exc_info=True)
                # Persist the reason so `hermes cron status` (separate process) shows WHY.
                _guarded_store_write(
                    record_ticker_error, "tick error", f"{type(e).__name__}: {e}"
                )
                consecutive_failures = _note_tick_failure(e, consecutive_failures)
            # Liveness every iteration; success marker only on a clean tick.
            # EMFILE: reclaim fds + back off exponentially so the exhausted process stops hammering the
            # store while it has no chance of making progress (#87644).
            # Record liveness every iteration; bump the success marker only on a clean tick, so status can
            # tell "alive but failing every tick" from "actually firing jobs" (#32612, #32895).
            _guarded_store_write(record_ticker_heartbeat, "heartbeat", success=ok)
            if ok:
                _guarded_store_write(clear_ticker_error, "error clear")
                consecutive_failures = 0
            wait_for = _backoff_wait_seconds(interval, consecutive_failures)
            next_tick += wait_for
            now = time.monotonic()
            if next_tick < now:
                # Tick overran interval or host was suspended; re-anchor to avoid
                # burst-firing zero-length sleep cycles (#114467).
                next_tick = now + wait_for
            stop_event.wait(max(0.0, next_tick - now))

    def _start_multiplex(
        self, stop_event, *, profile_homes, adapters=None, loop=None, interval=60,
        can_dispatch=None, profile_adapters=None, default_profile=None, profile_gate=None,
        profile_bot_platforms=None,
    ):
        """Tick every profile's store, each scoped via ``_profile_cron_scope``. ``profile_gate(name,
        home)``, when given, is consulted every cycle; a rejected profile is neither ticked nor
        heartbeated."""
        from cron.scheduler import tick as cron_tick
        from cron.scheduler import CronTickYielded, _is_fd_exhaustion
        from cron.jobs import clear_ticker_error, record_ticker_error, record_ticker_heartbeat
        from cron.scheduler_ownership import register_ticked_homes
        from cron.dispatch_hold import note_dispatching, note_held_profiles
        from cron.scheduler_preflight import primary_routes_pass

        initial_homes = _existing_profile_homes(profile_homes)
        register_ticked_homes([_profile_entry(entry)[1] for entry in initial_homes])
        logger.info(
            "Multiplex cron scheduler started for %d profile(s): %s%s",
            len(initial_homes),
            [p[0] if isinstance(p, tuple) else p for p in initial_homes],
            " (re-enumerated every cycle)" if callable(profile_homes) else "",
        )

        def tick_adapters_for(profile_name):
            return profile_delivery_adapters(
                profile_name, adapters=adapters, default_profile=default_profile,
                profile_adapters=profile_adapters, profile_bot_platforms=profile_bot_platforms)

        def tick_profiles(cycle_homes, profile_errors) -> BaseException | None:
            """Tick served profiles against the same primary route snapshot (#138105)."""
            cycle_exc: BaseException | None = None
            with primary_routes_pass():
                for _pname, home in cycle_homes:
                    try:
                        with _profile_cron_scope(home):
                            note_dispatching()
                            cron_tick(
                                verbose=False, adapters=tick_adapters_for(_pname), loop=loop,
                                sync=False, can_dispatch=can_dispatch,
                            )
                    except CronTickYielded as e:
                        # Yield for THIS profile only; one fresh gateway must not stop others.
                        logger.info("Cron tick yielded for profile at %s: %s", home, e)
                        profile_errors[str(home)] = f"{type(e).__name__}: {e}"
                    except BaseException as e:
                        # THIS profile only; BaseException as in the single-profile loop.
                        logger.error("Cron tick error for profile at %s: %s", home, e, exc_info=True)
                        profile_errors[str(home)] = f"{type(e).__name__}: {e}"
                        if cycle_exc is None or _is_fd_exhaustion(e):
                            cycle_exc = e
            return cycle_exc

        # Recovery + heartbeat per profile; one broken store must not abort startup for the others.
        # A profile may have been deleted since this snapshot was taken; never recreate a deleted home's
        # cron workspace via the heartbeat below (#47368).
        for entry in initial_homes:
            _, home = _profile_entry(entry)
            try:
                with _profile_cron_scope(home):
                    recovered = self.recover_interrupted()
                    if recovered:
                        logger.warning(
                            "Marked %d interrupted cron execution(s) for profile at %s",
                            recovered, home,
                        )
                    record_ticker_heartbeat()
            except BaseException as e:
                logger.error(
                    "Cron startup recovery error for profile at %s: %s", home, e, exc_info=True
                )

        consecutive_failures = 0
        next_tick = time.monotonic()
        while not stop_event.is_set():
            ok = False
            _tick_error = None
            _profile_errors: dict[str, str] = {}
            # Worst failure this cycle (fd exhaustion wins); backoff applied once per cycle.
            # See #87644.
            _cycle_exc: BaseException | None = None
            # Enumeration and gating run on the ticker thread; a raising gate callable must
            # fail THIS cycle (logged, no heartbeats, NO ticks), not end the thread (#111010).
            # Publish the list only once the gate has filtered it: a partial assignment would
            # tick the ungated set — the exact stand-down the Desktop gate exists for (#100489).
            cycle_homes: list = []
            try:
                enumerated = [_profile_entry(e) for e in _existing_profile_homes(profile_homes)]
                if profile_gate is not None:
                    enumerated = [(name, home) for name, home in enumerated if profile_gate(name, home)]
                cycle_homes = enumerated
                # Republish the owned set BEFORE any tick: the per-profile yield gate asks
                # "do I own cron for this home?" and a profile added or gated out this cycle
                # must be reflected in that answer, not one cycle late.
                register_ticked_homes([home for _name, home in cycle_homes])
            except BaseException as e:
                logger.error("Cron profile enumeration error: %s", e, exc_info=True)
                _tick_error = f"{type(e).__name__}: {e}"
                consecutive_failures = _note_tick_failure(e, consecutive_failures)
            try:
                if can_dispatch is not None and not can_dispatch():
                    logger.debug("Cron dispatch paused while gateway drains existing work")
                    note_held_profiles(cycle_homes)
                else:
                    _cycle_exc = tick_profiles(cycle_homes, _profile_errors)
                    ok = not _profile_errors
                    if _cycle_exc is not None:
                        consecutive_failures = _note_tick_failure(_cycle_exc, consecutive_failures)
            except BaseException as e:
                logger.error("Cron tick error: %s", e, exc_info=True)
                _tick_error = f"{type(e).__name__}: {e}"
                # EMFILE: reclaim fds + exponential backoff (#87644).
                consecutive_failures = _note_tick_failure(e, consecutive_failures)
            # Completed cycle: each profile's own outcome; aborted cycle: all beats unsuccessful.
            for _, home in cycle_homes:
                with _profile_cron_scope(home):
                    _home_ok = _tick_error is None and str(home) not in _profile_errors
                    _guarded_store_write(
                        record_ticker_heartbeat, "heartbeat", success=_home_ok
                    )
                    if _home_ok:
                        _guarded_store_write(clear_ticker_error, "error clear")
                    elif str(home) in _profile_errors:
                        _guarded_store_write(
                            record_ticker_error,
                            "tick error",
                            _profile_errors[str(home)],
                        )
                    elif _tick_error:
                        _guarded_store_write(
                            record_ticker_error, "tick error", _tick_error
                        )
            if ok:
                consecutive_failures = 0
            wait_for = _backoff_wait_seconds(interval, consecutive_failures)
            next_tick += wait_for
            now = time.monotonic()
            if next_tick < now:
                # Tick overran interval or host was suspended; re-anchor to avoid
                # burst-firing zero-length sleep cycles (#114467).
                next_tick = now + wait_for
            stop_event.wait(max(0.0, next_tick - now))
