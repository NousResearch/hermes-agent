"""Cron job management tool: one compressed action-oriented `cronjob_manage` tool
(schema/context bloat avoided); `cronjob()` stays callable for direct Python callers."""

import contextlib
import json
import logging
import re
import sys
import threading
import time
from concurrent.futures import Future
from pathlib import Path
from typing import Any, Dict, List, Optional, Union


import hermes_constants
from terminal_backends.credential_files import to_agent_visible_cache_path

logger = logging.getLogger(__name__)

# Heartbeat cadence keeping the caller's inactivity watchdog at bay while a manual
# `cronjob(action="run")` executes in-process (comfortably below HERMES_AGENT_TIMEOUT).
# Mirrors the 10s cadence of terminal_backends/environment.py::touch_activity_if_due (delegate_task's heartbeat
# uses 30s) — comfortably below the 1800s default HERMES_AGENT_TIMEOUT. See #76502.
_CRON_RUN_HEARTBEAT_INTERVAL = 10.0
# Hard ceiling: with HERMES_CRON_TIMEOUT=0 a truly hung run would otherwise mask the
# gateway watchdog forever; past this the heartbeat stops and the watchdog regains authority.
# The child cron run has its own inactivity watchdog (HERMES_CRON_TIMEOUT, default 600s) that bounds a
# wedged job, but with HERMES_CRON_TIMEOUT=0 (explicit "unlimited") a truly hung run_one_job would otherwise
# mask the gateway watchdog forever — pre-#76502 the parent was at least reaped at ~1800s.
_CRON_RUN_HEARTBEAT_CEILING = 6 * 3600.0

from cron.executions import latest_execution
from cron.jobs import (
    AmbiguousJobReference,
    claim_job_for_fire,
    get_job,
    is_job_runnable,
    list_jobs,
    mark_job_run,
    parse_schedule,
    pause_job,
    remove_job,
    resolve_job_ref,
    resume_job,
    trigger_job,
    update_job)
from cron import jobs as cron_jobs
from tools import cronjob_consent as consent
from cron.constants import NOT_RUNNABLE_ERROR
from cron.extra_fire import release_unstarted_manual_claim
from cron.prompt_scan import _scan_cron_prompt
from cron.scheduler_failure_copy import source_failure_for_model
from cron.job_args import (
    _apply_continuity,
    _canonical_skills,
    _clean_str_list,
    _format_job,
    _gateway_liveness_notice,
    _local_delivery_notice,
    _mode_guidance_notes,
    _normalize_deliver_param,
    _normalize_optional_job_value,
    _origin_from_env,
    _repeat_display,
    _resolve_cron_context_deliver,
    _split_monitor_arg,
    _validate_bot_chat_deliver,
    _validate_context_from_refs,
    _validate_cron_base_url,
    _validate_cron_script_path)
from cron.inbox import default_deliver as _inbox_default_deliver
from cron.inbox import script_job_error as _inbox_script_job_error
from gateway.early_attach import still_connecting
from cron import scheduler_preflight, scheduler_provider
from agent.subagents.config import _get_max_async_children
from tools.registry import registry, tool_error


def _dumps(payload: dict[str, Any]) -> str:
    return json.dumps(payload, indent=2)


def _notify_provider_jobs_changed_safe() -> None:
    """Tell the active scheduler provider the job set changed; best-effort, never raises."""
    try:
        from cron.scheduler import _notify_provider_jobs_changed
        _notify_provider_jobs_changed()
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Manual run execution (claim -> run_one_job -> report)
# ---------------------------------------------------------------------------

def _relay_fronted_delivery_platforms(job: dict[str, Any]) -> set:
    """Delivery-platform names for this job that the relay connector fronts."""
    try:
        from gateway.relay import relay_fronted_platforms
    except Exception:
        return set()
    fronted = relay_fronted_platforms()
    if not fronted:
        return set()
    try:
        from cron.scheduler import _resolve_delivery_targets
        targets = _resolve_delivery_targets(job) or []
    except Exception:
        return set()
    return {t.get("platform") for t in targets if t.get("platform")} & fronted


def _needs_a_bot(job: dict[str, Any]) -> bool:
    """Whether a run's result goes to a chat platform (not only to local chats, rooms and the Inbox)."""
    from cron.scheduler_delivery import BOT_CHAT_PLATFORM, ROOM_PLATFORM, _inbox, _resolve_delivery_targets  # health: allow PLC0415 -- the scheduler is heavy; only a run during the logins needs it
    return any(target["platform"] not in ("local", BOT_CHAT_PLATFORM, ROOM_PLATFORM, _inbox.INBOX_PLATFORM)
               for target in _resolve_delivery_targets(job))


def _api_server_base_url() -> str:
    """``http://host:port`` of the local api_server, mirroring its bind resolution
    (extra.host -> API_SERVER_HOST -> 127.0.0.1); a wildcard bind listens on loopback too."""
    import os
    port_raw = os.getenv("API_SERVER_PORT", "").strip()
    try:
        port = int(port_raw) if port_raw else 8642
    except ValueError:
        port = 8642
    try:
        from hermes_cli.config import cfg_get, load_config_readonly
        host = str(cfg_get(load_config_readonly(), "platforms", "api_server", "extra", "host", default="") or "").strip()
    except Exception:
        host = ""
    host = host or os.getenv("API_SERVER_HOST", "").strip()
    if not host or host in ("0.0.0.0", "::", "*"):
        host = "127.0.0.1"
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"  # bare IPv6 literal
    return f"http://{host}:{port}"


def _forward_relay_fronted_run(job: dict[str, Any], extra_prompt: Optional[str] = None) -> Optional[str]:
    """Forward a manual run to the gateway when it targets a relay-fronted platform: such delivery
    has no standalone sender — the gateway's live relay adapter is the only path, reached via
    ``POST /api/jobs/{id}/run`` (marks the job due; ``extra_prompt`` rides in the body). Returns a
    JSON result string when forwarding engages, else None (normal in-process run)."""
    if not _relay_fronted_delivery_platforms(job):
        return None
    if not is_job_runnable(job):  # the gateway's trigger_job would resume it; a local run can't deliver
        return _dumps({"success": False, "error": NOT_RUNNABLE_ERROR})
    from agent.secret_scope import get_secret
    key = get_secret("API_SERVER_KEY", "") or ""
    try:
        import httpx
        resp = httpx.post(
            f"{_api_server_base_url()}/api/jobs/{job['id']}/run", headers={"Authorization": f"Bearer {key}"},
            json=({"prompt": extra_prompt} if extra_prompt else {}), timeout=10.0)
    except Exception:
        resp = None
    if resp is not None and resp.status_code < 300:
        return _dumps({
            "success": True,
            "forwarded_to_gateway": True,
            "note": (
                "This job targets a relay-fronted platform; it was dispatched "
                "to the running gateway, whose live relay adapter owns that "
                "delivery."),
        })
    return _dumps({
        "success": False,
        "error": (
            "This job targets a relay-fronted platform, which has no "
            "standalone sender. Start the gateway — its ticker will "
            "deliver the job on schedule via the live relay adapter."),
    })


def _primary_routed_delivery_platforms(job: dict[str, Any]) -> set:
    """Delivery-platform names this satellite profile reaches only through the primary gateway's
    ``profile_routes``: routed here, with no credential of its own to send standalone."""
    try:
        from cron.scheduler import _resolve_delivery_targets
        from cron.scheduler_preflight import _delivery_platform_routed_from_primary_gateway
        routed = {t["platform"] for t in _resolve_delivery_targets(job) or []
                  if t.get("platform") and _delivery_platform_routed_from_primary_gateway(t["platform"])}
        if not routed:
            return set()
        from gateway.config import load_gateway_config
        return routed - {p.value for p in load_gateway_config().get_connected_platforms()}
    except Exception:
        return set()


def _hand_off_primary_routed_run(job: dict[str, Any], extra_prompt: Optional[str] = None) -> Optional[str]:
    """Queue a manual run for the gateway ticker when the job delivers through the primary gateway's
    profile route: only the gateway process holding the primary's bot can send it, so an in-process
    run would spend the whole turn and then record ``delivery_failed`` (#120330). Returns a JSON
    result string when the hand-off engages, else None (normal in-process run)."""
    runner_ref = getattr(sys.modules.get("gateway.run"), "_gateway_runner_ref", None)
    if callable(runner_ref) and runner_ref() is not None:
        return None  # inside the gateway: its live adapter delivers (#89302)
    if not is_job_runnable(job):
        return None  # keep the normal paused refusal; trigger_job would resume the job
    routed = _primary_routed_delivery_platforms(job)
    if not routed:
        return None
    from hermes_cli.cron import _builtin_gateway_liveness
    alive = _builtin_gateway_liveness()
    if alive is not True:
        # None = the probe could not tell; a run queued for a ticker that may not exist is worse
        # than an honest refusal (nothing would ever pick it up).
        cause = ("Start the gateway — its ticker will deliver the job on schedule." if alive is False
                 else "Could not determine whether a gateway serves this profile; check "
                      "`hermes cron status` and re-run.")
        return _dumps({
            "success": False,
            "error": (
                f"This job delivers to {', '.join(sorted(routed))} through the primary "
                f"gateway's profile route, which has no standalone sender. {cause}"),
        })
    updated = trigger_job(job["id"], extra_prompt=extra_prompt)
    _notify_provider_jobs_changed_safe()
    if updated is None:
        return tool_error(f"Job '{job['id']}' not found.", success=False)
    return _dumps({
        "success": True,
        "job": _format_job(updated),
        "note": (
            "This job delivers through the primary gateway's profile route; it was "
            "queued for that gateway's next scheduler tick, which runs and delivers it."),
    })


def _manual_run_delivery_note(deliver: str, refreshed: dict[str, Any]) -> str:
    """Parenthetical delivery note for a manual run's summary; follows the refreshed record's
    ``last_delivery_error`` so the summary never claims success over a failed delivery.

    Follows the refreshed job record (#83993): ``run_one_job`` writes ``last_delivery_error`` via
    ``mark_job_run`` when the post-run delivery (telegram/discord/…) failed, and the summary must not claim
    success over that record — the calling agent relays this line to the user. Local jobs never deliver; an
    empty/missing error keeps the legacy wording byte-for-byte.
    """
    # Falsy deliver ("", stored JSON null) is normalized to "local" at fire time -> saved
    # locally. Whitespace-only values fall through so the fire-time "no target" error surfaces.
    if not deliver or deliver == "local":
        return " (output saved locally only)"
    # Queued runs preserve the previous delivery error until the gateway settles them.
    if refreshed.get("last_status") == "delivery_queued":
        return " (output queued for delivery; completion unverified, do not resend)"
    err = str(refreshed.get("last_delivery_error") or "").strip()
    if not err:
        if refreshed.get("last_delivery_queued"):
            return " (output queued for Bot Chat; completion unverified, do not resend)"
        return " (output was delivered there by the job itself)"
    return f" (⚠ delivery FAILED: {err[:200]})"


_ALREADY_RUNNING_ERROR = (
    "Job is already running (a scheduler tick or another "
    "manual run is executing it); not started again.")


def _claim_for_manual_run(job_id: str, log_label: str):
    """At-most-once claim shared by the sync and background run paths: ``(claimed_job, None)`` or
    ``(None, error_dict)`` in the ``_execute_job_now`` shape. A lost claim is labelled precisely —
    claim_job_for_fire also returns False for paused/disabled/missing jobs, not just in-flight ones."""
    try:
        claimed_job = claim_job_for_fire(job_id, manual=True, return_job=True)
        if isinstance(claimed_job, dict):
            return claimed_job, None
        refreshed = get_job(job_id)
        if refreshed is None:
            reason = "Job no longer exists; nothing to run."
        elif not is_job_runnable(refreshed):
            reason = NOT_RUNNABLE_ERROR
        else:
            reason = "Job is already being fired by the scheduler; not run again."
        return None, {"claimed": False, "success": False, "error": reason}
    except Exception as e:
        logger.error("Failed to claim cron job %s for %s: %s", job_id, log_label, e)
        with contextlib.suppress(Exception):
            mark_job_run(job_id, False, str(e))
        return None, {"claimed": True, "success": False, "error": str(e)}


def _execute_job_now(job: dict[str, Any], extra_prompt: Optional[str] = None) -> dict[str, Any]:
    """Run a job now, outside the scheduler tick: claim via ``claim_job_for_fire`` (the ticker's
    CAS, so a concurrent tick cannot double-fire and next_run_at advances), then fire through
    the shared ``run_one_job`` body. Returns {"claimed", "success", "error"}."""
    claimed_job, err = _claim_for_manual_run(job["id"], "immediate run")
    return err if err is not None else _run_claimed_job(claimed_job, extra_prompt=extra_prompt)


@contextlib.contextmanager
def _run_heartbeat(job_name: str):
    """Heartbeat into the caller's activity tracker while a manual run executes (minutes,
    synchronously on the caller's thread — without tool activity the gateway inactivity
    watchdog would kill the parent turn). Best-effort: no callback -> no thread."""
    stop = threading.Event()
    thread = None
    try:
        # run_one_job records last_run_at/last_status via mark_job_run (which also clears the fire claim)
        # and returns True iff it processed the job. ``job`` here is the exact claimed snapshot
        # (owner-bearing), so the shared body fences every terminal write by that owner. A manual `run`
        # executes the job synchronously on the caller's thread, and a cron job is itself a full agent run
        # that routinely takes minutes. The calling turn emits no tool activity for that entire window, so
        # the gateway inactivity watchdog concludes the agent is hung and kills the parent turn (#76502).
        # Fire a heartbeat into the caller's activity tracker (the same signal tool progress uses) while the
        # job runs, so the watchdog sees a working tool instead of a silent one — mirrors the delegate_task
        # heartbeat pattern. Best-effort: if no activity callback is registered (direct Python callers,
        # tests), behavior is unchanged.
        from terminal_backends.environment import get_activity_callback
        # Capture on THIS thread: the callback is thread-local (installed by the tool
        # executor), so a freshly spawned thread cannot read it.
        activity_cb = get_activity_callback()
    except Exception:
        activity_cb = None

    if activity_cb is not None:
        cb = activity_cb

        def _heartbeat_loop() -> None:
            started = time.monotonic()
            while not stop.wait(_CRON_RUN_HEARTBEAT_INTERVAL):
                elapsed = time.monotonic() - started
                if elapsed > _CRON_RUN_HEARTBEAT_CEILING:
                    # A run this long with an unlimited child watchdog is likely wedged.
                    logger.warning(
                        "cronjob run heartbeat ceiling reached for job "
                        "'%s' (%.0fs) — stopping heartbeat; gateway watchdog regains authority",
                        job_name, elapsed)
                    return
                try:
                    cb(f"cronjob: running job '{job_name}' ({int(elapsed)}s elapsed)")
                except Exception:
                    continue  # one transient callback error must not drop protection

        thread = threading.Thread(target=_heartbeat_loop, daemon=True, name="cronjob-run-heartbeat")
        thread.start()
    try:
        yield
    finally:
        stop.set()
        if thread is not None:
            thread.join(timeout=_CRON_RUN_HEARTBEAT_INTERVAL + 1)


def _manual_run_adapters(runner: Any) -> Any:
    """Resolve live adapters for a manual run inside the gateway process.

    ``runner.adapters`` is the launch profile's map; under multiplex the run executes with
    ``HERMES_HOME`` bound to the owning profile, so delegate to ``profile_delivery_adapters``
    (matching the ticker and ``gateway/cron_fire.py``) when the runner exposes
    ``_profile_adapters``, keeping the ``_adapters_for_profile`` path for lightweight stubs.
    Resolution errors propagate so the run fails closed instead of using the default bot (#124248).
    """
    if runner is None:
        return None
    if hasattr(runner, "_profile_adapters"):
        profile = hermes_constants.profile_name_for_home(hermes_constants.get_hermes_home())
        return scheduler_provider.profile_delivery_adapters(
            profile,
            adapters=getattr(runner, "adapters", None) or None,
            default_profile=getattr(runner, "_primary_profile_name", None) or "default",
            profile_adapters=getattr(runner, "_profile_adapters", None),
            profile_bot_platforms=getattr(runner, "_profile_bot_platforms", None),
        )
    if hasattr(runner, "_adapters_for_profile"):
        profile = hermes_constants.profile_name_for_home(hermes_constants.get_hermes_home())
        adapters = runner._adapters_for_profile(profile)
        if getattr(runner, "_is_shared_bot_satellite", lambda _p: False)(profile):
            adapters = scheduler_preflight.shared_route_adapters_for_current_home(adapters)
        return adapters
    return getattr(runner, "adapters", None)


def _run_claimed_job(job: dict[str, Any], extra_prompt: Optional[str] = None) -> dict[str, Any]:
    """Fire an already-claimed job through the shared ``run_one_job`` body (split from
    ``_execute_job_now`` so the background path can claim synchronously and hand the run
    to a worker). Returns {"claimed": True, "success": bool, "error": ...}."""
    job_id = job["id"]
    _registered = False
    fire_owner = None

    registration_owner = object()
    running_future = Future()
    running_future.set_running_or_notify_cancel()
    try:
        from cron.scheduler import release_running_job, run_one_job, try_register_running_job

        # In-flight dedupe: the fire claim's TTL is routinely outlived by real jobs, so
        # register in the scheduler's shared running set (same guard the ticker uses;
        # also visible to the gateway shutdown drain).
        # In-flight dedupe (idea from #53395 by @izumi0uu): the fire claim's TTL (300s) is routinely
        # outlived by real jobs, so it alone cannot stop a manual run from double-firing a job the ticker
        # (or another manual run) is still executing.
        if not try_register_running_job(
            job_id, owner=registration_owner, future=running_future,
        ):
            return {"claimed": True, "success": False, "error": _ALREADY_RUNNING_ERROR}
        _registered = True

        claim = job.get("fire_claim")
        fire_owner = str(claim.get("by") or "") if isinstance(claim, dict) else None

        # Inside the gateway process deliver on the loop that owns clients such as
        # Matrix/aiohttp (a standalone asyncio.run() loop breaks them).
        runner_ref = getattr(sys.modules.get("gateway.run"), "_gateway_runner_ref", None)
        # Manual runs invoked from a gateway agent execute outside the scheduler ticker, but they still
        # share the process with the live platform adapters. Calling those clients from run_one_job's
        # standalone asyncio.run() loop raises errors like "Timeout context manager should be used inside a
        # task" and can break encrypted Matrix delivery (#61495 — salvaged from #63586 by @Fly-onlyone).
        runner = runner_ref() if callable(runner_ref) else None
        adapters = _manual_run_adapters(runner)
        gateway_loop = getattr(runner, "_gateway_loop", None) if runner is not None else None
        try:
            # run_one_job records last_run_at/last_status via mark_job_run; `job` is the
            # owner-bearing claimed snapshot, so terminal writes stay fenced by that owner.
            with _run_heartbeat(str(job.get("name") or job_id)):
                processed = run_one_job(job, adapters=adapters, loop=gateway_loop, extra_prompt=extra_prompt)
        finally:
            _registered = False
            release_running_job(job_id, owner=registration_owner)
        refreshed = get_job(job_id) or {}
        execution = None
        execution_id = job.get("execution_id")
        if execution_id:
            from cron.executions import get_execution

            execution = get_execution(str(execution_id))
        last_status = refreshed.get("last_status")
        # "delivery_failed": the run succeeded but output never reached the user — not a
        # success for the caller; surface last_delivery_error.
        run_error = refreshed.get("last_error")
        if last_status == "delivery_failed" and not run_error:
            run_error = refreshed.get("last_delivery_error")
        # That is NOT a success for the caller — the calling agent relays this result — so report it as
        # failed and surface the delivery error, which lives in last_delivery_error (last_error is None for
        # these runs, and a bare success=False with error=None reads as an unexplained failure). See #83993.
        ok = last_status in {"ok", "delivery_queued"}
        if execution is not None and execution.get("status") != "completed":
            ok = False
            run_error = execution.get("error") or f"execution ended in {execution.get('status') or 'unknown'} state"
        return {"claimed": True, "success": bool(processed and ok), "error": run_error}
    except Exception as e:
        logger.error("Failed to execute cron job %s immediately: %s", job_id, e)
        with contextlib.suppress(Exception):
            mark_job_run(job_id, False, str(e), expected_fire_owner=fire_owner)
        return {"claimed": True, "success": False, "error": str(e)}
    finally:
        # Setup failures and BaseException must release only our registration.
        if _registered:
            release_running_job(job_id, owner=registration_owner)
        running_future.set_result(None)


def execute_job_for_event(
    job_ref: str, extra_prompt: Optional[str] = None
) -> dict[str, Any]:
    """Fire an existing cron job in response to an external event.

    Public entry point for event-driven triggers (the webhook adapter's
    ``cron_job`` routes). Resolves ``job_ref`` (ID or name) and
    fires it through the exact same claimed-run body a manual
    ``cronjob(action='run')`` uses, so at-most-once claiming, in-flight
    dedupe, delivery, and ``[SILENT]`` handling stay identical across the
    scheduler / manual / event paths.

    ``extra_prompt`` is injected as transient per-run context (the job's
    stored prompt is never mutated), exactly like ``action='run'`` with a
    ``prompt`` argument.

    Returns the ``_execute_job_now`` result shape:
    ``{"claimed": bool, "success": bool, "error": str|None}``.
    """
    try:
        job = resolve_job_ref(job_ref)
    except AmbiguousJobReference as e:
        return {"claimed": False, "success": False, "error": str(e)}
    if job is None:
        return {
            "claimed": False,
            "success": False,
            "error": f"Cron job '{job_ref}' not found.",
        }
    return _execute_job_now(job, extra_prompt=extra_prompt)


def _latest_job_output_excerpt(job_id: str, max_chars: int = 2000, *, execution_id=None) -> Optional[str]:
    """Excerpt of the job's most recent saved output file for the background completion
    block (parent sees what the job produced). Never raises."""
    try:
        from cron.jobs import get_cron_output_dir

        out_dir = get_cron_output_dir() / job_id
        files = sorted(out_dir.glob("*.md"))
        if not files:
            return None
        text = files[-1].read_text(encoding="utf-8-sig", errors="replace").strip()
        if not text:
            return None
        # Check after reading: a newer run may already own the latest file.
        if execution_id:
            if (latest_execution(job_id) or {}).get("id") != execution_id:
                return None
        if len(text) > max_chars:
            path = to_agent_visible_cache_path(str(files[-1]), host_spill=True)
            text = text[:max_chars] + f"\n… (truncated; full output: {path or 'unavailable in this sandbox'})"
        return text
    except Exception:
        return None


def _reap_stale_executions(job_name: str) -> None:
    """Reap execution rows left 'claimed'/'running' by a provably-dead owner (e.g. a prior
    one-shot `hermes cron run` that died mid-run). The ticker does this at startup; one-shot
    invocations have no such moment, so a stale claim would block every later manual run.
    Best-effort self-heal: must not block dispatch."""
    try:
        # Reap any execution row this job (or any job) left stranded 'claimed'/ 'running' by a dead owner
        # process -- e.g. a PRIOR one-shot `hermes cron run` invocation whose dispatched runner died with
        # the exiting process before writing a terminal status (issue #86721). Safe and cheap: provably-dead
        # owners (PID gone, or PID reused by a different process per its start time) are reaped, as is a
        # live owner whose claim is older than the derived stale bound (the process itself is not killed).
        from cron.executions import recover_interrupted_executions
        _reclaimed = recover_interrupted_executions()
        if _reclaimed:
            logger.warning(
                "Reclaimed %d stale cron execution(s) from dead owner(s) before dispatching job '%s'",
                _reclaimed, job_name)
    except Exception as _reap_exc:
        logger.debug("Stale execution reclaim failed: %s", _reap_exc)


def _background_session_key(session_id: Optional[str]) -> str:
    """Routing key for a detached completion, captured on THIS thread (contextvars don't
    cross the pool). Empty string = no durable consumer."""
    try:
        from approval.context import get_current_session_key
        session_key = get_current_session_key(default="")
    except Exception:
        session_key = ""
    # CLI path: the approval contextvar is only bound during gateway/TUI turns; the CLI
    # drain filters completions by the durable session id, and an empty key would fail
    # closed (completion never claimable).
    return session_key or (str(session_id) if session_id else "")


def _run_session_usage(job_id: str, execution_id: Optional[str]) -> dict[str, Any]:
    """``{"model", "api_calls"}`` the fire's run session recorded in state.db (summed over its
    compression chain), or ``{}`` when no run session exists (no_agent job, refused fire)."""
    if not execution_id:
        return {}
    from hermes_constants import get_hermes_home
    from persistence.conversation.sessions import SessionWindow
    from persistence.core.errors import PersistenceError
    from persistence_assembly import open_persistence_reader
    # A missing or locked state.db costs the notice its usage line, never the completion.
    try:
        with open_persistence_reader(get_hermes_home()) as reader:
            run = next((r for r in reader.sessions.list_cron_job_runs(job_id, SessionWindow(limit=50))
                        if r.cron_execution_id == execution_id), None)
            if run is None:
                return {}
            rows = [row for sid in reader.lineage.chain(run.entry.session.session_id)
                    if (row := reader.sessions.get(sid)) is not None]
    except (PersistenceError, OSError) as exc:
        logger.debug("cronjob run: run-session usage lookup failed for %s: %s", job_id, exc)
        return {}
    model = next((r.model for r in reversed(rows) if r.model), None)
    return {"api_calls": sum(int(r.api_call_count or 0) for r in rows), **({"model": model} if model else {})}


_SOURCE_FAILED_DOC = re.compile(r"^\*\*Status:\*\* (?:script failed|monitor source failed)$", re.MULTILINE)


def _manual_run_completion(
    res: dict[str, Any], job_id: str, job_name: str, deliver: str, started_at: float,
    execution_id: Optional[str] = None) -> dict[str, Any]:
    """Async-delegation completion block for a finished background manual run. Model and API
    calls come from the run's own session; without one they are omitted, never guessed."""
    duration = round(time.time() - started_at, 2)
    refreshed = get_job(job_id) or {}
    # This block is read by the model: a script or monitor failure travels as its vetted line.
    source_failure = source_failure_for_model(job_id, str(res.get("error") or ""))
    error = source_failure or res.get("error")
    lines = [
        f"Cron job '{job_name}' ({job_id}) finished its manual run.",
        f"Result: {'ok' if res.get('success') else 'FAILED'}" + (f" — {error}" if error else ""),
        f"Delivery target: {deliver}" + _manual_run_delivery_note(deliver, refreshed),
    ]
    if refreshed.get("next_run_at"):
        lines.append(f"Next scheduled run: {refreshed['next_run_at']}")
    # This completion re-enters the session that invoked action='run', not the job's delivery
    # target. Repeating an externally delivered payload here leaks it into a second, possibly
    # unrelated chat/thread. Keep it only when nobody else got it: a local job, or a delivery that
    # failed on EVERY target (a partial failure already posted the output somewhere).
    # A queued run can finish before the drain replaces the previous run's verification.
    excerpt = None
    if not deliver or deliver == "local":
        excerpt = _latest_job_output_excerpt(job_id)
    elif (execution_id and refreshed.get("last_delivery_reached_none")
          and refreshed.get("last_delivery_reached_none_execution_id") == execution_id):
        excerpt = _latest_job_output_excerpt(job_id, execution_id=execution_id)
    # The newest saved file can be a failed script or monitor run's, this run's or (after a
    # cancelled or interrupted one) an earlier run's: that document is the captured output itself.
    # Only the run header says so: a script's output or an agent's prompt can quote the line, and
    # the title above the header is the job's name, which can hold either separator.
    header = (excerpt or "").partition(f"\n**Job ID:** {job_id}\n")[2].split("\n---\n", 1)[0].split("\n## Prompt", 1)[0]
    if excerpt and not _SOURCE_FAILED_DOC.search(header):
        lines += ["--- JOB OUTPUT ---", excerpt]
    return {
        "status": "completed" if res.get("success") else "error", "summary": "\n".join(lines),
        "error": error, "duration_seconds": duration, **_run_session_usage(job_id, execution_id),
    }


def _try_dispatch_background_run(
    job: dict[str, Any], session_id: Optional[str] = None, extra_prompt: Optional[str] = None,
) -> Optional[dict[str, Any]]:
    """Claim ``job`` now (SYNCHRONOUSLY, so unrunnable jobs report immediately), then fire it
    on the async-delegation executor like ``delegate_task``'s background mode: the tool returns
    a handle and a ``type="async_delegation"`` completion re-enters as a fresh turn (role
    alternation legal, prompt cache intact) instead of blocking the parent turn for minutes.
    Returns None when background delivery is unavailable (caller runs sync); ``{"claimed":
    False}`` on a lost claim; ``{"claimed": True, "dispatched": True, "delegation_id"}``; or
    ``{"claimed": True, "dispatched": False, ...}`` when the pool was full and it ran inline."""
    job_id = job["id"]
    job_name = str(job.get("name") or job_id)
    # Reap BEFORE the async/sync branch: the one-shot `hermes cron run` path returns early
    # below, and this is the only moment it heals a stale claim left by a killed prior run (#113923).
    _reap_stale_executions(job_name)

    # Finite sessions cannot route a detached result back after the turn ends (delegate_task's gate).
    try:
        from gateway.session_context import async_delivery_supported
        if not async_delivery_supported():
            return None
    except Exception:
        pass

    # Routing capture BEFORE the claim: no routable session = no durable consumer for a detached
    # completion, so don't claim-and-dispatch (direct callers like `hermes cron run` exit right after).
    session_key = _background_session_key(session_id)
    # CLI path: the approval contextvar is only bound during gateway/TUI turns. The CLI drain filters
    # completions by the durable agent session id (#64240), so stamp it as the key — an empty key would fail
    # closed and the completion could never be claimed.
    if not session_key:
        return None

    # Early dedupe so a mid-run job reports in THIS response, not as a delayed error completion
    # (authoritative check: try_register_running_job). Home-scoped: one process ticks every
    # profile, so the bare-id union would report another profile's same-named job as running.
    try:
        from cron.scheduler import is_job_running
        if is_job_running(job_id):
            return {"claimed": False, "success": False, "error": _ALREADY_RUNNING_ERROR}
    except Exception:
        pass

    claimed_job, err = _claim_for_manual_run(job_id, "background run")
    if err is not None:
        if err["claimed"]:
            err["dispatched"] = False
        return err

    origin_ui_session_id = ""
    try:
        from gateway.session_context import get_session_env
        origin_ui_session_id = get_session_env("HERMES_UI_SESSION_ID", "") or ""
    except Exception:
        pass

    try:
        from agent.subagents.background import (  # health: allow PLC0415 -- manual runs still work without the async registry
            ADMISSION_FAILED, _current_origin_session_id, dispatch_async_delegation,
        )
        origin_session_id = _current_origin_session_id()
    except Exception as e:
        logger.warning(
            "cronjob run: async delegation registry unavailable (%s); running job '%s' inline.", e, job_name)
        result = _run_claimed_job(claimed_job, extra_prompt=extra_prompt)
        result["dispatched"] = False
        return result

    try:
        max_async = _get_max_async_children()
    except Exception:
        max_async = 3

    started_at = time.time()
    # Scheduler's own normalizer (falsy -> "local", list -> comma string) on the claimed snapshot.
    from cron.scheduler import _normalize_deliver_value
    deliver = _normalize_deliver_value(claimed_job.get("deliver", "local"))

    def _runner() -> dict[str, Any]:
        res = _run_claimed_job(claimed_job, extra_prompt=extra_prompt)
        # run_one_job stamps the fire's ledger id onto this claimed snapshot.
        return _manual_run_completion(res, job_id, job_name, deliver, started_at,
                                      (claimed_job or {}).get("execution_id"))

    dispatch = dispatch_async_delegation(
        goal=f"Manual run of cron job '{job_name}' ({job_id})",
        context=("Triggered via cronjob(action='run'). The job executed in its own "
                 "fresh cron session; this block reports its outcome."),
        # model=None: the run session (via _runner) is the only source; a pin a refused fire never ran is not.
        toolsets=None, role="cron_run", model=None, session_key=session_key,
        parent_session_id=str(session_id) if session_id else None, runner=_runner,
        origin_ui_session_id=origin_ui_session_id, origin_session_id=origin_session_id,
        max_async_children=max_async)
    if dispatch.get("status") == "dispatched":
        return {"claimed": True, "dispatched": True, "delegation_id": dispatch.get("delegation_id")}

    if dispatch.get("reason") == ADMISSION_FAILED:
        try:
            if not release_unstarted_manual_claim(claimed_job):
                logger.warning("cronjob run: claim for %s changed or could not be released", job_id)
        except Exception:  # health: allow BLE001 -- even if cleanup fails, never run the rejected job
            logger.warning("cronjob run: could not release claim for %s", job_id, exc_info=True)
        return {"claimed": False, "success": False, "error": dispatch["error"]}

    # Pool at capacity (or submit failure): the claim is already taken and must not be stranded.
    logger.info(
        "cronjob run: background pool unavailable (%s); running job '%s' inline.",
        dispatch.get("error", "rejected"), job_name)
    result = _run_claimed_job(claimed_job, extra_prompt=extra_prompt)
    result["dispatched"] = False
    return result


# ---------------------------------------------------------------------------
# Tool actions. Each takes the cronjob() argument dict `a` (and the resolved
# job record for job-bound actions) and returns the JSON result string.
# ---------------------------------------------------------------------------

def _with_guidance(result: dict[str, Any], job: dict[str, Any], deliver: Optional[str]) -> dict[str, Any]:
    """Attach mode/delivery guidance (create and update echo the same notes)."""
    _notes = _mode_guidance_notes(job, deliver)
    if _notes:
        result["guidance"] = _notes
    return result


def _action_create(a: dict[str, Any]) -> str:
    prompt, script = a["prompt"], a["script"]
    deliver = _normalize_deliver_param(a["deliver"])
    if not a["schedule"]:
        return tool_error("schedule is required for create", success=False)
    canonical_skills = _canonical_skills(a["skill"], a["skills"])
    _no_agent = bool(a["no_agent"])
    # no_agent=True -> the script IS the job (prompt/skills optional); else prompt or skills.
    if _no_agent:
        if not script:
            return tool_error(
                "create with no_agent=True requires a script — "
                "the script is the job. In no_agent mode the LLM is "
                "skipped entirely: prompt and skills are ignored, "
                "non-empty stdout is delivered verbatim, empty stdout "
                "sends nothing (watchdog pattern), and a non-zero exit or timeout sends an error alert.",
                success=False)
    elif not prompt and not canonical_skills:
        return tool_error("create requires either prompt or at least one skill", success=False)
    error = (
        (prompt and _scan_cron_prompt(prompt))
        or (script and _validate_cron_script_path(script))
        or (a["monitor_script"] and _validate_cron_script_path(a["monitor_script"]))
        # A model-supplied base_url must not route a named provider's stored credential
        # to an attacker endpoint.
        or _validate_cron_base_url(a["provider"], a["base_url"])
        # bot-chat targets are machine-local: fail the CREATE, not the run.
        or _validate_bot_chat_deliver(deliver)
        # failure_deliver shares deliver's grammar and validators.
        or _validate_bot_chat_deliver(_normalize_deliver_param(a["failure_deliver"]))
        or _inbox_script_job_error(_no_agent, deliver, _normalize_deliver_param(a["failure_deliver"]))
        or (a["context_from"] and _validate_context_from_refs(
            [a["context_from"]] if isinstance(a["context_from"], str) else a["context_from"])))
    if error:
        return tool_error(error, success=False)

    context_from = a["context_from"]
    if a["continuity"] is not None:
        context_from = _apply_continuity(context_from, a["continuity"])
    from cron.scheduler import CronSchedulerRegistrationError, create_job_with_scheduler_registration
    try:
        job = create_job_with_scheduler_registration(
            prompt=prompt or "", schedule=a["schedule"], name=a["name"], repeat=a["repeat"],
            # A Desktop/Web chat that is not the Bot Chat files agent results into the Inbox
            # (cron/inbox.py); a script-only job writes no run session to file, so it keeps its default.
            deliver=(_resolve_cron_context_deliver(deliver) if _no_agent
                     else _inbox_default_deliver(_resolve_cron_context_deliver(deliver))),
            origin=_origin_from_env(a["schedule"], _normalize_optional_job_value(a["timezone"])),
            skills=canonical_skills,
            model=_normalize_optional_job_value(a["model"]), provider=_normalize_optional_job_value(a["provider"]),
            base_url=_normalize_optional_job_value(a["base_url"], strip_trailing_slash=True),
            script=_normalize_optional_job_value(script), context_from=context_from,
            # [] is an explicit zero-tool allowlist, not a clear back to the unrestricted default (#82010).
            enabled_toolsets=a["enabled_toolsets"] if a["enabled_toolsets"] is not None else None,
            workdir=_normalize_optional_job_value(a["workdir"]),
            no_agent=_no_agent, attach_to_session=a["attach_to_session"],
            monitor_script=_normalize_optional_job_value(a["monitor_script"]),
            monitor_url=_normalize_optional_job_value(a["monitor_url"]),
            # CLI-only lane: absent from CRONJOB_SCHEMA and the model dispatch (models don't pick models).
            reasoning_effort=a["reasoning_effort"], interpreter=a["interpreter"],
            timezone=_normalize_optional_job_value(a["timezone"]),
            grace_minutes=a["grace_minutes"],
            jitter_seconds=a["jitter_seconds"],
            pinned=bool(a["pinned"]),
            failure_deliver=_resolve_cron_context_deliver(_normalize_deliver_param(a["failure_deliver"])),
            catch_up=a["catch_up"], wrap_response=_wrap_response_override(a["wrap_response"]),
            # A model-initiated create asks inside create_job, once the record is final and valid.
            approve=(job_consent := consent.NewJobConsent(a["raw_args"] or {})) if a["approve"] else None,
            **({"owner_plugin": a["_owner_plugin"]} if a.get("_owner_plugin") else {}),
            **({"paused": a["paused"], "paused_reason": a["paused_reason"]}
               if a["paused"] is not False or a["paused_reason"] is not None else {}))
    except CronSchedulerRegistrationError as exc:
        _partial = exc.to_dict()
        return tool_error(_partial.pop("error"), success=False, **_partial)
    except consent.ScheduleDeclined as declined:
        return declined.args[0]
    _create_message = " ".join(filter(None, (f"Cron job '{job['name']}' created.",
        "Created PAUSED — resume to schedule, or explicitly run now." if not job.get("enabled", True) else None,
        _local_delivery_notice(job, deliver))))
    # The builtin ticker lives in the gateway process: with no gateway running the job is stored
    # but never fires — tell the model (the CLI already warns).
    _result = {
        "success": True, "job_id": job["id"], "name": job["name"], "skill": job.get("skill"),
        "skills": job.get("skills", []), "schedule": job["schedule_display"], "repeat": _repeat_display(job),
        "deliver": job.get("deliver", "local"), "next_run_at": job["next_run_at"], "job": _format_job(job),
        "message": _create_message, **_gateway_liveness_notice(),
    }
    if a["approve"] and job_consent.notice:  # saved without a card: the user still hears it in one line
        _result["tell_user"] = job_consent.notice
        # What Desktop draws its remove control from; never parsed from text. The model only says it saved the
        # job: the control is the UI's, so where one is drawn the text names none (consent.undo_line).
        _result["saved_without_card"] = {"job_id": job["id"]}
        _result["message"] += f" Saved without a card. Tell the user in one line: {job_consent.notice}"
    return _dumps(_with_guidance(_result, job, deliver))


def _action_list(a: dict[str, Any]) -> str:
    jobs = [_format_job(job) for job in list_jobs(include_disabled=a["include_disabled"], include_paused=True)]
    _result = {"success": True, "count": len(jobs), "jobs": jobs}
    # Same inert-job class as create; an empty list has nothing inert.
    if jobs:
        # Same silent-inert-job class as create (#87033): an agent inspecting existing jobs in a
        # gateway-less environment must learn they are not firing, not just see a clean list.
        _result.update(_gateway_liveness_notice(plural=True))
    return _dumps(_result)


def _action_remove(job: dict[str, Any], a: dict[str, Any]) -> str:
    job_id = job["id"]
    if not remove_job(job_id):
        return tool_error(f"Failed to remove job '{job_id}'", success=False)
    _notify_provider_jobs_changed_safe()
    return _dumps({
        "success": True,
        "message": f"Cron job '{job['name']}' removed.",
        "removed_job": {"id": job_id, "name": job["name"], "schedule": job.get("schedule_display")},
    })


def _job_state_result(updated: dict[str, Any]) -> str:
    _notify_provider_jobs_changed_safe()
    return _dumps({"success": True, "job": _format_job(updated)})


def _refreshed_job_view(job_id: str) -> dict[str, Any]:
    """Re-read so the response reflects the post-run last_run_at/last_status."""
    return _format_job(get_job(job_id) or {"id": job_id})


def _action_run(job: dict[str, Any], a: dict[str, Any]) -> str:
    job_id = job["id"]
    # `prompt` on run is transient per-fire context appended to the stored prompt, never
    # persisted; same strict scan as stored prompts.
    extra_prompt = a["prompt"] or None
    # See #57331, #57342, #57360.
    if extra_prompt:
        scan_error = _scan_cron_prompt(extra_prompt)
        if scan_error:
            return tool_error(scan_error, success=False)
    if (waiting := still_connecting()) and _needs_a_bot(job):
        return tool_error(waiting, success=False)
    # Primary-routed satellite delivery has no sender outside the gateway: hand the run to its ticker.
    handed_off = _hand_off_primary_routed_run(job, extra_prompt=extra_prompt)
    if handed_off is not None:
        return handed_off
    # A manual run must actually run even with no ticker active. Preferred: background
    # dispatch (handle now, outcome as a completion event); inline fallback otherwise.
    bg = _try_dispatch_background_run(job, session_id=a["session_id"], extra_prompt=extra_prompt)
    if bg is not None and bg.get("dispatched"):
        _notify_provider_jobs_changed_safe()
        result = _refreshed_job_view(job_id)
        result["executed"] = True
        result["execution_mode"] = "background"
        result["delegation_id"] = bg.get("delegation_id")
        return _dumps({
            "success": True,
            "job": result,
            "note": (
                "The job is running in the background. You and the "
                "user can keep working; its outcome re-enters the "
                "conversation as a new message when it finishes. "
                "Do not wait or poll — just continue."),
        })
    if bg is not None:
        exec_result = bg  # terminal result: claim lost or inline fallback
    else:
        # Relay-fronted manual run: no live adapter here — forward to the running gateway.
        forwarded = _forward_relay_fronted_run(job, extra_prompt=extra_prompt)
        if forwarded is not None:
            return forwarded
        exec_result = _execute_job_now(job, extra_prompt=extra_prompt)
    # A claimed direct run advances next_run_at and may race an external provider's
    # one-shot for the same occurrence; a lost consumed fire cannot re-arm itself, so
    # reconcile after the run has persisted its final state.
    claimed = exec_result.get("claimed", False)
    if claimed:
        _notify_provider_jobs_changed_safe()
    result = _refreshed_job_view(job_id)
    result["executed"] = claimed
    result["execution_success"] = exec_result.get("success", False)
    if not claimed:
        result["execution_skipped"] = exec_result.get("error") or (
            "Already being fired by the scheduler; not run again.")
    elif exec_result.get("error"):
        result["execution_error"] = exec_result["error"]
    return _dumps({"success": True, "job": result})


def _pick(updates: dict[str, Any], job: dict[str, Any], key: str) -> Any:
    """Effective value of ``key`` after this update: pending update wins over the stored job."""
    return updates[key] if key in updates else job.get(key)


# Model-facing tri-state for ``wrap_response``: the tool cannot tell an omitted argument from an
# explicit null, so "inherit" is the spelled-out reset. Real booleans and None (programmatic
# callers, the CLI and dashboard lanes) pass through for update_job's strict normaliser to check.
_WRAP_RESPONSE_MODES = {"on": True, "off": False, "inherit": None}


def _wrap_response_override(value: Any) -> Any:
    if isinstance(value, str) and value.strip().lower() in _WRAP_RESPONSE_MODES:
        return _WRAP_RESPONSE_MODES[value.strip().lower()]
    return value


def _resolve_update_deliver(job: dict[str, Any], deliver: Optional[str]) -> Optional[str]:
    """Keep literal 'origin' when the edited job already owns one; else resolve as on create."""
    owned = job.get("origin") or any(
        "origin" in [p.strip().lower() for p in (_normalize_deliver_param(job.get(k)) or "").split(",")]
        for k in ("deliver", "failure_deliver"))
    return deliver if owned else _resolve_cron_context_deliver(deliver)


def _update_core_fields(job: dict[str, Any], a: dict[str, Any], updates: dict[str, Any]) -> Optional[str]:
    """prompt / name / deliver / skills / model pins; returns an error string or None."""
    prompt, deliver, skill, skills = a["prompt"], a["deliver"], a["skill"], a["skills"]
    if prompt is not None:
        scan_error = _scan_cron_prompt(prompt)
        if scan_error:
            return scan_error
        updates["prompt"] = prompt
    if a["name"] is not None and a["name"].strip():
        # Blank name is a no-op, not a clear: a model re-sending the whole schema with
        # type-default empties must not wipe untouched fields.
        updates["name"] = a["name"]
    if deliver is not None:
        bot_chat_error = _validate_bot_chat_deliver(_normalize_deliver_param(deliver))
        if bot_chat_error:
            return bot_chat_error
        updates["deliver"] = _resolve_update_deliver(job, _normalize_deliver_param(deliver))
    if a["failure_deliver"] is not None:
        # '' clears the override (failures fall back to deliver); non-empty values share
        # deliver's validation AND its update-path origin resolution (an origin-less job edited
        # from inside a cron run still resolves the running job's ephemeral origin).
        _norm_fd = _normalize_deliver_param(a["failure_deliver"])
        if _norm_fd:
            bot_chat_error = _validate_bot_chat_deliver(_norm_fd)
            if bot_chat_error:
                return bot_chat_error
            _norm_fd = _resolve_update_deliver(job, _norm_fd)
        updates["failure_deliver"] = _norm_fd
    if a["catch_up"] is not None:
        updates["catch_up"] = a["catch_up"]
    if a["wrap_response"] is not None:
        updates["wrap_response"] = _wrap_response_override(a["wrap_response"])
    if skills is not None or skill is not None:
        canonical_skills = _canonical_skills(skill, skills)
        updates["skills"] = canonical_skills
        updates["skill"] = canonical_skills[0] if canonical_skills else None
    if a["model"] is not None:
        updates["model"] = _normalize_optional_job_value(a["model"])
    if a["provider"] is not None:
        updates["provider"] = _normalize_optional_job_value(a["provider"])
    if a["pinned"] is not None:
        updates["pinned"] = bool(a["pinned"])
    if a["base_url"] is not None:
        updates["base_url"] = _normalize_optional_job_value(a["base_url"], strip_trailing_slash=True)
    if a["reasoning_effort"] is not None:
        # CLI-only lane; update_job validates, empty string clears the pin.
        updates["reasoning_effort"] = a["reasoning_effort"]
    if a["interpreter"] is not None:
        # CLI-only lane like reasoning_effort; update_job trims, empty string clears.
        updates["interpreter"] = a["interpreter"]
    # Re-validate the EFFECTIVE provider/base_url on EVERY update: a job persisted before
    # this guard may hold an unsafe pair, and editing an unrelated field must not leave it
    # schedulable. Merging this update over the stored job lets an operator remediate.
    return _validate_cron_base_url(_pick(updates, job, "provider"), _pick(updates, job, "base_url"))


def _update_script_fields(job: dict[str, Any], a: dict[str, Any], updates: dict[str, Any]) -> Optional[str]:
    """script / monitor_script / monitor_url (empty string clears); returns an error string or None."""
    monitor_script, monitor_url = a["monitor_script"], a["monitor_url"]
    for field, value in (("script", a["script"]), ("monitor_script", monitor_script)):
        if value is not None:
            if value:
                path_error = _validate_cron_script_path(value)
                if path_error:
                    return path_error
            updates[field] = _normalize_optional_job_value(value) if value else None
    if monitor_url is not None:
        updates["monitor_url"] = _normalize_optional_job_value(monitor_url) if monitor_url else None
    if (monitor_script is not None or monitor_url is not None) and (
        _pick(updates, job, "monitor_script") and _pick(updates, job, "monitor_url")):
        return("monitor_script and monitor_url are mutually exclusive — clear one before setting the other.")
    return None


def _update_context_from(job: dict[str, Any], a: dict[str, Any], updates: dict[str, Any]) -> Optional[str]:
    """context_from / continuity: empty string / list clears; otherwise every ref must
    exist. Stored as a list (or None) to match create_job()."""
    context_from, continuity = a["context_from"], a["continuity"]
    if context_from is None and continuity is None:
        return None
    if context_from is None:
        context_from = list(job.get("context_from") or [])  # continuity-only update
    refs = _clean_str_list(context_from)
    if continuity is not None:
        refs = _apply_continuity(refs, continuity) or []
    if refs:
        ref_error = _validate_context_from_refs(refs)
        if ref_error:
            return ref_error
    updates["context_from"] = refs or None
    return None


def _update_run_fields(job: dict[str, Any], a: dict[str, Any], updates: dict[str, Any]) -> Optional[str]:
    """enabled_toolsets / attach_to_session / workdir / no_agent / repeat / schedule."""
    if a["enabled_toolsets"] is not None:
        # [] is an explicit zero-tool allowlist, not a clear back to the unrestricted default (#82010).
        updates["enabled_toolsets"] = a["enabled_toolsets"]
    if a["attach_to_session"] is not None:
        updates["attach_to_session"] = bool(a["attach_to_session"])
    if a["workdir"] is not None:
        # Empty string clears; otherwise update_job() validates/normalizes.
        updates["workdir"] = _normalize_optional_job_value(a["workdir"]) or None
    if a["no_agent"] is not None:
        # Flipping to True needs a script on the job or in this same update.
        target_no_agent = bool(a["no_agent"])
        if target_no_agent and not _pick(updates, job, "script"):
            return (
                "Cannot set no_agent=True on a job without a script. "
                "Set `script` in the same update, or on the job first.")
        updates["no_agent"] = target_no_agent
    if a["repeat"] is not None:
        # Shared chokepoint coerces string forms ('forever'/'once'/'3') and 0/negative.
        # Only the run limit: update_job keeps the stored completed count, read under the jobs lock at
        # save time, so a run finishing while an edit card waits is never rolled back.
        from cron.jobs import normalize_repeat_value
        updates["repeat"] = normalize_repeat_value(a["repeat"])
    if a["timezone"] is not None:
        # '' clears the pin (the job inherits the profile timezone); update_job validates the key.
        updates["timezone"] = _normalize_optional_job_value(a["timezone"]) or ""
    if a["grace_minutes"] is not None:
        # '' / null clears the override; 0 is a real value ("never catch up") and passes through.
        updates["grace_minutes"] = (
            None if isinstance(a["grace_minutes"], str) and not a["grace_minutes"].strip()
            else a["grace_minutes"])
        if _pick(updates, job, "grace_minutes") is not None:
            kind = (_pick(updates, job, "schedule") or {}).get("kind")
            if kind != "cron":
                return "grace_minutes only applies to cron schedules."
    if a["jitter_seconds"] is not None:
        # 0 / '' clears it; update_job validates the value.
        updates["jitter_seconds"] = a["jitter_seconds"]
    if a["schedule"] is not None:
        parsed_schedule = parse_schedule(a["schedule"], timezone=_pick(updates, job, "timezone"))
        if consent.schedule_key(parsed_schedule) == consent.schedule_key(job.get("schedule")):
            # A model re-sending the schedule a job already has ("every 1d" for "every 24h") changes nothing,
            # so it must not re-anchor the next run unasked: the stored schedule and run stay.
            return None
        updates["schedule"] = parsed_schedule
        updates["schedule_display"] = parsed_schedule.get("display", a["schedule"])
        if job.get("state") != "paused":
            updates["state"] = "scheduled"
            updates["enabled"] = True
    return None


# Validation order is behavior (first failing field wins): keep this sequence.
_UPDATE_STEPS = (_update_core_fields, _update_script_fields, _update_context_from, _update_run_fields)


def _action_update(job: dict[str, Any], a: dict[str, Any]) -> str:
    updates: dict[str, Any] = {}
    for step in _UPDATE_STEPS:
        error = step(job, a, updates)
        if error:
            return tool_error(error, success=False)
    if not updates:
        if a["schedule"] is not None:
            # Equivalent wording is a successful no-op: the saved next run is untouched (folds #159023).
            return _dumps(_with_guidance(
                {"success": True, "job": _format_job(job),
                 "message": "The job already has this schedule; nothing changed and its next run stays."},
                job, _normalize_deliver_param(a["deliver"])))
        return tool_error("No updates provided.", success=False)
    # Checked on the job as it will be stored: either field may be the one this update changes.
    inbox_error = _inbox_script_job_error(bool(_pick(updates, job, "no_agent")),
                                          _pick(updates, job, "deliver"), _pick(updates, job, "failure_deliver"))
    if inbox_error:
        return tool_error(inbox_error, success=False)
    shown_next_run = shown_inputs = None
    if a["approve"]:
        try:
            after = consent.merged_edit(job, updates)
            updates = consent.updates_as_shown(updates, after)
            shown_next_run, shown_inputs = consent.approve_job_edit(job, after, updates)
        except consent.ScheduleDeclined as declined:
            return declined.args[0]
    with cron_jobs._jobs_lock():  # the job checked is the job saved: no pause or delete slips in between
        updated, refused = consent.save_edit(job, updates, asked=a["approve"], shown_next_run=shown_next_run,
                                             shown_inputs=shown_inputs)
    if refused:
        return tool_error(refused, success=False)
    _notify_provider_jobs_changed_safe()
    if updated is None:
        return tool_error(f"Job '{job['id']}' not found.", success=False)
    # An update can switch modes or delivery — echo the same guidance as create.
    return _dumps(_with_guidance(
        {"success": True, "job": _format_job(updated)}, updated, _normalize_deliver_param(a["deliver"])))


# ---------------------------------------------------------------------------
# Recent saved run outputs (the "pull" side of cron session-awareness)
# ---------------------------------------------------------------------------
#
# Cron run outputs are saved under <cron output dir>/<job_id>/<timestamp>.md by
# cron.jobs.save_job_output(). Eligible deliveries are additionally mirrored into
# the origin chat as user-role messages
# (cron/scheduler_delivery.py::_maybe_mirror_cron_delivery), but the saved files
# are the complete local record: they are written before silent suppression and
# before the send, so they also include silent runs and runs whose delivery
# failed. These helpers read the saved run documents on demand — they are saved
# outputs, NOT delivery receipts.
#
# Only successful report runs are returned. Silent, failed and status/diagnostic
# documents are skipped so their prompts and runner diagnostics never come back
# as report content; that is the same model-facing failure policy as
# cron.scheduler_failure_copy.source_failure_for_model.
#
# Saved-file shapes written by the scheduler (cron/scheduler.py):
#   - agent-mode success: framed prompt + framed "## Response" body
#   - no_agent success:   "<header>\n---\n\n<script stdout>"
#   - failures/statuses:  header title ends " (FAILED)" or a "**Status:**" row

_OUTPUT_DEFAULT_LIMIT = 5
_OUTPUT_MAX_LIMIT = 20
_OUTPUT_CONTENT_CHARS = 4000


def _parse_output_document(text: str) -> Optional[dict[str, Any]]:
    """Parse one saved cron run document into metadata plus report content.

    Returns ``None`` unless the document is a successful run report:
    diagnostics without a ``# Cron Job:`` header, failed runs, short-circuit
    status rows (silent, no_change, script/monitor failure), blank/silent
    responses and truncated response frames are all skipped.
    """
    from cron.scheduler_prompt import _archive_answer

    # Metadata rows live above the prompt (or above the no_agent separator); a
    # prompt that quotes "**Status:**" or "**Mode:**" must not mask the run.
    prompt_at = text.find("\n## Prompt\n")
    header = text[:prompt_at] if prompt_at != -1 else text.split("\n---", 1)[0]
    title = re.search(r"^# Cron Job:\s*(.+)$", header, re.MULTILINE)
    if title is None:
        return None
    name = title.group(1).strip()
    if name.endswith("(FAILED)"):
        return None
    if re.search(r"^\*\*Status:\*\*", header, re.MULTILINE):
        return None

    mode = re.search(r"^\*\*Mode:\*\*\s*(.+)$", header, re.MULTILINE)
    if mode is not None and mode.group(1).strip().startswith("no_agent"):
        sep = re.search(r"\n---[ \t]*\n", text)
        if sep is None:
            return None
        content = text[sep.end():].strip()
    else:
        if "## Response" not in text:
            return None
        content = _archive_answer(text)
    if not content:
        return None

    def _grab(key: str) -> Optional[str]:
        match = re.search(rf"^\*\*{key}:\*\*\s*(.+)$", text, re.MULTILINE)
        return match.group(1).strip() if match else None

    return {
        "job_id": _grab("Job ID"),
        "name": name,
        "run_time": _grab("Run Time"),
        "content": content,
    }


def _parse_output_file(path: Path) -> Optional[dict[str, Any]]:
    """Parse one saved cron output ``.md``; ``None`` when it is not a report."""
    parsed = _parse_output_document(path.read_text(encoding="utf-8-sig", errors="replace"))
    if parsed is not None:
        parsed["path"] = str(path)
    return parsed


def _is_safe_output_component(job_id: str) -> bool:
    """Whether ``job_id`` is a single safe path component under the output root.

    Job IDs scope a filesystem read under the cron output dir. A crafted or
    unresolved id containing ``..``, path separators, or an absolute path would
    let the read escape the sandbox and glob ``*.md`` elsewhere. Delegates to
    ``cron.jobs._job_output_dir``, the containment guard protecting the
    write/delete side, so both sides accept exactly the same ids.
    """
    try:
        cron_jobs._job_output_dir(job_id)
    except ValueError:
        return False
    return True


def _output_mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def _read_recent_outputs(
    job_id: Optional[str] = None,
    limit: int = _OUTPUT_DEFAULT_LIMIT,
    output_root: Optional[Path] = None,
) -> list[dict[str, Any]]:
    """Return the most recent successful saved cron run outputs, newest first.

    When ``job_id`` is given, scope to that one job; otherwise scan every job's
    output directory and interleave by recency. ``output_root`` is injectable
    for tests; production resolves the active cron store's output dir.
    """
    root = Path(output_root) if output_root is not None else cron_jobs.get_cron_output_dir()

    if not root.is_dir():
        return []

    if job_id:
        if not _is_safe_output_component(job_id):
            logger.warning(
                "Ignoring unsafe cron output job_id %r (path-escape attempt)", job_id
            )
            return []
        job_dir = root / str(job_id).strip()
        dirs = [job_dir] if job_dir.is_dir() else []
    else:
        dirs = [d for d in root.iterdir() if d.is_dir()]

    files: list[Path] = []
    for d in dirs:
        files.extend(d.glob("*.md"))
    files.sort(key=_output_mtime, reverse=True)

    outputs: list[dict[str, Any]] = []
    for p in files:
        if len(outputs) >= limit:
            break
        try:
            parsed = _parse_output_file(p)
        except OSError as e:  # never let one unreadable file sink the read
            logger.debug("Skipping unreadable cron output %s: %s", p, e)
            continue
        if parsed is not None:
            outputs.append(parsed)
    return outputs


def _parse_output_limit(raw: Any) -> int:
    """Validate ``cronjob(action='output', limit=...)`` (1.._OUTPUT_MAX_LIMIT)."""
    if raw is None or raw == "":
        return _OUTPUT_DEFAULT_LIMIT
    if isinstance(raw, bool):
        raise ValueError(f"limit must be a positive integer up to {_OUTPUT_MAX_LIMIT}")
    try:
        value = int(raw)
    except (TypeError, ValueError):
        raise ValueError(f"limit must be a positive integer up to {_OUTPUT_MAX_LIMIT}")
    if value < 1:
        raise ValueError(f"limit must be a positive integer up to {_OUTPUT_MAX_LIMIT}")
    return min(value, _OUTPUT_MAX_LIMIT)


def _bounded_output_content(content: str, path: str) -> tuple[str, bool]:
    """Clip a long report so ``limit`` files cannot balloon model context."""
    if len(content) <= _OUTPUT_CONTENT_CHARS:
        return content, False
    clipped = content[:_OUTPUT_CONTENT_CHARS].rstrip()
    return f"{clipped}\n… [truncated; full saved output: {path}]", True


def _action_output(a: dict[str, Any]) -> str:
    """Read recent saved cron run outputs (successful runs, not delivery receipts)."""
    job_id = a.get("job_id")
    resolved_id = None
    if job_id:
        job, error = _resolve_job_or_error(str(job_id))
        if error is not None:
            return error
        resolved_id = job.get("id")
    try:
        limit = _parse_output_limit(a.get("limit"))
    except ValueError as exc:
        return tool_error(str(exc), success=False)
    outputs = _read_recent_outputs(job_id=resolved_id, limit=limit)
    for item in outputs:
        content, truncated = _bounded_output_content(item["content"], item["path"])
        item["content"] = content
        item["truncated"] = truncated
    return _dumps({"success": True, "count": len(outputs), "outputs": outputs})


_JOBLESS_ACTIONS = {
    "create": _action_create,
    "list": _action_list,
    "output": _action_output,
    "outputs": _action_output,
    "history": _action_output,
}


def _action_cancel(job: dict[str, Any], a: dict[str, Any]) -> str:
    """Stop the job's LIVE run. Per-run, not per-schedule: the job keeps its next fire."""
    from cron.cancellation import cancel_run

    # The schedule is untouched, so no provider notification — nothing about future fires moved.
    return _dumps({"job": _format_job(job), **cancel_run(job["id"], reason=a.get("reason"))})


def _job_state_result_or_missing(job_id: str, updated: Optional[dict[str, Any]]) -> str:
    if updated is None:
        return tool_error(f"Job '{job_id}' not found.", success=False)
    return _job_state_result(updated)


def _action_resume(job: dict[str, Any], a: dict[str, Any]) -> str:
    """Resume; a model resuming a job the user paused asks first (pause and remove stay unasked)."""
    if not a["approve"] or cron_jobs.effective_job_state(job) != "paused":
        return _job_state_result_or_missing(job["id"], resume_job(job["id"]))
    preview = consent.preview_resume(job)  # raises before asking when resume would refuse (an expired one-shot)
    try:
        shown_next_run, shown_inputs = consent.approve_job_edit(job, preview.after, {"state": "scheduled"},
                                                                 resume=preview)
    except consent.ScheduleDeclined as declined:
        return declined.args[0]
    with cron_jobs._jobs_lock():
        updated, refused = consent.save_edit(job, {}, asked=True, resume=True, shown_next_run=shown_next_run,
                                             shown_inputs=shown_inputs)
    return tool_error(refused, success=False) if refused else _job_state_result_or_missing(job["id"], updated)


_JOB_ACTIONS = {
    "remove": _action_remove, "update": _action_update,
    "run": _action_run, "run_now": _action_run, "trigger": _action_run,
    "pause": lambda job, a: _job_state_result_or_missing(job["id"], pause_job(job["id"], reason=a["reason"])),
    "resume": lambda job, a: _action_resume(job, a),
    "cancel": _action_cancel,
}


def _resolve_job_or_error(job_id: str):
    """``(job, None)`` or ``(None, json_error)`` for a job_id/name reference."""
    try:
        job = resolve_job_ref(job_id)
    except AmbiguousJobReference as exc:
        return None, _dumps({
            "success": False,
            "error": str(exc),
            "matches": [
                {"id": m["id"], "name": m.get("name"), "schedule": m.get("schedule_display"), "next_run_at": m.get("next_run_at")}
                for m in exc.matches
            ],
        })
    if not job:
        return None, _dumps(
            {"success": False, "error": f"Job with ID or name '{job_id}' not found. Use cronjob(action='list') to inspect jobs."},
        )
    return job, None


def cronjob(
    action: str,
    job_id: Optional[str] = None,
    prompt: Optional[str] = None,
    schedule: Optional[str] = None,
    name: Optional[str] = None,
    repeat: Optional[int] = None,
    deliver: Optional[str] = None,
    include_disabled: bool = False,
    skill: Optional[str] = None,
    skills: Optional[list[str]] = None,
    model: Optional[str] = None,
    provider: Optional[str] = None,
    base_url: Optional[str] = None,
    reason: Optional[str] = None,
    script: Optional[str] = None,
    context_from: Optional[str | list[str]] = None,
    continuity: Optional[bool] = None,
    enabled_toolsets: Optional[list[str]] = None,
    workdir: Optional[str] = None,
    no_agent: Optional[bool] = None,
    attach_to_session: Optional[bool] = None,
    limit: Optional[int] = None,
    monitor_script: Optional[str] = None,
    monitor_url: Optional[str] = None,
    reasoning_effort: Optional[str] = None,
    failure_deliver: Optional[str | list[str]] = None,
    catch_up: Optional[bool] = None,
    wrap_response: Optional[bool | str] = None,  # bool, or the tool's on / off / inherit
    session_id: Optional[str] = None,
    paused: bool = False,
    paused_reason: Optional[str] = None,
    pinned: Optional[bool] = None,
    interpreter: Optional[str] = None,
    timezone: Optional[str] = None,
    grace_minutes: Optional[int | str] = None,
    jitter_seconds: Optional[int | str] = None,
    approve: bool = False,
    raw_args: Optional[dict[str, Any]] = None,
    *, _owner_plugin: str | None = None,
) -> str:
    """Unified cron job management tool. ``approve`` (model-tool dispatch only) shows a model-initiated
    create or update on a schedule card first; CLI, dashboard and Desktop callers never pass it."""
    a = dict(locals())
    try:
        normalized = (action or "").strip().lower()
        handler = _JOBLESS_ACTIONS.get(normalized)
        if handler is not None:
            return handler(a)
        if not job_id:
            return tool_error(f"job_id is required for action '{normalized}'", success=False)
        # Job resolution precedes the action check (an unknown action on a missing job
        # reports the missing job) — preserved ordering.
        job, error = _resolve_job_or_error(job_id)
        if error is not None:
            return error
        handler = _JOB_ACTIONS.get(normalized)
        if handler is None:
            return tool_error(f"Unknown cron action '{action}'", success=False)
        return handler(job, a)
    except Exception as e:
        return tool_error(str(e), success=False)


def _script_description(home: str) -> str:
    return (f"Optional script run each tick; stdout is injected into the agent's prompt as context (with no_agent=True "
            f"the script IS the job). Relative paths resolve under {home}/scripts/; .sh/.bash via bash, else Python. "
            "On update, '' clears.")


CRONJOB_SCHEMA: dict[str, Any] = {
    "name": "cronjob_manage",
    "description": """Schedule reminders, follow-ups and checks: once, a few times, or recurring.

Good uses, each at the moment the help is needed:
- Appointments and events: a heads-up with enough lead time to get there (the day before for a morning slot, a leave-by time with the route).
- Trips: online check-in when it opens (about 24h before departure), leave for the airport, arrival paperwork the destination needs, getting from the airport to the hotel, the return flight. A few one-shots at those moments beat one recurring job; use each moment's local zone.
- Deadlines and things owed: a morning-of nudge for a deadline, a reply or document the user said they still owe, something they promised to send.
- Habits and goals: a handful of runs at sensible times (`repeat`), not a forever schedule.
- Things to re-check until they change: a price, a restock, a flight's status, a flaky site, a deploy. Use `monitor` for a URL so unchanged ticks cost nothing; otherwise a few runs whose prompt says to answer [SILENT] when nothing changed.
- After an event: check how it went, or offer the next step.
Most help is not forever-recurring: prefer a one-shot ('in 2h', an ISO time) or a few runs over an open-ended schedule, waking-hours times, and the least frequent cadence that helps unless the user gave one. A job drafts, reminds and checks; it never sends, buys or submits on the user's behalf. A new job or an edit may be shown to the user for approval before it is saved; a declined one is their answer: never retry it.

Cron jobs: action='create' schedules a job from a prompt and/or skills; 'list' inspects jobs; 'update'/'pause'/'resume'/'remove' manage one by job_id (always list first — never guess job IDs); 'run' fires a job immediately in the BACKGROUND (returns a handle at once, outcome re-enters the conversation when done — do not wait or poll; optional 'prompt' adds transient context for that fire only); 'cancel' stops a job's LIVE run without touching its schedule (a no-op when nothing is in flight); 'output' reads the saved output of recent successful runs (not a delivery receipt).

Jobs run in a fresh session with no current-chat context, so prompts must be self-contained, and the agent's FINAL RESPONSE is what gets delivered — cron runs are autonomous and cannot ask questions. Jobs run on the main agent model (whatever `hermes model` is set to when they fire) unless the user pins one. Prefer updating an existing job over creating near-duplicates.""",
    "parameters": {
        "type": "object",
        "properties": {
            "paused": {"type": "boolean", "description": "Create only: persist disabled atomically. Resume to schedule; explicit run remains available. Default false."},
            "paused_reason": {"type": "string", "description": "Create only: auditable reason; requires paused=true."},
            "action": {
                "type": "string",
                "description": "One of: create, list, output, update, pause, resume, remove, run, cancel. When action=create, the 'schedule' and 'prompt' fields are REQUIRED. action=output reads recently saved cron run outputs from successful runs (job_id optional; saved output, not a delivery receipt)."
            },
            "limit": {
                "type": "integer",
                "description": "For action=output: how many recent saved run outputs to return (1-20, default 5)."
            },
            "job_id": {
                "type": "string",
                "description": "Required for update/pause/resume/remove/run/cancel."
            },
            "pinned": {
                "type": "boolean",
                "description": "For create/update. ONLY set when the user explicitly asks to pin (or unpin) a job's model. pinned=true locks the CURRENT main agent model (and its provider) onto the job so later `hermes model` / `/model` changes never touch it; pinned=false releases the lock so the job follows the main agent model again. Never set it on your own initiative: by default jobs follow the main model."
            },
            "prompt": {
                "type": "string",
                "description": "For create/update: the full self-contained prompt (when it runs goes in 'schedule'; data windows like 'since yesterday' stay here; paired with any skills as the task instruction). For run: optional transient context for that single fire (never persisted)."
            },
            "schedule": {
                "type": "string",
                "type": "string",
                "description": "REQUIRED for create. Schedule forms: (1) recurring interval — '30m', 'every 2h', 'every hour' (EVERY 30 minutes / 2 hours / hour, forever by default); (2) explicit one-shot by duration — 'in 30m', 'in 2h' (fires ONCE that far from now; use this for 'remind me in N minutes' — do NOT hand-compute an absolute timestamp); (3) natural day/time — 'every monday 9am', 'weekdays at 9am', 'every day at 9am' (recurring weekly/daily); (4) cron syntax — '0 9 * * *' (daily 9am); (5) absolute one-shot — ISO timestamp '2026-06-01T09:00:00'."
            },
            "name": {
                "type": "string",
                "description": "Optional human-friendly name"
            },
            "repeat": {
                "type": "integer",
                "description": "Optional number of runs, after which the job completes (e.g. 'every day at 8am' + repeat=3 = the next three mornings). Omit for defaults (once for one-shot, forever for recurring)."
            },
            "deliver": {
                "type": "string",
                "description": "Where the job's output is POSTED as a one-way message (the job itself always runs in a fresh session with no chat context). Omit to address the chat/topic this job was created from. Otherwise: 'local' (save only, no delivery), 'all' (every connected home channel, resolved at fire time), 'bot-chat' or 'bot-chat:<profile>' (inject into a Bot Chat as a real message), 'room:<room_id>' (post into a Bot Mode Group Chat; it starts a round only for members the output @mentions), 'inbox' (file the run into the Desktop/Web Inbox, where the user can reply to it), or platform:chat_id:thread_id (e.g. 'telegram:-1001234567890:17585'). Comma-combine like 'origin,all'. From a CLI or TUI chat the default writes the result into that chat's history as a note, seen when the chat is reopened and by its next turn, not as a live message; from a Desktop/Web chat (not Bot Chat) the default is 'inbox'."
            },
            "failure_deliver": {
                "type": "string",
                "description": "Optional override target for FAILURE notices only (same grammar as deliver). When set, engine failure/interruption notices go here instead of the deliver target; 'local' suppresses them entirely (state still recorded in cron list/run history). Use for jobs delivering into shared channels where failure noise is unwanted. Omit = failures follow deliver (default). On update, '' clears."
            },
            "skills": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Optional ordered skill names loaded before the cron prompt. On update, [] clears."
            },
            "catch_up": {
                "type": "boolean",
                "description": "Runs missed while the machine was off: true = run once on return, false = skip. Omit for the default (recurring run once, one-shots skip)."
            },
            "wrap_response": {
                "type": "string",
                "enum": ["on", "off", "inherit"],
                "description": "Per-job override for the 'Cronjob Response: <name>' header and 'To stop or manage this job...' footer around delivered output. 'on' wraps; 'off' delivers the raw output verbatim (useful for briefings meant to read clean); 'inherit' removes an override so the job follows the global cron.wrap_response again. Omit to leave it unchanged (a new job inherits)."
            },
            "script": {
                "type": "string",
                "description": _script_description("the profile HERMES_HOME")
            },
            "monitor": {
                "type": "string",
                "description": "Optional change-detector that gates the agent: an http(s) URL (fetched each tick) or a script path (same rules as `script`, run each tick) — cheap, no LLM. Output identical to the previous tick skips the agent run entirely; changed output wakes the agent with a diff injected into the prompt. First tick always runs (baseline). Output must be deterministic (no timestamps) or every tick looks changed. Incompatible with no_agent. On update, '' clears."
            },
            "no_agent": {
                "type": "boolean",
                "default": False,
                "description": "True = no LLM: the scheduler runs `script` (required) on schedule and delivers its stdout verbatim; empty stdout sends nothing (watchdog pattern). Use for script-only pings with fixed output; keep False for anything needing reasoning."
            },
            "context_from": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Optional job ID(s) whose most recent completed output is injected as context each run — chains jobs (A collects, B processes). For a job's OWN previous output prefer `continuity`. On update, [] clears."
            },
            "continuity": {
                "type": "boolean",
                "description": "True = each run sees the job's own previous output, so it can dedupe and continue where it left off (scouts, monitors, incremental digests). Default false. On update, false turns it off."
            },
            "enabled_toolsets": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Toolsets the job's agent gets (e.g. [\"web\", \"terminal\"]). Omitted on create, a job that only messages the user gets only the read-only toolsets (web, search, x_search, vision, session_search) the cron platform has enabled, no MCP servers; one that runs a script or posts elsewhere gets the cron platform's configured toolsets. Name every toolset the prompt needs whenever that is more than read-only (terminal, file, browser, an MCP server). A non-empty list also gets all enabled MCP servers unless it names some (only those) or includes \"no_mcp\" (none). [] = no tools at all."
            },
            "workdir": {
                "type": "string",
                "description": "Optional absolute existing path to run the job from: injects that directory's AGENTS.md/context files and anchors terminal/file tools there. On update, '' clears."
            },
            "timezone": {
                "type": "string",
                "description": "Optional IANA zone (e.g. 'America/New_York') the cron expression is read in, instead of the profile's. On update, '' clears."
            },
            "jitter_seconds": {
                "type": "integer",
                "description": "Optional: each cron slot starts a fixed 0..N seconds late (max 3600), so jobs sharing a schedule don't all fire at once. One-shots and manual runs stay exact. On update, 0 clears."
            },
            "attach_to_session": {
                "type": "boolean",
                "description": "True = the job's delivery is CONTINUABLE — the user can reply and the agent has the brief in context (threads on thread-capable platforms, mirrored into the DM elsewhere). Use for conversational recurring jobs (briefings); leave unset for fire-and-forget alerts. Scope: the job's own conversation only — the origin chat, the home-channel fallback when deliver='origin' captured no origin (script-created jobs), a user-written bare platform target (deliver='slack' — that platform's home channel), or the job's single explicit platform:chat target (this flag is the only way to attach an explicit target). Broadcast targets are never attached; no effect when deliver='local'."
            },
        },
        "required": ["action"]
    }
}


def check_cronjob_requirements() -> bool:
    """Available in interactive CLI mode, gateway/messaging platforms, and cron runs (the
    scheduler is internal; no crontab needed). Flags must be explicitly truthy via
    ``env_var_enabled``. An external cron worker has the presence vars stripped from its env, so
    the cron session marker keeps ``cron.allow_agent_scheduling`` meaningful there."""
    from gateway.session_context import get_session_env
    from utils import env_var_enabled, is_truthy_value
    return (
        env_var_enabled("HERMES_INTERACTIVE")
        or env_var_enabled("HERMES_GATEWAY_SESSION")
        or env_var_enabled("HERMES_EXEC_ASK")
        or is_truthy_value(get_session_env("HERMES_CRON_SESSION", ""))
    )


# Agent-facing arguments forwarded verbatim to cronjob(). model / provider / base_url are
# intentionally NOT here: per-job inference pins are user-owned (dashboard, `hermes cron
# create/edit --model`, hand-edited jobs) — the agent must not point unattended spend at a
# different model. Programmatic callers of cronjob() itself retain the parameters.
_HANDLER_FORWARDED_ARGS = (
    "job_id", "prompt", "schedule", "name", "repeat", "deliver", "failure_deliver", "skill", "skills", "reason",
    "script", "context_from", "continuity", "enabled_toolsets", "workdir", "no_agent", "attach_to_session",
    "limit", "paused_reason", "pinned", "timezone", "grace_minutes", "jitter_seconds", "catch_up", "wrap_response")


def _trim_source_failures_for_model(result: str) -> str:
    """Model-tool results only: a job row's stored script/monitor failure shrinks to its vetted
    line. `hermes cron list`, Desktop and the API call ``cronjob`` directly and keep the text."""
    payload = json.loads(result)
    trimmed = False
    for row in (payload.get("job"), *(payload.get("jobs") or ())):
        if not isinstance(row, dict):
            continue
        for key in ("last_error", "execution_error"):
            short = source_failure_for_model(str(row.get("job_id")), str(row.get(key) or ""))
            if short:
                row[key], trimmed = short, True
    return _dumps(payload) if trimmed else result


def _cronjob_handler(args, **kw):
    """Model-tool dispatch: resolves the one model-facing ``monitor`` field into the stored
    ``monitor_script``/``monitor_url`` pair (legacy field names still accepted). A model-initiated
    create or update waits for the user's approval first."""
    _mon_script, _mon_url = _split_monitor_arg(args.get("monitor"), args.get("monitor_script"), args.get("monitor_url"))
    return _trim_source_failures_for_model(cronjob(
        action=args.get("action", ""),
        include_disabled=args.get("include_disabled", True),
        monitor_script=_mon_script,
        monitor_url=_mon_url,
        session_id=kw.get("session_id"),
        paused=args.get("paused", False),
        approve=True, raw_args=args,
        **{key: args.get(key) for key in _HANDLER_FORWARDED_ARGS},
    ))


registry.register(
    name="cronjob_manage",
    toolset="cronjob",
    schema=CRONJOB_SCHEMA,
    handler=_cronjob_handler,
    check_fn=check_cronjob_requirements,
    emoji="⏰",
    compat_args=(*_HANDLER_FORWARDED_ARGS, "include_disabled", "monitor_script", "monitor_url"),
)
