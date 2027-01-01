"""Cron dashboard routes.

The ``*_sync`` workers, profile resolution and the threadpool wrapper
(``_run_cron_dashboard_io``) live in web_server_cron and are reached through the
late-binding seam so ``monkeypatch.setattr(web_server_cron, ...)`` keeps working.
"""

import asyncio
import functools
import hashlib
import json
import math
import re
import threading
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import UUID

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import JSONResponse

from hermes_cli.web_deps import late
from hermes_cli.isolated_scope import scope_to_launch_profile
from hermes_cli.web_server_cron import (
    _create_cron_job_sync, _cron_optional_text, _cron_string_list, _keep_zero_tool_allowlist, _mutate_cron_for_profile, _normalize_dashboard_cron_script, _raise_if_cron_registration_error, _run_cron_dashboard_io, _validate_dashboard_cron_context_from, _validate_dashboard_cron_effective_job, _validate_dashboard_cron_inbox, _validate_dashboard_cron_security,
)
from hermes_cli.web_server_sessions import drop_dead_turn_clock
from hermes_cli.web_models import AutomationBlueprintInstantiate, CronJobCreate, CronJobUpdate
from hermes_cli.web_routers._common import log as _log
from hermes_time import get_timezone as _get_timezone
from persistence.authority.bindings import legacy_cron_run_job
from persistence.conversation.sessions import SessionWindow
from hermes_constants import (
    get_hermes_home as _get_hermes_home,
    reset_hermes_home_override as _reset_hermes_home_override,
    set_hermes_home_override as _set_hermes_home_override,
)

router = APIRouter()

_find_cron_job_profile = late("_find_cron_job_profile", "hermes_cli.web_server_cron")
_fire_cron_job_for_profile = late("_fire_cron_job_for_profile", "hermes_cli.web_server_cron")
_run_cron_job_on_gateway = late("_run_cron_job_on_gateway", "hermes_cli.web_server_cron")
_forward_cron_fire_to_gateway = late("_forward_cron_fire_to_gateway", "hermes_cli.web_server_cron")
_gateway_intentionally_stopped = late("_gateway_intentionally_stopped", "hermes_cli.web_server_cron")
_notify_cron_provider_for_profile = late("_notify_cron_provider_for_profile", "hermes_cli.web_server_cron")
_call_cron_for_profile = late("_call_cron_for_profile", "hermes_cli.web_server_cron")
_cron_profile_dicts = late("_cron_profile_dicts", "hermes_cli.web_server_cron")
_cron_profile_home = late("_cron_profile_home", "hermes_cli.web_server_cron")
_open_session_db_for_profile = late("_open_session_db_for_profile", "hermes_cli.web_server_sessions")
_config_profile_scope = late("_config_profile_scope", "hermes_cli.web_server_profiles")

def _job_not_found() -> HTTPException:
    return HTTPException(status_code=404, detail="Job not found")


# The cronjob tool's user-editable surface. Everything else on a stored job is scheduler
# bookkeeping (manual_run_prompt, run/fire claims, state, next_run_at, ...): update_job would
# store it verbatim, and manual_run_prompt reaches the agent as extra_prompt unscanned.
_DASHBOARD_UPDATABLE_FIELDS = frozenset({
    "name", "prompt", "schedule", "deliver", "failure_deliver", "skills", "skill", "repeat",
    "enabled", "model", "provider", "base_url", "reasoning_effort", "pinned", "script",
    "monitor_script", "monitor_url", "interpreter", "context_from", "enabled_toolsets",
    "attach_to_session", "workdir", "no_agent", "timezone", "grace_minutes", "catch_up", "wrap_response",
})


def _cron_list_form_field(value: Any, *, keep_empty: bool, field: str) -> Optional[list[str]]:
    """Normalize one list-shaped form field, refusing a shape that would silently clear it.

    ``CronJobUpdate.updates`` is a free-form dict, so the pydantic fields that vet the same
    names on ``CronJobCreate`` never see this route: an object where a list belongs reached
    ``_cron_string_list``, answered None and merged as "no restriction" / "no chain" — a
    malformed payload silently WIDENING a stored allowlist (#148886 follow-up).
    """
    if value is not None and not isinstance(value, (str, list, tuple)):
        raise HTTPException(
            status_code=400,
            detail=f"{field} must be a list, a delimited string, or null",
        )
    return _cron_string_list(value, keep_empty=keep_empty)


def _normalize_dashboard_cron_updates(updates: dict[str, Any], profile_home: Path) -> dict[str, Any]:
    """Normalize dashboard JSON into cron.jobs.update_job's storage shape.

    Stays in the dashboard adapter layer on purpose: cron/jobs.py is the source
    of truth for scheduling; this only translates form payloads into shapes the
    core functions already accept.
    """
    normalized = dict(updates or {})
    internal = sorted(set(normalized) - _DASHBOARD_UPDATABLE_FIELDS)
    if internal:
        raise HTTPException(
            status_code=400, detail=f"Cron job field(s) cannot be updated: {', '.join(internal)}")
    for key in ("model", "provider", "workdir"):
        if key in normalized:
            normalized[key] = _cron_optional_text(normalized[key])
    for key in ("script", "monitor_script"):
        if key in normalized:
            normalized[key] = _normalize_dashboard_cron_script(normalized[key], profile_home)
    if "base_url" in normalized:
        normalized["base_url"] = _cron_optional_text(normalized["base_url"], strip_trailing_slash=True)
    # The tool path's canonicalizer: a JSON list joins to "a,b" instead of a
    # Python list repr that the bot-chat guard and the scheduler cannot parse.
    from cron.job_args import _normalize_deliver_param
    if "deliver" in normalized:
        normalized["deliver"] = _normalize_deliver_param(normalized["deliver"]) or "local"
    if "failure_deliver" in normalized:
        # Same normalization as deliver, but empty CLEARS the override (failures
        # fall back to deliver) rather than coalescing — the field is optional.
        normalized["failure_deliver"] = _normalize_deliver_param(normalized["failure_deliver"])
    if "context_from" in normalized:
        normalized["context_from"] = _cron_list_form_field(
            normalized["context_from"], keep_empty=False, field="context_from")
    if "enabled_toolsets" in normalized:
        # [] is the zero-tool allowlist, not a clear — only context_from's [] collapses to null.
        normalized["enabled_toolsets"] = _cron_list_form_field(
            normalized["enabled_toolsets"], keep_empty=True, field="enabled_toolsets")
    return normalized


def _job_owner_profile(job_id: str, profile: Optional[str]) -> Optional[str]:
    """Profile that holds ``job_id`` (its jobs.json and the state.db with its run sessions).

    ``profile`` is a caller *hint*, not proof of ownership: the Desktop lists
    jobs cross-profile (``?profile=all``) while its per-item calls carry the
    ambient active profile. Trusting that hint opened a profile that does not
    hold the job, so the job's run-session lookup matched nothing and
    answered ``200 {"runs": []}`` — the UI rendered "No runs yet" for a job
    that had run many times (#115345). A hint that does hold the job still
    wins, so deliberately scoped lookups (the same job id in two profiles,
    e.g. a copied jobs.json) keep reading the named profile.
    """
    if profile:
        jobs = _call_cron_for_profile(profile, "list_jobs", True)
        if any(j.get("id") == job_id or j.get("name") == job_id for j in jobs):
            return profile
    return _find_cron_job_profile(job_id)


def _job_profile(job_id: str, profile: Optional[str], exact: bool = False) -> str:
    """Owning profile for the get/update/pause/resume/trigger/delete family; 404 when no profile
    holds the job. Same hint validation as the run lookup, so a wrong-profile hint from the
    cross-profile list cannot 404 (or act on the wrong store for) a job the server can locate.

    ``exact`` (``?exact_profile=true``): the caller read the job from ``profile``'s own store, so that
    store alone answers. Two profiles can hold the same id (a copied profile), and a repeated delete
    must find the job gone, never the other profile's copy."""
    if exact and profile:
        jobs = _call_cron_for_profile(profile, "list_jobs", True)
        if not any(j.get("id") == job_id for j in jobs):
            raise _job_not_found()
        return profile
    selected = _job_owner_profile(job_id, profile)
    if not selected:
        raise _job_not_found()
    return selected


def _found(job):
    if not job:
        raise _job_not_found()
    return job


def _list_cron_jobs_sync(profile: str = "all", include_errors: bool = False):
    requested = (profile or "all").strip()
    if requested.lower() != "all":
        return _call_cron_for_profile(requested, "list_jobs", True)

    # Aggregating across profiles can surface the SAME job id more than once —
    # e.g. a job copied into a second profile's cron/jobs.json during profile
    # creation. Deduplicate by id, deterministically preferring the default
    # profile's copy over per-iteration order (#51721): collect all jobs first,
    # then resolve duplicates by id with default-profile priority, rather than
    # keeping whichever copy happened to be seen first during the profile loop.
    all_jobs: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    for item in scope_to_launch_profile(_cron_profile_dicts(), lambda row: row.get("name")):
        name = str(item.get("name") or "")
        if not name:
            continue
        try:
            all_jobs.extend(_call_cron_for_profile(name, "list_jobs", True))
        except Exception as exc:  # health: allow BLE001 -- one unreadable profile never hides the others; logged with traceback
            _log.exception("Failed to list cron jobs for profile %s", name)
            errors.append({"profile": name, "error": str(exc)})

    # A caller that asked for ``include_errors`` names the profile in every per-job call, so each
    # profile's copy is its own row there; the plain list stays one row per id for older clients.
    by_id: dict[Any, dict[str, Any]] = {}
    unkeyed: list[dict[str, Any]] = []
    for job in all_jobs:
        if not isinstance(job, dict):
            continue
        jid = job.get("id") or job.get("job_id")
        # cron.jobs._normalize_job_record() fills a missing id with the literal
        # sentinel string "unknown" — which is truthy, so a plain `if not jid`
        # check would NOT catch it and two genuinely different id-less jobs from
        # different profiles would collapse into one under this shared sentinel
        # key. Treat the sentinel the same as no id: never deduplicated.
        if not jid or jid == "unknown":
            unkeyed.append(job)
            continue
        key = (job.get("profile"), jid) if include_errors else jid
        existing = by_id.get(key)
        if existing is None or (
            job.get("is_default_profile") and not existing.get("is_default_profile")
        ):
            by_id[key] = job
    jobs = list(by_id.values()) + unkeyed
    return {"jobs": jobs, "errors": errors} if include_errors else jobs


def _get_cron_job_sync(job_id: str, profile: Optional[str] = None):
    return _found(_call_cron_for_profile(_job_profile(job_id, profile), "get_job", job_id))


_CRON_OUTPUT_FILENAME_FORMAT = "%Y-%m-%d_%H-%M-%S"


def _cron_output_runs_dir(profile: Optional[str], job_id: str) -> Path:
    """Output docs live under the job's home — resolve it even without a hint."""
    if profile:
        try:
            _, profile_home = _cron_profile_home(profile)
        except Exception:
            profile_home = _get_hermes_home()
    else:
        profile_home = _get_hermes_home()
    return Path(profile_home) / "cron" / "output" / job_id


@contextmanager
def _owner_home_scope(profile: Optional[str]):
    """Keep reads in the owner's profile context for the whole run-history build.

    Filename stems, the execution ledger and ``hermes_time``'s configured zone all
    resolve through the *current* ``get_hermes_home()``; without this scope a
    cross-profile listing decodes another profile's docs with the dashboard's
    zone (an hours-off timestamp) and reads the dashboard's executions.db. The
    dashboard's own profile needs no override (its home is already current).
    """
    if not profile:
        yield None
        return
    try:
        _, profile_home = _cron_profile_home(profile)
    except Exception:
        yield None
        return
    if Path(profile_home).resolve() == _get_hermes_home().resolve():
        yield None
        return
    token = _set_hermes_home_override(str(profile_home))
    try:
        yield profile_home
    finally:
        _reset_hermes_home_override(token)


def _cron_output_run_timestamp(path: Path) -> Optional[float]:
    """Epoch seconds for an output filename's wall time.

    save_job_output writes the stem with hermes_time.now() — the configured
    IANA timezone (HERMES_TIMEZONE / config), falling back to server-local.
    Read it back with that same ZONE, not a fixed offset snapshot of today's
    local offset: a snapshot is wrong when the configured zone differs from
    the server's, and off by an hour for a historical file across a DST
    transition. With no configured zone, astimezone() on the naive datetime
    resolves the offset in effect on the filename's own date.
    """
    try:
        naive = datetime.strptime(path.stem, _CRON_OUTPUT_FILENAME_FORMAT)
    except ValueError:
        return None
    tz = _get_timezone()
    if tz is not None:
        return naive.replace(tzinfo=tz).timestamp()
    return naive.astimezone().timestamp()


def _cron_output_run_preview(path: Path, max_chars: int = 180) -> str:
    try:
        raw = path.read_text(encoding="utf-8-sig", errors="replace")
    except OSError:
        return ""
    preview = re.sub(r"\s+", " ", raw).strip()
    if len(preview) <= max_chars:
        return preview
    return preview[: max_chars - 1].rstrip() + "…"


def _cron_job_last_run_timestamp(job: Optional[dict[str, Any]]) -> Optional[float]:
    if not isinstance(job, dict):
        return None
    raw = job.get("last_run_at")
    if isinstance(raw, (int, float)):
        return float(raw)
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None
        try:
            return datetime.fromisoformat(text).timestamp()
        except ValueError:
            return None
    return None


def _cron_output_status_label(job: Optional[dict[str, Any]]) -> str:
    if not isinstance(job, dict):
        return ""
    status = str(job.get("last_status") or "").strip()
    if not status:
        return ""
    return status.replace("_", " ").upper()


def _cron_output_run_row(started_at: float, title: str, preview: Optional[str]) -> dict[str, Any]:
    return {
        "title": title,
        "preview": preview or None,
        "source": "cron_output",
        "started_at": started_at,
        "last_active": started_at,
        "ended_at": started_at,
        "input_tokens": 0,
        "output_tokens": 0,
        "message_count": 0,
        "tool_call_count": 0,
        "model": None,
        "cwd": None,
        "archived": False,
        "is_active": False,
    }


def _iso_to_epoch(text: Any) -> Optional[float]:
    if not isinstance(text, str) or not text.strip():
        return None
    try:
        return datetime.fromisoformat(text.strip()).timestamp()
    except ValueError:
        return None


def _owner_profile_executions(canonical_job_id: str) -> list[dict[str, Any]]:
    """Terminal execution-ledger rows for the job, newest first.

    Each script-only fire creates exactly one ledger row (claimed → completed /
    failed), so the ledger — not filename proximity to ``last_run_at`` — is the
    per-attempt record that pairs an output doc with its real status. Read inside
    the owner-home scope so it opens the OWNER's cron/executions.db.
    """
    try:
        from cron.executions import _TERMINAL_STATES, list_executions

        rows = list_executions(job_id=canonical_job_id, limit=100)
    except Exception:
        return []
    terminal: list[dict[str, Any]] = []
    for row in rows:
        if str(row.get("status") or "") not in _TERMINAL_STATES:
            continue
        terminal.append({
            "id": str(row.get("id") or ""),
            "claimed_at": _iso_to_epoch(row.get("claimed_at")) or 0.0,
            "finished_at": _iso_to_epoch(row.get("finished_at")),
            "status": str(row.get("status") or ""),
            "delivery_outcome": row.get("delivery_outcome"),
            "error": str(row.get("error") or "").strip(),
        })
    terminal.sort(key=lambda r: r["claimed_at"], reverse=True)
    return terminal


def _execution_contains(
    attempt: dict[str, Any], started_at: float, grace_seconds: float = 300.0,
) -> bool:
    """Whether an output doc's timestamp falls inside a ledger attempt's window.

    ``save_job_output`` runs after the script finishes but before
    ``finish_execution`` closes the attempt, and both clocks are
    ``hermes_time.now()`` in the owner's zone, so a doc written by an attempt
    lands within ``[claimed_at, finished_at + grace]`` of THAT attempt (a still-
    open attempt has no ``finished_at``). Older attempts closed before this doc
    was written, which is what keeps a fast-firing job's status from bleeding
    onto an earlier run's row. The doc's filename keeps whole seconds only, so
    the claim is floored to its second: an attempt claimed at ``:00.500`` that
    writes at ``:00.750`` files its doc as ``:00``.
    """
    if started_at + 0.001 < math.floor(attempt["claimed_at"]):
        return False
    finish = attempt["finished_at"]
    return finish is None or started_at <= finish + grace_seconds


# A cancelled or missed attempt's ``error`` is its reason ("job removed while running",
# "missed ×3 (...)"), the row's whole point — show it like a failure's.
_LABELS_WITH_REASON = frozenset({"FAILED", "CANCELLED", "MISSED"})
# Terminal attempts that carry a real outcome (``unknown`` is an owner that vanished).
_OUTCOME_STATES = ("completed", "failed", "cancelled", "missed")


def _execution_status_title(status: str, error: str, fallback: str) -> str:
    label = (status or "").replace("_", " ").upper()
    if label == "UNKNOWN":
        return fallback
    if not label:
        return fallback
    return f"{label} · {error}" if (label in _LABELS_WITH_REASON and error) else f"{label} · {fallback}"


def _list_cron_output_runs(
    job: Optional[dict[str, Any]],
    canonical_job_id: str,
    profile: Optional[str],
    limit: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """SessionDB-less run records for jobs that never create agent sessions: ``(docs, attempts)``.

    Script-only (no_agent) jobs deliberately skip SessionDB (cron/scheduler.run_job),
    so their completed runs are invisible to the run-history endpoint. Their
    output docs (one .md per fire under cron/output/<job_id>/) and the execution
    ledger (one row per fire) are the only per-run records. ``docs`` are rows in
    /api/sessions shape with source='cron_output', newest first, so the frontend
    reuses SessionInfo; ids use a cron_output: prefix that can never collide with a
    SessionDB session id. ``attempts`` are the job's terminal ledger rows, newest
    first. A doc never records its execution, so which attempt it stands for is
    decided by ``_reconcile_cron_runs`` beside the sessions, never here, and never
    from ``last_run_at`` proximity, which mislabels an older doc when the newest
    run's doc is missing.
    """
    output_dir = _cron_output_runs_dir(profile, canonical_job_id)
    try:
        files = sorted(
            (path for path in output_dir.glob("*.md") if path.is_file()),
            key=lambda path: path.name,
            reverse=True,
        )
    except OSError:
        files = []

    attempts = _owner_profile_executions(canonical_job_id)
    docs: list[dict[str, Any]] = []
    for path in files[:limit]:
        started_at = _cron_output_run_timestamp(path)
        if started_at is None:
            try:
                started_at = path.stat().st_mtime
            except OSError:
                started_at = 0.0
        preview = _cron_output_run_preview(path)
        docs.append({
            "id": f"cron_output:{canonical_job_id}:{path.stem}",
            **_cron_output_run_row(started_at, preview or "Script-only run", preview),
        })

    if docs or any(attempt["status"] in _OUTCOME_STATES for attempt in attempts):
        return docs, attempts

    # No output docs survived (pruned or never written) but the job HAS run:
    # surface one metadata-only row from last_run_at/last_status instead of the
    # bare "No runs" the issue reports.
    latest_ts = _cron_job_last_run_timestamp(job)
    if latest_ts is None:
        return [], attempts

    preview = ""
    if isinstance(job, dict):
        preview = str(job.get("last_error") or "").strip()
    title = _cron_output_status_label(job) or "Script-only run"
    if preview:
        title = f"{title} · {preview}"
    return [{
        "id": f"cron_output:{canonical_job_id}:latest",
        **_cron_output_run_row(latest_ts, title, preview),
    }], attempts


# A legacy run's session row is written just AFTER its execution claim; the grace only
# absorbs float/ISO rounding between the two clocks on one host.
_OWNERSHIP_CLAIM_GRACE_SECONDS = 5.0


def _live_inflight_execution(canonical_job_id: str) -> Optional[dict[str, Any]]:
    """The job's claimed/running ledger attempt under a live owner, or None (fail closed).

    Must run inside the owner-home scope so it reads the OWNER's executions.db.
    """
    try:
        from cron.executions import live_inflight_execution

        return live_inflight_execution(canonical_job_id)
    except Exception:
        return None


def _run_owned_by(session: dict[str, Any], inflight: Optional[dict[str, Any]]) -> bool:
    """Whether the scheduler still OWNS this never-closed run session (#88443).

    ``is_active`` is a 300s activity window, so a live run inside a long tool call
    (no heartbeat, no message) reads inactive exactly like a zombie whose process
    died. Ownership is the durable answer: the job's in-flight attempt is held by a
    live process and this session is that attempt's run. A unified-runtime run names
    its execution, so that is exact; a legacy run must have started under the claim,
    so an older never-closed run of the same job predates it and stays a zombie.
    """
    if not inflight or session.get("ended_at") is not None:
        return False
    if session.get("cron_execution_id"):
        return session["cron_execution_id"] == inflight.get("id")
    claimed_at = _iso_to_epoch(inflight.get("claimed_at"))
    try:
        started_at = float(session.get("started_at") or 0)
    except (TypeError, ValueError):
        return False
    return claimed_at is not None and started_at >= claimed_at - _OWNERSHIP_CLAIM_GRACE_SECONDS


def cron_run_scheduler_owned(session: dict[str, Any], profile: Optional[str] = None) -> Optional[bool]:
    """``scheduler_owned`` for one session row, or None when it is not a cron run session.

    The session-detail endpoint stamps this so a client re-checking a run it
    already has open (a restored tab, a send) gets the same answer as the runs list.
    A unified-runtime run's ``local-*`` id says nothing, so the caller stamps the
    row's ``cron_job_id`` / ``cron_execution_id`` (``SessionDB.cron_run_identity``)
    first; a legacy ``cron_{job_id}_{timestamp}`` id still names its job.
    """
    if session.get("source") != "cron":
        return None
    job_id = session.get("cron_job_id") or legacy_cron_run_job(session.get("id"))
    if not job_id:
        return None
    if session.get("ended_at") is not None:
        return False
    with _owner_home_scope(profile):
        return _run_owned_by(session, _live_inflight_execution(job_id))


def _list_cron_job_runs_sync(job_id: str, profile: Optional[str] = None, limit: int = 20):
    """Run history for a cron job, newest first: agent sessions PLUS script-only fires.

    Agent runs are ordinary ``source='cron'`` sessions: a legacy
    ``cron_{job_id}_{timestamp}`` id, or a unified-runtime ``local-*`` id bound to
    this job by its scheduler admission. Backed by ``SessionDB.list_cron_job_runs``
    — bounded index range scans, so cost scales with this job's runs, not total
    cron history. Script-only (no_agent) jobs never write sessions; their
    per-fire output docs (``_list_cron_output_runs``) fill the gaps. The two
    representations are reconciled PER EXECUTION, not by branch: a job can
    switch modes without changing its id (update_job supports no_agent on an
    existing record), so a surviving historical agent session must not hide
    newer script-only fires and a recent session must not hide older script
    output. Rows carrying the same execution (an agent fire writes BOTH a
    session and an output doc) are de-duplicated by execution id, or by
    timestamp window for a legacy session that names none; script-only rows
    that match no session are added in. All owner-scoped reads (SessionDB,
    output docs, execution ledger, filename timezone) run inside the owner's
    profile scope so the dashboard's own zone/store is never borrowed
    cross-profile.
    """
    selected = _job_owner_profile(job_id, profile)
    # job_id may be a human name; resolve to the canonical id used in run-session ids.
    canonical = job_id
    job = None
    if selected:
        job = _call_cron_for_profile(selected, "get_job", job_id)
        if job and job.get("id"):
            canonical = str(job["id"])

    try:
        limit_n = max(1, min(int(limit), 100))
    except (TypeError, ValueError):
        limit_n = 20

    with _owner_home_scope(selected):
        store = _open_session_db_for_profile(selected, read_only=True)
        try:
            session_runs = [run.as_cron_row() for run in
                            store.sessions.list_cron_job_runs(canonical, SessionWindow(limit=limit_n))]
        finally:
            store.close()

        now = time.time()
        inflight = _live_inflight_execution(canonical)
        for s in session_runs:
            s["is_active"] = s.get("ended_at") is None and (now - s.get("last_active", s.get("started_at", 0))) < 300
            drop_dead_turn_clock(s)
            s["scheduler_owned"] = _run_owned_by(s, inflight)
            s["archived"] = bool(s.get("archived"))
            if selected:
                s["profile"] = selected

        docs, attempts = _list_cron_output_runs(job, canonical, selected, limit_n)

    return {"runs": _reconcile_cron_runs(session_runs, docs, attempts, canonical, limit_n), "limit": limit_n}


# A doc within this of a session's span can be that session's run's doc (see _doc_matches_session).
_SESSION_DOC_MATCH_SECONDS = 300.0


def _reconcile_cron_runs(
    session_runs: list[dict[str, Any]],
    docs: list[dict[str, Any]],
    attempts: list[dict[str, Any]],
    canonical_job_id: str,
    limit: int,
) -> list[dict[str, Any]]:
    """One row per execution, newest first: each terminal ledger attempt is its session, else the
    output doc it wrote, else a metadata row from the ledger.

    An agent fire writes BOTH a session and an output doc; sessions carry the richer
    record (tokens, message counts, chat navigation), so the session wins and is never
    dropped. A unified-runtime session names its execution, so that pairing is exact.
    A doc only has a window guess (``_execution_contains``), so docs pair with attempts
    only once every attempt's session is known (``_doc_writer``), one doc per attempt:
    the doc folds into its writer's session, or into a legacy session (which names no
    execution) by time, and otherwise is its writer's row with the ledger status. A doc
    no attempt claims is matched against every session by time, and kept if none matches.
    """
    def matches(doc_ts: float, sessions: list[dict[str, Any]]) -> bool:
        return any(_doc_matches_session(doc_ts, s, _SESSION_DOC_MATCH_SECONDS) for s in sessions)

    by_execution = {s["cron_execution_id"]: s for s in session_runs if s.get("cron_execution_id")}
    legacy = [s for s in session_runs if not s.get("cron_execution_id")]
    terminal = [(index, a) for index, a in enumerate(attempts) if a["status"] in _OUTCOME_STATES]
    represented = {index for index, a in terminal if a["id"] in by_execution}
    paired: set = set()
    merged = _with_execution_outcomes(session_runs, terminal)

    for doc in docs:
        doc_ts = float(doc.get("started_at") or 0)
        candidates = [(index, a) for index, a in terminal
                      if index not in paired and _execution_contains(a, doc_ts)]
        if not candidates:
            if not matches(doc_ts, session_runs):
                merged.append(doc)
            continue
        index, attempt = min(candidates, key=lambda c: _doc_writer(doc_ts, c[1], by_execution.get(c[1]["id"])))
        paired.add(index)
        represented.add(index)
        if attempt["id"] in by_execution or matches(doc_ts, legacy):
            continue
        merged.append({**doc, "title": _execution_status_title(attempt["status"], attempt["error"], doc["title"])})

    # Attempts with neither a session nor a surviving doc (pruned, or the run never wrote one,
    # e.g. a failed fire) are still real executions: each keeps its own ledger row instead of
    # letting a neighbour's status bleed onto its doc. Only a legacy session can claim one by time.
    for index, attempt in terminal:
        if index in represented:
            continue
        when = attempt["finished_at"] or attempt["claimed_at"]
        if matches(when, legacy):
            continue
        error = attempt["error"]
        merged.append({
            "id": f"cron_output:{canonical_job_id}:exec:{index}",
            **_cron_output_run_row(
                when, _execution_status_title(attempt["status"], error, "Script-only run"), error or None),
        })
    merged.sort(key=lambda r: float(r.get("started_at") or 0), reverse=True)
    return merged[:limit]


def _with_execution_outcomes(
    session_runs: list[dict[str, Any]], terminal: list[tuple[int, dict[str, Any]]],
) -> list[dict[str, Any]]:
    """Attach a terminal attempt's verdict to the session that represents it.

    Unlike output deduplication, verdicts require an exact execution ID; a legacy
    session can overlap another attempt without belonging to it.
    """
    by_id = {a["id"]: a for _, a in terminal if a["id"]}
    enriched = []
    for session in session_runs:
        attempt = by_id.get(session.get("cron_execution_id"))
        if attempt is None:
            enriched.append(session)
            continue
        status = attempt["status"]
        outcome = {"status": status}
        if delivery := attempt.get("delivery_outcome"):
            outcome["delivery_outcome"] = delivery
        row = {**session, "execution_outcome": outcome}
        if status == "cancelled":  # keep the existing cancellation reason in the title
            row["title"] = _execution_status_title(status, attempt["error"], session.get("title") or "")
        enriched.append(row)
    return enriched


def _doc_writer(doc_ts: float, attempt: dict[str, Any], session: Optional[dict[str, Any]]) -> tuple:
    """Sort key over a doc's candidate attempts, likeliest writer first.

    ``save_job_output`` runs before ``finish_execution``, so an attempt that closed before
    the doc's second only reaches it through the grace. Among the rest, an attempt whose
    own session spans the doc beats an overlapping one that has none (a manual run claimed
    while a tick's run was still going); then the newest claim wins.
    """
    finish = attempt["finished_at"]
    return (
        finish is not None and doc_ts > finish,
        session is None or not _doc_matches_session(doc_ts, session, _SESSION_DOC_MATCH_SECONDS),
        -attempt["claimed_at"],
    )


def _doc_matches_session(doc_ts: float, session: dict[str, Any], grace_seconds: float) -> bool:
    """Whether an output doc belongs to a session's run.

    The doc is written when the run FINISHES, so its filename timestamp sits
    at the run's end — compare against the session's full span, not its start:
    ``[started_at - grace, last_active + grace]`` (``last_active`` covers the
    still-open case where ``ended_at`` is None).
    """
    start = float(session.get("started_at") or 0)
    end = float(session.get("ended_at") or session.get("last_active") or start)
    return start - grace_seconds <= doc_ts <= end + grace_seconds


_EXECUTION_FIELDS = {"prompt", "skill", "skills", "script", "no_agent"}


def _update_cron_job_sync(job_id: str, body: CronJobUpdate, profile: Optional[str] = None, exact: bool = False):
    selected = _job_profile(job_id, profile, exact)
    try:
        profile_name, profile_home = _cron_profile_home(selected)
        existing = _found(_call_cron_for_profile(profile_name, "get_job", job_id))
        updates = _normalize_dashboard_cron_updates(body.updates, profile_home)
        _keep_zero_tool_allowlist(updates, existing)
        if "context_from" in updates:
            _validate_dashboard_cron_context_from(updates.get("context_from"), profile_name)
        effective = {**existing, **updates}
        if _EXECUTION_FIELDS.intersection(updates):
            if "skills" in updates and "skill" not in updates:
                effective["skill"] = None
            _validate_dashboard_cron_effective_job(effective)
        # A script-only job that already names the Inbox (saved before this check) stays editable.
        if any(effective.get(key) != existing.get(key) for key in ("no_agent", "deliver", "failure_deliver")):
            _validate_dashboard_cron_inbox(effective)
        _validate_dashboard_cron_security(profile_name, effective, updates)
        job = _mutate_cron_for_profile(profile_name, "update_job", job_id, updates)
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _found(job)


def _pause_cron_job_sync(job_id: str, profile: Optional[str] = None, exact: bool = False):
    try:
        return _found(_mutate_cron_for_profile(_job_profile(job_id, profile, exact), "pause_job", job_id))
    except ValueError as exc:
        # A finished job has nothing to pause: the job's state refuses it, not a server fault.
        raise HTTPException(status_code=409, detail=str(exc)) from exc


def _resume_cron_job_sync(job_id: str, profile: Optional[str] = None, exact: bool = False):
    return _found(_mutate_cron_for_profile(_job_profile(job_id, profile, exact), "resume_job", job_id))


def _trigger_cron_job_sync(job_id: str, profile: Optional[str] = None, app: Any = None, exact: bool = False):
    """``app``: serve's app; while it relays its chats to the gateway, the gateway runs the job."""
    selected = _job_profile(job_id, profile, exact)
    job = _found(_call_cron_for_profile(selected, "resolve_job_ref", job_id))
    # Never expose the job as due before claiming it: the built-in ticker and
    # external/manual fire paths share one durable claim, so only one executes
    # this run even racing across processes. Active jobs keep the legacy call
    # shape; paused jobs need the explicit force flag to resume + claim atomically.
    force = not job.get("enabled", True) or job.get("state") == "paused"
    # The relay serve started with owns the decision (config is read once, at startup, as for the
    # chats); per-profile attach-only and gateway ensure are handled in _run_cron_job_on_gateway.
    relay = getattr(app.state, "session_relay", None) if app is not None else None
    if relay is not None:
        ran = _run_cron_job_on_gateway(selected, job["id"], force=force, relay=relay)
    else:
        ran = _fire_cron_job_for_profile(selected, job["id"], force=force)
    refreshed = _call_cron_for_profile(selected, "get_job", job["id"])
    if refreshed and refreshed.get("last_run_at") != job.get("last_run_at"):
        return refreshed
    if not ran:
        raise HTTPException(status_code=409, detail="Job is already running or was claimed by another scheduler")
    if refreshed:
        return refreshed
    # A one-shot may remove itself after exhausting repeat=1: keep the response
    # shape without inventing an outcome the store no longer holds; the list
    # refresh removes the completed row.
    return {**job, "enabled": False, "state": "completed"}


def _cancel_cron_job_sync(job_id: str, profile: Optional[str] = None, exact: bool = False):
    """Stop the job's live run; ``cancelled: false`` when nothing is in flight. Schedule untouched."""
    selected = _job_profile(job_id, profile, exact)
    job = _found(_call_cron_for_profile(selected, "resolve_job_ref", job_id))
    # The reason lands in the run history row, so it names the surface that asked.
    result = _call_cron_for_profile(selected, "cancel_job_run", job["id"], reason="cancelled on request (Stop)")
    return {**result, "job_id": job["id"]}


def _delete_cron_job_sync(job_id: str, profile: Optional[str] = None, undo_session: Optional[str] = None,
                          exact: bool = False):
    selected = _job_profile(job_id, profile, exact)
    existing = _call_cron_for_profile(selected, "get_job", job_id) if undo_session else None
    try:
        removed = _mutate_cron_for_profile(selected, "remove_job", job_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not removed:
        raise _job_not_found()
    if undo_session and existing:  # Desktop's Undo: the chat that saved the job hears it at its next turn
        from cron.session_notes import add_session_note
        from hermes_cli.web_server_cron import _cron_store_scope
        with _cron_store_scope(_cron_profile_home(selected)[1]):
            add_session_note(undo_session, f'[Schedule] The user removed "{existing.get("name") or job_id}" '
                                           "with Undo; it is no longer scheduled.")
    return {"ok": True}


# Retry-After (seconds) on retryable cron-fire 503s: sized to clear a
# scale-to-zero wake or gateway restart so a scheduler that honors it spaces its
# next attempt past the outage instead of burning its retry budget in it.
_CRON_FIRE_RETRY_AFTER_SECONDS = 60


_CRON_CACHE_LOCK = threading.Lock()
_CRON_JOBS_CACHE: dict[tuple, tuple[float, bytes, str]] = {}
_CRON_BLUEPRINTS_CACHE: dict[tuple, tuple[float, bytes, str]] = {}
_CRON_DELIVERY_CACHE: dict[tuple, tuple[float, bytes, str]] = {}
_CRON_JOBS_TTL_S = 3.0
_CRON_META_TTL_S = 5.0


def _cron_stat_sig(p: Path) -> Optional[tuple[int, int]]:
    try:
        st = p.stat()
        return (st.st_mtime_ns, st.st_size)
    except OSError:
        return None


def _invalidate_cron_jobs_cache() -> None:
    with _CRON_CACHE_LOCK:
        _CRON_JOBS_CACHE.clear()


def _cron_cache_get(cache: dict, key: tuple, ttl: float) -> Optional[tuple[bytes, str]]:
    now = time.monotonic()
    with _CRON_CACHE_LOCK:
        entry = cache.get(key)
        if entry is not None and (now - entry[0]) < ttl:
            return entry[1], entry[2]
    return None


def _cron_cache_put(cache: dict, key: tuple, payload: Any) -> tuple[bytes, str]:
    body = json.dumps(payload, separators=(",", ":"), ensure_ascii=False, default=str).encode("utf-8")
    etag = f'W/"{hashlib.sha256(body).hexdigest()[:16]}"'
    with _CRON_CACHE_LOCK:
        if len(cache) >= 24:
            cache.clear()
        cache[key] = (time.monotonic(), body, etag)
    return body, etag


def _cron_json_response(request: Optional[Request], body: bytes, etag: str):
    if request is None:
        return json.loads(body)
    if request.headers.get("if-none-match") == etag:
        return Response(status_code=304, headers={"ETag": etag})
    return Response(content=body, media_type="application/json", headers={"ETag": etag})


def _list_cron_jobs_cached_sync(profile: str = "all", include_errors: bool = False) -> tuple[bytes, str]:
    requested = (profile or "all").strip()
    call_id = id(_call_cron_for_profile._resolve())
    dicts_id = id(_cron_profile_dicts._resolve())
    home_id = id(_cron_profile_home._resolve())

    if requested.lower() != "all":
        try:
            pname, phome = _cron_profile_home(requested)
            stat_key: Any = (
                pname,
                str(phome),
                _cron_stat_sig(Path(phome) / "cron" / "jobs.json"),
                _cron_stat_sig(Path(phome) / "cron" / "runs.db"),
            )
        except (OSError, RuntimeError, ValueError, TypeError):
            stat_key = None
    else:
        rows = scope_to_launch_profile(_cron_profile_dicts(), lambda row: row.get("name"))
        sigs = []
        for item in rows:
            name = str(item.get("name") or "")
            if not name:
                continue
            try:
                _, phome = _cron_profile_home(name)
                sigs.append((
                    name,
                    str(phome),
                    _cron_stat_sig(Path(phome) / "cron" / "jobs.json"),
                    _cron_stat_sig(Path(phome) / "cron" / "runs.db"),
                ))
            except (OSError, RuntimeError, ValueError, TypeError):
                sigs.append((name, None, None, None))
        stat_key = tuple(sigs)

    cache_key = (requested, include_errors, stat_key, call_id, dicts_id, home_id)
    if stat_key is not None:
        hit = _cron_cache_get(_CRON_JOBS_CACHE, cache_key, _CRON_JOBS_TTL_S)
        if hit is not None:
            return hit

    payload = _list_cron_jobs_sync(profile, include_errors)
    if stat_key is not None:
        return _cron_cache_put(_CRON_JOBS_CACHE, cache_key, payload)
    body = json.dumps(payload, separators=(",", ":"), ensure_ascii=False, default=str).encode("utf-8")
    return body, f'W/"{hashlib.sha256(body).hexdigest()[:16]}"'


@router.get("/api/cron/jobs")
async def list_cron_jobs(profile: str = "all", include_errors: bool = False, request: Request = None):  # type: ignore[assignment]
    body, etag = await _run_cron_dashboard_io(_list_cron_jobs_cached_sync, profile, include_errors)
    return _cron_json_response(request, body, etag)


@router.get("/api/cron/jobs/{job_id}")
async def get_cron_job(job_id: str, profile: Optional[str] = None):
    return await _run_cron_dashboard_io(_get_cron_job_sync, job_id, profile)


@router.get("/api/cron/jobs/{job_id}/runs")
async def list_cron_job_runs(job_id: str, profile: Optional[str] = None, limit: int = 20):
    return await _run_cron_dashboard_io(_list_cron_job_runs_sync, job_id, profile, limit)


@router.post("/api/cron/jobs")
async def create_cron_job(body: CronJobCreate, profile: Optional[str] = None):
    try:
        return await _run_cron_dashboard_io(_create_cron_job_sync, body, profile)
    finally:
        _invalidate_cron_jobs_cache()


def _paused_route(profile: str) -> dict[str, str]:
    from hermes_cli.install_identity import get_install_id

    if not profile.strip():
        raise HTTPException(status_code=400, detail="Paused creation requires a profile.")
    name, _home = _cron_profile_home(profile)
    install_id = get_install_id()
    if not install_id:
        raise HTTPException(status_code=503, detail="Cannot verify the target installation.")
    return {"install_id": install_id, "profile": name}


@router.get("/api/cron/jobs/paused/{draft_id}")
async def paused_cron_target(draft_id: UUID, profile: str):
    """Resolve the backend's actual profile after Desktop has translated any routing alias."""
    return await _run_cron_dashboard_io(_paused_route, profile)


@router.post("/api/cron/jobs/paused/{draft_id}")
async def create_paused_cron_job(
    draft_id: UUID, body: CronJobCreate, profile: str,
    expected_profile: Optional[str] = None, expected_install: Optional[str] = None,
):
    """A separate route: an older server can ignore unknown create fields and arm the job."""
    if not profile.strip() or not body.paused:
        raise HTTPException(status_code=400, detail="Paused creation requires a profile and paused=true.")
    if expected_profile is not None or expected_install is not None:
        target = await _run_cron_dashboard_io(_paused_route, profile)
        if target != {"profile": expected_profile, "install_id": expected_install}:
            raise HTTPException(status_code=409, detail="The target machine or profile has changed.")
    try:
        return await _run_cron_dashboard_io(_create_cron_job_sync, body, profile, str(draft_id))
    finally:
        _invalidate_cron_jobs_cache()


def _cron_delivery_targets_cached_sync(profile: Optional[str]) -> tuple[bytes, str]:
    from hermes_cli.secret_snapshot import secret_snapshot_batch
    from cron.scheduler_delivery import cron_delivery_targets

    with _config_profile_scope(profile):
        home = Path(_get_hermes_home())
        key = (
            str(home),
            profile or "",
            _cron_stat_sig(home / "config.yaml"),
            _cron_stat_sig(home / ".env"),
            id(cron_delivery_targets),
        )
        hit = _cron_cache_get(_CRON_DELIVERY_CACHE, key, _CRON_META_TTL_S)
        if hit is not None:
            return hit

        targets = [{"id": "local", "name": "Local (save only)", "home_target_set": True, "home_env_var": None},
                    {"id": "inbox", "name": "Inbox", "home_target_set": True, "home_env_var": None}]
        with secret_snapshot_batch():
            targets.extend(cron_delivery_targets())
        return _cron_cache_put(_CRON_DELIVERY_CACHE, key, {"targets": targets})


@router.get("/api/cron/delivery-targets")
async def get_cron_delivery_targets(profile: Optional[str] = None, request: Request = None):  # type: ignore[assignment]
    """Delivery targets for the cron dropdown: implicit ``local`` and ``inbox``
    (the Desktop/Web Inbox, cron/inbox.py; agent jobs only, the pickers hide it
    for script-only ones) plus the configured gateway platforms (a platform
    without a cron home channel is still listed with ``home_target_set: false``
    so the UI can say so).

    ``cron_delivery_targets()`` reads each platform's home channel through
    ``get_secret``, which fails closed once this process hosts more than one
    profile home (the dashboard/desktop ``serve`` backend flips multi-profile
    hosting on the first ``?profile=`` request). The read must therefore run
    inside the profile scope, exactly like the sibling cron routes — otherwise
    the poll raises ``UnscopedSecretError`` on every tick and the dropdown
    silently loses every configured platform."""
    try:
        body, etag = await _run_cron_dashboard_io(_cron_delivery_targets_cached_sync, profile)
        return _cron_json_response(request, body, etag)
    except HTTPException:
        raise  # an unknown ?profile= is the scope's 404, not a missing platform list
    except Exception:
        _log.exception("GET /api/cron/delivery-targets failed")
        return {"targets": [{"id": "local", "name": "Local (save only)", "home_target_set": True, "home_env_var": None},
                    {"id": "inbox", "name": "Inbox", "home_target_set": True, "home_env_var": None}]}


@router.put("/api/cron/jobs/{job_id}")
async def update_cron_job(job_id: str, body: CronJobUpdate, profile: Optional[str] = None,
                          exact_profile: bool = False):
    try:
        return await _run_cron_dashboard_io(_update_cron_job_sync, job_id, body, profile, exact_profile)
    finally:
        _invalidate_cron_jobs_cache()


@router.post("/api/cron/jobs/{job_id}/pause")
async def pause_cron_job(job_id: str, profile: Optional[str] = None, exact_profile: bool = False):
    try:
        return await _run_cron_dashboard_io(_pause_cron_job_sync, job_id, profile, exact_profile)
    finally:
        _invalidate_cron_jobs_cache()


@router.post("/api/cron/jobs/{job_id}/resume")
async def resume_cron_job(job_id: str, profile: Optional[str] = None, exact_profile: bool = False):
    try:
        return await _run_cron_dashboard_io(_resume_cron_job_sync, job_id, profile, exact_profile)
    finally:
        _invalidate_cron_jobs_cache()


@router.post("/api/cron/jobs/{job_id}/trigger")
async def trigger_cron_job(job_id: str, profile: Optional[str] = None, exact_profile: bool = False,
                           request: Request = None):  # type: ignore[assignment]  # None when awaited in-process
    try:
        return await _run_cron_dashboard_io(_trigger_cron_job_sync, job_id, profile,
                                            request.app if request is not None else None, exact_profile)
    finally:
        _invalidate_cron_jobs_cache()


@router.post("/api/cron/jobs/{job_id}/cancel")
async def cancel_cron_job(job_id: str, profile: Optional[str] = None, exact_profile: bool = False):
    try:
        return await _run_cron_dashboard_io(_cancel_cron_job_sync, job_id, profile, exact_profile)
    finally:
        _invalidate_cron_jobs_cache()


@router.delete("/api/cron/jobs/{job_id}")
async def delete_cron_job(job_id: str, profile: Optional[str] = None, undo_session: Optional[str] = None,
                          exact_profile: bool = False):
    try:
        return await _run_cron_dashboard_io(_delete_cron_job_sync, job_id, profile, undo_session, exact_profile)
    finally:
        _invalidate_cron_jobs_cache()


@router.post("/api/cron/fire")
async def cron_fire_webhook(request: Request):
    """Chronos managed-cron fire webhook (NAS -> agent) — gateway forwarder.

    Gated by the NAS-minted JWT (path is in ``PUBLIC_API_PATHS``), not the
    dashboard cookie. Execution belongs to the GATEWAY process (it owns the live
    platform adapters relay-fronted and E2EE targets need), so the fire is
    handed to the gateway's ``cron-fire`` control-socket verb (never the API
    server channel) and its answer passed through (the gateway re-verifies the
    JWT). Gateway unreachable -> 503 so NAS retries; deliberately NO
    local-execution fallback.
    """
    from plugins.cron_providers.chronos.verify import fire_verification_settings, get_fire_verifier

    auth = request.headers.get("Authorization", "")
    token = auth[7:].strip() if auth.startswith("Bearer ") else ""

    # Same root-config settings the gateway re-verifies with; never a profile's config.
    settings = await asyncio.to_thread(fire_verification_settings)
    claims = get_fire_verifier()(token=token, **settings)
    if claims is None:
        return JSONResponse({"error": "invalid fire token"}, status_code=401)

    try:
        body = await request.json()
    except Exception:
        body = {}
    job_id = (body or {}).get("job_id") if isinstance(body, dict) else None
    if not job_id:
        return JSONResponse({"error": "missing job_id"}, status_code=400)

    # Walks every profile's job list (file I/O) — off the event loop.
    profile = await _run_cron_dashboard_io(_find_cron_job_profile, job_id)
    if not profile:  # job is gone (cancelled / completed): 200 so NAS does not retry
        return JSONResponse({"status": "gone", "job_id": job_id}, status_code=200)

    # The slot NAS armed this fire for: the gateway refuses a redelivery of a slot a run already took.
    fire_at = body.get("fire_at") if isinstance(body.get("fire_at"), str) else None
    forwarded = await _forward_cron_fire_to_gateway(profile, job_id, auth, **({"fire_at": fire_at} if fire_at else {}))
    if forwarded is None:
        # Stamp the miss on the job record (last_fire_error) so the dead hop is
        # visible in `cronjob list` / the dashboard. Best-effort: visibility
        # must never break the retry contract below.
        try:
            await _run_cron_dashboard_io(
                _call_cron_for_profile,
                profile,
                "note_fire_forward_failure",
                job_id,
                "scheduled fire could not be handed to the gateway (its "
                "control socket did not answer); the gateway process may be "
                "down, restarting or still starting",
            )
        except Exception:
            _log.debug("could not stamp last_fire_error for %s", job_id, exc_info=True)
        # Split by operator intent: a deliberately stopped gateway (durable
        # desired_state == "stopped") can never be reached by retrying, so drop
        # with 200 + a structured log line — the Chronos provider re-arms every
        # job on the next gateway start. A transient window (wake, restart,
        # crash loop) keeps the retryable 503 with a Retry-After hint.
        if await _run_cron_dashboard_io(_gateway_intentionally_stopped, profile):
            _log.info(
                "cron fire dropped: gateway for profile %r is deliberately "
                "stopped (desired_state=stopped); job %s will resume via "
                "Chronos reconcile on next gateway start",
                profile, job_id,
            )
            return JSONResponse(
                {
                    "status": "gateway_stopped",
                    "detail": "gateway deliberately stopped; fire dropped, jobs re-arm on next gateway start",
                    "job_id": job_id,
                    "profile": profile,
                },
                status_code=200,
            )
        return JSONResponse(
            {"error": "gateway unreachable; retry", "job_id": job_id, "profile": profile},
            status_code=503,
            headers={"Retry-After": str(_CRON_FIRE_RETRY_AFTER_SECONDS)},
        )
    status_code, gateway_body = forwarded
    if isinstance(gateway_body, dict):
        gateway_body.setdefault("job_id", job_id)
    # The gateway's own 503s (draining, admission failure) are equally transient.
    headers = {"Retry-After": str(_CRON_FIRE_RETRY_AFTER_SECONDS)} if status_code == 503 else None
    return JSONResponse(gateway_body, status_code=status_code, headers=headers)


def _blueprint_catalog_sync(profile: Optional[str]) -> list:
    """Built-in + ``profile``'s plugin blueprints, with the ``deliver`` slot's options rewritten
    from that profile's configured gateway platforms. Plugin discovery can import plugin code, so
    this runs off the event loop, inside the profile scope that picks the plugin manager."""
    from cron.blueprint_catalog import blueprint_catalog_entry, blueprint_prefill, list_blueprints

    with _config_profile_scope(profile):  # an unknown ?profile= raises the scope's 404
        catalog = list_blueprints()
        deliver_options = None
        try:
            from cron.scheduler_delivery import cron_delivery_targets

            platforms = [t["id"] for t in cron_delivery_targets() if t.get("id")]
            deliver_options = ["origin", "local", *platforms]
        except Exception:  # health: allow BLE001 -- gateway targets are optional; static options are the fallback
            _log.debug("cron_delivery_targets unavailable; using static deliver options", exc_info=True)

    entries = []
    for r in catalog:
        entry = blueprint_catalog_entry(r)
        entry["prefill"] = blueprint_prefill(r)
        if deliver_options:
            for f in entry.get("fields", []):
                if f.get("name") == "deliver":
                    f["options"] = deliver_options
        entries.append(entry)
    return entries


def _blueprint_catalog_cached_sync(profile: Optional[str]) -> tuple[bytes, str]:
    from hermes_cli.secret_snapshot import secret_snapshot_batch
    from cron.blueprint_catalog import list_blueprints

    with _config_profile_scope(profile):
        home = Path(_get_hermes_home())
        key = (
            str(home),
            profile or "",
            _cron_stat_sig(home / "config.yaml"),
            _cron_stat_sig(home / ".env"),
            _cron_stat_sig(home / "plugins"),
            id(list_blueprints),
        )
        hit = _cron_cache_get(_CRON_BLUEPRINTS_CACHE, key, _CRON_META_TTL_S)
        if hit is not None:
            return hit

        with secret_snapshot_batch():
            entries = _blueprint_catalog_sync(profile)
        return _cron_cache_put(_CRON_BLUEPRINTS_CACHE, key, {"blueprints": entries})


@router.get("/api/cron/blueprints")
async def list_cron_blueprints(profile: Optional[str] = None, request: Request = None):  # type: ignore[assignment]
    """Blueprint catalog (built-ins + the profile's plugin blueprints) as form schemas."""
    try:
        body, etag = await _run_cron_dashboard_io(_blueprint_catalog_cached_sync, profile)
        return _cron_json_response(request, body, etag)
    except HTTPException:
        raise
    except Exception as e:
        _log.exception("GET /api/cron/blueprints failed")
        raise HTTPException(status_code=500, detail=str(e))


def _blueprint_for_profile(key: str, profile: Optional[str]):
    from cron.blueprint_catalog import get_blueprint

    with _config_profile_scope(profile):
        return get_blueprint(key)


@router.post("/api/cron/blueprints/instantiate")
async def instantiate_blueprint(body: AutomationBlueprintInstantiate, profile: str = "default"):
    """Fill a blueprint's slots and create the cron job (form-submit path)."""
    try:
        from cron.blueprint_catalog import BlueprintFillError, fill_blueprint

        blueprint = await _run_cron_dashboard_io(_blueprint_for_profile, body.blueprint, profile)
        if blueprint is None:
            raise HTTPException(status_code=404, detail=f"Unknown blueprint: {body.blueprint}")
        try:
            spec = fill_blueprint(blueprint, body.values)
        except BlueprintFillError as exc:  # field-level error — 422 so the form shows it inline
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        # Blueprint jobs deliver to the dashboard's configured target by default;
        # the form's deliver slot overrides via spec["deliver"].
        spec.pop("origin", None)
        # Slot values are user text interpolated into the stored prompt; the
        # blueprint path must not bypass the tool path's prompt/deliver guards.
        await _run_cron_dashboard_io(_validate_dashboard_cron_security, profile, spec)
        # Off-loop like the siblings; partial keeps **spec keys from colliding
        # with the wrapper's own parameters.
        _create = functools.partial(_call_cron_for_profile, profile, "create_job", **spec)
        created = await _run_cron_dashboard_io(_create)
        # Reconcile the profile-scoped provider (file I/O + NAS calls) off-loop.
        await _run_cron_dashboard_io(_notify_cron_provider_for_profile, profile)
        _invalidate_cron_jobs_cache()
        return created
    except HTTPException:
        raise
    except Exception as e:
        _raise_if_cron_registration_error(e)
        _log.exception("POST /api/cron/blueprints/instantiate failed")
        raise HTTPException(status_code=400, detail=str(e))
