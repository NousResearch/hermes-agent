"""Pre-agent cron gates, run by the firing scheduler BEFORE gateway admission (#140222).

An agent cron fire is admitted into the gateway (session row, local-policy receipt, admission)
before ``run_job`` builds the agent. The gates that decide no agent runs (config check, empty
payload, monitor gate, ``wakeAgent`` script gate, empty script output) used to run only after that
admission, so every suppressed tick of a monitor or script-gated job left a session behind.

The firer now evaluates them first, as a pure observation, and only when the owner receiving the
submission affirms it consumes forwarded output (``run_canonical_job`` negotiates that on the
connection itself). A suppressed fire returns with nothing admitted. A passing fire forwards
``{monitor_context, monitor_state, prerun_script, gate_inputs}`` on its admission journal record (not
its params: wire shape and journal identity are unchanged). For an admitted run the owner commits
the staged hash when it accepts and executes it, over the pre-fire baseline, so a refused, draining
or uncertain admission loses no change. The one firer-side commit is a definitive script
suppression (``wakeAgent=false`` or empty output): nothing will be admitted, so the firer commits
the staged observation itself under its original claim and baseline. A finished ledger identity is only
observed, never submitted or gated again.
"""
from __future__ import annotations

import json
import logging
from typing import Any, Optional

from cron.executions import FIRER_FINISHED_STATES, get_execution
from cron.jobs import EMPTY_PAYLOAD_ERROR, job_payload_is_empty
from cron.monitor import commit_staged_monitor_state, job_has_monitor
from cron import scheduler_authority as authority
from cron.scheduler_authority import journal_path
from cron.scheduler_quiet import note_quiet
from hermes_constants import get_hermes_home

# Log-record parity with the origin module.
logger = logging.getLogger("cron.scheduler")


def run_pre_agent_gates(job: dict, job_id: str, job_name: str, extra_prompt: Optional[str], cancel_event,
                        prepared: Optional[dict] = None, staged: Optional[list] = None,
                        ) -> tuple[Optional[tuple], Optional[str], Optional[tuple]]:
    """Every gate before the prompt is built, for an agent job: ``(early_result, monitor_context,
    prerun_script)``. With *prepared* (the firer's forwarded output, read by the owner that accepted
    the run) the monitor source and the script are not run again and the staged monitor change is
    committed now. With *staged* (the firer) the monitor is only observed: its change is appended."""
    from cron import scheduler as s  # health: allow PLC0415 -- scheduler imports this module; its gate helpers stay patchable there
    from hermes_cli.config import InvalidUserConfigError, require_parseable_user_config  # health: allow PLC0415 -- config stack loads on first fire, as in run_job

    # Fail closed on a corrupt config.yaml: defaults would let auto-detection bill a provider the
    # user never chose. Escape hatch: HERMES_IGNORE_USER_CONFIG=1.
    try:
        require_parseable_user_config()
    except InvalidUserConfigError as exc:
        s.logger.error("Job '%s': refusing to run — %s", job_id, exc)
        return (False, f"# Cron Job: {job_name}\n\nError: {exc}\n", "", str(exc)), None, None
    # Legacy / hand-edited job with nothing to run: pause it instead of waking the LLM every fire.
    if job_payload_is_empty(job):
        return s._block_and_pause_job(job_id, job_name, EMPTY_PAYLOAD_ERROR), None, None
    script_path = job.get("script")
    to_commit = None
    if prepared is not None and prepared["monitor_ok"]:
        monitor_context, to_commit = prepared["monitor_context"], prepared["monitor_state"]
    else:
        # An owner rechecking an edited monitor source stages too: it commits below, under the
        # firer's claim, like a forwarded change.
        restage: Optional[list] = [] if prepared is not None else staged
        early, _extra, monitor_context = s._apply_monitor_gate(job, job_id, job_name, extra_prompt, restage)
        if early is not None:
            return early, None, None
        if prepared is not None and restage:
            to_commit = restage[0]
    if to_commit is not None and prepared is not None:
        if not commit_staged_monitor_state(job_id, to_commit, prepared["claim_by"]):
            # This fire lost its claim, or a newer run already published (overlap after an expiry).
            s.logger.info("Job '%s': monitor change already published by another run, skipping agent", job_id)
            s.note_cron_skipped(job)
            return (True, "", s.SILENT_MARKER, None), None, None
    prerun_script = None
    if prepared is not None and prepared["prerun_script"] is not None:
        prerun_script = tuple(prepared["prerun_script"])
    # The script runs once; its result feeds _build_job_prompt. The session store opens only after
    # every early return here (#96290).
    if prerun_script is None and script_path:
        prerun_script = s._run_job_script_with_claim_heartbeat(
            job, script_path, workdir=s._resolve_job_workdir(job, job_id), cancel_event=cancel_event)
    if prerun_script is not None and script_path:
        ran_ok, output = prerun_script
        if ran_ok and (not output or not s._parse_wake_gate(output)) and staged:
            # A definitive script suppression: nothing will be admitted, so the firer itself commits
            # the monitor change it observed (under its claim and baseline), as main stores it.
            claim = job.get("fire_claim")
            commit_staged_monitor_state(job_id, staged[0], claim.get("by") if isinstance(claim, dict) else None)
        if ran_ok and not s._parse_wake_gate(output):
            s.logger.info("Job '%s' (ID: %s): wakeAgent=false, skipping agent run", job_name, job_id)
            s.note_cron_skipped(job)
            note_quiet(job, "script_gate")
            silent_doc = (
                f"# Cron Job: {job_name}\n\n"
                f"**Job ID:** {job_id}\n"
                f"**Run Time:** {s._hermes_now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
                "Script gate returned `wakeAgent=false` — agent skipped.\n"
            )
            return (True, silent_doc, s.SILENT_MARKER, None), None, None
        if ran_ok and not output:
            s.logger.info("Job '%s': script produced no output, skipping AI call.", job_name)
            s.note_cron_skipped(job)
            note_quiet(job, "script_empty")
            empty_doc = (f"{s._job_doc_header(job_name, job_id, s._hermes_now().strftime('%Y-%m-%d %H:%M:%S'), 'script')}"
                         "**Status:** silent (empty output)\n")
            return (True, empty_doc, s.SILENT_MARKER, None), None, None
    return None, monitor_context, prerun_script


def _run_no_agent_job(
    job: dict, job_id: str, job_name: str, cancel_event,
) -> tuple[bool, str, str, Optional[str]]:
    """no_agent short-circuit — the script IS the job (no AIAgent, no tokens). stdout → delivered
    verbatim; empty stdout or wakeAgent=false → silent success; non-zero exit/timeout → error alert.
    """
    from cron import scheduler as s  # health: allow PLC0415 -- scheduler imports this module; its helpers stay patchable there

    s.prepare_no_agent_delivery(job, job_id)  # .env + delivery code loaded before the script runs
    script_path = job.get("script")
    # Legacy/hand-edited no_agent job without a script: pause it, or it re-fires every tick.
    if not str(script_path or "").strip():
        from cron.jobs_invariants import NO_AGENT_WITHOUT_SCRIPT_ERROR  # health: allow PLC0415 -- only a broken legacy job needs it

        return s._block_and_pause_job(job_id, job_name, NO_AGENT_WITHOUT_SCRIPT_ERROR)

    # Pass workdir as subprocess cwd; never os.chdir() (leaks into concurrent gateway sessions).
    _job_workdir = s._resolve_job_workdir(job, job_id)
    try:
        ok, output = s._run_job_script_with_claim_heartbeat(
            job, script_path, workdir=_job_workdir, cancel_event=cancel_event)
    except Exception as exc:
        logger.exception("Job '%s': script execution raised unexpectedly", job_id)
        ok, output = False, f"Script execution failed: {exc}"

    now_iso = s._hermes_now().strftime("%Y-%m-%d %H:%M:%S")
    header = s._job_doc_header(job_name, job_id, now_iso, "no_agent (script)")

    if not ok:
        # Deliver the error: a silently broken watchdog is the worst-case outcome.
        alert = (
            f"⚠ Cron watchdog '{job_name}' script failed\n\n"
            f"{output}\n\n"
            f"Time: {now_iso}"
        )
        return False, f"{header}**Status:** script failed\n\n{output}\n", alert, output

    # wakeAgent=false is a silent signal, same as empty stdout.
    if not s._parse_wake_gate(output):
        logger.info("Job '%s' (no_agent): wakeAgent=false gate — silent run", job_id)
        note_quiet(job, "script_gate")
        return True, f"{header}**Status:** silent (wakeAgent=false)\n", s.SILENT_MARKER, None

    if not output.strip():
        logger.info("Job '%s' (no_agent): empty stdout — silent run", job_id)
        note_quiet(job, "script_empty")
        return True, f"{header}**Status:** silent (empty output)\n", s.SILENT_MARKER, None

    return True, f"{header}\n---\n\n{output}\n", output, None


def _apply_monitor_gate(
    job: dict, job_id: str, job_name: str, extra_prompt: Optional[str], staged: Optional[list] = None,
) -> tuple[Optional[tuple], Optional[str], Optional[str]]:
    """Monitor gate (hash-suppressed change detection). Must run BEFORE any agent machinery so an
    unchanged tick costs no LLM/delivery. Returns ``(early_result | None, extra_prompt,
    monitor_context)``. Monitor context is runtime data and must remain distinct from a
    user-authored ``extra_prompt`` so the prompt scanner keeps its strict user-input boundary.
    """
    from cron import scheduler as s  # health: allow PLC0415 -- scheduler imports this module; its helpers stay patchable there
    from cron.monitor import check_monitor  # health: allow PLC0415 -- resolved per call so cron.monitor.check_monitor stays patchable

    if not job_has_monitor(job):
        return None, extra_prompt, None
    _mon = check_monitor(job, commit=staged is None)  # ``staged``: observe only, hand the new state back
    if staged is not None and _mon.staged is not None:
        staged.append(_mon.staged)
    _mon_now = s._hermes_now().strftime("%Y-%m-%d %H:%M:%S")
    header = s._job_doc_header(job_name, job_id, _mon_now, "monitor")
    if not _mon.ok:
        # Source failure is an ERROR, never a change: alert so a broken monitor can't silently
        # stop watching. Stored hash untouched.
        logger.error("Job '%s': monitor source failed: %s", job_id, _mon.error)
        _mon_alert = (
            f"⚠ Cron monitor '{job_name}' source failed\n\n"
            f"{_mon.error}\n\n"
            f"Time: {_mon_now}"
        )
        return (
            False, f"{header}**Status:** monitor source failed\n\n{_mon.error}\n", _mon_alert, _mon.error,
        ), extra_prompt, None
    if not _mon.changed:
        # Unchanged: silent no_change tick (ledger doc kept; SILENT_MARKER blocks delivery).
        logger.info("Job '%s': monitor output unchanged — suppressing agent run", job_id)
        note_quiet(job, "monitor_unchanged")
        return (
            True, f"{header}**Status:** no_change (agent run suppressed)\n", s.SILENT_MARKER, None,
        ), extra_prompt, None
    # Changed (or first run): pass monitor output through the runtime-data seam. Keep any manual
    # per-run prompt separate: it remains user input and is therefore still strict-scanned.
    return None, extra_prompt, _mon.context_block


_MONITOR_FIELDS = ("monitor_script", "monitor_url", "interpreter", "workdir")
_SCRIPT_FIELDS = ("script", "interpreter", "workdir")


def _gate_inputs(job: dict) -> dict:
    """The job fields each forwarded result was computed from."""
    return {"monitor": {f: job.get(f) for f in _MONITOR_FIELDS}, "script": {f: job.get(f) for f in _SCRIPT_FIELDS}}


def _firer_gates(job: dict, extra_prompt: Optional[str], cancel_event) -> tuple[Optional[tuple], Optional[dict]]:
    job_id = job["id"]
    job_name = str(job.get("name") or job.get("prompt") or job_id or "cron job")
    staged: list = []
    early, monitor_context, prerun_script = run_pre_agent_gates(
        job, job_id, job_name, extra_prompt, cancel_event, staged=staged)
    if early is not None:
        return early, None
    claim = job.get("fire_claim")  # the firer's own claim, not the job the owner reloads at admission
    return None, {"monitor_context": monitor_context, "monitor_state": staged[0] if staged else None,
                  "claim_by": claim.get("by") if isinstance(claim, dict) else None,
                  "gate_inputs": _gate_inputs(job),
                  "prerun_script": None if prerun_script is None else list(prerun_script)}


def pregate_and_submit(job: dict, *, extra_prompt: Optional[str], cancel_event, execution_id: Optional[str]):
    """``run_job``'s firer side for an agent job: gate first, admit only a fire that will run."""
    kwargs: dict[str, Any] = {}
    request_id = execution_id or job.get("execution_id")
    admitted = bool(request_id) and journal_path(job["id"], request_id).exists()
    row = get_execution(request_id) if request_id else None
    if row is not None and row["status"] in FIRER_FINISHED_STATES:
        # Already booked (even with its journal retained): observe its admission if it has one,
        # else return the refusal or result it booked. Never rerun its gates or start an agent.
        from cron.scheduler import SILENT_MARKER  # health: allow PLC0415 -- scheduler imports this module
        completed = row["status"] == "completed"
        kwargs["booked"] = (completed, "", SILENT_MARKER if completed else "", row["error"])
    elif not admitted and (job_has_monitor(job) or str(job.get("script") or "").strip()):
        kwargs["pregate"] = lambda: _firer_gates(job, extra_prompt, cancel_event)
    return authority.run_canonical_job(job, extra_prompt=extra_prompt, cancel_event=cancel_event,
                                       execution_id=execution_id, **kwargs)


def owner_prepared(owner_execution: Optional[tuple], job: dict, extra_prompt: Optional[str]) -> Optional[dict]:
    """The gate output the firer forwarded for this owner execution, or None (run the gates)."""
    if owner_execution is None:
        return None
    execution_id = owner_execution[3]
    try:
        record = json.loads(journal_path(job["id"], execution_id).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    if not isinstance(record, dict) or record.get("params") != {
            "job_id": job["id"], "request_id": execution_id, "extra_prompt": extra_prompt}:
        return None
    prepared = _valid_prepared(record.get("prepared"))
    if prepared is None:
        return None
    # A job edited between the firer's gates and admission froze other sources: rerun only the
    # check whose inputs changed. Nothing was committed by the firer, so a rerun monitor diffs
    # against the pre-fire baseline.
    inputs = record["prepared"].get("gate_inputs") or {}
    now = _gate_inputs(job)
    prepared["monitor_ok"] = inputs.get("monitor") == now["monitor"]
    if inputs.get("script") != now["script"]:
        prepared["prerun_script"] = None
    return prepared


def _valid_prepared(prepared: Any) -> Optional[dict]:
    if not isinstance(prepared, dict):
        return None
    context, script = prepared.get("monitor_context"), prepared.get("prerun_script")
    state, claim_by = prepared.get("monitor_state"), prepared.get("claim_by")
    if claim_by is not None and not isinstance(claim_by, str):
        return None
    if context is not None and not isinstance(context, str):
        return None
    if state is not None and not (isinstance(state, dict) and isinstance(state.get("hash"), str)
                                  and isinstance(state.get("output"), str)
                                  and (state.get("baseline") is None or isinstance(state["baseline"], str))):
        return None
    if script is not None and not (isinstance(script, list) and len(script) == 2
                                   and isinstance(script[0], bool) and isinstance(script[1], str)):
        return None
    return {"monitor_context": context, "monitor_state": state, "claim_by": claim_by, "prerun_script": script}
