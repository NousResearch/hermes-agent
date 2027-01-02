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
from typing import Any, Optional

from cron.executions import FIRER_FINISHED_STATES, get_execution
from cron.jobs import EMPTY_PAYLOAD_ERROR, job_payload_is_empty
from cron.monitor import commit_staged_monitor_state, job_has_monitor, note_run_change
from cron import scheduler_authority as authority
from cron.scheduler_authority import journal_path
from hermes_constants import get_hermes_home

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
    # An agent the catalog removed: its routines are paused once. A sibling or the agent list may have
    # done it after this fire was claimed, so the stored routine decides, not who paused it.
    from hermes_cli.marketplace import recall  # health: allow PLC0415 -- the catalog loads on first fire

    recalled = recall.find_recall(get_hermes_home())
    if recalled is not None:
        recall.pause_routines(get_hermes_home(), recalled)
        why = recall.held_reason(get_hermes_home(), job_id)
        if why is not None:
            s.logger.error("Job '%s': %s", job_id, why)
            return s._blocked_result(job_id, job_name, why), None, None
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
        note_run_change(job, to_commit, monitor_context or "")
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
            return (True, "", s.SILENT_MARKER, None), None, None
    return None, monitor_context, prerun_script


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
