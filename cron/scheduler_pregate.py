"""Pre-agent cron gates, run by the firing scheduler BEFORE gateway admission (#140222).

An agent cron fire is admitted into the gateway (session row, local-policy receipt, admission)
before ``run_job`` builds the agent. The gates that decide no agent runs (config check, empty
payload, monitor gate, ``wakeAgent`` script gate, empty script output) used to run only after that
admission, so every suppressed tick of a monitor or script-gated job left a session behind.

The firer now evaluates them first, when the owner that will execute the fire is provably this code
version: the owner bound in this process (``owner_for_home``), or an external worker whose spawning
gateway says it consumes the handoff. A suppressed fire returns its result with nothing admitted. A
fire that passes forwards its gate output ``{monitor_context, prerun_script}`` in the fire's
admission journal record (not its params, so the wire and journal identity are unchanged), and the
owner consumes it instead of running the script or the monitor source again. An identity whose
journal already exists (exact retry) is never pre-gated, and an owner that finds no forwarded
output (an old firer, ``hermes cron run`` against a remote gateway) runs the gates itself as before.
"""
from __future__ import annotations

import json
from typing import Any, Optional

from cron.executions import FIRER_FINISHED_STATES, get_execution
from cron.jobs import EMPTY_PAYLOAD_ERROR, job_payload_is_empty
from cron.monitor import job_has_monitor
from cron import scheduler_authority as authority
from cron.scheduler_authority import journal_path
from hermes_constants import get_hermes_home

_owner_consumes_pregate = False


def mark_owner_consumes_pregate() -> None:
    """An external worker whose spawning gateway consumes the forwarded gate output."""
    global _owner_consumes_pregate
    _owner_consumes_pregate = True


def run_pre_agent_gates(job: dict, job_id: str, job_name: str, extra_prompt: Optional[str], cancel_event,
                        prepared: Optional[dict] = None) -> tuple[Optional[tuple], Optional[str], Optional[tuple]]:
    """Every gate before the prompt is built, for an agent job: ``(early_result, monitor_context,
    prerun_script)``. With *prepared* (the firer's forwarded output) the monitor source and the
    script are not run again."""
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
    if prepared is not None and prepared["monitor_ok"]:
        monitor_context = prepared["monitor_context"]
    else:
        early, _extra, monitor_context = s._apply_monitor_gate(job, job_id, job_name, extra_prompt)
        if early is not None:
            return early, None, None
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


def _pregate_applies(job: dict, execution_id: Optional[str]) -> bool:
    from gateway.session_cron import owner_for_home  # health: allow PLC0415 -- cron never imports the gateway at module load (scheduler_authority does the same)

    if not (job_has_monitor(job) or str(job.get("script") or "").strip()):
        return False
    if owner_for_home(get_hermes_home()) is None and not _owner_consumes_pregate:
        return False  # the owner may predate the handoff: it would run the gates again
    request_id = execution_id or job.get("execution_id")
    if not request_id:
        return True
    # An identity already admitted (a journal awaiting its receipt) or already booked (a finished
    # ledger row) keeps the decision its first attempt made: gates never run twice for one fire.
    row = get_execution(request_id)
    return not journal_path(job["id"], request_id).exists() and not (
        row is not None and row["status"] in FIRER_FINISHED_STATES)


def pregate_and_submit(job: dict, *, extra_prompt: Optional[str], cancel_event, execution_id: Optional[str]):
    """``run_job``'s firer side for an agent job: gate first, admit only a fire that will run."""

    if not _pregate_applies(job, execution_id):
        return authority.run_canonical_job(job, extra_prompt=extra_prompt, cancel_event=cancel_event,
                                           execution_id=execution_id)
    job_id = job["id"]
    job_name = str(job.get("name") or job.get("prompt") or job_id or "cron job")
    early, monitor_context, prerun_script = run_pre_agent_gates(job, job_id, job_name, extra_prompt, cancel_event)
    if early is not None:
        return early
    prepared = {"monitor_context": monitor_context, "gate_inputs": _gate_inputs(job),
                "prerun_script": None if prerun_script is None else list(prerun_script)}
    return authority.run_canonical_job(job, extra_prompt=extra_prompt, cancel_event=cancel_event,
                                       execution_id=execution_id, prepared=prepared)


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
    # check whose inputs changed. The monitor already saved its new hash, so its result is kept
    # whenever its own source is unchanged (rerunning it would read the change as no_change).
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
    if context is not None and not isinstance(context, str):
        return None
    if script is not None and not (isinstance(script, list) and len(script) == 2
                                   and isinstance(script[0], bool) and isinstance(script[1], str)):
        return None
    return {"monitor_context": context, "prerun_script": script}
