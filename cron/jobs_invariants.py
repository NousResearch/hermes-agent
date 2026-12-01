"""Execution-mode invariants every cron job definition must satisfy.

``create_job`` and ``update_job`` (``cron/jobs.py``) both run these, so an update cannot
bypass a rule the create door enforces.
"""
from typing import Any, Optional

from hermes_constants import display_hermes_home, get_hermes_home
from cron.jobs_normalize import _normalize_job_optional_text
from tools.path_security import validate_within_dir

NO_AGENT_WITHOUT_SCRIPT_ERROR = (
    "no_agent=True requires a script — with no agent and no script "
    "there is nothing for the job to run."
)

SCRIPT_IS_COMMAND_LINE_ERROR = (
    "script must name a file under {scripts_dir} (e.g. 'watchdog.sh'), not a shell command line: "
    "{script!r} has no such file. Write the command into a script there and pass its filename."
)


def _validate_job_mode_invariants(
    monitor_script: Optional[str],
    monitor_url: Optional[str],
    no_agent: bool,
    script: Optional[str],
    *, armed: bool,
) -> None:
    """Execution-mode invariants shared by create_job and update_job (no bypass via the update
    door)."""
    if monitor_script and monitor_url:
        raise ValueError(
            "monitor_script and monitor_url are mutually exclusive — a job "
            "can only have one monitor source.")
    if (monitor_script or monitor_url) and no_agent:
        raise ValueError(
            "monitor_script/monitor_url cannot be combined with no_agent=True — "
            "the whole point of a monitor job is to suppress or wake the AGENT "
            "based on source changes. Use a plain no_agent script job instead.")
    if no_agent and not script:
        raise ValueError(NO_AGENT_WITHOUT_SCRIPT_ERROR)
    if script and _script_is_command_line(script):
        raise ValueError(SCRIPT_IS_COMMAND_LINE_ERROR.format(
            scripts_dir=display_hermes_home() + "/scripts/", script=script))
    if no_agent and script:
        error = _validate_cron_script_path(
            script, require_file=armed, require_readable=armed)
        if error:
            raise ValueError(error)


def validate_job_mode_update(updated: dict[str, Any], updates: dict[str, Any]) -> None:
    """Recheck merged definitions when changing mode or arming, never block a pause.

    A metadata update can also arm a legacy record through _fill_missing_next_run.
    Existing inactive records must remain pausable and repairable without a ready file.
    """
    armed = bool(updated.get("enabled", True)) and updated.get("state") != "paused"
    mode_changed = {"monitor_script", "monitor_url", "no_agent", "script"}.intersection(updates)
    arming_changed = {"enabled", "state", "next_run_at", "schedule", "timezone"}.intersection(updates)
    if mode_changed or (armed and (arming_changed or not updated.get("next_run_at"))):
        _validate_job_mode_invariants(
            updated.get("monitor_script") or None,
            updated.get("monitor_url") or None,
            bool(updated.get("no_agent")),
            _normalize_job_optional_text(updated.get("script")), armed=armed)


def _validate_cron_script_path(
    script: Optional[str], *, require_file: bool = True, require_readable: bool = False,
) -> Optional[str]:
    """Require a profile-contained relative path, and a readable file before arming.

    A paused no-agent definition may name a file that will be provisioned later;
    containment still applies. Tool callers retain their existing file-only check;
    storage callers explicitly require readability before no-agent activation.
    Validation never creates a directory or provisions a profile.
    """
    if not script or not script.strip():
        return None
    raw = script.strip()
    scripts_dir = get_hermes_home() / "scripts"
    if raw.startswith(("/", "~")) or (len(raw) >= 2 and raw[1] == ":"):
        return (
            f"Script path must be relative to {scripts_dir}/. "
            f"Got absolute or home-relative path: {raw!r}. "
            f"Place scripts in {scripts_dir}/ and use just the filename.")
    resolved_script = scripts_dir / raw
    if validate_within_dir(resolved_script, scripts_dir):
        return f"Script path escapes the scripts directory via traversal: {raw!r}"
    if not require_file and not require_readable:
        return None
    if not resolved_script.is_file():
        return (
            f"Script file not found: {resolved_script}. "
            f"Create it in {scripts_dir}/ first.")
    if require_readable:
        try:
            with resolved_script.open("rb"):
                pass
        except OSError:
            return f"Script file cannot be read: {resolved_script}. Check its permissions."
    return None


def validate_schedule_knobs(
    schedule: dict, timezone: Optional[str], grace_minutes: Optional[int],
) -> None:
    """Per-job schedule knobs (``timezone``/``grace_minutes``) are validated at BOTH doors —
    ``create_job`` and ``update_job`` — so an update cannot store a schedule knob a create
    would reject.

    Raises ValueError for an unknown IANA zone, and for ``grace_minutes`` on a schedule that has
    no wall clock to be late for (``once``/``interval``): the catch-up window only means
    something to a recurring cron cadence, so accepting it silently would suggest an effect it
    cannot have.
    """
    from cron.jobs_time import normalize_grace_minutes, normalize_timezone

    normalize_timezone(timezone)
    minutes = normalize_grace_minutes(grace_minutes)
    if minutes is None:
        return
    kind = (schedule or {}).get("kind")
    if kind != "cron":
        raise ValueError(
            f"grace_minutes only applies to cron schedules (a fixed wall clock that can be "
            f"missed); this job's schedule kind is {kind!r}.")


def _script_is_command_line(script: str) -> bool:
    """A ``script`` with whitespace that resolves to no file is a command line (``echo hi``),
    not a path; run every tick it would deliver "Script not found" as the payload. A plain
    missing filename stays creatable for agent jobs or paused setup (doctor reports it)."""
    if not any(ch.isspace() for ch in script.strip()):
        return False
    from cron.lifecycle_guard import _resolve_script_path
    path = _resolve_script_path(script)
    return path is None or not path.is_file()
