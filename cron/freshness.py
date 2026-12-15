"""Source freshness for opted-in digest jobs.

A job opts in with ``freshness = {"cutoff": "same_day" | "<N>h", "action": "warn" | "hold"}``.
Its pre-run script declares what the run is about on the same last-line JSON object the wake
gate reads: ``{"sourceTime": "<ISO>"}`` and/or ``{"coverage": {"from": "<ISO>", "to": "<ISO>"}}``.

The verdict is judged once per execution from that declaration, never from when the run
executed: a source with no declared time is ``unknown`` (never presumed fresh), and a re-run
over the same source is judged from the source's own time again. ``hold`` withholds a stale or
unknown run before the agent spends anything; ``warn`` delivers it behind a one-line notice.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Literal, Optional

from hermes_time import now as _hermes_now

Action = Literal["warn", "hold"]
Verdict = Literal["fresh", "stale", "unknown"]

SAME_DAY = "same_day"
_HOURS = re.compile(r"^(\d{1,3})h$")
MAX_HOURS = 24 * 14


@dataclass(frozen=True)
class FreshnessRule:
    cutoff: str
    action: Action

    def as_dict(self) -> dict[str, str]:
        return {"cutoff": self.cutoff, "action": self.action}


@dataclass(frozen=True)
class SourceStamp:
    source_time: Optional[datetime]
    coverage_from: Optional[datetime]
    coverage_to: Optional[datetime]

    @property
    def effective(self) -> Optional[datetime]:
        """The instant the briefing's content dates from: the declared source time, else the
        end of the declared coverage interval."""
        return self.source_time or self.coverage_to


def normalize_freshness(value: Any) -> Optional[dict[str, str]]:
    """Validate a job's ``freshness`` field; None/''/'off' clears it. Raises ValueError."""
    if value in (None, "", "off", False):
        return None
    if not isinstance(value, dict):
        raise ValueError("freshness must be an object like {'cutoff': 'same_day', 'action': 'warn'}.")
    cutoff = str(value.get("cutoff") or "").strip().lower()
    action = str(value.get("action") or "warn").strip().lower()
    hours = _HOURS.match(cutoff)
    if cutoff != SAME_DAY and not (hours and 1 <= int(hours.group(1)) <= MAX_HOURS):
        raise ValueError(f"freshness cutoff must be 'same_day' or '<N>h' (1-{MAX_HOURS}), got {cutoff!r}.")
    if action not in ("warn", "hold"):
        raise ValueError(f"freshness action must be 'warn' or 'hold', got {action!r}.")
    return {"cutoff": cutoff, "action": action}


def rule_for_job(job: dict) -> Optional[FreshnessRule]:
    """The job's opted-in rule, or None. A corrupt stored value disables the check."""
    try:
        normalized = normalize_freshness(job.get("freshness"))
    except ValueError:
        return None
    if not normalized:
        return None
    return FreshnessRule(normalized["cutoff"], "hold" if normalized["action"] == "hold" else "warn")


def _instant(value: Any, zone) -> Optional[datetime]:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.strip())
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=zone)


def read_source_stamp(script_output: Optional[str], zone) -> SourceStamp:
    """The source time and coverage a script declared on its last-line JSON object."""
    lines = [line for line in (script_output or "").splitlines() if line.strip()]
    try:
        gate = json.loads(lines[-1]) if lines else None
    except (json.JSONDecodeError, ValueError):
        gate = None
    if not isinstance(gate, dict):
        return SourceStamp(None, None, None)
    coverage = gate.get("coverage") if isinstance(gate.get("coverage"), dict) else {}
    return SourceStamp(
        _instant(gate.get("sourceTime"), zone),
        _instant(coverage.get("from"), zone),
        _instant(coverage.get("to"), zone),
    )


def judge(rule: FreshnessRule, stamp: SourceStamp, now: datetime) -> Verdict:
    """Fresh/stale from the declared source time against the cutoff; unknown without one."""
    source = stamp.effective
    if source is None:
        return "unknown"
    if rule.cutoff == SAME_DAY:
        return "fresh" if source.astimezone(now.tzinfo).date() == now.date() else "stale"
    hours = int(rule.cutoff[:-1])
    return "fresh" if now - source <= timedelta(hours=hours) else "stale"


def _iso(value: Optional[datetime]) -> Optional[str]:
    return value.isoformat() if value else None


def assess(job: dict, script_output: Optional[str]) -> Optional[dict[str, Any]]:
    """The run's freshness record for an opted-in job, or None when the job did not opt in."""
    rule = rule_for_job(job)
    if rule is None:
        return None
    from cron.jobs_time import zone_for_job

    now = _hermes_now()
    zone = zone_for_job(job) or now.tzinfo
    now = now.astimezone(zone)
    stamp = read_source_stamp(script_output, zone)
    verdict = judge(rule, stamp, now)
    return {
        **rule.as_dict(),
        "verdict": verdict,
        "held": verdict != "fresh" and rule.action == "hold",
        "source_time": _iso(stamp.source_time),
        "coverage_from": _iso(stamp.coverage_from),
        "coverage_to": _iso(stamp.coverage_to),
        "judged_at": now.isoformat(),
    }


def _describe(record: dict[str, Any]) -> str:
    source = _instant(record.get("source_time") or record.get("coverage_to"), None)
    rule = "today" if record["cutoff"] == SAME_DAY else f"the last {record['cutoff'][:-1]} hours"
    if source is None:
        return f"the source declared no date, so it can't be shown to be from {rule}."
    return f"the source dates from {source.strftime('%Y-%m-%d %H:%M')}, older than {rule}."


def notice(record: Optional[dict[str, Any]]) -> str:
    """The one-line warning a ``warn`` run carries ahead of its briefing; '' when fresh."""
    if not record or record["verdict"] == "fresh":
        return ""
    head = "⚠️ Stale source" if record["verdict"] == "stale" else "⚠️ Source date unknown"
    return f"{head}: {_describe(record)}"


def held_doc(job_name: str, job_id: str, record: dict[str, Any]) -> str:
    """The audit document a held run leaves in place of a briefing."""
    return (
        f"# Cron Job: {job_name}\n\n**Job ID:** {job_id}\n"
        f"**Run Time:** {_hermes_now().strftime('%Y-%m-%d %H:%M:%S')}\n"
        "**Status:** held (stale source)\n\n"
        f"Held before delivery: {_describe(record)}\n"
    )


def gate(job: dict, job_id: str, job_name: str, script_output: Optional[str]) -> Optional[dict]:
    """Judge and record this execution's freshness; return the record when the run is held."""
    record = assess(job, script_output)
    if record is None:
        return None
    if job.get("execution_id"):
        from cron.executions import record_execution_freshness

        record_execution_freshness(str(job["execution_id"]), record)
    job["_freshness"] = record
    return record if record["held"] else None
