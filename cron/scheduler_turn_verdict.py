"""Turn-level failure evidence shared by cron execution and receipt recovery."""
import logging
from typing import Optional

CRON_FAILURE_MARKER = "[CRON_FAILURE]"
CRON_INCOMPLETE_MARKER = "[CRON_INCOMPLETE]"


def _cron_failure_marker_error(text: str) -> Optional[str]:
    """Only the exact, standalone first line declares failure; keep the rest as evidence."""
    lines = (text or "").splitlines()
    if not lines or lines[0].rstrip() != CRON_FAILURE_MARKER:
        return None
    evidence = "\n".join(lines[1:]).strip()
    return evidence or "Cron agent reported failure."


def _cron_incomplete_handoff(text: str) -> Optional[tuple[str, str]]:
    """Parse a first-line incomplete handoff into ``(reason, report)``.

    The reason and deliverable report travel separately so the report keeps its
    normal delivery lane instead of becoming failure-notice evidence.
    """
    lines = (text or "").splitlines(keepends=True)
    if not lines or lines[0].rstrip("\r\n") != CRON_INCOMPLETE_MARKER:
        return None
    reason = lines[1].rstrip("\r\n") if len(lines) > 1 else ""
    report = "".join(lines[2:]) if len(lines) > 2 else ""
    return reason or "Cron run reached the iteration limit before finishing.", report


def refused_turn_error(result: dict, final_response: str) -> Optional[str]:
    """Only positive refusals of every attempt declare a failed turn."""
    if _cron_failure_marker_error(final_response) is not None:
        return None
    attempted, refused = result.get("tool_calls_attempted"), result.get("tool_calls_refused")
    if attempted is None or attempted <= 0 or refused != attempted:
        return None
    logging.getLogger(__name__).info("Cron turn refused tools: %s", result.get("tool_calls_refused_names") or [])
    return ("Every tool call in this run was refused before it ran "
            "(by a plugin, guardrail, scope, terminal guard or approval policy); no work was done.")
