"""Turn-level failure evidence shared by cron execution and receipt recovery."""
import logging
import re
from typing import Optional

CRON_FAILURE_MARKER = "[CRON_FAILURE]"
# A report that stopped right after opening bold, a heading or a code block ("🔍 **"): no letter or digit of
# any script, then one Markdown opener with nothing behind it. "✅", "42", "#" and "***" are answers.
_UNFINISHED_MARKUP = re.compile(r"[^\w*#`]*(?:\*\*|#{2,6}|```)")


def _cron_failure_marker_error(text: str) -> Optional[str]:
    """Only the exact, standalone first line declares failure; keep the rest as evidence."""
    lines = (text or "").splitlines()
    if not lines or lines[0].rstrip() != CRON_FAILURE_MARKER:
        return None
    evidence = "\n".join(lines[1:]).strip()
    return evidence or "Cron agent reported failure."


def useless_turn_error(result: dict, final_response: str) -> Optional[str]:
    """A turn that did no work (every tool call refused) or whose whole answer is an unfinished Markdown opener."""
    if _UNFINISHED_MARKUP.fullmatch(final_response.strip()):
        return f"The model stopped before writing its report. Its whole answer was: {final_response.strip()}"
    if _cron_failure_marker_error(final_response) is not None:
        return None
    attempted, refused = result.get("tool_calls_attempted"), result.get("tool_calls_refused")
    if attempted is None or attempted <= 0 or refused != attempted:
        return None
    logging.getLogger(__name__).info("Cron turn refused tools: %s", result.get("tool_calls_refused_names") or [])
    return ("Every tool call in this run was refused before it ran "
            "(by a plugin, guardrail, scope, terminal guard or approval policy); no work was done.")
