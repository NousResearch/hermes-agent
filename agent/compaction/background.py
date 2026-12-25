"""Lean compaction appendix: background processes this session still has running.

A backgrounded command's handle lives in its tool result, which compaction can summarise
away; this section re-lists the live handles so the model can poll, wait on or kill them
instead of losing track or starting duplicates. Rebuilt from the registry every compaction.
"""

import contextlib
import logging
from typing import Any

from agent.compaction.attempt import _redact_compaction_text
from agent.compaction.skills import _LEAN_BACKGROUND_HEADING, without_code_built_sections
from agent.redact import redact_derived_text

logger = logging.getLogger(__name__)

_LEAN_BACKGROUND_MAX_ENTRIES = 10
_LEAN_BACKGROUND_BUDGET_CHARS = 1_500
_LEAN_BACKGROUND_COMMAND_CHARS = 80
_LEAN_BACKGROUND_MORE_RESERVE = 48  # room for the "+N more" line inside the budget


def _session_owner_ids(compressor: Any, session_id: str) -> set[str]:
    """Every id this session's processes can be registered under: the turns' own task ids (cron runs
    and subagents use one that is not the session id), the session id, and its compression ancestors,
    since compaction rotates that id while the process keeps running."""
    owners = {session_id, *compressor._process_owner_ids}
    lineage = getattr(compressor._session_db, "get_compression_lineage", None)
    if callable(lineage):
        with contextlib.suppress(Exception):  # the current id alone still scopes the list
            owners.update(lineage(session_id) or ())
    return owners


def _short_command(command: str) -> str:
    # Masked before the cut: half of a secret no longer matches the scrub the whole section gets.
    text = " ".join(redact_derived_text(command).split())
    limit = _LEAN_BACKGROUND_COMMAND_CHARS
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _build_background_section(compressor: Any) -> str:
    """Running processes owned by the compressor's session, or "" when none (or no session)."""
    session_id = getattr(compressor, "_session_id", "") or ""
    if not session_id:
        return ""
    owners = _session_owner_ids(compressor, session_id)
    try:  # optional appendix: an unavailable registry omits it and never fails the compaction
        from terminal_backends.process_registry import process_registry

        # list_sessions refreshes recovered detached entries, so an exited PID is not reported running.
        procs = sorted((p for p in process_registry.list_sessions()
                        if p["owner_task_id"] in owners and p["status"] == "running"),
                       key=lambda p: p["started_at"])
    except Exception:
        logger.debug("background-process appendix omitted: registry unavailable", exc_info=True)
        return ""
    if not procs:
        return ""
    lines = [
        "\n\n" + _LEAN_BACKGROUND_HEADING,
        "Use process_manage(action='poll'|'log'|'wait'|'kill', session_id=...); do not start duplicates.",
    ]
    used = sum(len(line) + 1 for line in lines)
    shown = 0
    for proc in procs[:_LEAN_BACKGROUND_MAX_ENTRIES]:
        started = str(proc["started_at"])[:16].replace("T", " ")
        line = f"- {proc['session_id']} (started {started}): {_short_command(proc['command'])}"
        if used + len(line) + 1 > _LEAN_BACKGROUND_BUDGET_CHARS - _LEAN_BACKGROUND_MORE_RESERVE:
            break
        lines.append(line)
        used += len(line) + 1
        shown += 1
    if shown < len(procs):
        lines.append(f"- (+{len(procs) - shown} more: process_manage(action='list'))")
    return "\n".join(lines)


def with_live_background_section(compressor: Any, text: str) -> str:
    """*text* (a prepared lean summary, written earlier) with its process list rebuilt from the registry now."""
    if compressor.tail_mode != "lean":
        return text
    return without_code_built_sections(text, (_LEAN_BACKGROUND_HEADING,)) + _redact_compaction_text(_build_background_section(compressor))
