"""Skills that change mid-conversation reach the model without a prompt rebuild.

The ``<available_skills>`` index lives in the system prompt, and a conversation keeps those bytes
for its whole life so the provider prefix cache stays warm (#104414). A skill installed, created,
removed or given a new description after the prompt was built would otherwise leave the routing
index stale until compaction. Every turn compares the index the prompt carries with the index the
session would build now and delivers the difference on the per-turn user-message note channel,
behind the cached prefix (ported from cloudflare/cloudflare-os#267).

Each note states the full availability difference against the prompt. Description updates are
incremental so an unrelated skill change does not repeat them. A fresh agent (the gateway builds
one per turn) recovers both from the transcript; a long-lived agent keeps them on itself.
"""
from __future__ import annotations

import logging
import re
from typing import Any

from session_rules.turns import flatten_message_text

logger = logging.getLogger("run_agent")

_NOTE_PREFIX = "[System: The skills available in this conversation changed after its system prompt was built."
_ADDED_HEAD = "Now available (load with skill_view(name) when relevant, like the skills listed in the system prompt):"
_UPDATED_HEAD = "Updated:"
_REMOVED_HEAD = "No longer available:"
_ACCURATE_AGAIN = " The skills listed in the system prompt are accurate again; earlier skill-change notes are superseded."
_NAMES_ACCURATE_AGAIN = " The skill names listed in the system prompt are accurate again. Earlier description updates still apply."
_ROW = "    - "

_BLOCK_RE = re.compile(r"<available_skills>\n?(.*?)</available_skills>", re.DOTALL)
_NAMES_ONLY_RE = re.compile(r"\[names only\]:\s*(.+)$")

_Delta = tuple[frozenset[str], frozenset[str], dict[str, str]]


def _row_name(line: str) -> str:
    """Skill name of an index row (``    - name: description`` / ``    - name``). Split on ``": "``:
    plugin skills are qualified (``plugin:skill``), so a bare ``":"`` is part of the name."""
    return line.strip()[2:].split(": ", 1)[0].strip()


def index_entries(prompt: Any) -> dict[str, str]:
    """``{name: index row}`` for every skill in ``prompt``'s ``<available_skills>`` block; names-only
    category rows (focus mode) map to ``""``. ``{}`` without a block."""
    match = _BLOCK_RE.search(prompt) if isinstance(prompt, str) else None
    entries: dict[str, str] = {}
    for line in match.group(1).splitlines() if match else ():
        if line.strip().startswith("- ") and (name := _row_name(line)):
            entries.setdefault(name, line.rstrip())
        elif names_only := _NAMES_ONLY_RE.search(line):
            for name in filter(None, (n.strip() for n in names_only.group(1).split(","))):
                entries.setdefault(name, "")
    return entries


def _changed_rows(baseline: dict[str, str], current: dict[str, str]) -> dict[str, str]:
    # Names-only focus entries have no description to compare. Category layout can reindent a row.
    return {
        name: row.lstrip()
        for name, row in current.items()
        if row and (previous := baseline.get(name)) and row.lstrip() != previous.lstrip()
    }


def _render(added: dict[str, str], removed: set[str], updated: dict[str, str], restored: str) -> str:
    parts = [_NOTE_PREFIX + restored]
    if added:
        parts += [_ADDED_HEAD, *(_ROW + (added[name].lstrip() or f"- {name}")[2:] for name in sorted(added))]
    if updated:
        parts += [_UPDATED_HEAD, *(_ROW + updated[name][2:] for name in sorted(updated))]
    if removed:
        parts.append(f"{_REMOVED_HEAD} {', '.join(sorted(removed))}")
    return "\n".join(parts) + "]"


def _parse(note: str) -> _Delta:
    """Inverse of :func:`_render` for the text that follows ``_NOTE_PREFIX``."""
    # Only strip the note's closing bracket, not a bracket in a skill description.
    lines = note.partition("\n\n")[0].rstrip().removesuffix("]").splitlines()
    added: set[str] = set()
    removed: set[str] = set()
    updated: dict[str, str] = {}
    section = ""
    for line in lines[1:]:
        if line in (_ADDED_HEAD, _UPDATED_HEAD):
            section = line
        elif line.startswith(_REMOVED_HEAD):
            tail = line[len(_REMOVED_HEAD):]
            removed = {n.strip() for n in tail.split(",") if n.strip()}
            break
        elif line.startswith(_ROW) and section == _ADDED_HEAD:
            added.add(_row_name(line))
        elif line.startswith(_ROW) and section == _UPDATED_HEAD:
            updated[_row_name(line)] = line.lstrip()
        else:
            break
    return frozenset(added), frozenset(removed), updated


def _announced(conversation_history: Any) -> _Delta:
    """Read availability from the newest note and the newest description per skill."""
    availability: tuple[frozenset[str], frozenset[str]] | None = None
    updated: dict[str, str] = {}
    removed_since: set[str] = set()
    for msg in reversed(conversation_history or []):
        if not isinstance(msg, dict) or msg.get("role") != "user":
            continue
        text = msg.get("api_content")
        if not isinstance(text, str) or _NOTE_PREFIX not in text:
            text = flatten_message_text(msg.get("content"))
        _, prefix, note = text.rpartition(_NOTE_PREFIX)
        if not prefix:
            continue
        added, removed, rows = _parse(note)
        if availability is None:
            availability = added, removed
        if note.startswith(_ACCURATE_AGAIN):
            break
        for name, row in rows.items():
            if name not in removed_since:
                updated.setdefault(name, row)
        removed_since.update(removed)
    added, removed = availability or (frozenset(), frozenset())
    return added, removed, updated


def stage_skills_index_note(agent: Any, prompt: Any, conversation_history: Any) -> bool:
    """Stage a one-shot note when the skills this session can load differ from ``prompt``'s index
    by something the model has not been told yet. Returns whether it staged.

    A prompt without an index is compared only when Hermes built it with no skills to list (it then
    carries the no-skills help guidance): a seeded or embedder-supplied prompt has no baseline, and
    announcing the whole catalog there would only add noise. MoA and
    codex_app_server turns never stamp the ``api_content`` sidecar, so the note could not be read
    back from the transcript; those modes skip it, like the surface-switch note."""
    if getattr(agent, "provider", None) == "moa" or getattr(agent, "api_mode", None) == "codex_app_server":
        return False
    from agent.prompt_builder import HERMES_AGENT_HELP_GUIDANCE_NO_SKILLS  # health: allow PLC0415 -- gateway.session imports this module, and prompt_builder at module top pulls the approval package into that import
    stored = index_entries(prompt)
    if not stored and not (isinstance(prompt, str) and HERMES_AGENT_HELP_GUIDANCE_NO_SKILLS in prompt):
        return False
    try:
        from agent.system_prompt import _skills_prompt
        current = index_entries(_skills_prompt(agent))
    except Exception:
        logger.debug("skills index delta: current index unavailable", exc_info=True)
        return False
    told = getattr(agent, "_skills_index_told", None)
    key = hash(prompt)
    told_delta = told[1] if isinstance(told, tuple) and told[0] == key else _announced(conversation_history)
    told_added, told_removed, told_updated = told_delta
    # A rebuilt prompt (compaction) that already lists the rows the model was told about needs no note.
    updated = _changed_rows(stored | told_updated, current)
    if (set(stored) | told_added) - told_removed == set(current) and not updated:
        agent._skills_index_told = (key, told_delta)
        return False
    added = {name: row for name, row in current.items() if name not in stored}
    removed = set(stored) - set(current)
    restored = ""
    if not added and not removed:
        if not _changed_rows(stored, current):
            restored = _ACCURATE_AGAIN
            updated = {}
        elif told_added or told_removed:
            restored = _NAMES_ACCURATE_AGAIN
    known_updates = (
        {} if restored == _ACCURATE_AGAIN
        else {name: row for name, row in (told_updated | updated).items() if name in current}
    )
    agent._skills_index_told = (key, (frozenset(added), frozenset(removed), known_updates))
    agent._skills_index_note = _render(added, removed, updated, restored)
    logger.info(
        "Session %s: skills changed (+%d/-%d, %d updated) since the system prompt was built; "
        "delivering the change as a turn note (prefix cache preserved).",
        getattr(agent, "session_id", None), len(added), len(removed), len(updated),
    )
    return True
