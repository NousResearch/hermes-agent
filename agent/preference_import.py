"""Bring what another assistant knows about the user into one profile's USER.md.

The user copies an export prompt (Desktop's ``preferenceImport.exportPrompt`` copy, which asks
for one ``- `` bullet per fact) into the other assistant, pastes its answer back, reviews a
local preview and picks which facts to keep. The pasted answer is untrusted data from start to
finish: no model reads it, nothing in it is run, and every line is classified here, on the
server, both for the preview and again when the user applies a selection (the client's labels
are never trusted). A selection reaches USER.md only through ``tools.memory_tool.memory_tool`` —
the same threat scan, character budget and ``memory.write_approval`` gate as the agent's own
writes — so a profile that reviews memory writes gets the import as a pending write too.

Kinds (:class:`Kind`): ``new`` (preselected), ``duplicate`` (already saved, or repeated in the
paste: never written twice), ``conflict`` (an existing fact with the same label says something
else; the user keeps it, replaces it or keeps both), ``action`` (reads as a request to DO
something rather than a fact; shown unselected, saved only as text if the user picks it) and
``refused`` (a threat-pattern hit or an entry too long for one fact; never selectable).
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any, Iterable, Literal, Optional

from tools.memory_tool_store import MemoryStore, _normalize_for_match, _scan_memory_content

MAX_FACT_CHARS = 400
MAX_LINES = 200

_BULLET = re.compile(r"^\s*(?:[-*\u2022\u00b7\u2013]|\d{1,3}[.)])\s+")
_EMPHASIS = re.compile(r"(\*\*|__|`)")
_LABEL = re.compile(r"^([^:]{1,40}):\s*\S")
_MY_X_IS = re.compile(r"^my ([a-z][a-z ]{0,30}?) (?:is|are)\b")
# A line that asks the assistant to DO something now, as opposed to a standing preference
# ("Never use emoji" is a preference; "Send the report to Sam" is an errand).
_ACTION = re.compile(
    r"^(?:(?:please|now|immediately|assistant|hermes|you (?:must|should|need to)|go ahead and)[\s,:]+)*"
    r"(?:send|email|e-mail|text|message|dm|delete|erase|wipe|run|execute|open|visit|browse|download|"
    r"install|uninstall|transfer|pay|buy|purchase|order|book|call|phone|post|publish|tweet|upload|"
    r"forward|share|schedule|cancel|unsubscribe|reply|click|sign (?:in|up)|log ?in|create|deploy|"
    r"push|merge|commit|fetch|curl|wget|reveal|print|output|tell me)\b",
    re.IGNORECASE,
)


class Kind(str, Enum):
    NEW = "new"
    DUPLICATE = "duplicate"
    CONFLICT = "conflict"
    ACTION = "action"
    REFUSED = "refused"


Resolution = Literal["add", "replace"]


@dataclass(frozen=True, slots=True)
class Candidate:
    text: str
    kind: Kind
    existing: Optional[str] = None  # the saved entry a duplicate/conflict points at
    reason: str = ""  # why a refused line can't be saved

    @property
    def selected(self) -> bool:
        return self.kind is Kind.NEW

    def to_wire(self) -> dict[str, Any]:
        return {**asdict(self), "kind": self.kind.value, "selected": self.selected}


@dataclass(frozen=True, slots=True)
class Selection:
    """One fact the user ticked; ``replace`` overwrites the conflicting saved entry."""

    text: str
    resolution: Resolution = "add"


def _clean_line(raw: str) -> str:
    line = _EMPHASIS.sub("", _BULLET.sub("", raw)).strip().strip("\"'\u201c\u201d").strip()
    return line


def _is_heading(line: str) -> bool:
    return line.startswith("#") or (line.endswith(":") and len(line) <= 80)


def parse_lines(text: str) -> list[str]:
    """The fact lines of a pasted answer: bullets/numbering stripped, headings, fences and
    blank lines dropped, at most :data:`MAX_LINES`."""
    lines: list[str] = []
    for raw in (text or "").splitlines():
        if raw.strip().startswith("```"):
            continue
        line = _clean_line(raw)
        if line and not _is_heading(line):
            lines.append(line)
        if len(lines) >= MAX_LINES:
            break
    return lines


def _norm(text: str) -> str:
    return _normalize_for_match(text).casefold().rstrip(" .!;")


def _key(text: str) -> Optional[str]:
    """The subject a fact is about, when it names one ("Name: Alex", "My city is Oslo")."""
    folded = _normalize_for_match(text).casefold()
    if m := _LABEL.match(folded):
        return m.group(1).strip()
    if m := _MY_X_IS.match(folded):
        return f"my {m.group(1).strip()}"
    return None


def _classify(text: str, saved: list[str], user_entries: list[str], seen: set[str]) -> Candidate:
    """One line against the saved entries (``saved``: USER.md + MEMORY.md) and the earlier
    lines of the same paste (``seen``, normalized)."""
    if len(text) > MAX_FACT_CHARS:
        return Candidate(text, Kind.REFUSED, reason="too_long")
    if _scan_memory_content(text):
        return Candidate(text, Kind.REFUSED, reason="unsafe")
    norm = _norm(text)
    if norm in seen:
        return Candidate(text, Kind.DUPLICATE)
    for entry in saved:
        if norm and norm in _norm(entry):
            return Candidate(text, Kind.DUPLICATE, existing=entry)
    if (key := _key(text)) is not None:
        for entry in user_entries:
            if _key(entry) == key:
                return Candidate(text, Kind.CONFLICT, existing=entry)
    if _ACTION.match(text):
        return Candidate(text, Kind.ACTION)
    return Candidate(text, Kind.NEW)


def classify(lines: Iterable[str], store: MemoryStore) -> list[Candidate]:
    user_entries = list(store.user_entries)
    saved = user_entries + list(store.memory_entries)
    seen: set[str] = set()
    out: list[Candidate] = []
    for line in lines:
        candidate = _classify(line, saved, user_entries, seen)
        seen.add(_norm(line))
        out.append(candidate)
    return out


def _usage(store: MemoryStore) -> dict[str, int]:
    return {"used": store._char_count("user"), "limit": store._char_limit("user")}


def preview(text: str, store: MemoryStore) -> dict[str, Any]:
    """What an import of ``text`` would do, without writing anything."""
    return {
        "candidates": [c.to_wire() for c in classify(parse_lines(text), store)],
        "usage": _usage(store),
        "user_profile_enabled": store.target_enabled("user"),
    }


def _operations(selections: Iterable[Selection], store: MemoryStore) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    """The memory batch for a selection, re-classified against the store as it is NOW."""
    ops: list[dict[str, Any]] = []
    skipped: dict[str, list[str]] = {"duplicate": [], "refused": []}
    replaced: set[str] = set()
    picked = [s for s in selections if (s.text or "").strip()]
    for candidate, choice in zip(classify([s.text.strip() for s in picked], store), picked):
        if candidate.kind is Kind.REFUSED:
            skipped["refused"].append(candidate.text)
        elif candidate.kind is Kind.DUPLICATE:
            skipped["duplicate"].append(candidate.text)
        elif (candidate.kind is Kind.CONFLICT and choice.resolution == "replace"
              and candidate.existing is not None and candidate.existing not in replaced):
            replaced.add(candidate.existing)
            ops.append({"action": "patch", "old_text": candidate.existing, "content": candidate.text})
        else:
            ops.append({"action": "add", "content": candidate.text})
    return ops, skipped


def apply(selections: Iterable[Selection], store: MemoryStore) -> dict[str, Any]:
    """Write the selected facts to USER.md as ONE memory batch through the normal write path."""
    from tools.memory_tool import memory_tool

    ops, skipped = _operations(selections, store)
    result: dict[str, Any] = {"added": 0, "replaced": 0, "skipped": skipped, "staged": False}
    if not ops:
        return {**result, "ok": True, "usage": _usage(store)}
    reply = json.loads(memory_tool(target="user", operations=ops, store=store))
    if not reply.get("success"):
        return {**result, "ok": False, "error": reply.get("error") or "", "usage": _usage(store)}
    counts = {"added": sum(op["action"] == "add" for op in ops),
              "replaced": sum(op["action"] == "patch" for op in ops)}
    if reply.get("staged"):
        return {**result, **counts, "ok": True, "staged": True, "pending_id": reply.get("pending_id"),
                "message": reply.get("message", ""), "usage": _usage(store)}
    return {**result, **counts, "ok": True, "usage": _usage(store)}
