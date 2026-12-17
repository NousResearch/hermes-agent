"""Iterative compaction: the summarizer writes what changed, code merges it (#169875).

The update prompt used to send the previous summary back with "PRESERVE all existing information",
so every compaction re-wrote the whole summary and the call took longer as the summary grew. Here
each entry of the previous summary's list sections carries an id. The reply holds the current-state
sections in full, the entries that are new, and DROP/REPLACE lines for previous entries. An entry the
reply does not name stays word for word. Past a token cap, list entries are trimmed oldest first. The
sections code builds (Anchor Index, verbatim user messages, Context Recovery) are left out of the merge:
the compressor builds them again from the turns it compacts, as on a first compaction.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal

from agent.context_compressor_prompt_rules import UNVERIFIED_SECTION_HEADING
from agent.model_metadata import estimate_tokens_rough
from session_rules.turns import _TASK_SNAPSHOT_HEADINGS

CHANGES_HEADING = "## Changes to Previous Entries"
# Current-state sections: the reply writes them in full and replaces the previous version.
STATE_HEADINGS = (*_TASK_SNAPSHOT_HEADINGS, "## Goal", "## Active State", "## Blocked", UNVERIFIED_SECTION_HEADING)
# Problems and doubts: a reply that leaves one out has nothing open there any more.
_TRANSIENT_HEADINGS = ("## Blocked", UNVERIFIED_SECTION_HEADING)
# The cap never trims the user's standing instructions; the prompt tells the model not to drop them either.
_NEVER_TRIMMED = "## Constraints & Preferences"
_NONE_ENTRIES = frozenset({"none", "none."})
# Ids carry an "E" so they cannot be mistaken for the numbers of a numbered list ("[E39|70] 40. ...").
# An operation without it names nothing, and the entry stays.
_REPLACE_RE = re.compile(r"REPLACE\s+\[?E(\d+)(?:\|\d+)?\]?\s*(?:with\s*)?[:=]\s*(.*)", re.IGNORECASE)
_DROP_RE = re.compile(r"DROP\b:?(.*)", re.IGNORECASE)
# One id or range of the list that leads a DROP line ("E12", "[E12|40]", "E15-E18"). Parsing stops at
# the first other word, so a reason after the list never names an entry.
_DROP_ITEM_RE = re.compile(r"\s*,?\s*(?:and\s+)?\[?E(\d+)(?:\|\d+)?\]?(?:\s*[-–]\s*\[?E?(\d+)(?:\|\d+)?\]?)?", re.IGNORECASE)
# A previous entry copied with its id, also behind a bullet or a list number.
_ID_PREFIX_RE = re.compile(r"\s*(?:[-*•]\s+|\d+[.)]\s+)?\[E(\d+)\|\d+\]\s*")


@dataclass
class _Section:
    heading: str  # "" for text before the first heading
    kind: Literal["state", "code", "entries"]  # state: replaced whole; code: built by code, not merged
    entries: list[str] = field(default_factory=list)
    ids: list[int] = field(default_factory=list)  # parallel to entries; 0 for an entry the reply added

    def tokens(self) -> int:
        return sum(estimate_tokens_rough(entry) for entry in self.entries)


def _toggles_fence(line: str) -> bool:
    """A line that opens or closes a fence; ```code``` on one line does neither."""
    stripped = line.lstrip()
    return stripped.startswith("```") and stripped.count("```") % 2 == 1


def _split_sections(text: str) -> list[tuple[str, list[str]]]:
    """``## `` sections outside code fences as (heading, body lines); text before the first heading gets ""."""
    sections: list[tuple[str, list[str]]] = [("", [])]
    fenced = False
    for line in text.splitlines():
        if _toggles_fence(line):
            fenced = not fenced
        elif not fenced and line.startswith("## "):
            sections.append((line.strip(), []))
            continue
        sections[-1][1].append(line)
    return [(heading, body) for heading, body in sections if heading or any(line.strip() for line in body)]


def _entries(lines: list[str]) -> list[str]:
    """One entry per line; indented lines and fenced blocks belong to the entry above them."""
    entries: list[str] = []
    fenced = False
    for line in lines:
        if not line.strip() and not fenced:
            continue
        opens = _toggles_fence(line) and not fenced
        if entries and (fenced or opens or line[:1] in (" ", "\t")):
            entries[-1] += "\n" + line
        else:
            entries.append(line)
        if _toggles_fence(line):
            fenced = not fenced
    return entries


def _parse_changes(lines: list[str], last_id: int) -> tuple[set[int], dict[int, str]]:
    """DROP and REPLACE operations; ids outside the previous summary are ignored by the caller."""
    drop: set[int] = set()
    replace: dict[int, str] = {}
    for operation in _entries(lines):
        first, _, continued = operation.partition("\n")
        text = first.strip().lstrip("-*• ").strip("`").strip()
        if match := _REPLACE_RE.match(text):
            new = "\n".join(part for part in (match[2].strip(), continued.rstrip()) if part)
            copied = _ID_PREFIX_RE.match(new)
            replace[int(match[1])] = new[copied.end():] if copied else new
        elif match := _DROP_RE.match(text):
            rest = match[1]
            while (item := _DROP_ITEM_RE.match(rest)) and item.end():
                first, last = int(item[1]), int(item[2] or item[1])
                drop.update(range(first, min(max(first, last), last_id) + 1))
                rest = rest[item.end():]
    return drop, replace


def _render(sections: list[_Section], numbered: bool = False) -> str:
    parts = []
    for section in sections:
        if section.kind == "entries" and not section.entries:
            continue
        if numbered and section.kind == "entries":
            body = "\n".join(
                f"[E{entry_id}|{estimate_tokens_rough(entry)}] {entry}" for entry_id, entry in zip(section.ids, section.entries)
            )
        else:
            body = "\n".join(section.entries)
        parts.append(f"{section.heading}\n{body}".strip("\n") if section.heading else body)
    return "\n\n".join(part for part in parts if part)


def _same_section(heading: str, other: str) -> bool:
    return heading == other or (heading in _TASK_SNAPSHOT_HEADINGS and other in _TASK_SNAPSHOT_HEADINGS)


def _unfenced(reply: str) -> str:
    """A reply wrapped whole in one code fence, as some models answer, without the fence."""
    lines = reply.strip().splitlines()
    if len(lines) > 1 and lines[0].startswith("```") and lines[-1].strip() == "```":
        return "\n".join(lines[1:-1])
    return reply


def _is_changes(heading: str) -> bool:
    return heading.rstrip(":").lower() == CHANGES_HEADING.lower()


@dataclass
class PreviousSummary:
    sections: list[_Section]
    code_built: tuple[str, ...]
    cap: int  # tokens the merged summary may hold, code-built sections not counted

    @classmethod
    def parse(cls, text: str, code_built: tuple[str, ...], cap: int) -> PreviousSummary:
        sections: list[_Section] = []
        next_id = 1
        for heading, lines in _split_sections(text):
            kind = "state" if heading in STATE_HEADINGS else "code" if heading in code_built else "entries"
            if kind != "entries":
                sections.append(_Section(heading, kind, ["\n".join(lines).strip("\n")]))
                continue
            entries = _entries(lines)
            sections.append(_Section(heading, kind, entries, list(range(next_id, next_id + len(entries)))))
            next_id += len(entries)
        return cls(sections, code_built, cap)

    @property
    def tokens(self) -> int:
        return sum(section.tokens() for section in self.sections if section.kind != "code")

    def numbered(self) -> str:
        """The previous summary as the summarizer sees it: ``[id|tokens]`` on every entry it may drop or replace."""
        return _render(self.sections, numbered=True)

    def instructions(self, new_text_tokens: int) -> str:
        """The update rule for the system prompt; the section template follows it."""
        size = self.tokens
        return f"""You are updating a context compaction summary. A previous compaction produced the summary in the PREVIOUS SUMMARY block. Each entry of its list sections starts with its id and size, for example [E12|40]: id E12, 40 tokens. New conversation turns have occurred since then. A program merges your reply into the previous summary: every previous entry you do not name is KEPT word for word. Never repeat, restate or rephrase an entry that stays valid.

Write the sections of the structure below:
- "{STATE_HEADINGS[0]}", "## Goal", "## Active State", "## Blocked" and "{UNVERIFIED_SECTION_HEADING}" replace their previous version: write each in full, current state only, or "None." when nothing is left. Leave out a hypothesis the new turns confirmed or refuted.
- In every other section write ONLY new entries that come from the new turns, without ids. Do not copy previous entries: one you do not name stays as it is, one whose facts changed goes into REPLACE. Omit a section that has nothing new. Continue the numbering of "Completed Actions".
- Previous sections without ids that are not named above are built by code. Never copy them.

End with this section, one operation per line (indent further lines of a long REPLACE):
{CHANGES_HEADING}
DROP <ids> - for example "DROP E12, E15-E18": entries that are superseded, contradicted, resolved, duplicated, or no longer needed to continue the work.
REPLACE <id>: <the complete new text of that entry> - for example "REPLACE E7: ...": an entry that stays relevant but whose facts changed.

SIZE: the previous summary has {size} tokens, the merged summary may have at most {self.cap}. Your new text adds to it, so DROP at least {max(0, size + new_text_tokens - self.cap)} tokens of previous entries, least useful for continuing the work first. Never drop standing user instructions and constraints, open tasks, or identifiers that are still in use.

CRITICAL: Update "{STATE_HEADINGS[0]}" to reflect the user's most recent unfulfilled input — this includes any question, decision request, or discussion turn that the assistant has not yet answered. Only write "None" if the last exchange was fully resolved."""

    def merge(self, reply: str) -> str:
        """Apply the reply's changes and new entries; past the cap, the largest list section loses its oldest entries."""
        reply_sections = [(heading, lines) for heading, lines in _split_sections(_unfenced(reply)) if heading not in self.code_built]
        previous = {i: entry for section in self.sections for i, entry in zip(section.ids, section.entries)}
        drop, replace = _parse_changes(
            next((lines for heading, lines in reply_sections if _is_changes(heading)), []), max(previous, default=0),
        )
        added: list[tuple[str, list[str]]] = []
        for heading, lines in reply_sections:
            if heading in STATE_HEADINGS:
                added.append((heading, ["\n".join(lines).strip("\n")]))
            elif not _is_changes(heading):
                added.append((heading, self._new_entries(lines, previous, replace)))
        merged: list[_Section] = []
        for section in (s for s in self.sections if s.kind != "code"):
            kept = [(i, replace.get(i, entry)) for i, entry in zip(section.ids, section.entries) if i in replace or i not in drop]
            entries = [entry for _, entry in kept] if section.kind == "entries" else list(section.entries)
            merged.append(_Section(section.heading, section.kind, entries, [i for i, _ in kept]))
        for heading, entries in added:
            self._add(merged, heading, entries)
        if any(heading in STATE_HEADINGS for heading, _ in added):
            written = {heading for heading, _ in added}
            merged[:] = [s for s in merged if s.heading not in _TRANSIENT_HEADINGS or s.heading in written]
        self._trim(merged)
        return _render(merged)

    @staticmethod
    def _new_entries(lines: list[str], previous: dict[int, str], replace: dict[int, str]) -> list[str]:
        """Entries the reply added. A previous entry it copied with its id stays put; a copy with new text replaces it."""
        new = []
        for entry in _entries(lines):
            match = _ID_PREFIX_RE.match(entry)
            text = entry[match.end():] if match else entry
            if match and int(match[1]) in previous:
                if text.split() != previous[int(match[1])].split():
                    replace.setdefault(int(match[1]), text)
            elif text.strip().lower() not in _NONE_ENTRIES:
                new.append(text)
        return new

    def _add(self, merged: list[_Section], heading: str, entries: list[str]) -> None:
        state = heading in STATE_HEADINGS
        target = next((s for s in merged if _same_section(heading, s.heading)), None)
        if target is None:
            target = _Section(heading, "state" if state else "entries")
            # Text before any heading stays in front, where the next parse reads it as such.
            merged.insert(0 if not heading else len(merged), target)
        if state:
            # One current version: a fallback summary nests the previous one, so a heading can repeat.
            target.heading, target.entries = heading, entries
            merged[:] = [s for s in merged if s is target or not _same_section(heading, s.heading)]
            return
        for entry in entries:
            if entry not in target.entries:
                target.entries.append(entry)
                target.ids.append(0)

    def _trim(self, merged: list[_Section]) -> None:
        total = sum(section.tokens() for section in merged)
        while total > self.cap:
            lists = [s for s in merged if s.kind == "entries" and len(s.entries) > 1 and s.heading != _NEVER_TRIMMED]
            if not lists:
                return
            largest = max(lists, key=_Section.tokens)
            total -= estimate_tokens_rough(largest.entries.pop(0))
            largest.ids.pop(0)
