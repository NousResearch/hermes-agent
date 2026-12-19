"""Read-only note inspector: why can't a saved note be found?

A provider's ready status only says the service is up. This answers the per-note question
locally: which notes lack a title, which point at notes that no longer exist, which are never
shown to this agent, and which visible notes a test query would match. Inspecting never writes:
no usage feedback, no access counters, no remote calls. Providers opt in through
:meth:`agent.memory_provider.MemoryProvider.inspect_notes`; :func:`inspect_builtin_memory` covers
the built-in MEMORY.md / USER.md store.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

# Markdown links to other notes: [[wiki-style]] and [label](ref). URLs are not note links.
_WIKI_LINK = re.compile(r"\[\[([^\]|#]+)(?:[|#][^\]]*)?\]\]")
_MD_LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")
_URL = re.compile(r"^[a-z][a-z0-9+.-]*:", re.IGNORECASE)
_WORD = re.compile(r"\w+", re.UNICODE)


@dataclass(frozen=True)
class NoteWarning:
    """One finding on one note: a stable ``code`` plus a sentence saying what to do."""

    code: str
    message: str


@dataclass(frozen=True)
class IndexedNote:
    """A note as an indexed-note provider holds it, for :func:`check_indexed_notes`.

    ``visible`` is False when the note is scoped out of this agent (another profile, user,
    workspace, a muted or private note); ``hidden_reason`` says why, in the user's words.
    """

    ref: str
    title: str = ""
    body: str = ""
    visible: bool = True
    hidden_reason: str = ""


@dataclass
class NoteFinding:
    ref: str
    title: str
    visible: bool
    warnings: list[NoteWarning] = field(default_factory=list)


@dataclass
class NoteInspection:
    """What :meth:`MemoryProvider.inspect_notes` returns. ``matches`` holds the refs a test query
    would select, visible notes only; ``checks`` names the checks this provider ran."""

    provider: str
    notes: list[NoteFinding] = field(default_factory=list)
    query: str = ""
    matches: list[str] = field(default_factory=list)
    checks: tuple[str, ...] = ()
    notices: list[str] = field(default_factory=list)

    @property
    def warning_count(self) -> int:
        return sum(len(n.warnings) for n in self.notes)

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider, "query": self.query, "matches": list(self.matches),
            "checks": list(self.checks), "notices": list(self.notices),
            "notes": [{"ref": n.ref, "title": n.title, "visible": n.visible,
                       "warnings": [{"code": w.code, "message": w.message} for w in n.warnings]}
                      for n in self.notes],
        }


def _terms(text: str) -> set[str]:
    return {w.lower() for w in _WORD.findall(text or "") if len(w) > 1}


def preview_query(notes: Iterable[IndexedNote], query: str) -> list[str]:
    """Refs of VISIBLE notes sharing every query term with their title or body. A dry run: a
    scoped-out note never appears, and nothing is recorded as used."""
    wanted = _terms(query)
    if not wanted:
        return []
    return [n.ref for n in notes if n.visible and wanted <= _terms(f"{n.title}\n{n.body}")]


def _note_links(body: str) -> list[str]:
    links = [m.strip() for m in _WIKI_LINK.findall(body)]
    links += [m.split("#", 1)[0] for m in _MD_LINK.findall(body) if not _URL.match(m) and not m.startswith("#")]
    return [link for link in links if link]


def check_indexed_notes(provider: str, notes: list[IndexedNote], query: str = "") -> NoteInspection:
    """Title, link and visibility checks for an indexed-note store, plus a query preview.

    Links resolve against every note's ref, title and ref stem (``a/b.md`` matches ``b``), so a
    link to a scoped-out note is not reported as broken; its target simply stays unselectable.
    """
    known: set[str] = set()
    for n in notes:
        stem = n.ref.rsplit("/", 1)[-1]
        known.update(k.lower() for k in (n.ref, stem, stem.rsplit(".", 1)[0], n.title) if k)
    report = NoteInspection(provider=provider, query=query,
                            checks=("titles", "links", "visibility", "preview"))
    for n in notes:
        finding = NoteFinding(ref=n.ref, title=n.title, visible=n.visible)
        if not n.title.strip():
            finding.warnings.append(NoteWarning(
                "missing_title", "No title: give this note a title so search and the index can name it."))
        for link in _note_links(n.body):
            if link.lower() not in known and link.rsplit(".", 1)[0].lower() not in known:
                finding.warnings.append(NoteWarning(
                    "broken_link", f"Links to '{link}', which no longer exists: fix or remove the link."))
        if not n.visible:
            finding.warnings.append(NoteWarning(
                "not_visible", f"Never selected for this agent: {n.hidden_reason or 'scoped out'}."))
        report.notes.append(finding)
    report.matches = preview_query(notes, query)
    return report


_TARGET_FILE = {"memory": "MEMORY.md", "user": "USER.md"}
_TARGET_SWITCH = {"memory": "memory.memory_enabled", "user": "memory.user_profile_enabled"}


def inspect_builtin_memory(query: str = "", config: Optional[dict[str, Any]] = None) -> NoteInspection:
    """Inspect MEMORY.md / USER.md for the current profile without changing them.

    Built-in entries have no titles or links, so only visibility and the query preview apply:
    an entry is hidden when its file's injection switch is off, when the load-time safety scan
    blocks it, or when this host does not own the profile's built-in memory.
    """
    from approval.threat_patterns import scan_for_threats
    from tools.context import host_feature_enabled
    from tools.memory_tool import get_builtin_memory_config, get_builtin_memory_store_flags, get_memory_dir
    from tools.memory_tool_store import ENTRY_DELIMITER, MemoryStore

    report = NoteInspection(provider="builtin", query=query, checks=("visibility", "preview"))
    report.notices.append("Built-in entries have no titles or links; only visibility and the preview apply.")
    hosted = not host_feature_enabled("builtin_memory")
    if hosted:
        report.notices.append("This host does not load this profile's built-in memory; no entry is selected.")
    flags = dict(zip(("memory", "user"), get_builtin_memory_store_flags(config)))
    section = get_builtin_memory_config(config)
    limits = {"memory": section.get("memory_char_limit", 2200), "user": section.get("user_char_limit", 1375)}
    notes: list[IndexedNote] = []
    for target, filename in _TARGET_FILE.items():
        # Same parse and dedupe as MemoryStore.load_from_disk, minus its directory creation.
        entries = list(dict.fromkeys(MemoryStore._read_file(get_memory_dir() / filename)))
        try:
            if len(ENTRY_DELIMITER.join(entries)) > int(limits[target]):
                report.notices.append(f"{filename} is over its {limits[target]}-char limit: new saves "
                                      "are refused until you trim it.")
        except (TypeError, ValueError):
            pass
        for i, entry in enumerate(entries, 1):
            reason = ""
            if hosted:
                reason = "this host does not load built-in memory"
            elif not flags[target]:
                reason = f"{filename} is turned off ({_TARGET_SWITCH[target]}: false)"
            elif not entry.startswith("[BLOCKED:") and (found := scan_for_threats(entry, scope="strict")):
                reason = (f"blocked by the safety scan ({', '.join(found)}); "
                          f"remove it with memory(action=remove, target='{target}')")
            first = entry.splitlines()[0] if entry else ""
            notes.append(IndexedNote(ref=f"{filename}#{i}", title=first[:60], body=entry,
                                     visible=not reason, hidden_reason=reason))
    for n in notes:
        finding = NoteFinding(ref=n.ref, title=n.title, visible=n.visible)
        if not n.visible:
            finding.warnings.append(NoteWarning("not_visible", f"Never in the prompt: {n.hidden_reason}."))
        report.notes.append(finding)
    report.matches = preview_query(notes, query)
    return report
