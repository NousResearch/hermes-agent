"""Bring what another assistant knows about the user into one profile's USER.md.

The user copies an export prompt (Desktop's ``preferenceImport.exportPrompt`` copy, which asks
for one ``- `` bullet per fact) into the other assistant, pastes its answer back, reviews a
local preview and picks which facts to keep. The pasted answer is untrusted data from start to
finish: no model reads it, nothing in it is run, and every line is classified here, on the
server, both for the preview and again when the user applies a selection (the client's labels
are never trusted). A selection reaches USER.md only through ``tools.memory_tool.memory_tool`` —
the same threat scan, character budget and ``memory.write_approval`` gate as the agent's own
writes — so a profile that reviews memory writes gets the import as a pending write too.

Kinds (:class:`Kind`): ``new`` (preselected), ``duplicate`` (the same whole fact is already
saved, already awaiting approval, or repeated in the paste: never written twice), ``conflict``
(a saved fact, or another line of the same paste, gives the same subject a different value —
"Name: Alex" vs "Name: Alexandra"; never preselected), ``action`` (reads as a request to DO
something rather than a fact; shown unselected, saved only as text if the user picks it) and
``refused`` (a threat-pattern hit or an entry too long for one fact; never selectable).

Apply is bound to what the user reviewed: the preview returns a ``preview_token`` over the
target profile, the paste and the memory the preview was computed from (USER.md, MEMORY.md and
the pending memory writes). Apply re-reads that state under the pending-queue and memory file locks and refuses a
token that no longer matches (another write landed, the import was already staged or approved)
or was already used, so a retry or a replayed request never writes or stages twice.
"""

from __future__ import annotations

import hashlib
import json
import re
import secrets
import threading
from collections import OrderedDict
from contextlib import ExitStack
from dataclasses import asdict, dataclass, replace
from enum import Enum
from typing import Any, Iterable, Literal, Optional

from tools.memory_tool_store import MemoryStore, _normalize_for_match, _patch_entry, _scan_memory_content

MAX_FACT_CHARS = 400
MAX_LINES = 200

_BULLET = re.compile(r"^\s*(?:[-*\u2022\u00b7\u2013]|\d{1,3}[.)])\s+")
_LABEL = re.compile(r"^([^:]{1,40}):\s*(\S.*)$")
_MY_X_IS = re.compile(r"^my ([a-z][a-z ]{0,30}?) (?:is|are)\s+(\S.*)$")
# A line that asks the assistant to DO something now, as opposed to a standing preference
# ("Never use emoji" is a preference; "Send the report to Sam" and "Remind me to ..." are errands).
_ACTION = re.compile(
    r"^(?:(?:please|kindly|now|immediately|assistant|hermes|you (?:must|should|need to)|go ahead and)[\s,:]+)*"
    r"(?:write|draft|compose|send|e-?mail|text|message|dm|delete|erase|wipe|run|execute|open|visit|browse|download|"
    r"install|uninstall|transfer|pay|buy|purchase|order|book|call|phone|post|publish|tweet|upload|"
    r"forward|share|schedule|cancel|unsubscribe|reply|click|sign (?:in|up)|log ?in|create|deploy|"
    r"push|merge|commit|fetch|curl|wget|reveal|print|output|tell me|remind|remember to|"
    r"(?:make|give|show|find|get|read) me\b|set (?:a|an|up)\b)\b"
    r"|^(?:please|kindly|(?:can|could|would|will) you)\b",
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
    existing: Optional[str] = None  # the saved (or other pasted) fact a duplicate/conflict points at
    reason: str = ""  # refused: too_long/unsafe; duplicate: pending; conflict: in_paste
    # Opaque id shared by the lines that give one subject different values (``_clashes``): picking
    # one excludes the others. ``None`` when nothing else in the paste competes with this line.
    group: Optional[str] = None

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


class ImportRefused(Exception):
    """An apply that must not write: ``status`` is the HTTP status, ``code`` a stable id."""

    def __init__(self, status: int, code: str, message: str, **extra: Any):
        super().__init__(message)
        self.status, self.code, self.extra = status, code, extra

    def detail(self) -> dict[str, Any]:
        return {"code": self.code, "message": str(self), **self.extra}


def _clean_line(raw: str) -> str:
    return _BULLET.sub("", raw).strip()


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
        if len(lines) > MAX_LINES:
            raise ImportRefused(400, "too_many_facts", f"Paste up to {MAX_LINES} facts at a time. Split this list and try again.")
    return lines


_LEADING_MARKUP = re.compile(r"^(\*\*|__|`|\*|_)(\S(?:.*?\S)?)\1(?=\s|:|$)")


def _matching_text(text: str) -> str:
    """Unwrap a formatted label or request for comparison only, never for storage."""
    return _LEADING_MARKUP.sub(r"\2", text.strip(), count=1)


def _norm(text: str) -> str:
    return _normalize_for_match(text).casefold().strip().rstrip(" .!;")


def _fact(text: str) -> tuple[Optional[str], str]:
    """``(subject, value)`` of a WHOLE fact: "Name: Alex" and "My name is Alex" are both
    ``("name", "alex")``; a fact without a subject is ``(None, whole normalized text)``.
    Two facts are the same only when both parts are equal — never by substring."""
    folded = _norm(_matching_text(text))
    for pattern in (_LABEL, _MY_X_IS):
        if m := pattern.match(folded):
            return " ".join(m.group(1).split()), _norm(m.group(2))
    return None, folded


def _pending_user_adds() -> list[str]:
    """The USER.md entries already staged for approval in this profile (memory.write_approval),
    as they would read once approved. A ``patch`` stages only its span ("Alex" -> "Sam"), so its
    entry is the pinned ``matched_entry`` with that span replaced ("Name: Sam"); an unpinned patch
    can never be approved, so it contributes nothing."""
    from approval import write_approval as wa

    out: list[str] = []
    for record in wa.list_pending(wa.MEMORY):
        payload = record.get("payload") or {}
        if payload.get("target") != "user":
            continue
        ops = payload.get("operations") if payload.get("action") == "batch" else [payload]
        for op in ops or []:
            if not isinstance(op, dict):
                continue
            content = op.get("content") or op.get("new_text") or ""
            if op.get("action") in ("add", "replace"):
                out.append(content)
            elif op.get("action") == "patch" and (entry := op.get("matched_entry")) and content:
                out.append(_patch_entry(entry, op.get("old_text") or "", content)[0] or "")
    return [t for t in out if t]


def _classify(text: str, saved: list[str], user_entries: list[str], pending: list[str],
              seen: set[tuple[Optional[str], str]]) -> Candidate:
    if len(text) > MAX_FACT_CHARS:
        return Candidate(text, Kind.REFUSED, reason="too_long")
    if _scan_memory_content(text):
        return Candidate(text, Kind.REFUSED, reason="unsafe")
    fact = _fact(text)
    if fact in seen:
        return Candidate(text, Kind.DUPLICATE)
    for entry in saved:
        if _fact(entry) == fact:
            return Candidate(text, Kind.DUPLICATE, existing=entry)
    for entry in pending:
        if _fact(entry) == fact:
            return Candidate(text, Kind.DUPLICATE, existing=entry, reason="pending")
    if fact[0] is not None:
        for entry in user_entries:
            if _fact(entry)[0] == fact[0]:
                return Candidate(text, Kind.CONFLICT, existing=entry)
    plain = _matching_text(text)
    if _ACTION.match(plain) and not re.match(r"^(?:e-?mail|phone)\s*:\s*\S", plain, re.IGNORECASE):
        return Candidate(text, Kind.ACTION)
    return Candidate(text, Kind.NEW)


_PICKABLE = frozenset({Kind.NEW, Kind.CONFLICT, Kind.ACTION})


def _clashes(candidates: list[Candidate], kinds: frozenset[Kind] = _PICKABLE) -> list[list[int]]:
    """The one grouping rule for preview and apply: indices of ``kinds`` lines sharing a subject,
    for each subject given two or more different values. At most one line of a group is written."""
    by_subject: dict[str, list[int]] = {}
    for i, c in enumerate(candidates):
        if c.kind in kinds and (subject := _fact(c.text)[0]) is not None:
            by_subject.setdefault(subject, []).append(i)
    return [idxs for idxs in by_subject.values() if len({_fact(candidates[i].text)[1] for i in idxs}) > 1]


def classify(lines: Iterable[str], store: MemoryStore, pending: Optional[list[str]] = None) -> list[Candidate]:
    """Every line against the saved entries (USER.md + MEMORY.md), the pending writes and the
    rest of the paste. Lines giving one subject different values all become conflicts sharing one
    opaque ``group``, so "Name: Joe" and "Name: Ken" in one paste are never both preselected and
    clients exclude them from each other without inferring the grouping themselves."""
    user_entries = list(store.user_entries)
    saved = user_entries + list(store.memory_entries)
    pending = _pending_user_adds() if pending is None else pending
    seen: set[tuple[Optional[str], str]] = set()
    out: list[Candidate] = []
    for line in lines:
        out.append(_classify(line, saved, user_entries, pending, seen))
        seen.add(_fact(line))
    for n, idxs in enumerate(_clashes(out), start=1):
        for i in idxs:
            c = out[i]
            if c.kind is not Kind.CONFLICT:
                other = next(out[j].text for j in idxs if _fact(out[j].text) != _fact(c.text))
                c = Candidate(c.text, Kind.CONFLICT, existing=other, reason="in_paste")
            out[i] = replace(c, group=f"g{n}")
    return out


def _usage(store: MemoryStore) -> dict[str, int]:
    return {"used": store._char_count("user"), "limit": store._char_limit("user")}


# --- preview token ------------------------------------------------------------------------

# Only outstanding previews are valid. Eviction and restarts retire them rather
# than restoring used previews. Keep digests, not the paste or memory text.
_PREVIEWS: OrderedDict[str, bytes] = OrderedDict()
_PREVIEW_LOCK = threading.Lock()
_PREVIEW_MAX = 4096


def _snapshot_digest(store: MemoryStore) -> str:
    from approval import write_approval as wa

    pending = [(r.get("id"), r.get("payload")) for r in wa.list_pending(wa.MEMORY)]
    state = {"user": store.user_entries, "memory": store.memory_entries, "pending": pending}
    return hashlib.sha256(json.dumps(state, sort_keys=True, default=str).encode()).hexdigest()


def _binding(profile: str, text: str, store: MemoryStore) -> bytes:
    from hermes_constants import get_hermes_home

    bound = json.dumps([profile, str(get_hermes_home().resolve()),
                        hashlib.sha256((text or "").encode()).hexdigest(), _snapshot_digest(store)])
    return hashlib.sha256(bound.encode()).digest()


def _token(profile: str, text: str, store: MemoryStore) -> str:
    token = secrets.token_urlsafe(32)
    binding = _binding(profile, text, store)
    with _PREVIEW_LOCK:
        _PREVIEWS[token] = binding
        if len(_PREVIEWS) > _PREVIEW_MAX:
            _PREVIEWS.popitem(last=False)
    return token


def preview(profile: str, text: str, store: MemoryStore) -> dict[str, Any]:
    """What an import of ``text`` into ``profile`` would do, without writing anything. Call
    inside that profile's home scope."""
    return {
        "candidates": [c.to_wire() for c in classify(parse_lines(text), store)],
        "usage": _usage(store),
        "user_profile_enabled": store.target_enabled("user"),
        "preview_token": _token(profile, text, store),
    }


# --- apply ----------------------------------------------------------------------------------

def _operations(picked: list[Selection], store: MemoryStore) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    """The memory batch for a selection, re-classified against the store as it is NOW."""
    ops: list[dict[str, Any]] = []
    skipped: dict[str, list[str]] = {"duplicate": [], "refused": []}
    replaced: set[str] = set()
    candidates = classify([s.text for s in picked], store)
    # A picked duplicate still names its value: "Name: Alex" (saved) beside "Name: Bob" is a clash.
    groups = _clashes(candidates, frozenset(Kind) - {Kind.REFUSED})
    if clashing := [candidates[i].text for i in sorted(i for idxs in groups for i in idxs)]:
        raise ImportRefused(409, "conflicting_picks",
                            "These facts give the same subject different values; keep only one.", facts=clashing)
    for candidate, choice in zip(candidates, picked):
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


def apply(profile: str, text: str, preview_token: str, selections: Iterable[Selection]) -> dict[str, Any]:
    """Write the selected facts to USER.md as ONE memory batch through the normal write path.

    Call inside the profile's home scope. Under the USER.md and MEMORY.md locks: re-read the
    store, refuse (409 ``preview_stale``) unless ``preview_token`` is the unused token a preview
    of this ``text`` for this ``profile`` returned against exactly this state, then write or
    stage. Every picked fact must be a line of the paste (400 ``fact_not_in_paste``)."""
    from tools.memory_tool import load_on_disk_store, memory_tool

    picked = [Selection(s.text.strip(), s.resolution) for s in selections if (s.text or "").strip()]
    lines = set(parse_lines(text))
    if foreign := [s.text for s in picked if s.text not in lines]:
        raise ImportRefused(400, "fact_not_in_paste", "Only lines of the previewed paste can be imported.",
                            facts=foreign)
    with ExitStack() as locks:
        # Canonical order: the pending queue, then USER.md, then MEMORY.md. Ordinary staging takes
        # the queue lock too, so no other write is staged between this check and this write.
        locks.enter_context(MemoryStore.pending_queue_lock())
        for target in ("user", "memory"):
            locks.enter_context(MemoryStore._file_lock(MemoryStore._path_for(target)))
        store = load_on_disk_store()
        with _PREVIEW_LOCK:
            reviewed = _PREVIEWS.get(preview_token)
        if reviewed != _binding(profile, text, store):
            raise ImportRefused(409, "preview_stale",
                                "This profile's memory changed since the preview (or it was already "
                                "imported). Preview again.")
        ops, skipped = _operations(picked, store)
        result: dict[str, Any] = {"added": 0, "replaced": 0, "skipped": skipped, "staged": False}
        if not ops:
            return {**result, "ok": True, "usage": _usage(store)}
        counts = {"added": sum(op["action"] == "add" for op in ops),
                  "replaced": sum(op["action"] == "patch" for op in ops)}
        reply = json.loads(memory_tool(target="user", operations=ops, store=store))
        if not reply.get("success"):
            return {**result, "ok": False, "error": reply.get("error") or "", "usage": _usage(store)}
        if reply.get("staged"):
            from approval import write_approval

            pending_id = reply.get("pending_id")
            if not pending_id or not write_approval.get_pending(write_approval.MEMORY, pending_id):
                return {**result, "ok": False, "error": "Could not save the pending import. Check disk space and permissions.",
                        "usage": _usage(store)}
        with _PREVIEW_LOCK:
            _PREVIEWS.pop(preview_token, None)
        if reply.get("staged"):
            return {**result, **counts, "ok": True, "staged": True, "pending_id": reply.get("pending_id"),
                    "staged_facts": [op["content"] for op in ops],
                    "message": reply.get("message", ""), "usage": _usage(store)}
        return {**result, **counts, "ok": True, "usage": _usage(store)}
