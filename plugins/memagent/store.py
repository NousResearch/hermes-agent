"""Durable stores for the memagent plugin.

Three tiers, three files:

* task file  — ``<hermes_home>/memagent/projects/<key>/sessions/<session>.json`` (thought graph,
  one per conversation);
* project book — ``<hermes_home>/memagent/projects/<key>/project.json`` (facts that hold for
  every conversation started in that workspace);
* global book — ``<hermes_home>/memagent/global.json`` (the subset worth carrying across
  projects).

Books are read-merge-write JSON: several conversations can touch one project at the same time,
so entries are merged by content key instead of overwriting the file. Promotions copy an entry
into the global book and mark it in the project book, so the same fact is never re-promoted.
"""

from __future__ import annotations

import hashlib
import re
import time
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from utils import atomic_json_write, read_json_or_empty

from .thoughts import (
    KIND_SUMMARY,
    STATUS_OPEN,
    STATUS_RESOLVED,
    Thought,
    prune,
)

SCHEMA_VERSION = 1

ENTRY_KINDS = frozenset({"fact", "decision", "convention", "pitfall", "command", "goal"})

# Kinds that describe how a workspace is built rather than a one-off observation; these are
# the ones worth promoting to the shared book once they have been reinforced.
PORTABLE_KINDS = frozenset({"convention", "pitfall", "decision"})

_WS = re.compile(r"\s+")
_KEY_CLEAN = re.compile(r"[^a-z0-9一-鿿 ]+")

MAX_HITS = 99


def now_epoch() -> float:
    return time.time()


def _clean(value: Any, limit: int) -> str:
    if value is None:
        return ""
    return _WS.sub(" ", str(value)).strip()[:limit].rstrip()


def _int(value: Any, default: int, *, minimum: int = 0, maximum: int = 1_000_000) -> int:
    try:
        return max(minimum, min(maximum, int(value)))
    except (TypeError, ValueError):
        return default


def _float(value: Any, default: float, *, minimum: float = 0.0, maximum: float = 1.0) -> float:
    try:
        return max(minimum, min(maximum, float(value)))
    except (TypeError, ValueError):
        return default


def _ts(value: Any, default: float) -> float:
    """Epoch seconds; never clamped to a score's [0, 1] range."""
    try:
        return max(0.0, float(value))
    except (TypeError, ValueError):
        return default


# ---------------------------------------------------------------------------
# JSON plumbing
# ---------------------------------------------------------------------------


def load_json(path: Path) -> dict:
    return read_json_or_empty(path)


def save_json(path: Path, data: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json_write(path, dict(data))


# ---------------------------------------------------------------------------
# Book entries
# ---------------------------------------------------------------------------


def entry_key(text: str) -> str:
    """Normalized identity of an entry: whitespace, case and punctuation do not create duplicates."""
    return _KEY_CLEAN.sub(" ", _WS.sub(" ", text or "").casefold()).strip()[:240]


def entry_id(text: str) -> str:
    return "p-" + hashlib.sha256(entry_key(text).encode("utf-8", "replace")).hexdigest()[:10]


def normalize_entry(
    raw: Mapping[str, Any], *, now: float, max_chars: int, source_session: str = "",
) -> dict | None:
    if not isinstance(raw, Mapping):
        return None
    text = _clean(raw.get("text") or raw.get("note") or raw.get("fact"), max_chars)
    if not text:
        return None
    kind = _clean(raw.get("kind"), 24).lower()
    if kind not in ENTRY_KINDS:
        kind = "fact"
    return {
        "id": entry_id(text),
        "kind": kind,
        "text": text,
        "source_session": _clean(raw.get("source_session") or source_session, 80),
        "source_project": _clean(raw.get("source_project"), 120),
        "created_at": min(now, _ts(raw.get("created_at"), now)),
        "updated_at": now,
        "hits": _int(raw.get("hits"), 0, maximum=MAX_HITS),
        "votes": _int(raw.get("votes"), 1, maximum=MAX_HITS),
        "confidence": _float(raw.get("confidence"), 0.6),
        "promoted": bool(raw.get("promoted", False)),
        "global": bool(raw.get("global", False)),
    }


def empty_book(*, root: str = "", kind: str = "project") -> dict:
    now = now_epoch()
    return {
        "version": SCHEMA_VERSION,
        "kind": kind,
        "project_root": root,
        "activation": "",
        "activated_at": 0.0,
        "created_at": now,
        "updated_at": now,
        "distilled_at": 0.0,
        "entries": [],
    }


def load_book(path: Path, *, root: str = "", kind: str = "project") -> dict:
    raw = load_json(path)
    book = empty_book(root=root, kind=kind)
    if not isinstance(raw, dict) or raw.get("version") != SCHEMA_VERSION:
        return book
    book.update(
        project_root=_clean(raw.get("project_root"), 400) or root,
        activation=_clean(raw.get("activation"), 8).lower(),
        activated_at=_ts(raw.get("activated_at"), 0.0),
        created_at=_ts(raw.get("created_at"), book["created_at"]),
        updated_at=_ts(raw.get("updated_at"), book["updated_at"]),
        distilled_at=_ts(raw.get("distilled_at"), 0.0),
    )
    max_chars = 2000
    entries: list[dict] = []
    for item in raw.get("entries") or []:
        entry = normalize_entry(item, now=book["updated_at"] or now_epoch(), max_chars=max_chars)
        if entry is not None:
            entries.append(entry)
    book["entries"] = entries
    return book


def save_book(path: Path, book: Mapping[str, Any], *, char_limit: int, limit: int = 0) -> None:
    book = dict(book)
    book["version"] = SCHEMA_VERSION
    book["updated_at"] = now_epoch()
    book["entries"] = trim_entries(book.get("entries") or [], char_limit=char_limit, limit=limit)
    save_json(path, book)


def add_entries(
    book: dict,
    incoming: Iterable[Mapping[str, Any]],
    *,
    now: float,
    max_chars: int,
    source_session: str = "",
    limit: int,
) -> int:
    """Merge entries into *book* in place. Returns the number of genuinely new entries."""
    by_key = {entry_key(entry["text"]): entry for entry in book.get("entries") or []}
    added = 0
    for raw in incoming:
        entry = normalize_entry(raw, now=now, max_chars=max_chars, source_session=source_session)
        if entry is None:
            continue
        key = entry_key(entry["text"])
        existing = by_key.get(key)
        if existing is not None:
            existing["updated_at"] = now
            existing["confidence"] = min(1.0, _float(existing.get("confidence"), 0.6) + 0.05)
            if entry.get("global"):
                existing["global"] = True
            continue
        by_key[key] = entry
        book.setdefault("entries", []).append(entry)
        added += 1
    if limit > 0:
        book["entries"] = trim_entries(book.get("entries") or [], char_limit=0, limit=limit)
    return added


def trim_entries(
    entries: Sequence[Mapping[str, Any]], *, char_limit: int = 0, limit: int = 0,
) -> list[dict[str, Any]]:
    """Keep high-value entries within the character and count budgets."""
    ranked = sorted(
        entries,
        key=lambda item: (
            _float(item.get("confidence"), 0.6) + min(0.3, 0.03 * _int(item.get("hits"), 0)),
            _ts(item.get("updated_at"), 0.0),
        ),
        reverse=True,
    )
    kept: list[dict[str, Any]] = []
    used = 0
    for item in ranked:
        if limit and len(kept) >= limit:
            break
        size = len(str(item.get("text") or ""))
        if char_limit and kept and used + size > char_limit:
            continue
        kept.append(dict(item))
        used += size
    return sorted(kept, key=lambda item: _ts(item.get("created_at"), 0.0))


# ---------------------------------------------------------------------------
# Promotion: project book -> global book
# ---------------------------------------------------------------------------


def promote_entries(
    project_book: dict,
    global_book: dict,
    *,
    project_key: str,
    now: float,
    char_limit: int,
    limit: int,
    max_promotions: int,
    min_hits: int = 2,
) -> int:
    """Copy portable, reinforced entries into the global book; mark them in the project book."""
    global_by_key = {entry_key(entry["text"]): entry for entry in global_book.get("entries") or []}
    candidates = [
        entry for entry in project_book.get("entries") or []
        if not entry.get("promoted")
        and (
            entry.get("global")
            or (entry.get("kind") in PORTABLE_KINDS and _int(entry.get("hits"), 0) >= min_hits)
        )
    ]
    candidates.sort(
        key=lambda item: (bool(item.get("global")), _int(item.get("hits"), 0), _float(item.get("confidence"), 0.6)),
        reverse=True,
    )
    promoted = 0
    for entry in candidates:
        if promoted >= max_promotions:
            break
        key = entry_key(entry["text"])
        existing = global_by_key.get(key)
        if existing is not None:
            existing["votes"] = min(MAX_HITS, _int(existing.get("votes"), 1) + 1)
            existing["confidence"] = min(1.0, _float(existing.get("confidence"), 0.6) + 0.05)
            existing["updated_at"] = now
        else:
            copy = dict(entry)
            copy.update(
                id=entry["id"],
                source_project=project_key,
                promoted=True,
                votes=1,
                created_at=now,
                updated_at=now,
            )
            copy["global"] = True
            global_book.setdefault("entries", []).append(copy)
            global_by_key[key] = copy
        entry["promoted"] = True
        promoted += 1
    if promoted:
        global_book["entries"] = trim_entries(
            global_book.get("entries") or [], char_limit=char_limit, limit=limit)
    return promoted


def promote_explicit(
    project_book: dict,
    global_book: dict,
    entries: Sequence[Mapping[str, Any]],
    *,
    project_key: str,
    now: float,
    max_chars: int,
    source_session: str,
    char_limit: int,
    limit: int,
) -> int:
    """Entries the curator marked global during a turn: recorded in both books at once."""
    added = add_entries(
        project_book, entries, now=now, max_chars=max_chars, source_session=source_session, limit=0)
    global_added = add_entries(
        global_book, entries, now=now, max_chars=max_chars, source_session=source_session, limit=limit)
    for entry in entries:
        text = _clean(entry.get("text"), max_chars) if isinstance(entry, Mapping) else ""
        if not text:
            continue
        key = entry_key(text)
        for item in project_book.get("entries") or []:
            if entry_key(item["text"]) == key:
                item["global"] = True
                item["promoted"] = True
                break
        for item in global_book.get("entries") or []:
            if entry_key(item["text"]) == key:
                item["source_project"] = project_key
                break
    if global_added:
        global_book["entries"] = trim_entries(
            global_book.get("entries") or [], char_limit=char_limit, limit=limit)
    return max(added, global_added)


# ---------------------------------------------------------------------------
# Task store
# ---------------------------------------------------------------------------


def empty_task(session_id: str, *, now: float, goal: str = "") -> dict:
    return {
        "version": SCHEMA_VERSION,
        "session_id": session_id,
        "goal": _clean(goal, 400),
        "created_at": now,
        "updated_at": now,
        "turn": 0,
        "last_curated_turn": 0,
        "last_curated_turn_id": "",
        "carried_from": "",
        "thoughts": [],
    }


def load_task(path: Path, *, session_id: str = "", now: float | None = None) -> dict:
    now = now if now is not None else now_epoch()
    raw = load_json(path)
    if not isinstance(raw, dict) or raw.get("version") != SCHEMA_VERSION:
        return empty_task(session_id, now=now)
    task = empty_task(session_id or _clean(raw.get("session_id"), 80), now=now)
    task.update(
        goal=_clean(raw.get("goal"), 400),
        created_at=min(now, _ts(raw.get("created_at"), now)),
        updated_at=min(now, _ts(raw.get("updated_at"), now)),
        turn=_int(raw.get("turn"), 0),
        last_curated_turn=_int(raw.get("last_curated_turn"), 0),
        last_curated_turn_id=_clean(raw.get("last_curated_turn_id"), 80),
        carried_from=_clean(raw.get("carried_from"), 80),
    )
    thoughts: list[Thought] = []
    for item in raw.get("thoughts") or []:
        thought = Thought.from_dict(item)
        if thought is not None:
            thoughts.append(thought)
    task["thoughts"] = [thought.to_dict() for thought in thoughts]
    return task


def task_thoughts(task: Mapping[str, Any]) -> list[Thought]:
    thoughts: list[Thought] = []
    for item in task.get("thoughts") or []:
        thought = Thought.from_dict(item)
        if thought is not None:
            thoughts.append(thought)
    return thoughts


def save_task(path: Path, task: Mapping[str, Any], *, max_thoughts: int) -> None:
    task = dict(task)
    task["version"] = SCHEMA_VERSION
    task["updated_at"] = now_epoch()
    thoughts = prune(task_thoughts(task), max_thoughts)
    task["thoughts"] = [thought.to_dict() for thought in thoughts]
    save_json(path, task)


def latest_task(paths: Iterable[Path], *, exclude: Path | None = None) -> tuple[Path, dict] | None:
    """Most recently written task file in a project, excluding *exclude*."""
    candidates = []
    for path in paths:
        if exclude is not None and path == exclude:
            continue
        try:
            candidates.append((path.stat().st_mtime, path))
        except OSError:
            continue
    if not candidates:
        return None
    path = max(candidates)[1]
    return path, load_task(path)


def carry_over(
    task: dict, previous: Mapping[str, Any], *, now: float, max_hours: int, limit: int,
) -> int:
    """Seed a fresh conversation with the previous conversation's still-relevant thoughts."""
    if max_hours <= 0:
        return 0
    cutoff = now - max_hours * 3600
    carried: list[Thought] = []
    for thought in task_thoughts(previous):
        if thought.created_at and thought.created_at < cutoff:
            continue
        if thought.status == STATUS_OPEN or thought.kind == KIND_SUMMARY or thought.utility >= 0.5:
            carried.append(thought)
    if not carried:
        return 0
    carried.sort(key=lambda item: (item.status == STATUS_OPEN, item.utility), reverse=True)
    taken = carried[: max(1, limit)]
    existing_ids = {item.id for item in task_thoughts(task)}
    next_number = 1
    for item in taken:
        while f"t{next_number}" in existing_ids:
            next_number += 1
        existing_ids.add(f"t{next_number}")
        task.setdefault("thoughts", []).append(
            Thought(
                id=f"t{next_number}",
                subproblem=item.subproblem,
                action=item.action,
                outcome=item.outcome,
                status=item.status,
                kind=item.kind,
                utility=round(item.utility * 0.85, 3),
                turn=0,
                created_at=item.created_at,
                covers=item.covers,
                refs=item.refs,
            ).to_dict()
        )
    task["carried_from"] = _clean(previous.get("session_id"), 80)
    return len(taken)


def load_previous_task(paths: Iterable[Path], *, exclude: Path) -> dict | None:
    found = latest_task(paths, exclude=exclude)
    return found[1] if found else None


def task_summary(task: Mapping[str, Any]) -> tuple[int, int]:
    """(total, open) thought counts."""
    thoughts = task_thoughts(task)
    return len(thoughts), sum(1 for item in thoughts if item.status == STATUS_OPEN)


__all__ = [
    "ENTRY_KINDS",
    "PORTABLE_KINDS",
    "SCHEMA_VERSION",
    "STATUS_OPEN",
    "STATUS_RESOLVED",
    "add_entries",
    "carry_over",
    "empty_book",
    "empty_task",
    "entry_key",
    "latest_task",
    "load_book",
    "load_previous_task",
    "load_task",
    "now_epoch",
    "promote_entries",
    "promote_explicit",
    "save_book",
    "save_task",
    "task_summary",
    "task_thoughts",
    "trim_entries",
]
