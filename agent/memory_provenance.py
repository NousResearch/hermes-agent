"""Where a built-in memory entry came from: an optional sidecar beside MEMORY.md / USER.md.

A committed memory write records, per entry VERSION (the fingerprint of the entry text, the same
digest the Journey cards carry), the smallest reference to what it was saved from: the chat
(session id) and the files the agent read in that turn. Never a copy of the source text. An edit
moves the record to the new version and keeps the earlier versions' references as history.

Entries with no record (saved before this existed, hand edits, imports) stay unattributed: nothing
is guessed after the fact. Access is checked when a source is opened, not when it was recorded,
so a deleted chat or a file that is gone or unreadable shows as unavailable.

The sidecar is ``<memory file>.sources.json`` and is written under that memory file's lock
(``MemoryStore._mutate``), so it never races its own entries.
"""

from __future__ import annotations

import json
import logging
import os
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterator, Optional

from hermes_constants import get_hermes_home

logger = logging.getLogger(__name__)

_HISTORY_CAP = 20
_FILES_CAP = 8
# Tools whose ``path`` argument is a file the agent read; a write tool is not evidence.
_READ_TOOLS = frozenset({"read_file"})


@dataclass(frozen=True)
class WriteSource:
    """What the write in progress was saved from. ``origin`` is the writer (``assistant_tool``,
    ``background_review``, ``journey_edit``); ``session_id`` is empty when no chat produced it."""

    origin: str
    session_id: str = ""
    files: tuple[str, ...] = ()


_CURRENT: ContextVar[Optional[WriteSource]] = ContextVar("memory_write_source", default=None)


@contextmanager
def attributed_to(source: Optional[WriteSource]) -> Iterator[None]:
    """Attribute memory writes committed inside this block to *source*."""
    token = _CURRENT.set(source)
    try:
        yield
    finally:
        _CURRENT.reset(token)


def _turn_read_paths(messages: Optional[list], resolve) -> tuple[str, ...]:
    """Files read with a read tool since the turn's user message, oldest first, deduped."""
    calls: list[dict] = []
    for message in reversed(messages or []):
        if not isinstance(message, dict):
            continue
        if message.get("role") == "user":
            break
        if message.get("role") == "assistant":
            calls[:0] = [c for c in message.get("tool_calls") or [] if isinstance(c, dict)]
    paths: list[str] = []
    for call in calls:
        fn = call.get("function") or {}
        if fn.get("name") not in _READ_TOOLS:
            continue
        try:
            args = json.loads(fn.get("arguments") or "{}")
        except (TypeError, ValueError):
            continue
        raw = args.get("path") if isinstance(args, dict) else None
        if isinstance(raw, str) and raw.strip():
            path = resolve(raw.strip())
            if path not in paths:
                paths.append(path)
    return tuple(paths[-_FILES_CAP:])


def source_from_turn(*, origin: str, session_id: str, messages: Optional[list], task_id: str) -> WriteSource:
    """The source of a memory-tool write made in the current turn of *session_id*."""
    def _resolve(raw: str) -> str:
        try:
            from tools.builtin.files.tool import _resolve_path_for_task
            return str(_resolve_path_for_task(raw, task_id))
        except (OSError, ValueError, RuntimeError):  # an unresolvable path is still worth naming as read
            return os.path.expanduser(raw)

    return WriteSource(origin=origin or "assistant_tool", session_id=session_id or "",
                       files=_turn_read_paths(messages, _resolve))


def _sidecar(memory_path: Path) -> Path:
    return memory_path.with_name(memory_path.name + ".sources.json")


def _load(memory_path: Path) -> dict[str, Any]:
    try:
        data = json.loads(_sidecar(memory_path).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}
    entries = data.get("entries") if isinstance(data, dict) else None
    return entries if isinstance(entries, dict) else {}


def _fingerprint(entry: str) -> str:
    from agent.learning_graph import memory_fingerprint
    return memory_fingerprint(entry)


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _predecessors(before: list[str], after: list[str], extra: dict[str, Any]) -> dict[str, str]:
    """New entry text -> the entry it rewrote, from what the store reported for this write."""
    pairs: dict[str, str] = {}
    if isinstance(extra.get("patched_entry_after"), str) and isinstance(extra.get("patched_entry_before"), str):
        pairs[extra["patched_entry_after"]] = extra["patched_entry_before"]
    after_map, before_map = extra.get("patched_entries_after") or {}, extra.get("patched_entries") or {}
    for index, new in after_map.items() if isinstance(after_map, dict) else ():
        old = before_map.get(index, before_map.get(str(index))) if isinstance(before_map, dict) else None
        if isinstance(new, str) and isinstance(old, str):
            pairs[new] = old
    before_set, after_set = set(before), set(after)
    added = [e for e in after if e not in before_set and e not in pairs]
    removed = [e for e in before if e not in after_set and e not in pairs.values()]
    if len(added) == 1 and len(removed) == 1:  # a lone replace (or a Journey edit)
        pairs[added[0]] = removed[0]
    return pairs


def record_committed_write(memory_path: Path, before: list[str], after: list[str], extra: dict[str, Any]) -> None:
    """Update the sidecar after a committed write of *memory_path*; called under its lock.

    New entries get the current ``WriteSource``; a rewritten entry keeps its predecessor's
    record as history; removed entries drop their record. A write with no current source
    still carries an attributed entry's record across its edit (a staged approval replay)."""
    source = _CURRENT.get()
    ledger = _load(memory_path)
    if not ledger and source is None:
        return  # nothing attributed yet and nothing to attribute: never create the file
    before_set, after_set = set(before), set(after)
    pairs = _predecessors(before, after, extra)
    for entry in (e for e in after if e not in before_set):
        previous = pairs.get(entry)
        prev_record = ledger.pop(_fingerprint(previous), None) if previous is not None else None
        history: list[dict[str, Any]] = []
        if previous is not None:
            history = list((prev_record or {}).get("history") or [])
            earlier = {k: v for k, v in (prev_record or {}).items() if k != "history"}
            history.append({**earlier, "fingerprint": _fingerprint(previous)} if earlier
                           else {"fingerprint": _fingerprint(previous), "origin": "unrecorded"})
        if source is not None:
            record = {"origin": source.origin, "session_id": source.session_id,
                      "files": list(source.files), "saved_at": _now()}
        elif prev_record is not None:
            record = {k: v for k, v in prev_record.items() if k != "history"}
        else:
            continue
        ledger[_fingerprint(entry)] = {**{k: v for k, v in record.items() if v not in ("", [])},
                                       **({"history": history[-_HISTORY_CAP:]} if history else {})}
    for entry in (e for e in before if e not in after_set):
        ledger.pop(_fingerprint(entry), None)
    live = {_fingerprint(e) for e in after}
    ledger = {fp: rec for fp, rec in ledger.items() if fp in live}
    from utils import atomic_write_text
    atomic_write_text(_sidecar(memory_path), json.dumps({"version": 1, "entries": ledger}, indent=1))


# ── Open time ───────────────────────────────────────────────────────────────


def _open_chat(session_id: str) -> dict[str, Any]:
    # Deferred: the memory store imports this module at startup and the session store costs ~0.7 s.
    from persistence.core.errors import STORE_FAILURES
    from persistence_assembly import open_persistence_reader

    ref: dict[str, Any] = {"kind": "chat", "session_id": session_id, "available": False}
    try:
        with open_persistence_reader(get_hermes_home()) as store:
            if store.sessions.get(session_id) is None:
                return {**ref, "reason": "deleted"}
            title = store.sessions.get_title(session_id)
    except (*STORE_FAILURES, OSError, ValueError):  # an unreadable history is reported, not raised
        logger.debug("memory source chat lookup failed", exc_info=True)
        return {**ref, "reason": "unreadable"}
    return {**ref, "available": True, "title": str(title or "")}


def _open_file(path: str) -> dict[str, Any]:
    ref: dict[str, Any] = {"kind": "file", "path": path, "available": False}
    target = Path(path)
    if not target.is_file():
        return {**ref, "reason": "missing"}
    if not os.access(target, os.R_OK):
        return {**ref, "reason": "no_access"}
    return {**ref, "available": True}


def _open_record(record: dict[str, Any]) -> dict[str, Any]:
    sources = ([_open_chat(record["session_id"])] if record.get("session_id") else []) + [
        _open_file(p) for p in record.get("files") or [] if isinstance(p, str)]
    return {"origin": record.get("origin") or "unrecorded", "saved_at": record.get("saved_at"), "sources": sources}


def describe_source(memory_path: Path, entry: str) -> dict[str, Any]:
    """The entry's recorded sources, each checked for access now. ``attributed: False`` for an
    entry with no record. Carries references only — never a source's contents."""
    record = _load(memory_path).get(_fingerprint(entry))
    if not isinstance(record, dict):
        return {"attributed": False}
    return {"attributed": True, **_open_record(record),
            "history": [_open_record(h) for h in reversed(record.get("history") or []) if isinstance(h, dict)]}
