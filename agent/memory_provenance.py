"""Where a built-in memory entry came from: an optional sidecar beside MEMORY.md / USER.md.

A committed memory write records, per entry VERSION (the fingerprint of the entry text, the same
digest the Journey cards carry), the smallest reference to what it was saved from: the chat
(session id) and the files the agent successfully read in that turn. Never a copy of the source
text. An edit moves the record to the new version and keeps the earlier versions' references as
history. Which version an entry rewrote comes from the store's own operations (``LINEAGE_KEY``),
never from guessing at the before/after diff: an add is new even beside a remove.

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
import stat
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterator, Optional

from hermes_constants import get_hermes_home, profile_name_for_home

logger = logging.getLogger(__name__)

_HISTORY_CAP = 20
_FILES_CAP = 8
# Tools whose ``path`` argument is a file the agent read; a write tool is not evidence.
_READ_TOOLS = frozenset({"read_file"})
# Tools that can move the session's working directory: a relative read made before one of them
# no longer resolves to the file it read, so it is not named at all rather than named wrongly.
_CWD_TOOLS = frozenset({"terminal"})


@dataclass(frozen=True)
class WriteSource:
    """What the write in progress was saved from. ``origin`` is the writer (``assistant_tool``,
    ``background_review``, ``journey_edit``); ``session_id`` is empty when no chat produced it."""

    origin: str
    session_id: str = ""
    files: tuple[str, ...] = ()
    # The backend the files were read through when it is not this machine (``docker``, ``ssh``,
    # ``hosted``...); empty for the host. Their availability can only be checked on the host.
    files_on: str = ""

    def to_dict(self) -> dict[str, Any]:
        """The source as JSON, carried on a staged write so its replay is attributed to it."""
        return {"origin": self.origin, "session_id": self.session_id, "files": list(self.files),
                **({"files_on": self.files_on} if self.files_on else {})}

    @classmethod
    def from_dict(cls, data: Any) -> Optional[WriteSource]:
        """A source a staged write carried, or None when it carried none (or a malformed one)."""
        if not isinstance(data, dict) or not isinstance(data.get("origin"), str) or not data["origin"]:
            return None
        files = data.get("files") if isinstance(data.get("files"), list) else []
        session_id, files_on = data.get("session_id"), data.get("files_on")
        return cls(origin=data["origin"], session_id=session_id if isinstance(session_id, str) else "",
                   files=tuple(f for f in files if isinstance(f, str))[:_FILES_CAP],
                   files_on=files_on if isinstance(files_on, str) else "")


# Private key a store closure adds to its extra fields: ``{entry after the write: the entry it was
# rewritten from, or None when this write created it}``. ``MemoryStore._mutate`` pops it before
# the tool result is built; entries it does not name are unchanged (or, if new, created).
LINEAGE_KEY = "_provenance_lineage"

_CURRENT: ContextVar[Optional[WriteSource]] = ContextVar("memory_write_source", default=None)


@contextmanager
def attributed_to(source: Optional[WriteSource]) -> Iterator[None]:
    """Attribute memory writes committed inside this block to *source*."""
    token = _CURRENT.set(source)
    try:
        yield
    finally:
        _CURRENT.reset(token)


def current_source() -> Optional[WriteSource]:
    """The source writes committed now are attributed to (None outside ``attributed_to``)."""
    return _CURRENT.get()


def _served(data: Any) -> bool:
    return (isinstance(data, dict) and not data.get("error") and data.get("success") is not False
            and not data.get("is_binary") and not data.get("is_directory"))


def _spilled_read_succeeded(content: str) -> bool:
    """A read result the turn budget replaced with a ``<persisted-output>`` preview. The spill
    keeps the result's scalar fields (``error``, ``is_binary``...) in a metadata block ahead of the
    file text, naming the field it unwrapped; a served read unwrapped ``content``."""
    from tools.results import _TOOL_METADATA_CLOSING_TAG, _TOOL_METADATA_TAG

    start = content.find(_TOOL_METADATA_TAG)
    end = content.find(_TOOL_METADATA_CLOSING_TAG, start)
    if start < 0 or end < 0:
        return False
    try:
        lead = json.loads(content[start + len(_TOOL_METADATA_TAG):end])
    except ValueError:
        return False
    return _served(lead) and lead.get("text_field") == "content"


def _read_succeeded(content: Any) -> bool:
    """True when a read tool's result reports content it served: a JSON object with no error,
    no ``success: false`` and no binary refusal, inline or spilled by the turn budget. Any other
    result proves no read."""
    from tools.results import PERSISTED_OUTPUT_TAG

    if isinstance(content, list):  # content parts: the text ones carry the JSON
        content = "".join(p.get("text") or "" for p in content if isinstance(p, dict))
    if not isinstance(content, str):
        return False
    if content.lstrip().startswith(PERSISTED_OUTPUT_TAG):
        return _spilled_read_succeeded(content)
    try:
        data, _ = json.JSONDecoder().raw_decode(content.lstrip())
    except ValueError:
        return False
    return _served(data)


def _turn_read_paths(messages: Optional[list], resolve) -> tuple[str, ...]:
    """Files read with a read tool since the turn's user message whose result came back and
    succeeded, oldest first, deduped. A failed, refused or still-running read is no evidence."""
    calls: list[dict] = []
    results: dict[str, Any] = {}
    for message in reversed(messages or []):
        if not isinstance(message, dict):
            continue
        if message.get("role") == "user":
            break
        if message.get("role") == "assistant":
            calls[:0] = [c for c in message.get("tool_calls") or [] if isinstance(c, dict)]
        elif message.get("role") == "tool" and isinstance(message.get("tool_call_id"), str):
            results[message["tool_call_id"]] = message.get("content")
    paths: list[str] = []
    names = [(c.get("function") or {}).get("name") for c in calls]
    for index, call in enumerate(calls):
        fn = call.get("function") or {}
        if fn.get("name") not in _READ_TOOLS or not _read_succeeded(results.get(call.get("id"))):
            continue
        try:
            args = json.loads(fn.get("arguments") or "{}")
        except (TypeError, ValueError):
            continue
        raw = (args.get("path") if isinstance(args, dict) else None) or ""
        raw = raw.strip() if isinstance(raw, str) else ""
        relative = raw and not os.path.isabs(os.path.expanduser(raw))
        if not raw or (relative and _CWD_TOOLS.intersection(names[index + 1:])):
            continue  # resolving it now could name a different file than the one it read
        path = resolve(raw)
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

    files = _turn_read_paths(messages, _resolve)
    return WriteSource(origin=origin or "assistant_tool", session_id=session_id or "",
                       files=files, files_on=_files_backend(task_id) if files else "")


def _files_backend(task_id: str) -> str:
    """Where *task_id*'s file tools read: empty for this machine, else the backend name. Only the
    local backend reads the host's disk; an undeterminable backend is not assumed to be it."""
    try:
        from terminal_backends.hosted_scope import hosted_scope
        from tools.terminal_tool import _planned_backends

        if hosted_scope() is not None:
            return "hosted"
        backends = _planned_backends(task_id)
    except (ImportError, OSError, ValueError, RuntimeError, KeyError):
        logger.debug("memory source backend lookup failed", exc_info=True)
        return "unknown"
    return "" if backends == {"local"} else "/".join(sorted(backends)) or "unknown"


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


def _record_for(source: WriteSource) -> dict[str, Any]:
    record = {"origin": source.origin, "session_id": source.session_id, "files": list(source.files),
              "files_on": source.files_on, "saved_at": _now()}
    return {k: v for k, v in record.items() if v not in ("", [])}


def record_committed_write(memory_path: Path, before: list[str], after: list[str],
                           lineage: Optional[dict[str, Optional[str]]] = None) -> None:
    """Update the sidecar after a committed write of *memory_path*; called under its lock.

    *lineage* (``LINEAGE_KEY``) names each entry this write produced and the pre-write entry it
    was rewritten from (None: created by this write, e.g. an add, or a remove + re-add of the
    same text). A created entry gets the current ``WriteSource``; a rewritten one also keeps its
    predecessor's record as history; an entry no longer present drops its record. With no
    current source, a rewrite carries its predecessor's record across and a created entry stays
    unattributed. An entry outside *lineage* that was not there before counts as created."""
    source = _CURRENT.get()
    ledger = _load(memory_path)
    if not ledger and source is None:
        return  # nothing attributed yet and nothing to attribute: never create the file
    lineage = lineage or {}
    before_set = set(before)
    updated: dict[str, Any] = {}
    for entry in dict.fromkeys(after):
        fingerprint = _fingerprint(entry)
        if entry not in lineage and entry in before_set:  # untouched by this write
            if fingerprint in ledger:
                updated[fingerprint] = ledger[fingerprint]
            continue
        root = lineage.get(entry)
        prev_record = ledger.get(_fingerprint(root)) if root is not None else None
        history: list[dict[str, Any]] = []
        if root is not None:
            history = list((prev_record or {}).get("history") or [])
            earlier = {k: v for k, v in (prev_record or {}).items() if k != "history"}
            history.append({**earlier, "fingerprint": _fingerprint(root)} if earlier
                           else {"fingerprint": _fingerprint(root), "origin": "unrecorded"})
        if source is not None:
            record = _record_for(source)
        elif prev_record is not None:
            record = {k: v for k, v in prev_record.items() if k != "history"}
        else:
            continue
        updated[fingerprint] = {**record, **({"history": history[-_HISTORY_CAP:]} if history else {})}
    from utils import atomic_write_text
    atomic_write_text(_sidecar(memory_path), json.dumps({"version": 1, "entries": updated}, indent=1))


# ── Open time ───────────────────────────────────────────────────────────────


def _open_chat(session_id: str) -> dict[str, Any]:
    # Deferred: the memory store imports this module at startup and the session store costs ~0.7 s.
    from persistence.core.errors import STORE_FAILURES
    from persistence_assembly import open_persistence_reader

    ref: dict[str, Any] = {"kind": "chat", "session_id": session_id, "available": False}
    try:
        home = get_hermes_home()
        with open_persistence_reader(home) as store:
            row = store.sessions.get(session_id)
            if row is None or row.profile_name not in (None, profile_name_for_home(home) or "default"):
                return {**ref, "reason": "deleted"}
            title = store.sessions.get_title(session_id)
    except (*STORE_FAILURES, OSError, ValueError):  # an unreadable history is reported, not raised
        logger.debug("memory source chat lookup failed", exc_info=True)
        return {**ref, "reason": "unreadable"}
    return {**ref, "available": True, "title": str(title or "")}


def _open_file(path: str, backend: str = "") -> dict[str, Any]:
    ref: dict[str, Any] = {"kind": "file", "path": path, "available": False}
    if backend:  # read through another machine: this host's disk says nothing about it
        return {**ref, "reason": "remote", "backend": backend}
    # ``os.stat``, not ``Path.is_file``: depending on the Python version that either raises or
    # answers False for a parent directory without search permission, which is no access, not gone.
    try:
        mode = os.stat(path).st_mode
    except PermissionError:
        return {**ref, "reason": "no_access"}
    except (OSError, ValueError):
        return {**ref, "reason": "missing"}
    if not stat.S_ISREG(mode):
        return {**ref, "reason": "missing"}
    if not os.access(path, os.R_OK):
        return {**ref, "reason": "no_access"}
    return {**ref, "available": True}


def _open_record(record: dict[str, Any]) -> dict[str, Any]:
    location = record.get("files_on")
    backend = location if isinstance(location, str) else ""
    sources = ([_open_chat(record["session_id"])] if record.get("session_id") else []) + [
        _open_file(p, backend) for p in record.get("files") or [] if isinstance(p, str)]
    return {"origin": record.get("origin") or "unrecorded", "saved_at": record.get("saved_at"), "sources": sources}


def describe_source(memory_path: Path, entry: str) -> dict[str, Any]:
    """The entry's recorded sources, each checked for access now. ``attributed: False`` for an
    entry with no record. Carries references only — never a source's contents."""
    record = _load(memory_path).get(_fingerprint(entry))
    if not isinstance(record, dict):
        return {"attributed": False}
    return {"attributed": True, **_open_record(record),
            "history": [_open_record(h) for h in reversed(record.get("history") or []) if isinstance(h, dict)]}
