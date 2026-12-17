"""Exactly-once admission for a delegate_task spawn, keyed by the caller's own request id (RUN-063).

A spawn's reply can be lost after its children were admitted: a crash or restart before the tool result persisted,
or a caller retrying the same call. Resending that call must not start a second run. The request identity is the
id the caller already has for the call (the model's ``tool_call_id``); no schema field is added, and nothing is
ever deduplicated by goal: a new call with an identical goal has a new id and runs.

One durable record per request, ``<profile home>/subagents/dispatch_receipts/<digest>.json``, binds the id to its
owner (the calling session, within its conversation root), a digest of the spawn payload and, once admitted, the
original receipt (the dispatch handle or joined result, naming its delegation ids). Only digests of the id and
payload are stored. On a resend:

* same owner + same payload: the ORIGINAL receipt returns, marked ``replayed``; nothing new starts;
* different payload or different owner: refused; nothing starts and the original receipt is not disclosed;
* the original is still being admitted (a concurrent retry): waits briefly for its receipt, else refuses;
* the original's admission never settled (the process died mid-admission): refused as unconfirmed, naming the
  delegation id when it was known, since its children may be running.

A claim whose admission started nothing (a tool error before any child) is released, so a retry runs.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

ADMITTING, ADMITTED = "admitting", "admitted"
_CONCURRENT_WAIT_S = 10.0
_RETENTION_S = 7 * 24 * 3600


def _digest(*parts: Any) -> str:
    canon = json.dumps(parts, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canon.encode()).hexdigest()[:32]


def payload_digest(payload: dict[str, Any]) -> str:
    """Stable identity of a spawn's arguments (canonical JSON; never stored raw)."""
    return _digest(payload)


def _owner_of(parent_agent: Any) -> tuple[str, str]:
    """``(namespace, owner)``: the conversation root (stable across compression and restart) and the session."""
    sid = str(getattr(parent_agent, "session_id", "") or "")
    root = ""
    root_fn = getattr(parent_agent, "_conversation_root_id", None)
    if callable(root_fn):
        try:
            root = str(root_fn() or "")
        except Exception:
            logger.debug("conversation root lookup failed", exc_info=True)
    return root or sid, sid


def _dir() -> Path:
    from hermes_constants import get_hermes_home
    return get_hermes_home() / "subagents" / "dispatch_receipts"


def _read(path: Path) -> Optional[dict[str, Any]]:
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None


def _write(path: Path, record: dict[str, Any]) -> None:
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _prune(directory: Path) -> None:
    cutoff = time.time() - _RETENTION_S
    try:
        for p in directory.glob("*.json"):
            if p.stat().st_mtime < cutoff:
                p.unlink(missing_ok=True)
    except OSError:
        logger.debug("dispatch receipt prune failed", exc_info=True)


def _claim(path: Path, record: dict[str, Any]) -> bool:
    """Atomically create the record; False when another admission of this request already holds it."""
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        return False
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(record, fh)
    return True


def _refusal(why: str) -> str:
    from tools.registry import tool_error
    return tool_error(f"Not dispatched: {why} No new subagent was started.")


def _started_nothing(result: str) -> bool:
    try:
        data = json.loads(result)
    except (TypeError, ValueError):
        return False
    return isinstance(data, dict) and "error" in data and "results" not in data and "status" not in data


def _replay(record: dict[str, Any]) -> str:
    try:
        receipt = json.loads(record.get("receipt") or "")
    except (TypeError, ValueError):
        receipt = None
    if not isinstance(receipt, dict):
        return record.get("receipt") or ""
    receipt["replayed"] = True
    receipt["replay_note"] = (
        "This exact request was already admitted; this is its original receipt and no new subagent was started. "
        "Results of a background run re-enter the conversation once, as their own message.")
    return json.dumps(receipt, ensure_ascii=False)


def _answer_existing(path: Path, owner: str, digest: str) -> str:
    """Reply for a request whose record already exists (resend, concurrent retry, or crashed admission)."""
    deadline = time.monotonic() + _CONCURRENT_WAIT_S
    while True:
        record = _read(path) or {}
        if record.get("owner") != owner:
            return _refusal("this request id belongs to another session.")
        if record.get("payload") != digest:
            return _refusal("this request id was already used with different arguments.")
        if record.get("state") == ADMITTED:
            return _replay(record)
        if record.get("pid") == os.getpid() and time.monotonic() < deadline:
            time.sleep(0.1)  # a concurrent retry in this process: wait for the original's receipt
            continue
        deleg = record.get("delegation_id")
        return _refusal(
            "an earlier admission of this exact request did not confirm"
            + (f" (delegation {deleg}; its subagents may be running)." if deleg else ".")
            + " Use delegate_task(action='list') to check before dispatching again with a new call.")


class Admission:
    """A held claim on one request: ``note_delegation`` while admitting, then ``settle`` with the reply."""

    def __init__(self, path: Path, record: dict[str, Any]):
        self.path, self.record = path, record

    def note_delegation(self, delegation_id: Optional[str]) -> None:
        if delegation_id:
            self.record["delegation_id"] = delegation_id
            _write(self.path, self.record)

    def release(self) -> None:
        self.path.unlink(missing_ok=True)

    def settle(self, result: str) -> None:
        if _started_nothing(result):
            self.release()
            return
        self.record.update(state=ADMITTED, receipt=result)
        try:
            data = json.loads(result)
            if isinstance(data, dict) and data.get("delegation_id"):
                self.record["delegation_id"] = data["delegation_id"]
        except (TypeError, ValueError):
            pass
        _write(self.path, self.record)


def admit(parent_agent: Any, request_id: Optional[str], payload: dict[str, Any],
          run: Callable[[Optional[Admission]], str]) -> str:
    """Run ``run`` once per (conversation, request id); a resend gets the original receipt or a refusal.
    No request id (an internal caller) means no identity: every call runs."""
    if not request_id:
        return run(None)
    namespace, owner = _owner_of(parent_agent)
    directory = _dir()
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{_digest(namespace, request_id)}.json"
    digest = payload_digest(payload)
    record = {"owner": owner, "payload": digest, "state": ADMITTING, "pid": os.getpid(), "at": time.time()}
    if not _claim(path, record):
        return _answer_existing(path, owner, digest)
    _prune(directory)
    held = Admission(path, record)
    try:
        result = run(held)
    except BaseException:
        if not held.record.get("delegation_id"):
            held.release()  # raised before anything was dispatched: a retry may run
        raise  # else stays unconfirmed: its children may be running, so a resend is refused, never re-run
    held.settle(result)
    return result
