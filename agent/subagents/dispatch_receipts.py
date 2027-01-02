"""Exactly-once admission for a delegate_task spawn, keyed by the caller's own request id (RUN-063).

A spawn's reply can be lost after its children were admitted: a crash or restart before the tool result persisted,
or a caller retrying the same call. Resending that call must not start a second run. The request identity is the
id the caller already has for the call (the model's ``tool_call_id``); no schema field is added, and nothing is
ever deduplicated by goal: a new call with an identical goal has a new id and runs.

The owner is the calling session's compression chain (its root), so a resend survives compression rotation, while
a fork, a subagent or another conversation is its own owner with its own key space.

A tool call id is unique only among the ids its owner can see: providers reuse ids (``call_0`` every turn) and
Hermes synthesizes content-derived ones when a provider omits them, and ``uniquify_tool_call_ids`` repairs a
collision only against the visible history. Once compression, a rewind or resume pruning drops the original call,
a fresh call can arrive under the same id. :func:`held_request_ids` extends that uniqueness window to the ids this
owner holds receipts for, so a fresh emission is renamed away from them; a call that still arrives under a held id
is therefore a re-dispatch of the original request.

One durable record per request, ``<profile home>/subagents/dispatch_receipts/<digest>.json``, binds the id to its
owner, a digest of the spawn payload and, once admitted, the original receipt (the dispatch handle or joined
result, naming its delegation ids). Only digests of the id and payload are stored. On a resend:

* same payload: the ORIGINAL receipt returns, marked ``replayed``; nothing new starts;
* different payload: refused; nothing starts and the original receipt is not disclosed;
* the original is still being admitted (a concurrent retry): waits briefly for its receipt, else refuses;
* the original's admission never settled (the process died mid-admission): the delegation ledger decides. A unit
  it recorded for that delegation id started, so its receipt is replayed; an admission whose owner died before any
  child could start (never reached ``note_delegation``) never started, so the resend runs; anything else is
  unknown and is refused as unconfirmed, naming the delegation id when it was known (fails closed).

A claim whose admission started nothing (a tool error before any child) is released, so a retry runs.
"""

from __future__ import annotations

import hashlib
import contextlib
import json
import logging
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

ADMITTING, ADMITTED = "admitting", "admitted"
STARTED, NEVER_STARTED, UNKNOWN = "started", "never_started", "unknown"
_CONCURRENT_WAIT_S = 10.0
_RETENTION_S = 7 * 24 * 3600


def _digest(*parts: Any) -> str:
    canon = json.dumps(parts, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canon.encode()).hexdigest()[:32]


def payload_digest(payload: dict[str, Any]) -> str:
    """Stable identity of a spawn's arguments (canonical JSON; never stored raw)."""
    return _digest(payload)


class _OwnerLookupError(RuntimeError):
    """Raised when a configured lineage store fails transiently during admission."""


def _owner_of(parent_agent: Any, *, strict: bool = False) -> str:
    """Root of the calling session's compression chain (shared with ``owner_identity.durable_owner_id``);
    when ``strict=True``, a transient store failure raises ``_OwnerLookupError`` so admission fails closed."""
    from agent.subagents.owner_identity import durable_owner_id

    sid = str(getattr(parent_agent, "session_id", "") or "")
    if not sid:
        return ""
    try:
        return durable_owner_id(sid, parent_agent, strict=strict)
    except Exception as exc:
        if strict:
            raise _OwnerLookupError("compression lineage lookup failed") from exc
        return sid


def _record_path(owner: str, request_id: str, *, home: Optional[Path] = None) -> Path:
    return _dir(home) / f"{_digest(owner, request_id)}.json"


def _dir(home: Optional[Path] = None) -> Path:
    if home is not None:
        return home / "subagents" / "dispatch_receipts"
    from hermes_constants import get_hermes_home
    return get_hermes_home() / "subagents" / "dispatch_receipts"


def _read(path: Path) -> Optional[dict[str, Any]]:
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None


def _write(path: Path, record: dict[str, Any]) -> None:
    tmp = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
    fd = os.open(tmp, os.O_CREAT | os.O_TRUNC | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(record, fh, ensure_ascii=False)
    os.replace(tmp, path)


@contextlib.contextmanager
def _reclaim_lock(path: Path):
    """OS-released advisory lock for dispatch receipt claim/reclaim/prune (kernel releases on crash)."""
    lock = path.parent / ".dispatch.lock"
    fd = os.open(lock, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        if sys.platform == "win32":
            import msvcrt
            msvcrt.locking(fd, msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            yield
        finally:
            if sys.platform == "win32":
                import msvcrt
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def _reclaim_and_claim(path: Path, expected_record: dict[str, Any], new_record: dict[str, Any]) -> bool:
    """Atomically swap a confirmed-stale claim for ``new_record``. Returns True only for the one
    worker that observed and replaced ``expected_record``; concurrent racers see the new claim."""
    with _reclaim_lock(path):
        if _read(path) != expected_record:
            return False
        _write(path, new_record)
        return True


def _prune(directory: Path) -> None:
    cutoff = time.time() - _RETENTION_S
    try:
        for p in directory.glob("*.json"):
            if p.stat().st_mtime < cutoff:
                with _reclaim_lock(p):
                    if p.exists() and p.stat().st_mtime < cutoff:
                        p.unlink(missing_ok=True)
    except OSError:
        logger.debug("dispatch receipt prune failed", exc_info=True)


def _claim(path: Path, record: dict[str, Any]) -> bool:
    """Atomically create the record; False when another admission of this request already holds it."""
    with _reclaim_lock(path):
        if path.exists():
            return False
        _write(path, record)
        return True


def _refusal(why: str) -> str:
    from tools.registry import tool_error
    return tool_error(f"Not dispatched: {why} No new subagent was started.")


def _is_whole_call_admission_rejected(result: str) -> bool:
    try:
        data = json.loads(result)
    except (TypeError, ValueError):
        return False
    return (
        isinstance(data, dict)
        and data.get("status") == "rejected"
        and data.get("reason") in ("admission_failed", "queue_full")
        and "delegation_id" not in data
        and "results" not in data
    )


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


def _process_started_at(pid: int) -> Any:
    try:
        from gateway.status import get_process_start_time
        return get_process_start_time(pid)
    except Exception:  # health: allow BLE001 -- no fingerprint: liveness falls back to the pid alone
        return None


def _ledger_unit(delegation_id: str, *, home: Optional[Path] = None) -> Optional[dict[str, Any]]:
    """The delegation ledger's row for this call: the unit itself, or the first unit of a split call."""
    from agent.subagents.background import _ledger_exists, get_durable_delegation, worker_ledger
    if worker_ledger() is None and not _ledger_exists(home):
        return None
    return get_durable_delegation(delegation_id, home=home) or get_durable_delegation(f"{delegation_id}-1", home=home)


_PROVEN_EXECUTION_STATES = frozenset({
    "completed", "error", "failed", "failure", "timeout", "interrupted", "stalled",
})


def _crashed_admission(record: dict[str, Any], *, home: Optional[Path] = None) -> tuple[str, Optional[dict[str, Any]]]:
    """What became of an admission that never settled: ``started`` (with its ledger row), ``never_started`` or
    ``unknown``. Any read failure is unknown."""
    try:
        from agent.subagents.background import _owner_liveness
        alive, pid = _owner_liveness(), record.get("pid")
        if alive is None or not isinstance(pid, int) or pid <= 0 or alive(pid, record.get("pid_started")):
            return UNKNOWN, None  # the owner may still be admitting
        if deleg := record.get("delegation_id"):
            row = _ledger_unit(deleg, home=home)
            # Ledger registration happens before runner submission, and startup recovery marks
            # abandoned running rows as 'unknown'. Require explicit submission evidence or a
            # positively enumerated post-execution state before replaying as dispatched.
            if record.get("partial_submission"):
                return UNKNOWN, None
            if row and (record.get("submitted") or row.get("state") in _PROVEN_EXECUTION_STATES):
                return STARTED, row
            return UNKNOWN, None
        if record.get("children_may_start"):
            return UNKNOWN, None
        return NEVER_STARTED, None  # its owner died before any child could start
    except Exception:  # health: allow BLE001 -- an unreadable ledger proves nothing: stay refused
        logger.debug("crashed admission lookup failed", exc_info=True)
        return UNKNOWN, None


def _recovered_receipt(path: Path, record: dict[str, Any], row: dict[str, Any]) -> str:
    """Settle a crashed admission from its ledger row and replay that receipt."""
    receipt = {"status": "dispatched", "delegation_id": record["delegation_id"], "ledger_state": row.get("state"),
               "recovered_from": "delegation_ledger"}
    record.update(state=ADMITTED, receipt=json.dumps(receipt))
    _write(path, record)
    return _replay(record)


def _answer_existing(
    path: Path, owner: str, digest: str, new_record: dict[str, Any], *, home: Optional[Path] = None,
) -> Optional[str]:
    """Reply for a request whose record already exists (resend, concurrent retry, or crashed admission); None when
    the earlier admission demonstrably never started and this worker atomically claimed ``new_record``."""
    deadline = time.monotonic() + _CONCURRENT_WAIT_S
    while True:
        record = _read(path) or {}
        if record.get("owner") != owner:
            return _refusal("this request id belongs to another conversation.")  # digest collision guard
        if record.get("payload") != digest:
            return _refusal("this request id was already used with different arguments.")
        if record.get("state") == ADMITTED:
            return _replay(record)
        if record.get("pid") == os.getpid() and time.monotonic() < deadline:
            time.sleep(0.1)  # a concurrent retry in this process: wait for the original's receipt
            continue
        verdict, row = _crashed_admission(record, home=home)
        if verdict == STARTED and row is not None:
            return _recovered_receipt(path, record, row)
        if verdict == NEVER_STARTED:
            if _reclaim_and_claim(path, record, new_record):
                return None
            if time.monotonic() < deadline:
                time.sleep(0.05)
                continue
            return _refusal("a retry of this request is being admitted.")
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
        """Mark that children may start from here on (even without a delegation id): a crash after this is never
        read as 'never started'."""
        updated = {**self.record, "children_may_start": True}
        if delegation_id:
            updated["delegation_id"] = delegation_id
        _write(self.path, updated)
        self.record.update(updated)

    def note_split_batch(self) -> None:
        """Mark a multi-unit split call BEFORE submitting unit 0 so a crash after unit 0 finishes
        never replays a call-wide dispatched receipt while later units were never submitted."""
        if not self.record.get("partial_submission"):
            self.record["partial_submission"] = True
            _write(self.path, self.record)

    def note_submitted(self, *, partial: bool = False) -> None:
        """Record positive evidence that a background unit was submitted; ``partial=True`` keeps
        split-batch crash recovery fail-closed until the final unit is submitted."""
        if not self.record.get("submitted") or self.record.get("partial_submission") != partial:
            self.record["submitted"] = True
            self.record["partial_submission"] = partial
            _write(self.path, self.record)

    def release(self) -> None:
        self.path.unlink(missing_ok=True)

    def settle(self, result: str) -> None:
        if _is_whole_call_admission_rejected(result) or (
            _started_nothing(result) and not self.record.get("children_may_start")
        ):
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
    """Run ``run`` once per (owner, request id); a resend gets the original receipt or a refusal.
    No request id (an internal caller) means no identity: every call runs."""
    if not request_id:
        return run(None)
    from agent.subagents.owner_identity import profile_home
    try:
        owner = _owner_of(parent_agent, strict=True)
    except _OwnerLookupError:
        return _refusal("could not verify conversation lineage to check for duplicate dispatch.")
    home = profile_home(parent_agent)
    path = _record_path(owner, request_id, home=home)
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = payload_digest(payload)
    record = {"owner": owner, "payload": digest, "state": ADMITTING, "pid": os.getpid(),
              "pid_started": _process_started_at(os.getpid()), "at": time.time()}
    if not _claim(path, record):
        if (answer := _answer_existing(path, owner, digest, record, home=home)) is not None:
            return answer
    _prune(path.parent)
    held = Admission(path, record)
    try:
        result = run(held)
    except BaseException:
        if not held.record.get("children_may_start"):
            held.release()  # raised before anything was dispatched: a retry may run
        raise  # else stays unconfirmed: its children may be running, so a resend is refused, never re-run
    held.settle(result)
    return result


def held_request_ids(parent_agent: Any, tool_calls: Any) -> Optional[set[str]]:
    """Ids of this batch's delegate_task calls that already name a receipt of the caller's owner. Added to the
    ``taken`` set of ``uniquify_tool_call_ids`` at emission, so a FRESH call is renamed away from a request whose
    original left the visible history (compression, rewind, resume pruning) instead of replaying it.
    Returns ``None`` if conversation lineage could not be verified (caller must fail closed without looping)."""
    from session_rules.turns import coalesce_tool_call_id
    ids = []
    for tc in tool_calls or ():
        fn = tc.get("function") if isinstance(tc, dict) else getattr(tc, "function", None)
        name = fn.get("name") if isinstance(fn, dict) else getattr(fn, "name", None)
        cid = coalesce_tool_call_id(tc) if name == "delegate_task" else ""
        if cid:
            ids.append(cid)
    if not ids:
        return set()
    from agent.subagents.owner_identity import profile_home
    try:
        owner = _owner_of(parent_agent, strict=True)
    except _OwnerLookupError:
        return None
    home = profile_home(parent_agent)
    return {cid for cid in ids if _record_path(owner, cid, home=home).exists()}
