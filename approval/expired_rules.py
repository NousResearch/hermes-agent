"""Save a rule for next time from an approval that expired unanswered, without running it.

A gateway approval that times out is terminal: its command was refused and its waiting tool call
has already returned. Its card may still be on screen, and the person who missed the window may
want the answer they would have given ("always allow this kind of command") to apply to the NEXT
request instead. This module keeps that possible without reopening the old one.

* :func:`rule_proposal` is the typed proposal a prompt carries: only the detector pattern keys an
  ``always`` answer would have saved, and only when ``always`` was on offer (never a one-run class
  such as a command too complex to scan, a manual-only class or a smart-DENY override).
* :func:`record_expired` keeps the expired request's proposal, keyed by session and request id,
  with the profile home that asked. It holds no callable: nothing here can resume the old action.
* :func:`save_rule` revalidates the proposal against the CURRENT policy, under the profile that
  asked (never the caller's), saves it as that profile's ``command_allowlist`` entry, and marks
  the record spent so a repeat or a late answer cannot act on it again.
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from contextlib import nullcontext

from agent.runtime_scope import bind_profile_scope
from hermes_constants import named_profile_is_deleted

# Expired requests kept per session, and for how long a missed card may still be turned into a rule.
_PER_SESSION = 8
_TTL_S = 30 * 60

_lock = threading.Lock()
_expired: dict[str, OrderedDict[str, dict]] = {}


def _known_keys() -> frozenset[str]:
    from approval.detection.patterns import DANGEROUS_PATTERNS, SMART_MANUAL_ONLY_DESCRIPTIONS
    return frozenset(d for _, d in DANGEROUS_PATTERNS) - SMART_MANUAL_ONLY_DESCRIPTIONS


def rule_proposal(pattern_keys: list[str], *, allow_permanent: bool) -> dict | None:
    """The rule an ``always`` answer would save, or None when no narrow saved rule is safe.

    Every key must be a current detector key that may be remembered; one key that may not (a
    scan-incomplete finding, a manual-only class, a plugin action) means no proposal at all,
    because saving the others would not cover the next identical request anyway."""
    keys = [k for k in dict.fromkeys(pattern_keys or []) if isinstance(k, str)]
    if not allow_permanent or not keys or not set(keys) <= _known_keys():
        return None
    return {"kind": "command_patterns", "scope": "profile", "pattern_keys": keys}


def rule_proposal_field(pattern_keys: list[str], *, allow_permanent: bool, kind: str) -> dict:
    """``{"rule_proposal": ...}`` for a command or code prompt that has one, else ``{}``."""
    proposal = rule_proposal(pattern_keys, allow_permanent=allow_permanent) if kind in ("command", "code") else None
    return {"rule_proposal": proposal} if proposal else {}


def _home_override():
    from hermes_constants import get_hermes_home_override
    return get_hermes_home_override()


def record_expired(session_key: str, data: dict) -> None:
    """Remember an unanswered, timed-out request that carried a proposal (else do nothing)."""
    proposal, request_id = data.get("rule_proposal"), data.get("request_id")
    if not session_key or not request_id or not isinstance(proposal, dict):
        return
    from hermes_constants import hermes_home_key
    record = {"proposal": dict(proposal), "home_override": _home_override(), "home_key": hermes_home_key(),
              "expired_at": time.monotonic(), "state": "expired"}
    with _lock:
        records = _expired.setdefault(session_key, OrderedDict())
        records[request_id] = record
        while len(records) > _PER_SESSION:
            records.popitem(last=False)


def forget_session(session_key: str) -> None:
    with _lock:
        _expired.pop(session_key, None)


def _take(session_key: str, request_id: str) -> tuple[str, dict | None]:
    """Claim the record for saving: ``("ok", record)`` or a refusal status. Claiming marks it spent
    under the lock, so two concurrent saves (or a double tap) cannot both write."""
    with _lock:
        record = (_expired.get(session_key) or {}).get(request_id)
        if record is None or time.monotonic() - record["expired_at"] > _TTL_S:
            return "unknown", None
        if record["state"] != "expired":
            return "already_saved", None
        record["state"] = "saving"
        return "ok", record


def _release(record: dict, state: str) -> None:
    with _lock:
        record["state"] = state


def save_rule(session_key: str, request_id: str) -> dict:
    """Save the expired request's proposal as a rule for next time. Never runs the old command.

    ``status``: ``saved`` | ``already_covered`` (the profile already allows every key) |
    ``pending`` (still waiting: answer the prompt instead) | ``unknown`` (no such expired request in
    this session, or too old) | ``already_saved`` | ``not_allowed`` (current policy no longer permits
    remembering it) | ``profile_gone`` (the profile that asked was deleted)."""
    from approval import gate

    with gate._lock:
        if gate._entry_for_request(session_key, request_id) is not None:
            return {"status": "pending"}
    status, record = _take(session_key, request_id or "")
    if record is None:
        return {"status": status}
    home = record["home_override"]
    if home and named_profile_is_deleted(home):
        _release(record, "expired")
        return {"status": "profile_gone"}
    # The profile that asked, never the caller's: a routed profile's rule lands in ITS config. An
    # unscoped (launch-profile) record binds nothing, and the home check refuses a caller elsewhere.
    with bind_profile_scope(home, hydrate_secrets=False) if home else nullcontext():
        status = _save_keys(record)
    _release(record, "saved" if status in ("saved", "already_covered") else "expired")
    if status in ("saved", "already_covered"):
        return {"status": status, "pattern_keys": list(record["proposal"]["pattern_keys"])}
    return {"status": status}


def _save_keys(record: dict) -> str:
    from approval import gate
    from hermes_constants import hermes_home_key

    keys = list(record["proposal"].get("pattern_keys") or [])
    if hermes_home_key() != record["home_key"] or rule_proposal(keys, allow_permanent=True) is None:
        return "not_allowed"
    if all(gate._is_permanently_approved(key) for key in keys):
        return "already_covered"
    for key in keys:
        gate.approve_permanent(key)
    with gate._lock:
        grants = gate._permanent_set() - gate._permanent_baseline_by_home.get(gate._baseline_key(), set())
    gate.save_permanent_allowlist(grants)
    return "saved"
