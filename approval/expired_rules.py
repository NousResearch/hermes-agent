"""Save a rule for next time from an approval that expired unanswered, without running it.

A gateway approval that times out is terminal: its command was refused and its waiting tool call
has already returned. Its card may still be on screen, and the person who missed the window may
want the answer they would have given ("always allow this kind of command") to apply to the NEXT
request instead. This module keeps that possible without reopening the old one.

* :func:`rule_proposal` is the typed proposal a prompt carries: only the detector pattern keys an
  ``always`` answer would have saved, and only when ``always`` was on offer (never a one-run class
  such as a command too complex to scan, a manual-only class or a smart-DENY override).
* :func:`record_expired` keeps the expired request's proposal, keyed by session and request id,
  with the profile home that asked and who could have answered it (its ``authority`` and whether
  ``always`` was on offer). It holds no callable: nothing here can resume the old action. Records
  live in this process only: at most 8 per session, 256 sessions, and 30 minutes each, pruned as
  records are added and read.
* :func:`save_rule` revalidates the proposal against the CURRENT policy and the request's own
  authority, under the profile that asked (never the caller's), saves it as that profile's
  ``command_allowlist`` entry, and marks the record spent only once the write landed, so a repeat
  or a late answer cannot act on it again and a failed write can be retried.
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from contextlib import nullcontext

from agent.runtime_scope import bind_profile_scope
from hermes_cli.config_read_errors import FailedConfigRead
from hermes_constants import named_profile_is_deleted

# Expired requests kept per session, sessions kept, and for how long a missed card may still be
# turned into a rule.
_PER_SESSION = 8
_MAX_SESSIONS = 256
_TTL_S = 30 * 60

# How long a second save of the same request waits for the first one's write to settle.
_SAVE_WAIT_S = 10.0

_lock = threading.Lock()
# Notified whenever a record leaves ``saving``: a competing save of the same request waits for that
# outcome rather than reporting a write that may still fail.
_settled = threading.Condition(_lock)
_expired: OrderedDict[str, OrderedDict[str, dict]] = OrderedDict()


def _known_keys() -> frozenset[str]:
    from approval.detection.patterns import (
        DANGEROUS_PATTERNS, INSTRUCTION_FILE_WRITE_DESCRIPTION, SMART_MANUAL_ONLY_DESCRIPTIONS)
    return (frozenset(d for _, d in DANGEROUS_PATTERNS) | {INSTRUCTION_FILE_WRITE_DESCRIPTION}
            ) - SMART_MANUAL_ONLY_DESCRIPTIONS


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


def _prune_locked(now: float) -> None:
    """Drop records past their TTL and the sessions they leave empty. Caller holds ``_lock``."""
    for session_key in list(_expired):
        records = _expired[session_key]
        for request_id in [r for r, rec in records.items() if now - rec["expired_at"] > _TTL_S]:
            del records[request_id]
        if not records:
            del _expired[session_key]


def record_expired(session_key: str, data: dict, *, authority: dict | None = None) -> None:
    """Remember an unanswered, timed-out request that carried a proposal (else do nothing).

    *authority* is who could have answered the live request (``gateway.approval_actor``); a save
    must satisfy it as an ``approve`` answer would have."""
    proposal, request_id = data.get("rule_proposal"), data.get("request_id")
    if not session_key or not request_id or not isinstance(proposal, dict):
        return
    from hermes_constants import hermes_home_key
    now = time.monotonic()
    record = {"proposal": dict(proposal), "home_override": _home_override(), "home_key": hermes_home_key(),
              "allow_permanent": data.get("allow_permanent") is True, "authority": dict(authority or {}),
              "expired_at": now, "state": "expired"}
    with _lock:
        _prune_locked(now)
        records = _expired.setdefault(session_key, OrderedDict())
        _expired.move_to_end(session_key)
        records[request_id] = record
        while len(records) > _PER_SESSION:
            records.popitem(last=False)
        while len(_expired) > _MAX_SESSIONS:
            _expired.popitem(last=False)


def forget_session(session_key: str) -> None:
    with _settled:
        _expired.pop(session_key, None)
        _settled.notify_all()


def _wait_settled_locked(session_key: str, request_id: str) -> dict | None:
    """The record once no other save holds it (None: gone, or still held after ``_SAVE_WAIT_S``).
    Caller holds ``_lock``; the wait releases it."""
    deadline = time.monotonic() + _SAVE_WAIT_S
    while True:
        _prune_locked(time.monotonic())
        record = (_expired.get(session_key) or {}).get(request_id)
        if record is None or record["state"] != "saving":
            return record
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        _settled.wait(remaining)


def _take(session_key: str, request_id: str) -> tuple[str, dict | None]:
    """Claim the record for saving: ``("ok", record)`` or a refusal status. Claiming marks it
    ``saving`` under the lock, so two concurrent saves (or a double tap) cannot both write; a second
    save waits for the first one's outcome, so it is never told ``already_saved`` for a write that
    then fails (``busy`` when the first one is still writing after the wait)."""
    with _settled:
        record = _wait_settled_locked(session_key, request_id)
        if record is None:
            known = request_id in (_expired.get(session_key) or {})
            return ("busy" if known else "unknown"), None
        if record["state"] == "saved":
            return "already_saved", record
        record["state"] = "saving"
        return "ok", record


def _reclaim(session_key: str, request_id: str, record: dict) -> bool:
    """Claim a saved record again for a re-save (its rule is gone from the allowlist). Waits out a
    competing claim; False when the record is gone or still held after the wait."""
    with _settled:
        if _wait_settled_locked(session_key, request_id) is not record:
            return False
        record["state"] = "saving"
        return True


def _still_covered(record: dict) -> bool:
    """Whether the profile that asked still allows every key this record saved. A deleted profile
    counts as covered: there is nothing left to save into."""
    from approval import gate

    home = record["home_override"]
    if home and named_profile_is_deleted(home):
        return True
    with bind_profile_scope(home, hydrate_secrets=False) if home else nullcontext():
        return gate.permanently_covers(list(record["proposal"]["pattern_keys"]))


def _release(record: dict, state: str) -> None:
    with _settled:
        record["state"] = state
        _settled.notify_all()


def _authority_refusal(record: dict, actor_id, admin_ids, extra) -> str | None:
    """Why this save may not stand in for the ``always`` answer the request could have taken, or None.

    A request that never offered ``always`` cannot gain it by expiring. An identified *actor_id*
    must pass the request's own authority as an ``approve`` answer. With no identity (a local
    client), a request whose policy (then or now) sets ``approvers_only`` or narrows ``approvers``
    (a list without ``"*"``) is refused: nothing here can show the caller is one. A current policy
    that could not be read (``FailedConfigRead``) is not an unrestricted one: ``not_saved``, retry later."""
    from approval import context as approval_context

    if not record["allow_permanent"]:
        return "not_allowed"
    authority = record["authority"]
    if actor_id is not None:
        from gateway.approval_actor import may_answer
        return None if may_answer(authority, actor_id, admin_ids, extra, ("approve",)) else "not_allowed"
    from gateway.slash_access import _coerce_id_list
    cfg = approval_context._get_approval_config()
    if isinstance(cfg, FailedConfigRead):
        return "not_saved"
    if authority.get("approvers_only") is True or cfg.get("approvers_only") is True:
        return "not_allowed"
    # A narrowed list (``[]`` or ids, no ``"*"``) names who may answer; an unidentified caller is none of them.
    narrowed = any(approvers is not None and "*" not in _coerce_id_list(approvers)
                   for approvers in (authority.get("approvers"), cfg.get("approvers")))
    return "not_allowed" if narrowed else None


def save_rule(session_key: str, request_id: str, *, actor_id=None, admin_ids=(), extra=None) -> dict:
    """Save the expired request's proposal as a rule for next time. Never runs the old command.

    ``status``: ``saved`` | ``already_covered`` (the profile already allows every key) |
    ``pending`` (still waiting: answer the prompt instead) | ``unknown`` (no such expired request in
    this session, or too old) | ``already_saved`` (the rule it saved still applies) | ``not_allowed`` (current policy or the request's
    authority no longer permits remembering it) | ``profile_gone`` (the profile that asked was
    deleted) | ``not_saved`` (the config write failed or is refused, the approval policy could not be
    read, or another save of the same
    request was still writing after ``_SAVE_WAIT_S``; nothing reported saved, retry later).
    *actor_id* / *admin_ids* / *extra* identify the caller as for ``gateway.approval_actor.may_answer``."""
    from approval import gate

    if gate.has_pending_request(session_key, request_id):
        return {"status": "pending"}
    request_id = request_id or ""
    status, record = _take(session_key, request_id)
    if status == "already_saved" and record is not None:
        # A spent record whose rule another write lost (or the operator removed) is saveable again,
        # so ``already_saved`` never reports a rule the next check would not find.
        if _still_covered(record):
            return {"status": "already_saved"}
        if not _reclaim(session_key, request_id, record):
            return {"status": "not_saved"}
    elif record is None:
        # Another save of this request is still writing: its outcome is unknown, so nothing is
        # reported saved; the caller may retry.
        return {"status": "not_saved" if status == "busy" else status}
    # Released on every exit, an exception included, so a failure never strands the record as spent.
    final = "expired"
    try:
        home = record["home_override"]
        if home and named_profile_is_deleted(home):
            return {"status": "profile_gone"}
        # The profile that asked, never the caller's: a routed profile's rule lands in ITS config and
        # its approval policy is the one checked. An unscoped (launch-profile) record binds nothing,
        # and the home check refuses a caller elsewhere.
        with bind_profile_scope(home, hydrate_secrets=False) if home else nullcontext():
            status = _authority_refusal(record, actor_id, admin_ids, extra) or _save_keys(record)
        if status not in ("saved", "already_covered"):
            return {"status": status}
        final = "saved"
        return {"status": status, "pattern_keys": list(record["proposal"]["pattern_keys"])}
    finally:
        _release(record, final)


def _save_keys(record: dict) -> str:
    from approval import gate
    from hermes_constants import hermes_home_key

    keys = list(record["proposal"].get("pattern_keys") or [])
    if hermes_home_key() != record["home_key"] or rule_proposal(keys, allow_permanent=record["allow_permanent"]) is None:
        return "not_allowed"
    if gate.permanently_covers(keys):
        return "already_covered"
    return "saved" if gate.save_permanent_grants(keys) else "not_saved"
