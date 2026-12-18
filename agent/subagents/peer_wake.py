"""Bounded peer wakes: one child of an owner asks a FINISHED sibling a follow-up, through the owner.

A peer never resumes its sibling directly. The owner approves a ``(requester -> target)`` edge between two of its
own children (``approve_peer_edges``); a request over that edge (``request_peer_wake``) lands in the owner's inbox
for the target, and the inbox is drained (``flush_peer_wake``) into ONE ``delegate_task(action='continue')`` run as
the owner (``continuation.continue_subagent``), so ownership, closed-chat, pause, depth, capacity, durable-claim and
route checks are exactly the owner's continue. Bounds:

- coalescing: requests that arrive before the drain share one follow-up, each question labelled with its asker;
  a target that is running again is steered instead;
- chain cap: a child that was itself woken by peers carries its hop count and may not wake further peers past
  ``delegation.peer_wake.max_hops`` (default 1: a woken child cannot wake anyone);
- budget: at most ``delegation.peer_wake.max_wakes_per_target`` peer wakes per target per owner;
- closed targets: only a child whose durable record says it finished NORMALLY (``completed``) and has not expired
  can be woken. Stopped, dismissed, superseded or expired children stay closed; only their owner may continue them.
  The early checks are advisory; the authority is the durable claim itself (``resumable.claim(only='completed')``),
  one guarded UPDATE, so a stop or owner continue that lands between a check and the claim still refuses.
- owner context: only the owner's IMMEDIATE children can be on an edge (never a grandchild, either side). The
  owner's context is captured when it approves; the limit reads, closed checks, drain and continue all run in a
  fresh copy of it, never in the asking child's (possibly profile-routed) context.

Every queued ask carries a ``receipt_id``. When the inbox drains, each asker still running is steered the outcome
(woken, steered or refused, with the reason), and the owner's ``delegate_task(action='list')`` shows the last
receipts under ``peer_wake_receipts``, so an ask that already returned ``queued`` is never refused silently.
"""

from __future__ import annotations

import contextvars
import json
import logging
import threading
import uuid
import weakref
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Optional

from agent.subagents import peer_budget
from tools.registry import tool_error

logger = logging.getLogger("agent.subagents.spawn")  # log-record parity with the origin module

_RECEIPTS_KEPT = 20


@dataclass
class _Inbox:
    questions: list[tuple[str, str]] = field(default_factory=list)  # (asker subagent_id, question)
    hops: int = 1  # hop count the woken run carries
    timer: Optional[threading.Timer] = None
    route: tuple[str, str, str] = ("", "", "")
    cancelled: bool = False
    admitted: bool = False
    receipt_id: str = field(default_factory=lambda: "pw_" + uuid.uuid4().hex[:10])


@dataclass
class _OwnerState:
    edges: set[tuple[str, str]] = field(default_factory=set)
    inboxes: dict[str, _Inbox] = field(default_factory=dict)
    draining: dict[str, _Inbox] = field(default_factory=dict)
    receipts: deque = field(default_factory=lambda: deque(maxlen=_RECEIPTS_KEPT))
    ctx: Optional[contextvars.Context] = None  # the owner's context at its latest approval


_lock = threading.Lock()
_owners: weakref.WeakKeyDictionary[Any, _OwnerState] = weakref.WeakKeyDictionary()


_drain: contextvars.ContextVar[Optional[_Inbox]] = contextvars.ContextVar("peer_drain", default=None)


def admit_peer_wake() -> bool:
    """Called under the background registry lock, immediately before insertion.

    An interrupt wins here or sees the registered unit when it snapshots the registry.
    Never take the registry lock while holding the inbox lock.
    """
    inbox = _drain.get()
    if inbox is None:
        return True
    with _lock:
        if inbox.cancelled:
            return False
        inbox.admitted = True
        return True


def cancel_peer_wakes(*, owner=None, target="", session_key="", origin_ui_session_id="",
                      parent_session_id="", shutdown=False) -> int:
    """Stop queued or draining follow-ups without changing an already completed child's result."""
    selectors = (session_key, origin_ui_session_id, parent_session_id)
    queued = []
    cancelled = 0
    with _lock:
        for parent, state in list(_owners.items()):
            if owner is not None and owner is not parent:
                continue
            for sid, inbox in [*state.inboxes.items(), *state.draining.items()]:
                matches = any(key and key == value for key, value in zip(selectors, inbox.route))
                if not (shutdown or matches or (owner is parent and sid == target)):
                    continue
                if inbox.admitted or inbox.cancelled:
                    continue
                inbox.cancelled = True
                cancelled += 1
                if state.inboxes.get(sid) is inbox:
                    del state.inboxes[sid]
                    if inbox.timer:
                        inbox.timer.cancel()
                    queued.append((parent, sid, inbox))
    for parent, sid, inbox in queued:
        _deliver_receipt(parent, sid, inbox, "refused", {"reason": "Peer follow-up stopped before dispatch."})
    return cancelled


def _settings() -> dict[str, float]:
    from agent.subagents.config import _load_config
    from hermes_cli.config_defaults import DEFAULT_CONFIG
    raw = _load_config().get("peer_wake")
    defaults = DEFAULT_CONFIG["delegation"]["peer_wake"]
    out = dict(defaults)
    for key, default in defaults.items():
        try:
            value = type(default)(raw.get(key, default)) if isinstance(raw, dict) else default
            if key == "coalesce_seconds" and not -threading.TIMEOUT_MAX <= value <= threading.TIMEOUT_MAX:
                continue  # an unrepresentable wait kills Timer's thread before it drains the inbox
            out[key] = max(0, value)
        except (TypeError, ValueError, OverflowError):
            out[key] = default
    return out


def _state(owner: Any) -> _OwnerState:
    with _lock:
        return _owners.setdefault(owner, _OwnerState())


def _as_owner(ctx: contextvars.Context, fn: Any, *args: Any) -> Any:
    """Run *fn* in a fresh copy of the owner's captured context: its profile, config and session bindings, and no
    leftovers from (or concurrent entry into) another run of the same capture."""
    return ctx.copy().run(fn, *args)


def _owned(sid: str, owner: Any) -> bool:
    """True only for *owner*'s immediate child; a grandchild is its own parent's peer, never this owner's."""
    from agent.subagents.registry import (
        _active_subagents, _active_subagents_lock, _directly_owns_subagent_record, _recent_subagents,
    )
    with _active_subagents_lock:
        record = _active_subagents.get(sid) or _recent_subagents.get(sid)
    return record is not None and _directly_owns_subagent_record(record, owner)


def _closed(sid: str, owner: Any) -> Optional[str]:
    """None when *sid* finished normally and is still retained; else why a peer may not wake it."""
    from agent.subagents.resumable import finished_state
    state = finished_state(owner, sid)
    if state is None or state == "expired":
        return f"Subagent '{sid}' is no longer retained (expired or unknown); peers cannot wake it."
    if state != "completed":
        return f"Subagent '{sid}' is {state}, not finished normally; only its owner can continue it."
    return None


def _owner_of(requester: Any) -> Any:
    ref = getattr(requester, "_delegate_parent_ref", None)
    return ref() if callable(ref) else None


def approve_peer_edges(owner: Any, requesters: list[str], target_sid: str) -> Optional[str]:
    """Validate the entire request before granting any sibling permission."""
    if target_sid in requesters:
        return "A peer edge needs two different subagent ids."
    for sid in [target_sid, *requesters]:
        if not _owned(sid, owner):
            return f"Subagent '{sid}' is not a child of this conversation."
    st = _state(owner)
    with _lock:
        st.ctx = contextvars.copy_context()  # approval runs in the owner's turn: every later owner decision uses it
        st.edges.update((requester, target_sid) for requester in requesters)
    return None


def _labelled(questions: list[tuple[str, str]]) -> str:
    if len(questions) == 1:
        asker, text = questions[0]
        return f"Follow-up question from peer subagent {asker}:\n\n{text}"
    parts = [f"[{n}] from peer subagent {asker}:\n{text}" for n, (asker, text) in enumerate(questions, 1)]
    return "Follow-up questions from peer subagents; answer each one, by number:\n\n" + "\n\n".join(parts)


def request_peer_wake(requester: Any, target_sid: Optional[str], message: Optional[str]) -> str:
    """A child asks a sibling a question over an approved edge (``delegate_task(action='ask_peer')``)."""
    target_sid, text = (target_sid or "").strip(), (message or "").strip()
    asker = getattr(requester, "_subagent_id", None)
    owner = _owner_of(requester)
    if not isinstance(asker, str) or not asker or owner is None:
        return tool_error("action='ask_peer' is only available to a subagent whose owner is still running.")
    if not target_sid or not text:
        return tool_error("action='ask_peer' requires subagent_id (the peer) and a non-empty 'message'.")
    st = _state(owner)
    with _lock:
        ctx = st.ctx if (asker, target_sid) in st.edges else None
    if ctx is None:
        return tool_error(f"Your owner has not approved asking subagent '{target_sid}'.")
    hops = getattr(requester, "_peer_wake_hops", 0)
    hops = hops if isinstance(hops, int) and not isinstance(hops, bool) else 0
    return _as_owner(ctx, _ask_as_owner, owner, st, ctx, asker, target_sid, text, hops)


def _ask_as_owner(owner: Any, st: _OwnerState, ctx: contextvars.Context, asker: str, target_sid: str, text: str,
                  hops: int) -> str:
    """The owner's half of an ask: its limits, its view of the target, and a drain timer bound to its context."""
    from agent.subagents.registry import steer_subagent
    cfg = _settings()
    if hops >= cfg["max_hops"]:
        return tool_error(f"Peer chain limit reached (hops={hops}, delegation.peer_wake.max_hops="
                          f"{cfg['max_hops']}). Put the question in your final answer instead.")
    if steer_subagent(target_sid, _labelled([(asker, text)])):  # running again: no wake needed
        return json.dumps({"action": "ask_peer", "subagent_id": target_sid, "status": "steered"})
    if refusal := _closed(target_sid, owner):
        return tool_error(refusal)
    from agent.subagents.batch import _resolve_async_session_key
    route = (*_resolve_async_session_key(owner, ""), str(owner.session_id or ""))
    used = peer_budget.used(owner, target_sid)
    with _lock:
        if target_sid in st.draining:
            return tool_error("A peer follow-up is already starting for this subagent.")
        if used >= cfg["max_wakes_per_target"]:
            return tool_error(f"Subagent '{target_sid}' was already woken by peers "
                              f"{used} time(s) (delegation.peer_wake.max_wakes_per_target).")
        inbox = st.inboxes.setdefault(target_sid, _Inbox(route=route))
        inbox.questions.append((asker, text))
        inbox.hops = max(inbox.hops, hops + 1)
        queued_with = len(inbox.questions) - 1
        if inbox.timer is None:
            inbox.timer = threading.Timer(cfg["coalesce_seconds"], _as_owner,
                                          (ctx, flush_peer_wake, owner, target_sid, inbox.receipt_id))
            inbox.timer.daemon = True
            inbox.timer.start()
    return json.dumps({"action": "ask_peer", "subagent_id": target_sid, "status": "queued",
                       "coalesced_with": queued_with, "receipt_id": inbox.receipt_id,
                       "note": "Your owner runs one follow-up for all queued questions; the answer reaches your "
                               "owner as a normal completion. If you are still running when it starts or is "
                               "refused, you are told; your owner also sees it under peer_wake_receipts."})


def handle_peer_action(action: str, subagent_id: Optional[str], message: Optional[str], agent: Any) -> str:
    """``delegate_task`` entry: ``approve_peer`` (owner; ``subagent_id`` = target, ``message`` = comma-separated
    requester ids) and ``ask_peer`` (child; ``subagent_id`` = target, ``message`` = the question)."""
    if action == "ask_peer":
        return request_peer_wake(agent, subagent_id, message)
    target = (subagent_id or "").strip()
    requesters = [r.strip() for r in (message or "").split(",") if r.strip()]
    if not target or not requesters:
        return tool_error("action='approve_peer' requires subagent_id (the peer to be asked) and 'message' "
                          "(comma-separated subagent ids allowed to ask it).")
    if err := approve_peer_edges(agent, requesters, target):
        return tool_error(err)
    return json.dumps({"action": "approve_peer", "subagent_id": target, "status": "approved",
                       "requesters": requesters})


def peer_wake_receipts(owner: Any) -> list[dict[str, Any]]:
    """The owner's most recent drained peer asks, oldest first (``delegate_task(action='list')``)."""
    with _lock:
        try:
            st = _owners.get(owner)
        except TypeError:
            # Read-only monitor proxies cannot be weak keys and never own an inbox.
            return []
        return [dict(r) for r in st.receipts] if st is not None else []


def _deliver_receipt(owner: Any, target_sid: str, inbox: _Inbox, status: str, detail: dict[str, Any]) -> None:
    """Record the drain outcome for the owner and steer it into every asker still running."""
    from agent.subagents.registry import steer_subagent
    askers = list(dict.fromkeys(a for a, _ in inbox.questions))
    receipt = {"receipt_id": inbox.receipt_id, "subagent_id": target_sid, "status": status, "askers": askers, **detail}
    told = [a for a in askers if steer_subagent(a, f"Peer ask receipt {inbox.receipt_id} for subagent {target_sid}: "
                                                    + json.dumps({"status": status, **detail}))]
    receipt["askers_told"] = told
    st = _state(owner)
    with _lock:
        st.receipts.append(receipt)
    logger.info("peer wake receipt %s", json.dumps(receipt)[:300])


def flush_peer_wake(owner: Any, target_sid: str, expected: str = "") -> Optional[str]:
    """Drain *target_sid*'s inbox into one owner continue (or a steer, if it is running). The tool result, or None.
    Every outcome is a receipt (``_deliver_receipt``): askers already returned ``queued`` and learn it here."""
    st = _state(owner)
    with _lock:
        inbox = st.inboxes.get(target_sid)
        if inbox is None or not inbox.questions or (expected and expected != inbox.receipt_id):
            return None
        st.draining[target_sid] = st.inboxes.pop(target_sid)
        if inbox.timer is not None:
            inbox.timer.cancel()
    token = _drain.set(inbox)
    try:
        return _dispatch_inbox(owner, target_sid, inbox)
    finally:
        _drain.reset(token)
        with _lock:
            st.draining.pop(target_sid, None)


def _wake_with_budget(owner: Any, target_sid: str, inbox: _Inbox, text: str) -> str:
    from agent.subagents.continuation import continue_subagent
    # The ask-time count is advisory. Reserve once per coalesced group, across owner instances.
    hold = peer_budget.reserve(owner, target_sid, int(_settings()["max_wakes_per_target"]))
    if hold is None:
        return tool_error("Peer wake budget unavailable or exhausted (delegation.peer_wake.max_wakes_per_target).")
    try:
        return continue_subagent(target_sid, text, owner, background=True, peer_hops=inbox.hops, only="completed")
    finally:
        if not peer_budget.finish(hold, admitted=inbox.admitted):
            logger.warning("Could not settle peer wake reservation for %s", target_sid)


def _dispatch_inbox(owner: Any, target_sid: str, inbox: _Inbox) -> str:
    from agent.subagents.registry import steer_subagent
    text = _labelled(inbox.questions)
    if steer_subagent(target_sid, text):
        _deliver_receipt(owner, target_sid, inbox, "steered", {})
        return json.dumps({"action": "ask_peer", "subagent_id": target_sid, "status": "steered"})
    refusal = _closed(target_sid, owner)  # stopped or expired while the requests waited (advisory: the claim decides)
    result = tool_error(refusal) if refusal else _wake_with_budget(owner, target_sid, inbox, text)
    try:
        parsed = json.loads(result)
    except (TypeError, ValueError):
        parsed = {}
    if not isinstance(parsed, dict) or parsed.get("status") != "dispatched" or not parsed.get("delegation_id"):
        reason = parsed.get("error") if isinstance(parsed, dict) else str(result)[:300]
        _deliver_receipt(owner, target_sid, inbox, "refused", {"reason": reason})
    else:
        _deliver_receipt(owner, target_sid, inbox, "woken", {"delegation_id": parsed.get("delegation_id")})
    return result
