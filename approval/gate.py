"""Dangerous command approval -- the gate flow and per-session state.

Owns the session state (approvals, yolo, gateway queues, denial breaker), the guard
entry points (``check_all_command_guards``, ``check_preconfirmed_command_guards``,
``check_execute_code_guard``, ``request_tool_approval`` / ``_run_approval_gate``) and the
shared human-decision engine behind them. Leaves: ``approval_detection`` (hardline/dangerous patterns), ``approval_context``
(contextvars, config readers), ``approval_floors`` (pre-gate blocks, allowlist match),
``approval_prompt`` (CLI prompt, plugin transports, MCP elicitation), ``approval_gateway_wait``
(blocking gateway round-trip), ``approval_smart`` (guardian LLM), ``approval_human_wait``.
Leaves read facade-owned state (``_lock``, queues, denial breaker) back through ``approval.gate`` at
call time; sibling-defined names are imported from their defining module.
"""

from dataclasses import dataclass
import hashlib
import importlib
import logging
import os
import threading
from copy import deepcopy
from typing import Any, Callable, Iterable, Optional

from utils import env_var_enabled, is_truthy_value
from agent.i18n import t
from agent.safe_worker_policy import _current_policy
from hermes_constants import get_hermes_home_override, hermes_home_key
from hermes_cli import config as _hermes_config
from hermes_cli.config import _load_config_cache_sig, get_config_path
from hermes_cli.config_effective import _effective
from hermes_cli.config_read_errors import FailedConfigRead
from hermes_cli.config_worker_save import ABSENT as _ABSENT
from hermes_cli.config_strict_read import require_readable_strict_config
from approval import context as approval_context
from approval.allowlist_file import allowlist_of, roll_back_allowlist
from approval.boundary import boundary_facts
from approval.context import (
    _get_session_platform, _is_cron_approval_context,
    _is_gateway_approval_context, _is_interactive_cli, _is_single_query_approval_context,
    _is_unattended_platform_approval_context, _is_unattended_turn_approval_context, _resolve_cli_approval_callback,
    _should_fall_through_to_cli_approval,
    get_current_session_key,
)
from approval.detection.patterns import (
    _SCAN_INCOMPLETE_DESCRIPTION, _approval_key_aliases, _check_sudo_stdin_guard, detect_content_rule_keys,
    detect_dangerous_command, detect_hardline_command, hardline_scan_incomplete, SMART_MANUAL_ONLY_DESCRIPTIONS,
)
from approval.detection.remote_vcs import detect_remote_writes
from approval.expired_rules import forget_session as _forget_expired_rules, rule_proposal_field
from approval.floors import (
    _command_matches_permanent_allowlist, _hardline_block_result, _has_allowlist_shell_operator,
    _matching_permanent_allowlist_entry, _match_user_deny_rule, _sudo_stdin_block_result, _user_deny_block_result,
)
from approval.gateway_wait import _await_gateway_decision
from approval import preapproved
from approval.provenance import allowlisted_result, nearest_saved_rule, preapproved_result, prompt_reason
from approval.prompt import _present_with_selected_transport, _transport_choice, prompt_dangerous_approval
from approval.smart import _smart_verdict

logger = logging.getLogger(__name__)

# Frozen at import: reading os.environ per call would let any skill running in the process set
# this and bypass every approval check (prompt-injection escalation path).
_YOLO_MODE_FROZEN: bool = is_truthy_value(os.getenv("HERMES_YOLO_MODE", ""))


# --- Per-session approval state (thread-safe) -----------------------------------------------------------------------

_lock = threading.RLock()  # re-entrant: a card settle checks and resolves under one hold
# Serializes every ``command_allowlist`` read-modify-write (load, merge, save, baseline) across sessions,
# so one save's stale read cannot drop another's grant. Taken before ``_lock``, never while holding it.
_allowlist_write_lock = threading.RLock()
_session_approved: dict[str | tuple[str, str], set] = {}
_session_yolo: set[str] = set()
# Session keys whose launch YOLO (`hermes chat --yolo` session policy) was already seeded by
# ``approval.yolo.apply_launch_yolo``: once per boundary, so a later `/yolo` off sticks.
_launch_yolo_applied: set[str] = set()
_permanent_approved: set = set()
# Routed multiplex profiles: one permanent allowlist per profile home (see ``_permanent_set``).
_permanent_approved_by_home: dict[str, set] = {}

# --- Consecutive-denial circuit breaker for smart approvals ---------------------------------------------------------
# Each retry of a smart-denied command burns another guardian LLM call. After ``approvals.denial_breaker_threshold``
# consecutive guardian DENY verdicts in one session (default 3; 0 disables) the deny message escalates to a hard-stop
# instruction; any approval resets the tally. Only TOOL RESULT text changes — no history surgery, no interrupts — so
# it is prompt-cache-invariant. Capped so short-lived session keys cannot grow it without bound; oldest (least
# recently denied) entries are evicted.
_denial_tally: dict[str, int] = {}
_DENIAL_TALLY_MAX_SESSIONS = 256


def _get_denial_breaker_threshold() -> int:
    """``approvals.denial_breaker_threshold``: default 3; 0 or negative disables."""
    try:
        return int(approval_context._get_approval_config().get("denial_breaker_threshold", 3))
    except (ValueError, TypeError):
        return 3


def _record_denial(session_key: str) -> int:
    """Increment and return the session's consecutive guardian-denial count. Pop-and-reinsert
    keeps actively-denying sessions at the most-recent end so eviction drops idle keys."""
    with _lock:
        count = _denial_tally.pop(session_key, 0) + 1
        _denial_tally[session_key] = count
        while len(_denial_tally) > _DENIAL_TALLY_MAX_SESSIONS:
            _denial_tally.pop(next(iter(_denial_tally)))
        return count


def _reset_denials(session_key: str) -> None:
    """Clear the session's consecutive-denial tally (an approval happened)."""
    with _lock:
        _denial_tally.pop(session_key, None)


def _denial_breaker_addendum(session_key: str) -> str:
    """Escalated hard-stop text once the breaker has tripped, else ''. Read-only: callers
    increment via :func:`_record_denial`; the text is appended verbatim to the deny message."""
    with _lock:
        count = _denial_tally.get(session_key, 0)
    threshold = _get_denial_breaker_threshold()
    if threshold <= 0 or count < threshold:
        return ""
    # WARNING (was DEBUG): a failed/blocked guardian call is a real event the operator needs to see — the
    # whole point of #82846 is that the hang was invisible. Log the elapsed time and error class too.
    logger.warning(
        "Smart-approval circuit breaker tripped for session %s: %d consecutive denials (threshold %d)",
        session_key, count, threshold,
    )
    return (
        f" CIRCUIT BREAKER: {count} consecutive commands were blocked by "
        "the security reviewer. STOP attempting variations of this "
        "operation. Report the blocked operation to the user and either ask them to run it manually or use /approve."
    )

# --- Gateway approval queue (the blocking wait loop lives in approval_gateway_wait) ---------------------------------


# Optional free-text reason supplied with an explicit deny (``/deny <reason>``) so the agent can adapt
# instead of only hearing "denied". Ported from qwibitai/nanoclaw#2832.
_gateway_queues: dict[str, list] = {}        # session_key → [_ApprovalEntry, …]
_gateway_notify_cbs: dict[str, object] = {}  # session_key → callable(approval_data)


def register_gateway_notify(session_key: str, cb) -> None:
    """Register ``cb(approval_data: dict) -> None`` for sending approval requests. The callback
    bridges sync→async: it runs in the agent thread and must schedule the send on the loop."""
    with _lock:
        _gateway_notify_cbs[session_key] = cb


def unregister_gateway_notify(session_key: str) -> None:
    """Withdraw foreground waits when the turn ends. Dispatch-owned background
    waits survive until their worker ends or the session is cleared."""
    with _lock:
        _gateway_notify_cbs.pop(session_key, None)
        queue = _gateway_queues.get(session_key, [])
        for entry in list(queue):
            # A background child's wait stays answerable when its lease can still deliver prompts.
            if entry.owner is None or entry.owner.callback is None:
                queue.remove(entry)
                entry.event.set()
        if not queue:
            _gateway_queues.pop(session_key, None)


def resolve_gateway_approval(session_key: str, choice: str,
                             resolve_all: bool = False,
                             reason: Optional[str] = None,
                             request_id: Optional[str] = None,
                             include: Optional[list] = None) -> int:
    """Unblock waiting agent thread(s) from the gateway's /approve or /deny handler.

    *resolve_all* resolves every pending approval (``/approve all``); otherwise the oldest
    (FIFO) or the one matching *request_id*. *reason* is the ``/deny <reason>`` free text,
    relayed to the agent in the BLOCKED message. *include* (1-based) keeps only those jobs of a batched
    schedule card. Returns the number resolved.
    """
    # Canonicalize where the answer is stored, not only in ``grant``: coalesced followers
    # (``choice == "once"`` covers only the leader) and the protected-write and elicitation
    # gates read ``entry.result`` directly, so an alias of "once" must already be "once" here.
    choice = canonical_approval_choice(choice)
    with _lock:
        queue = _gateway_queues.get(session_key)
        if not queue:
            return 0
        if request_id:
            entry = _entry_for_request(session_key, request_id)
            if entry is None:
                return 0
            queue.remove(entry)
            targets = [entry]
        elif resolve_all:
            targets = list(queue)
            queue.clear()
        else:
            targets = [queue.pop(0)]
        if not queue:
            _gateway_queues.pop(session_key, None)
        # Popping the entry and committing its outcome are ONE critical section: the waiter's
        # ``_drop_entry`` reads ``entry.result`` under this same lock after its deadline check, so a
        # choice acked to the client here can never be popped-and-lost as a timeout (#112548).
        for entry in targets:
            entry.result = _settled_choice(entry, choice)
            if reason:
                entry.reason = reason
            if include is not None:  # [] = every job unticked: keeps none, never "all of them"
                entry.include = list(include)
            entry.event.set()
    return len(targets)


def _settled_choice(entry, choice: str) -> str:
    """The tier an answer grants *entry*: an ``always`` for a request raised without the Always tier
    (``allow_permanent`` false: a one-shot class, or ``shared_chat_always: false``) settles as its
    widest offered tier, so every surface (typed ``/approve all always``, a native card, a coalesced
    follower) reads the grant that actually applies, request by request."""
    if choice != "always" or entry.data.get("allow_permanent", True) is not False:
        return choice
    return "session" if entry.data.get("allow_session", True) is not False else "once"


def _entry_for_request(session_key: str, request_id: Optional[str]):
    """The pending entry with this ``request_id`` (a fresh uuid per entry, so at most one), never
    another. Caller holds ``_lock``."""
    if not request_id:
        return None
    return next((e for e in _gateway_queues.get(session_key) or [] if e.data.get("request_id") == request_id), None)


def has_pending_request(session_key: str, request_id: Optional[str]) -> bool:
    """True while the request with this id is still waiting for an answer in *session_key*."""
    with _lock:
        return _entry_for_request(session_key, request_id) is not None


def restrict_gateway_approval_card_to_deny(session_key: str, request_id: Optional[str], restricted: bool = True) -> None:
    """Mark a pending request whose card could not show the whole command: a card tap may only deny it.
    Every request starts marked; ``restricted=False`` lifts the mark once its card shows the whole command."""
    with _lock:
        entry = _entry_for_request(session_key, request_id)
        if entry is not None:
            entry.card_deny_only = restricted


def restrict_gateway_approval_text_to_deny(session_key: str, request_id: Optional[str]) -> None:
    with _lock:
        entry = _entry_for_request(session_key, request_id)
        if entry is not None:
            entry.card_deny_only = entry.text_deny_only = True


def approve_gateway_text_requests(session_key: str, choice: str, request_ids: list[str],
                                  include: Optional[list] = None) -> Optional[list[str]]:
    """Settle the authorized selection and return the tier each settled request got
    (:func:`_settled_choice`), or None if it includes a Deny-only text prompt. *include* (``/approve 1,3``)
    keeps only those jobs of a batched schedule card; other requests ignore it.

    Check the whole selection before settling any so an /approve all refusal is unambiguous.
    """
    with _lock:
        entries = [_entry_for_request(session_key, rid) for rid in request_ids]
        if any(entry is not None and entry.text_deny_only for entry in entries):
            return None
        return [entry.result for entry in entries if entry is not None
                and resolve_gateway_approval(session_key, choice, request_id=entry.data.get("request_id"),
                                             include=include if entry.data.get("jobs") else None)]


def resolve_gateway_approval_card(session_key: str, choice: str, request_id: Optional[str], *,
                                  actor_id: Any = None, admin_ids: Any = (), extra: Any = None,
                                  admitted: bool = True) -> int:
    """Resolve the approval a native button card was rendered for.

    Only the card's own request can resolve: a card whose request already settled (timed out, answered
    by ``/approve``) resolves nothing instead of the next queued approval in the same session. A tap
    without a request id (a card from an older build) cannot say which request it was rendered for, so
    it resolves nothing; typed ``/approve`` stays the way to answer one. A request stays Deny-only from
    its creation until its card shows the whole command, so a forged or early approve tap resolves
    nothing.

    With *actor_id* the clicker's authority (``gateway.approval_actor.may_answer``, with the platform
    *extra* / *admin_ids*, and the chat's slash policy for the answer's own ``/approve`` or ``/deny``)
    is checked against that same entry (*admitted* as there). The Deny-only check, the authority
    check and the settle are one critical section."""
    if not request_id:
        return 0
    with _lock:  # re-entrant: the settle below takes it again
        target = _entry_for_request(session_key, request_id)
        if target is not None and choice != "deny" and target.card_deny_only:
            return 0
        if target is not None and actor_id is not None:
            from gateway.approval_actor import may_answer
            from gateway.approval_actor import approval_commands
            if not may_answer(target.authority, actor_id, admin_ids, extra, approval_commands(choice),
                              admitted=admitted):
                return 0
        return resolve_gateway_approval(session_key, choice, request_id=request_id)


def withdraw_gateway_approval(session_key: str, request_id: str, cause: str) -> bool:
    """Withdraw one pending approval nobody can answer (the only attached client cannot render it).
    The waiter wakes at once with ``cancelled=cause`` — a withdrawal, never a user deny — instead of
    idling for the whole approvals.timeout (#112548). False when it is no longer pending."""
    with _lock:
        entry = _entry_for_request(session_key, request_id)
        if entry is None:
            return False
        queue = _gateway_queues[session_key]
        queue.remove(entry)
        if not queue:
            _gateway_queues.pop(session_key, None)
        entry.cancelled = cause
        entry.event.set()
    return True


def list_gateway_approvals(session_key: str) -> list[dict]:
    """Return replay-safe snapshots of unresolved approvals for one session."""
    with _lock:
        return [dict(entry.data) for entry in _gateway_queues.get(session_key, [])]


def list_gateway_approval_authority(session_key: str) -> list[dict]:
    """Per unresolved approval: its ``request_id`` and who may answer it (requester, approvers)."""
    with _lock:
        return [{"request_id": e.data.get("request_id"), **e.authority} for e in _gateway_queues.get(session_key, [])]


def register_gateway_settle(session_key: str, request_id: str, settle) -> bool:
    """Attach ``settle(reason)`` to one pending approval; it runs once when that wait ends by any path.
    False when the request is no longer pending (the surface should withdraw its prompt itself)."""
    with _lock:
        entry = _entry_for_request(session_key, request_id)
        if entry is None:
            return False
        entry.settle = settle
        return True


def observe_gateway_settle(session_key: str, request_id: str, observer) -> bool:
    """Observe a pending approval without replacing its existing settle hook."""
    with _lock:
        entry = _entry_for_request(session_key, request_id)
        if entry is None:
            return False
        entry.observers.append(observer)
        return True


def ack_gateway_approval(session_key: str, request_id: str) -> bool:
    """A client's receipt of one approval request: True while that request is still pending."""
    with _lock:
        return _entry_for_request(session_key, request_id) is not None


def has_blocking_approval(session_key: str) -> bool:
    """Check if a session has one or more blocking gateway approvals waiting."""
    with _lock:
        return bool(_gateway_queues.get(session_key))


def pending_gateway_approval_count() -> int:
    """Unresolved gateway approvals across every session — a backend blocked on one is not idle."""
    with _lock:
        return sum(len(queue) for queue in _gateway_queues.values())


def get_pending_gateway_approval(session_key: str) -> dict | None:
    """Copy of the oldest unresolved gateway approval, for reconnecting clients
    to restore a prompt. Read-only snapshot — the queue stays authoritative."""
    if not session_key:
        return None
    with _lock:
        queue = _gateway_queues.get(session_key)
        if not queue:
            return None
        return dict(queue[0].data)


def pending_gateway_approvals(session_key: str, request_ids) -> list[dict]:
    """Copies of the pending approvals among ``request_ids``, in order: what a typed ``/approve`` or
    ``/deny`` is about to answer, so its reply can say what it answered (a job card is not a command)."""
    with _lock:
        entries = [_entry_for_request(session_key, rid) for rid in request_ids or ()]
    return [dict(e.data) for e in entries if e is not None]


def approve_session(session_key: str, pattern_key: str):
    """Approve a pattern for this session and the profile executing it."""
    with _lock:
        _session_approved.setdefault(_session_grant_key(session_key), set()).add(pattern_key)


def _release_permission_mode_dependents(session_key: str) -> None:
    """Drop resources whose immutable mode derives from Hermes YOLO. Lazy import so approval-only
    sessions never load computer-use; releasing on BOTH edges makes enabling YOLO replace a
    standard backend and disabling it revoke a private unrestricted daemon immediately."""
    try:
        from tools.computer_use.tool import release_computer_use_session

        release_computer_use_session(session_key)
    except Exception:
        logger.debug("Failed to release permission-mode dependent resources for %s", session_key, exc_info=True)


def _set_session_yolo(session_key: str, enabled: bool) -> None:
    if not session_key:
        return
    with _lock:
        (_session_yolo.add if enabled else _session_yolo.discard)(session_key)
    _release_permission_mode_dependents(session_key)


def enable_session_yolo(session_key: str) -> None:
    """Enable YOLO bypass for a single session key."""
    _set_session_yolo(session_key, True)


def disable_session_yolo(session_key: str) -> None:
    """Disable YOLO bypass for a single session key."""
    _set_session_yolo(session_key, False)


def clear_session(session_key: str) -> None:
    """Remove all approval and yolo state for a given session."""
    if not session_key:
        return
    with _lock:
        # A child routed to another profile keeps its grants in that profile's
        # namespace; retire those grants with the same conversation session.
        for key in list(_session_approved):
            if key == session_key or (isinstance(key, tuple) and key[0] == session_key):
                _session_approved.pop(key, None)
        _session_yolo.discard(session_key)
        _launch_yolo_applied.discard(session_key)
        preapproved.disable(session_key)
        from approval.notify_lease import revoke_session_locked
        revoke_session_locked(session_key)
        for entry in _gateway_queues.pop(session_key, []):
            # Cancel blocked waits now so the old run unwinds instead of idling until timeout;
            # the prompt was withdrawn, nobody denied it.
            entry.cancelled = "the session ended before the prompt was answered"
            entry.event.set()
    _forget_expired_rules(session_key)
    _release_permission_mode_dependents(session_key)
    # Session-persistent code kernels (local and remote) share this owner key and die at the same boundary so a
    # finished conversation cannot leak a live interpreter.
    for module, shutdown in (("tools.code_kernel", "shutdown_kernels_for_owner"),
                             ("tools.code_kernel_remote", "shutdown_remote_kernels_for_owner")):
        try:
            getattr(importlib.import_module(module), shutdown)(session_key)
        except Exception:
            pass


def is_session_yolo_enabled(session_key: str) -> bool:
    """Return True when YOLO bypass is enabled for a specific session."""
    if not session_key:
        return False
    with _lock:
        return session_key in _session_yolo


def is_current_session_yolo_enabled() -> bool:
    """Return True when the active approval session has YOLO bypass enabled."""
    return is_session_yolo_enabled(get_current_session_key(default=""))


def _bypass_honoured(approval_mode: str) -> bool:
    """yolo or ``approvals.mode: off`` approves without asking, except in a preapproved-only chat: a bypass
    turned on after it (``/yolo``, a restored ``--yolo`` launch, ``off`` written from another chat) must not
    silently lift a restriction the chat still reports as on."""
    # Same key the gate below asks under (and the CLI's ``default`` chat enables under).
    if preapproved.is_active(get_current_session_key()):
        return False
    return _yolo_active() or approval_mode == "off"


def _yolo_active() -> bool:
    """CLI ``--yolo`` (process-scoped, frozen at import) or gateway ``/yolo``
    (session-scoped). Hardline / deny-rule floors run BEFORE this everywhere."""
    if _YOLO_MODE_FROZEN or is_current_session_yolo_enabled():
        return True
    from gateway.session_finite import unattended_turn
    return unattended_turn()


def _permanent_set() -> set:
    """The permanent allowlist that governs the ACTIVE profile. Unscoped (single-profile process,
    or the multiplexer's own launch profile) → the module-level set tests and the CLI seed. A routed
    profile (HERMES_HOME override) → its own set, lazily loaded from ITS ``command_allowlist``: the
    launch profile's "always" approvals must not pre-approve commands for a secondary, nor may a
    secondary's "always" choice be written back into the launch profile's config. Callers hold ``_lock``.
    """
    approved, key = _governing_set()
    _sync_permanent_from_disk(approved, key)
    return approved


def _governing_set() -> tuple[set, str]:
    """``(set, baseline key)`` behind :func:`_permanent_set`, without the disk sync."""
    if get_hermes_home_override() is None:
        return _permanent_approved, ""
    key = hermes_home_key()
    return _permanent_approved_by_home.setdefault(key, set()), key


def _sync_permanent_from_disk(approved: set, key: str, on_disk: Optional[set] = None) -> None:
    """Apply hand edits to ``command_allowlist`` made since the last sync. The gateway daemon
    outlives any one session, so an entry the operator removed must stop being honoured now, not
    at restart. Only the on-disk delta is applied: approvals this process made but could not save
    survive. The config read is cached on the file signature; *on_disk* is a list the caller
    already read. Callers hold ``_lock``."""
    if on_disk is None:
        on_disk = _read_permanent_allowlist_logged(key)
    if on_disk is None:
        return
    baseline = _permanent_baseline_by_home.get(key, set())
    if on_disk == baseline:
        return
    approved.difference_update(baseline - on_disk)
    approved.update(on_disk - baseline)
    _permanent_baseline_by_home[key] = on_disk


def _read_permanent_allowlist_logged(key: str) -> Optional[set]:
    """:func:`_read_permanent_allowlist`, or None when it raised (each distinct failure logged once)."""
    try:
        on_disk = _read_permanent_allowlist()
    except Exception as e:
        # Every approval check lands here while the file stays broken: log each distinct failure once.
        if _permanent_read_failure.get(key) != repr(e):
            _permanent_read_failure[key] = repr(e)
            logger.warning("Failed to load permanent allowlist: %s", e, exc_info=True)
        return None
    _permanent_read_failure.pop(key, None)
    return on_disk


def _session_grant_key(session_key: str) -> str | tuple[str, str]:
    """A parent's session grant cannot authorize a child running as another profile (any route, room or not).

    Ordinary turns keep their legacy session key. A profile route runs with its own
    home/credentials; approvals in that child are keyed by both the session and home.
    The mark is scoped by delegated_profile_scope and survives nested child routes.
    """
    from gateway.hosted_room_execution_policy import profile_routed
    if not profile_routed():
        return session_key
    from hermes_constants import hermes_home_key
    return (session_key, hermes_home_key())


def _approval_scope(session_key: str, pattern_key: str) -> str | None:
    """``'permanent'``, ``'session'`` or None for one key, from ONE read of both stores, so the
    decision and its provenance label cannot disagree when a grant is revoked concurrently.
    Accepts the canonical key and the legacy regex-derived key so existing command_allowlist
    entries survive key migrations. The scan-incomplete key is never pre-approved: only a human
    may approve that finding, once, so a hand-edited command_allowlist or session entry is ignored."""
    if pattern_key == _SCAN_INCOMPLETE_DESCRIPTION:
        return None
    aliases = _approval_key_aliases(pattern_key)
    with _lock:
        permanent = _permanent_set()
        session = _session_approved.get(_session_grant_key(session_key), set())
        if any(alias in permanent for alias in aliases):
            return "permanent"
        if any(alias in session for alias in aliases):
            return "session"
    return None


def is_approved(session_key: str, pattern_key: str) -> bool:
    """Session-scoped or permanent approval (see :func:`_approval_scope`)."""
    return _approval_scope(session_key, pattern_key) is not None


def _is_permanently_approved(pattern_key: str) -> bool:
    """Permanent approval only, with compatibility for migrated pattern keys (never the
    scan-incomplete key, see :func:`_approval_scope`)."""
    if pattern_key == _SCAN_INCOMPLETE_DESCRIPTION:
        return False
    aliases = _approval_key_aliases(pattern_key)
    with _lock:
        return any(alias in _permanent_set() for alias in aliases)


def approve_permanent(pattern_key: str):
    """Add a pattern to the permanent allowlist."""
    with _lock:
        _permanent_set().add(pattern_key)


def permanently_covers(pattern_keys: list[str]) -> bool:
    """True when the active profile's permanent allowlist already approves every key.

    The config read runs under ``_allowlist_write_lock`` alone, as a save's does: ``_lock`` is taken
    only for the in-memory sync and lookup, so a stalled read never blocks ``has_pending_request``
    (an expired-rule save's first step), and no concurrent save lands between the read and the sync."""
    if _SCAN_INCOMPLETE_DESCRIPTION in pattern_keys:
        return False
    with _allowlist_write_lock:
        on_disk = _read_permanent_allowlist_logged(_baseline_key())
        with _lock:
            approved, key = _governing_set()
            if on_disk is not None:
                _sync_permanent_from_disk(approved, key, on_disk)
            return all(any(alias in approved for alias in _approval_key_aliases(k)) for k in pattern_keys)


def save_permanent_grants(pattern_keys: list[str]) -> bool:
    """Write *pattern_keys* to the active profile's ``command_allowlist`` and only then let them
    govern. False (nothing activated) when the write failed or a managed install refuses config
    writes, so a caller never reports a rule saved that the next check would not find on disk."""
    return save_permanent_allowlist(set(pattern_keys), require_written=True)


def load_permanent(patterns: set):
    """Bulk-load permanent allowlist entries from config."""
    with _lock:
        governing = _permanent_set()
        governing.clear()
        governing.update(patterns)


def _shared_chat_withholds_always() -> bool:
    """Whether ``approvals.shared_chat_always: false`` withholds Always from an approval raised now:
    only when it is request-scoped (``gateway.approval_actor.is_request_scoped``), read from the same
    authority and ``approvers_only`` pin the pending entry records. The default (true) keeps Always."""
    from gateway.approval_actor import is_request_scoped  # health: allow PLC0415 -- the approval layer never imports gateway at load (see may_answer above)

    if approval_context._get_approval_config().get("shared_chat_always", True) is not False:
        return False
    return is_request_scoped(approval_context.exec_prompt_authority())


def _persist_choice(session_key: str, choice: str, keys: list[str]) -> None:
    """Persist a human ``session``/``always`` choice for each pattern key. ``once`` persists nothing.

    ``always`` writes only the profile's permanent allowlist, never a session grant as well: a
    shadow session grant would keep the pattern approved in this chat after the operator removes
    the ``command_allowlist`` entry. The in-memory permanent set still covers a save that failed
    or was refused (managed install): such a grant stays out of the baseline, so the next check
    does not mistake it for an operator removal. A separate, earlier ``session`` answer is its
    own grant and is left alone."""
    for key in keys:
        if choice == "session":
            approve_session(session_key, key)
        elif choice == "always":
            # Grant and save under the write lock, so a concurrent allowlist save (another chat's
            # Always, an expired prompt's rule) cannot read the file between the two and drop it.
            # Pass only this process's grants, taken against the baseline of the same snapshot. A
            # check that syncs a hand removal before the save runs advances the baseline, so a
            # removed entry left in a full snapshot would pass for a new grant and be written back.
            with _allowlist_write_lock:
                approve_permanent(key)
                with _lock:
                    grants = _permanent_set() - _permanent_baseline_by_home.get(_baseline_key(), set())
                save_permanent_allowlist(grants)


# --- Config persistence for permanent allowlist ---------------------------------------------------------------------

def _worker_live_config() -> dict | None:
    """The live profile config an ordinary managed worker takes ``command_allowlist`` from, else None.

    Such a worker binds its session's frozen launch config, but ``command_allowlist`` is approval
    state, not launch policy: the owner seeds it from the LIVE profile file at bootstrap
    (``gateway.session_managed_worker._worker_config``), and removing an entry there must withdraw
    the grant mid-turn too. So that one key is read from the live file (effective pipeline, as the
    bootstrap does); every other key stays frozen. A bypass worker (safe mode,
    ``--ignore-user-config``) never follows the profile file, at bootstrap or here.

    Runs on every approval check, so a successful result (only ``command_allowlist``, when
    present) is cached on the profile + managed file signatures. A read failure is not cached: a
    transient I/O error must clear on the next check without another edit to the file, and
    ``_sync_permanent_from_disk`` already logs each distinct failure once. Never mutate the result."""
    policy = _current_policy()
    if policy is None or policy.ignore_user_config:
        return None
    path = get_config_path()
    sig = _load_config_cache_sig(path)[1]
    cached = _worker_live_cache.get(str(path))
    if sig is not None and cached is not None and cached[0] == sig:
        return cached[1]
    effective = _effective(require_readable_strict_config(path))
    live = {"command_allowlist": effective["command_allowlist"]} if "command_allowlist" in effective else {}
    _worker_live_cache[str(path)] = (sig, live)
    return live


# config path -> (profile + managed file signature, live ``command_allowlist`` view) of the last
# successful read.
_worker_live_cache: dict[str, tuple[Any, dict]] = {}
# baseline key -> repr of the last allowlist read failure already logged.
_permanent_read_failure: dict[str, str] = {}


def _read_permanent_allowlist() -> set:
    """``command_allowlist`` of the active profile's config as a set (empty on a malformed value).
    In an ordinary managed worker an unreadable live file raises; callers keep their state."""
    config = _worker_live_config()
    if config is None:
        from hermes_cli.config import load_config_readonly
        config = load_config_readonly()
    return allowlist_of(config)


# What ``command_allowlist`` held the last time this process synchronised with the
# file, per profile home ("" = the unscoped launch profile). Everything in the
# governing permanent set beyond it is an approval THIS process made, and is the
# only thing a save is entitled to add: the difference separates "the operator
# granted this here" from "this was on disk when we started, and may since have
# been revoked".
_permanent_baseline_by_home: dict[str, set] = {}
_unsaved_permanent_by_home: dict[str, set] = {}


def _baseline_key() -> str:
    from hermes_constants import get_hermes_home_override, hermes_home_key
    return "" if get_hermes_home_override() is None else hermes_home_key()


def load_permanent_allowlist() -> set:
    """Load ``command_allowlist`` from config and sync it into the approval state
    so is_approved() honors 'always' choices from previous sessions."""
    try:
        patterns = _read_permanent_allowlist()
        with _lock:
            approved, key = _governing_set()
            unsaved = _unsaved_permanent_by_home.get(key, set()) & approved
            load_permanent(patterns | unsaved)
            _permanent_baseline_by_home[key] = set(patterns)
        return patterns
    except Exception as e:
        logger.warning("Failed to load permanent allowlist: %s", e)
        return set()


def save_permanent_allowlist(patterns: set, *, require_written: bool = False) -> bool:
    """Save permanently allowed command patterns to config, reconciling with the file.

    ``command_allowlist`` is a file an operator edits by hand; removing an entry
    there is the documented way to withdraw a standing approval. Returns whether the
    write landed; on failure the governing set is left as it was. This process read
    it once at import and ``load_permanent`` only ever unions, so writing the
    in-memory set straight back deleted entries added on disk since import and
    resurrected the ones removed. The result written is ``what is on disk now``
    plus ``what this process approved since its own baseline``; revoked entries are
    also dropped from the governing permanent set so ``is_approved()`` stops
    honouring them (``_sync_permanent_from_disk`` does the same on every check).

    ``patterns`` may only ADD: an entry left out of it is not removed, because the
    on-disk list wins for anything this process did not approve itself. Remove
    entries by editing ``command_allowlist`` in config.yaml.

    After a write, the file is re-read and is authoritative: an entry removed between the write
    and that read stops being honoured. A grant whose write failed or was refused (a managed
    install's ``save_config`` prints an error and returns) stays in memory only, outside the
    baseline, so the next check keeps honouring it instead of reading it as a removal.

    ``require_written`` is for a rule saved on purpose outside a live answer (an expired prompt's
    rule): every key in *patterns* is written even if an earlier sync had it, none governs before
    the re-read file holds every one of them, and the result is True only then. A write whose
    re-read raises is rolled back (best-effort) to the prior list, so False never leaves on disk a
    grant the next check would honour.
    The whole read-merge-write-reread runs under ``_allowlist_write_lock``, so a live **Always**
    and such a save cannot drop each other's entry; ``_lock`` is never held across that disk I/O.
    """
    saved = False
    grants = set(patterns)
    try:
        # Disk reads and writes run under ``_allowlist_write_lock`` alone; ``_lock`` is taken only around the
        # in-memory sets, so a stalled config write never blocks an approval check or a pending-request lookup.
        with _allowlist_write_lock:
            config = _hermes_config.load_config()
            # A frozen worker's load_config() is its creation snapshot; the list comes from the live file.
            live = _worker_live_config()
            on_disk = allowlist_of(live if live is not None else config)
            with _lock:
                governing, key = _governing_set()
                if not require_written:
                    grants = set(patterns) - _permanent_baseline_by_home.get(key, set())
                _sync_permanent_from_disk(governing, key, on_disk)
                if not require_written:
                    governing.update(grants)
            if not grants - on_disk:
                return True
            if _hermes_config.is_managed():  # save_config would refuse (print, return); keep the grants out of the baseline
                if not require_written:
                    with _lock:
                        _unsaved_permanent_by_home.setdefault(key, set()).update(grants)
                logger.warning("Allowlist not saved: this install's configuration is managed%s.",
                               "" if require_written else "; the approval lasts until this process exits")
                return False
            merged = on_disk | grants
            raw_prior = (live if live is not None else config).get("command_allowlist", _ABSENT)
            prior = deepcopy(raw_prior) if raw_prior is not _ABSENT else _ABSENT  # a copied sentinel reads as a value
            config["command_allowlist"] = sorted(merged)
            # Tell a frozen worker's save that this edit was made against the LIVE list, so a grant the
            # operator withdrew after the snapshot was taken can be granted (and written) again.
            if live is None:
                _hermes_config.save_config(config)
            else:
                _hermes_config.save_config(config, edit_base={
                    "command_allowlist": live.get("command_allowlist", _ABSENT)})
            saved = True
            if live is None and _current_policy() is not None:
                with _lock:
                    governing.update(grants)
                return True  # bypass worker: it reads its frozen snapshot, which the write leaves as the baseline
            if not require_written:
                with _lock:
                    _unsaved_permanent_by_home.get(key, set()).difference_update(merged)
                    _permanent_baseline_by_home[key] = merged
            try:
                after = _worker_live_config()
                loaded = after if after is not None else _hermes_config.load_config()
            except Exception:
                # Unverified is unsaved: a rule reported ``not_saved`` must not activate on the next check.
                if require_written:
                    roll_back_allowlist(config, live, prior, sorted(merged))
                raise
            # A fail-open fallback (last-known-good) is not the file: it cannot verify the write.
            if require_written and isinstance(loaded, FailedConfigRead):
                logger.warning("Allowlist not saved: config.yaml could not be re-read: %s", loaded.read_error)
                roll_back_allowlist(config, live, prior, sorted(merged))
                return False
            written = allowlist_of(loaded)
            with _lock:
                # A require_written grant governs only once the re-read holds every key; until then (and when
                # the re-read raises) memory is left as it was.
                if require_written:
                    if not grants <= written:
                        return False
                    _unsaved_permanent_by_home.get(key, set()).difference_update(merged)
                    _permanent_baseline_by_home[key] = merged
                    governing.update(grants)
                # The re-read decides: a key save_config dropped (a managed-layer pin such as
                # ``command_allowlist: []``) leaves the governing set here and is reported unsaved.
                _sync_permanent_from_disk(governing, key, written)
                return grants <= written
    except Exception as e:
        if not saved and grants and not require_written:
            with _lock:
                _unsaved_permanent_by_home.setdefault(_baseline_key(), set()).update(grants)
        logger.warning("Could not save allowlist: %s", e)
        return False
    return True


# --- Bypass check (yolo / mode=off) ---------------------------------------------------------------------------------

def is_approval_bypass_active_for_session(session_key: str) -> bool:
    """Canonical three-source bypass check: process ``--yolo`` (frozen at import), the
    session-scoped gateway ``/yolo`` toggle, ``approvals.mode: off``. Pure bypass
    sub-expression only — hardline blocklist / permanent allowlist are the caller's job."""
    # A preapproved-only chat outranks every bypass source (see ``_bypass_honoured``).
    return not preapproved.is_active(session_key) and (
        _YOLO_MODE_FROZEN or is_session_yolo_enabled(session_key) or approval_context._get_approval_mode() == "off")


def is_approval_bypass_active() -> bool:
    """Return whether the current approval context has bypass enabled."""
    return is_approval_bypass_active_for_session(get_current_session_key(default=""))


# --- Result builders shared by the gates ----------------------------------------------------------------------------

def _approved() -> dict:
    return {"approved": True, "message": None}


# ``outcome`` -> one plain sentence for the person who just answered (or did not), keyed as
# ``approval.summary.<outcome>`` (``approval.summary.default`` for unknown outcomes). ``message`` is
# addressed to the model ("Do NOT retry ..."); surfaces render ``user_summary`` first and fold the
# model text away, so a Reject click does not read like an error the user caused.
_USER_SUMMARY_OUTCOMES = frozenset({"denied", "timeout", "notify_failed", "cancelled", "blocked", "preapproved"})
# ``_GateSpec.noun`` values (identifiers) -> ``approval.noun.<noun>`` for the human sentence.
_USER_SUMMARY_NOUNS = frozenset({"command", "code", "action"})


def _user_summary(outcome: str, noun: str = "command") -> str:
    from approval.context import _get_approval_timeout, format_approval_window
    window = format_approval_window(_get_approval_timeout())
    key = f"approval.summary.{outcome}" if outcome in _USER_SUMMARY_OUTCOMES else "approval.summary.default"
    noun_text = t(f"approval.noun.{noun}") if noun in _USER_SUMMARY_NOUNS else noun
    return t(key, noun=noun_text, window=window)


def _denied(message: str, *, pattern_key: str, description: str, outcome: str, noun: str = "command",
            **extra) -> dict:
    """Standard non-consent result: the agent must not retry or rephrase. ``user_summary`` is the
    one-line human reading of the same outcome (see ``_user_summary``)."""
    return {"approved": False, "message": message, "pattern_key": pattern_key,
            "description": description, "outcome": outcome, "user_consent": False,
            "user_summary": _user_summary(outcome, noun), **extra}


def _blocked(message: str, *, pattern_key: str, description: str) -> dict:
    """Non-interactive block (cron / -q / unattended / no-human): no consent keys."""
    return {"approved": False, "message": message, "pattern_key": pattern_key, "description": description}


_FORK_DENIED = (
    "BLOCKED: this needs the user's approval ({description}), but a background task cannot ask "
    "the user. Do NOT retry; find an approach that needs no approval."
)

_SCAN_INCOMPLETE_BLOCK_MESSAGE = (
    "BLOCKED: this command is too long or complex for the approval guard to read to the end, so "
    "only a human may approve it, and {why}. Split it into smaller commands the guard can read, "
    "or ask the user to run it themselves. Do not run it from a file to get around this check."
)


def _scan_incomplete_block(why: str) -> dict:
    """Refusal for a command the hardline scan could not finish where no human reviews it (YOLO,
    ``approvals.mode: off``, cron / -q / unattended approve-mode, no prompt surface, a pre-confirmed
    ``terminal(force=True)``). Its hardline coverage is only the linear fallback, so nothing but a
    person may wave it through."""
    return _blocked(_SCAN_INCOMPLETE_BLOCK_MESSAGE.format(why=why),
                    pattern_key=_SCAN_INCOMPLETE_DESCRIPTION, description=_SCAN_INCOMPLETE_DESCRIPTION)


_NO_REVIEWER_BYPASS = "approvals are bypassed (--yolo, /yolo or approvals.mode: off)"
_NO_REVIEWER_PRESENT = "no human is present to review it"
_NO_REVIEWER_PRECONFIRMED = "Hermes pre-confirmed it without a human reviewing it"


def _user_approved(session_key: str, description: str) -> dict:
    """A human approval (incl. ESCALATE-then-approve or a smart-DENY owner
    override) resets the consecutive-denial tally."""
    _reset_denials(session_key)
    return {"approved": True, "message": None, "user_approved": True, "description": description}


def _gateway_notify_cb(session_key: str):
    from approval.notify_lease import current
    lease = current(session_key)
    if lease is not None:
        return lease.notify if lease.deliverable() else None
    with _lock:
        return _gateway_notify_cbs.get(session_key)


def _pending_result(spec, session_key: str, *, command: str, description: str,
                    pattern_key: str, pattern_keys: list[str], body: str | None,
                    smart_denied: bool, gateway: bool = False, one_shot: bool = False) -> dict:
    """Return the result for an approval nobody can answer right now (no gateway notifier, no
    CLI panel): a refusal when the scanners could not read the command to the end (only a human
    may approve it), a fail-closed denial for a gateway background child no chat can prompt for
    (#133514), ``approval_required`` for the action gate, and otherwise the ``pending_approval``
    shape (STOP text, plus the one-shot/smart-deny capability flags) for command/code gates."""
    from approval.notify_lease import stranded_denial
    if _SCAN_INCOMPLETE_DESCRIPTION in pattern_keys:
        return _scan_incomplete_block(_NO_REVIEWER_PRESENT)
    if (denied := stranded_denial(session_key, gateway, spec.noun, pattern_key, description)) is not None:
        return denied
    if not spec.pending_keys:
        return {
            "approved": False, "pattern_key": pattern_key, "status": "approval_required",
            "command": command, "description": description,
            "message": (f"⚠️ This action is potentially dangerous ({description}). "
                        f"Asking the user for approval.\n\n**Target:**\n```\n{command}\n```"),
        }
    body = body or f"**Command:**\n```\n{command}\n```"
    result = {
        "approved": False, "pattern_key": pattern_key, "status": "pending_approval",
        "approval_pending": True, "command": command, "description": description,
        "message": (
            f"⚠️ {description}. Asking the user for approval.\n\n{body}\n\n"
            f"STOP: do NOT re-run, rephrase, or re-issue this {spec.noun} — each "
            "variant sends the user ANOTHER approval card. Wait for the "
            "user's decision; if this turn must end, report that approval is pending."
        ),
    }
    if smart_denied:
        result.update(smart_denied=True, allow_permanent=False)
    if one_shot:
        result.update(allow_session=False, allow_permanent=False)
    return result


# --- Unattended contexts (nobody present to answer a prompt) --------------------------------------------------------

@dataclass(frozen=True)
class _Unattended:
    """One non-interactive context and the text every gate uses to explain it."""
    name: str       # "single_query" | "cron" | "unattended"
    cfg_key: str    # approvals.<cfg_key>: approve|deny
    clause: str     # "why nobody can approve" (lower-case sentence fragment)
    scope: str      # "in cron jobs" — completes "To allow ... {scope}"
    trust: str      # execute_code: "approve only if {trust}"
    # A person typed this turn's request and only cannot answer a prompt (-q). Hermes itself started
    # every other context's turn (cron, an unattended platform, a wake), so only those refuse a remote
    # repository write the person never asked for.
    person_asked: bool = False

    def mode(self) -> str:
        # Looked up on the defining module at call time so tests patching the getters keep working.
        return getattr(approval_context, f"_get_{self.name}_approval_mode")()

    def block_message(self, subject: str, *, noun: str, advice: str) -> str:
        return (f"BLOCKED: {subject} but {self.clause}. {advice} To allow {noun} {self.scope}, set "
                f"approvals.{self.cfg_key}: approve in config.yaml.")

    @property
    def exec_tail(self) -> str:
        return (f"{self.clause[0].upper()}{self.clause[1:]}. Use normal tools "
                f"instead, or set approvals.{self.cfg_key}: approve only if {self.trust}.")


_SINGLE_QUERY_CTX = _Unattended(
    "single_query", "single_query_mode",
    "single-query mode (-q) runs without a user present to approve it",
    "in single-query mode", "this single-query run is intentionally trusted", person_asked=True,
)
# A person asked only when no Hermes turn launched the request: a `chat -q` a Kanban wake,
# background process or delegate ran, or a Kanban worker, is that turn's request, not theirs.
_HERMES_LAUNCHED_SINGLE_QUERY_CTX = _Unattended(
    "single_query", "single_query_mode",
    "this single-query run (-q) was started by a Hermes turn, not by a user present to approve it",
    "in single-query mode", "this single-query run is intentionally trusted",
)
_CRON_CTX = _Unattended(
    "cron", "cron_mode", "cron jobs run without a user present to approve it",
    "in cron jobs", "this cron profile is intentionally trusted",
)


def _unattended_contexts() -> list[_Unattended]:
    """Active unattended contexts. Single-query is first (``hermes chat -q`` exports
    HERMES_INTERACTIVE=1 but nobody answers); cron beats a platform marker because cron
    binds the platform for delivery routing only. Callers block on any deny; this order
    only chooses which denial is reported."""
    contexts = []
    if _is_single_query_approval_context():
        contexts.append(_HERMES_LAUNCHED_SINGLE_QUERY_CTX if approval_context._is_hermes_launched_single_query()
                        else _SINGLE_QUERY_CTX)
    if _is_cron_approval_context():
        contexts.append(_CRON_CTX)
    elif _is_unattended_platform_approval_context():
        contexts.append(_Unattended(
            "unattended", "unattended_mode", _unattended_clause(),
            "on unattended platforms", "sessions on this surface are intentionally trusted",
        ))
    elif _is_unattended_turn_approval_context():
        contexts.append(_Unattended(
            "unattended", "unattended_mode", _unattended_clause(),
            "in unattended turns", "turns Hermes starts on this profile are intentionally trusted",
        ))
    return contexts


def _unattended_scan(contexts: list[_Unattended] | None = None) -> tuple[list[_Unattended], _Unattended | None]:
    """Active unattended contexts (or the given subset) and the first one whose mode is deny.

    Single-query is listed ahead of cron or an unattended platform. A later deny
    still blocks: an earlier approve does not waive it (#156677).
    """
    if contexts is None:
        contexts = _unattended_contexts()
    denial = next((ctx for ctx in contexts if ctx.mode() == "deny"), None)
    return contexts, denial


def _unattended_clause() -> str:
    """Why nobody can approve in the ``unattended`` context: its platform, else what started its turn."""
    if _is_unattended_platform_approval_context():
        return f"this session runs on an unattended platform ({_get_session_platform()}) with no user present to approve it"
    return f"this turn was started by {approval_context._unattended_turn_starter()}, not by a user present to approve it"


def _command_findings(command: str) -> list[tuple[str, str]]:
    """``[(pattern_key, description)]`` that each need their own consent; empty when clean. The first
    match plus every content-level rule (credential upload, invisible Unicode), so an approved
    pipe-to-shell cannot wave through the credential upload in the same command; overlapping verb
    rules keep the first key only. A command the hardline scan could not read to the end also
    carries the scan-incomplete finding, so a remembered grant for its first match cannot run it."""
    is_dangerous, pattern_key, description = detect_dangerous_command(command)
    if not is_dangerous:
        return []
    findings = [(pattern_key, description)] + [
        (key, key) for key in detect_content_rule_keys(command) if key != pattern_key]
    if pattern_key != _SCAN_INCOMPLETE_DESCRIPTION and hardline_scan_incomplete(command):
        findings.append((_SCAN_INCOMPLETE_DESCRIPTION, _SCAN_INCOMPLETE_DESCRIPTION))
    return findings


def _pending_findings(findings: list[tuple[str, str]], approved) -> tuple[list[str], str] | None:
    """``(pattern_keys, description)`` of *findings* still needing consent, or None.
    ``approved(key)`` is the session or permanent check."""
    pending = [(key, text) for key, text in findings if not approved(key)]
    if not pending:
        return None
    return [key for key, _ in pending], "; ".join(text for _, text in pending)


def _unapproved_findings(command: str, approved) -> tuple[list[str], str] | None:
    """:func:`_pending_findings` over :func:`_command_findings` of *command*."""
    return _pending_findings(_command_findings(command), approved)


def _approved_with_provenance(findings: list[tuple[str, str]], scopes: dict[str, str | None]) -> dict:
    """Approved result for a command whose *findings* (possibly none) an earlier answer covers.
    *scopes* are the :func:`_approval_scope` reads the approval check itself accepted; rereading the
    stores here could label a grant revoked since the check as a session answer."""
    if not findings:
        return _approved()
    return preapproved_result(findings, scopes.__getitem__)


def _saved_choice_context(command: str, findings: list[tuple[str, str]], scopes: dict[str, str | None]) -> dict:
    """What the asking chat's and profile's saved choices already say about *command*, for the
    prompt's explanation line: the findings a saved approval covers, and the nearest saved command
    rule that did not match. *scopes* are the reads the approval check accepted."""
    with _lock:
        entries = tuple(_permanent_set())
    return {"covered": [(text, scopes[key]) for key, text in findings if scopes[key] is not None],
            "near_rule": nearest_saved_rule(command, entries),
            "chained": _has_allowlist_shell_operator(command) and any(op in command for op in ("&&", "||", ";", "|", "\n"))}


def _allowlisted(command: str) -> dict:
    """Approved result for a ``command_allowlist`` match; names the entry when the command was flagged."""
    findings = _command_findings(command)
    rule = _matching_permanent_allowlist_entry(command)
    if not findings or rule is None:
        return _approved()
    return allowlisted_result(rule, "; ".join(text for _, text in findings))


def _unattended_deny(command: str, ctx: _Unattended) -> dict | None:
    """Deny-mode handling for one unattended context (cron / -q / webhook); None = allow."""
    if ctx.mode() != "deny":
        return None

    def block(subject: str, noun: str = "dangerous commands",
              advice: str = "Find an alternative approach that avoids this command.") -> dict:
        return {"approved": False, "message": ctx.block_message(subject, noun=noun, advice=advice)}

    pending = _unapproved_findings(command, _is_permanently_approved)
    if pending is not None:
        keys, description = pending
        result = block(f"Command flagged as dangerous ({description})")
        if ctx.name == "single_query":
            result.update(pattern_key=keys[0], description=description)
        return result
    # A person's own turn (attended, or -q) runs these unprompted; a turn Hermes started may not.
    if ctx.person_asked:
        return None
    writes = [key for key in detect_remote_writes(command) if not _is_permanently_approved(key)]
    if not writes:
        return None
    description = "; ".join(writes)
    return block(f"Command writes to a remote repository ({description})", noun="remote repository writes",
                 advice="Do not retry it by another route; leave the merge or push for the user and report "
                        "that it is waiting for them.")


# --- Human-decision engine shared by the three gates ----------------------------------------------------------------
# Every flagged action reaches a human the same way — selected plugin transport → gateway round-trip → pending
# fallback → CLI prompt → persist — so the consent contract (silence is not consent, deny is a hard halt, a smart-DENY
# override is one operation) cannot drift between gates. Only wording and a few policy knobs differ per flavor; they
# live in _GateSpec.

@dataclass(frozen=True)
class _GateSpec:
    noun: str                 # "command" | "code" — for the pending STOP text
    transport: bool           # offer the selected plugin transport first
    user_approved: bool       # human approval resets the denial tally
    redact_cli: bool          # CLI prompt + hooks see the redacted copy
    pending_keys: bool        # pending fallback: redacted ``pending_approval`` shape (True)
                              # vs raw ``approval_required`` (False)
    # Message templates. ``{breaker}`` = the denial circuit-breaker addendum,
    # read only where a template shows it (reading it logs when tripped).
    notify_failed: str
    gateway_refused: str      # {reason}{reason_addendum}{timeout_addendum}{breaker}
    transport_denied: str     # {breaker}
    cli_timeout: str          # {breaker}
    cli_denied: str           # {description}{breaker}
    smart_log: str            # {command}{description}{session_key}


# The only answers that count as consent. The gate used to be a deny-list — it refused "deny",
# ``None`` and "timeout" and treated every other value as a yes — so an unexpected answer reaching
# ``grant`` executed the action. The local CLI prompt is unaffected either way because
# ``prompt_dangerous_approval`` normalizes keystrokes through a lookup table, but two paths hand
# their answer straight through: the gateway round-trip (``_await_gateway_decision``) and
# third-party approval transport plugins. Consent is now an allow-list: anything not listed here is
# refused, so a renamed field, a truncated payload or a plugin bug fails closed instead of open.
CONSENT_ANSWERS = frozenset({"once", "session", "always"})

# Platform adapters do not all speak the canonical vocabulary, so normalize BEFORE the allow-list
# rather than widening it. Two things are handled:
#   * case and surrounding whitespace — a chat payload can carry either, and "ONCE" is the same
#     decision as "once"; accepting it loses nothing, since the values being refused are
#     *unrecognized* ones, not differently-spelled ones.
#   * affirmative aliases -> "once". The WhatsApp Cloud adapter's Approve button emits a literal
#     "approve" (the ``appr:<id>:approve`` payload goes straight to ``resolve_gateway_approval``),
#     so without this a real Approve tap is refused while the adapter still replies "✅ Approved."
#     to the user. This is the single definition: the API server's ``POST /v1/runs/{id}/approval``
#     (``gateway/platforms/api_server_runs.py``) calls ``canonical_approval_choice`` too.
#
# Every alias maps to "once", the NARROWEST scope: an Approve tap is one operation and must never
# persist a session or permanent grant. Anything not listed is returned unchanged and refused.
_CHOICE_ALIASES = {"approve": "once", "approved": "once", "allow": "once"}


def canonical_approval_choice(choice):
    """Normalize a platform adapter's approval answer onto the canonical vocabulary."""
    if not isinstance(choice, str):
        return ""  # a JSON list/object/number is no decision; "" is refused, and hashable for the checks
    normalized = choice.strip().lower()
    return _CHOICE_ALIASES.get(normalized, normalized)


_UNRECOGNIZED_ANSWER = (
    "BLOCKED: the approval response was not a recognized decision (expected one of "
    "once/session/always to approve, or deny to refuse). An unrecognized answer is treated as "
    "NO consent. Do NOT retry this action, do NOT rephrase it, and do NOT attempt the same "
    "outcome via a different route — report the failed approval to the user instead."
)

_STOP_COMMAND = (
    " The user has NOT consented to this action. Do NOT retry this command, do "
    "NOT rephrase it, and do NOT attempt the same outcome via a different "
    "command. Stop the current workflow and wait for the user to respond before "
    "taking any further destructive or irreversible action."
)
_STOP_ACTION = (
    " The user has NOT consented to this action. Do NOT retry it, do NOT "
    "rephrase it, and do NOT attempt the same outcome via a different path."
)

_COMMAND_GATE = _GateSpec(
    noun="command", transport=True, user_approved=True, redact_cli=False, pending_keys=True,
    notify_failed="BLOCKED: Failed to send approval request to user. Do NOT retry.",
    gateway_refused="BLOCKED: Command {reason}.{reason_addendum}" + _STOP_COMMAND
                    + "{timeout_addendum}{breaker}",
    transport_denied=(
        "BLOCKED: User denied this command through the selected approval "
        "transport. The user has NOT consented to this action. Do NOT retry or "
        "attempt the same outcome through another route.{breaker}"
    ),
    cli_timeout="BLOCKED: Command timed out without user response." + _STOP_COMMAND
                + " Silence is not consent.{breaker}",
    cli_denied="BLOCKED: User denied this command." + _STOP_COMMAND + "{breaker}",
    smart_log="Smart approval: auto-approved '{command}' ({description})",
)
def _code_gate(tool: str) -> _GateSpec:
    """The whole-script gate for a tool that runs model-written Python on this host: execute_code, and
    browser_exec, whose harness exec()s its code here (#157913), each under its own name and approval key."""
    return _GateSpec(
        noun="code", transport=True, user_approved=True, redact_cli=True, pending_keys=True,
        notify_failed=f"BLOCKED: Failed to send {tool} approval request to user. Do NOT retry.",
        gateway_refused=(
            f"BLOCKED: {tool} script {{reason}}.{{reason_addendum}} The user has "
            "NOT consented to running this code. Do NOT retry, do NOT rephrase the "
            "script, and do NOT attempt the same outcome via a different tool.{timeout_addendum}{breaker}"
        ),
        transport_denied=(
            f"BLOCKED: User denied {tool} through the selected approval transport. The user has NOT consented."
        ),
        cli_timeout="BLOCKED: Action timed out without user response." + _STOP_ACTION
                    + " Silence is not consent.{breaker}",
        cli_denied=(
            f"BLOCKED: User denied {tool} script execution (matched "
            "'{description}'). Do NOT retry — the user has explicitly rejected it.{breaker}"
        ),
        smart_log=f"Smart approval: auto-approved {tool} for session {{session_key}}",
    )


_EXECUTE_CODE_GATE = _code_gate("execute_code")
_BROWSER_EXEC_GATE = _code_gate("browser_exec")
# Plugin-escalated tool calls / protected writes: no transport, no breaker,
# no user_approved marker (parity with the historical gate).
_ACTION_GATE = _GateSpec(
    noun="action", transport=False, user_approved=False, redact_cli=False, pending_keys=False,
    notify_failed="BLOCKED: Failed to send approval request to user. Do NOT retry.",
    gateway_refused="BLOCKED: Action {reason}.{reason_addendum}" + _STOP_ACTION
                    + "{timeout_addendum}",
    transport_denied="",
    cli_timeout="BLOCKED: Action timed out without user response." + _STOP_ACTION
                + " Silence is not consent.",
    cli_denied=(
        "BLOCKED: User denied this potentially dangerous action (matched "
        "'{description}'). Do NOT retry — the user has explicitly rejected it."
    ),
    smart_log="",
)


def _smart_gate(spec: _GateSpec, command: str, description: str, pattern_key: str,
                pattern_keys: list[str], session_key: str, *,
                human_present: bool) -> tuple[dict | None, bool]:
    """Guardian-LLM step -> ``(result, smart_denied_for_owner)``: a result ends the gate;
    ``smart_denied_for_owner`` means an interactive owner may still override the DENY for this
    one operation (once/deny only, nothing persists).

    APPROVE approves this command only — pattern-level persistence would let one benign
    command suppress review of later commands in the same broad detector category. A DENY
    counts toward the denial breaker even when an owner may override it. ESCALATE follows the
    normal, potentially persistent manual behavior.
    """
    verdict = _smart_verdict(command, description, pattern_key, pattern_keys, session_key)
    if verdict == "approve":
        _reset_denials(session_key)
        logger.debug(spec.smart_log.format(command=command[:60], description=description, session_key=session_key))
        return {"approved": True, "message": None, "smart_approved": True, "description": description}, False
    if verdict != "deny":
        return None, False
    _record_denial(session_key)
    if human_present:
        return None, True
    return {
        # Unattended programmatic platforms (webhook/msgraph_webhook/ api_server): respect unattended_mode
        # config. Resolves instantly — never a pending approval nobody can answer (#37284, #87509).
        "approved": False,
        "message": (f"BLOCKED by smart approval: {description}. The command was assessed as genuinely "
                    f"dangerous. Do NOT retry.{_denial_breaker_addendum(session_key)}"),
        "smart_denied": True,
    }, True


def _kind_field(kind: str, jobs: Optional[list] = None) -> dict:
    """The approval-card fields: absent for a command, so a command approval's payload is unchanged;
    ``jobs`` only on a batched schedule card."""
    return {**({} if kind == "command" else {"kind": kind}), **({"jobs": jobs} if jobs else {})}


def _kept_jobs(result: dict, jobs: Optional[list], include) -> dict:
    """An approved result, with the 1-based jobs a batched card's answer kept (``include``)."""
    if jobs and include is not None:
        result["include"] = sorted({int(i) for i in include if 1 <= int(i) <= len(jobs)})
    return result


def _human_decision(spec: _GateSpec, *, description: str, pattern_key: str, **ask) -> dict:
    """The shared decision point every gate reaches once a human would be asked: a detached fork
    (background review, side question, plugin fork) keeps the calling session's CLI/gateway
    context, but nobody watches it, so its request is denied here, before any transport, notifier,
    guardian LLM or panel could reach the user's chat on its behalf. Everyone else: :func:`_ask_human`."""
    from agent.turn_facade import detached_fork_origin

    if fork := detached_fork_origin():
        logger.warning("approval: %s denied in detached fork %s (pattern: %s)", spec.noun, fork, pattern_key)
        return _denied(_FORK_DENIED.format(description=description), pattern_key=pattern_key,
                       description=description, outcome="blocked", noun=spec.noun)
    # A chat in preapproved-only mode never asks: anything not already granted is skipped and listed.
    target = ask["command"] if spec.noun == "command" else description
    if refusal := preapproved.refuse(ask["session_key"], kind=spec.noun, target=target):
        return _denied(refusal, pattern_key=pattern_key, description=description, outcome="preapproved",
                       noun=spec.noun)
    return _ask_human(spec, description=description, pattern_key=pattern_key, **ask)


def _gateway_command_prompt(command: str, description: str, pattern_key: str, pattern_keys: list[str],
                            *, one_shot: bool, allow_permanent: bool, runs_on: str | None,
                            smart_denied: bool, why: str | None = None, boundary: dict | None = None,
                            effect: dict | None = None) -> dict:
    """Build display fields from already-redacted command and description."""
    # Smart DENY overrides are one-operation decisions, so the UI must not offer a
    # permanent or session scope.
    data = {
        "command": command, "pattern_key": pattern_key,
        "pattern_keys": pattern_keys, "description": description,
        "allow_permanent": allow_permanent,
        "allow_session": not one_shot,
        "why": why, "effect": effect,  # effect: what a connector call will do (tools/connectors/effects.py)
    }
    if runs_on:
        data["runs_on"] = runs_on
        if boundary:
            data["boundary"] = boundary
    if smart_denied:
        data["smart_denied"] = True
    return data


def _ask_human(spec: _GateSpec, *, command: str, description: str,
               pattern_key: str, pattern_keys: list[str],
               session_key: str, approval_callback, is_cli: bool, is_gateway: bool,
               is_ask: bool, smart: bool = False, pending_body=None, runs_on: str | None = None,
               why=None, boundary=None, effect: dict | None = None, once_only: bool = False,
               kind: str = "command", jobs: Optional[list] = None) -> dict:
    """Ask a human (after the optional guardian-LLM step) and turn the answer into the gate result.

    ``kind`` picks which card every surface draws (``ApprovalKind``: command, schedule, ...). It is
    sent only when it is not ``command``, so a command approval's payload is unchanged. ``jobs`` (a
    batched schedule card) lists ``{index, name, summary}``; an answer may keep only some
    (``include``: 1-based indices), returned on the approved result.

    ``runs_on`` is the terminal backend the command will execute under (``device`` = the user's own
    computer through the Desktop app); the card names it so an approval never reads as covering the
    agent's sandbox when it acts outside it. ``boundary`` is a thunk for :func:`approval.boundary.boundary_facts`
    on that backend (tool host vs user device, availability, mounts, network, each labelled by source), built
    only when a gateway card is drawn, so an auto-approved or CLI command never reads the terminal config.

    ``pattern_keys`` are what :func:`_persist_choice` stores on session/always; a smart-DENY
    owner override reduces every surface to once/deny and persists nothing. ``pending_body`` is a thunk, built only once a human is
    actually asked, so a smart APPROVE never pays for redacting a large script.

    A key in ``SMART_MANUAL_ONLY_DESCRIPTIONS`` (osascript that can discard the operator's unsaved
    work) skips the guardian: its APPROVE is not the consent of the person who owns that work
    (#141346). The human answer then covers this one command; session/always are not offered.

    ``why`` is a thunk for what the asking chat's and profile's saved choices already say about the
    command (:func:`_saved_choice_context`), built only once a human is asked; every surface shows
    it as one line saying which policy asked. ``once_only`` asks for the same one-call answer from
    the caller (a connector effect whose recipients or account the card could not name).
    """
    from agent.redact import redact_approval_display

    smart_denied = False
    manual_only = not SMART_MANUAL_ONLY_DESCRIPTIONS.isdisjoint(pattern_keys)
    if smart and not manual_only:
        result, smart_denied = _smart_gate(spec, command, description, pattern_key, pattern_keys,
                                           session_key, human_present=is_cli or is_gateway or is_ask)
        if result is not None:
            return result
    pending_body = pending_body() if pending_body else None
    # A command the scanners could not read to the end is approved one run at a time: a session or
    # always grant on its key would wave through every later command that trips the scan budget.
    # A manual-only class (an osascript program that can discard unsaved work) is one run too, as is ``once_only``.
    one_shot = once_only or smart_denied or manual_only or _SCAN_INCOMPLETE_DESCRIPTION in pattern_keys
    # Opt-in (approvals.shared_chat_always: false): a shared chat with request-scoped approvers grants
    # at most this chat's session, so no Always rule lets every later member's identical command through.
    allow_permanent = not one_shot and not ((is_gateway or is_ask) and _shared_chat_withholds_always())
    # Only a prompt smart review actually escalated says so. A plugin or file-write approval in Smart mode
    # never ran the review and is not in Manual mode either: no policy line rather than a false one.
    # A job card (kind != command) asks whatever approvals.mode says, so no mode line fits it either.
    layer = (None if kind != "command" else "smart_denied" if smart_denied else "one_run" if one_shot
             else "smart_escalated" if smart
             else None if approval_context._get_approval_mode() == "smart" else "manual")
    why_text = prompt_reason(layer, pending=description, **(why() if why else {})) if layer else None

    def deny(template: str, outcome: str, **fmt) -> dict:
        breaker = ""
        if "{breaker}" in template:
            breaker = _denial_breaker_addendum(session_key)
        deny_reason = fmt.pop("deny_reason", None)
        extra = {"deny_reason": deny_reason} if "reason" in fmt else {}
        return _denied(template.format(description=description, breaker=breaker, **fmt),
                       pattern_key=pattern_key, description=description,
                       outcome=outcome, noun=spec.noun, **extra)

    def grant(choice: str, include=None) -> dict:
        # Consent is an allow-list, not a deny-list: normalize the answer, then refuse anything
        # that is not one of CONSENT_ANSWERS rather than executing it. See the constant for why.
        choice = canonical_approval_choice(choice)
        if choice not in CONSENT_ANSWERS:
            logger.warning(
                "approval: refusing unrecognized approval answer %r (pattern_key=%s, session=%s); "
                "only %s count as consent",
                choice, pattern_key, session_key, "/".join(sorted(CONSENT_ANSWERS)))
            return _denied(_UNRECOGNIZED_ANSWER, pattern_key=pattern_key,
                           description=description, outcome="unrecognized_answer", noun=spec.noun)
        # A smart-DENY owner override or a manual-only class is always one operation, even if an older
        # client returns "session" or "always".
        if choice == "always" and not allow_permanent:
            choice = "session"  # an older client or typed `always` never writes the durable tier
        if not one_shot:
            _persist_choice(session_key, choice, pattern_keys)
        if spec.user_approved:
            return _kept_jobs(_user_approved(session_key, description), jobs, include)
        return _kept_jobs(_approved(), jobs, include)

    if spec.transport:
        attempt = _present_with_selected_transport(
            command=command, description=description, pattern_key=pattern_key, pattern_keys=pattern_keys,
            session_key=session_key, allow_session=not one_shot, allow_permanent=allow_permanent,
            surface=approval_context.gateway_approval_surface() if (is_gateway or is_ask) else "cli",
        )
        choice, denied = _transport_choice(attempt, pattern_key=pattern_key, description=description)
        if denied is not None:
            return denied
        if choice is not None:
            if choice == "deny":
                _record_denial(session_key)
                return deny(spec.transport_denied, "denied")
            return grant(choice)

    # Gateway/async approval: block the agent thread until /approve or /deny, mirroring the CLI's synchronous input()
    # flow. The agent never sees "approval_required" here — it gets output or a definitive BLOCKED.
    if is_gateway or is_ask:
        # Redacted copies for user-visible rendering only (the gateway paints them into Discord/Slack); the raw
        # command still executes after approval and persistence keys off pattern_key.
        display_command = redact_approval_display(command)
        display_description = redact_approval_display(description)
        notify_cb = _gateway_notify_cb(session_key)
        if notify_cb is not None:
            data = _gateway_command_prompt(
                display_command, display_description, pattern_key, pattern_keys,
                one_shot=one_shot, allow_permanent=allow_permanent, runs_on=runs_on, smart_denied=smart_denied,
                boundary=boundary() if boundary and runs_on else None,
                why=redact_approval_display(why_text), effect=effect,
            )
            data.update(_kind_field(kind, [{**job, "name": redact_approval_display(str(job.get("name") or "")),
                                             "summary": redact_approval_display(str(job.get("summary") or ""))}
                                            for job in jobs or ()]))
            # Typed rule an expired card may still save for next time (approval/expired_rules.py).
            data.update(rule_proposal_field(pattern_keys, allow_permanent=allow_permanent, kind=spec.noun))
            # A once-only answer covers this call alone, so it never shares a prompt with a parallel call; nor
            # does a job card: two cards naming the same job can propose different jobs, and a coalesced
            # follower would adopt an answer (and a job selection) given to the other card.
            decision = _await_gateway_decision(session_key, notify_cb, data, surface="gateway", identity=command,
                                               coalesce=not once_only and kind == "command")
            if decision.get("notify_failed"):
                return _denied(spec.notify_failed, pattern_key=pattern_key,
                               description=description, outcome="notify_failed", noun=spec.noun)
            # Consent contract: silence is NOT consent, and an explicit deny is a hard
            # halt — both produce a BLOCKED outcome. ``/deny <reason>`` free text is
            # relayed verbatim so the agent can adapt rather than only hearing "denied".
            choice, deny_reason = decision["choice"], decision.get("reason")
            if decision.get("cancelled"):
                # The prompt was withdrawn (turn interrupted or ended) before anyone answered:
                # still fail closed, but do not attribute a refusal to the user.
                return deny(spec.gateway_refused, "cancelled",
                            reason=f"approval was withdrawn before the user answered ({decision['cancelled']})",
                            reason_addendum="", timeout_addendum="", deny_reason=None)
            if not decision["resolved"]:
                return deny(spec.gateway_refused, "timeout", reason="timed out without user response",
                            reason_addendum="", timeout_addendum=" Silence is not consent.",
                            deny_reason=deny_reason)
            if choice is None or choice == "deny":
                return deny(spec.gateway_refused, "denied", reason="denied by user",
                            reason_addendum=(f' Reason given by the user: "{deny_reason}".' if deny_reason else ""),
                            timeout_addendum="", deny_reason=deny_reason)
            return grant(choice, decision.get("include"))

        # No gateway callback (cron, batch, or ask-mode leaked into an interactive CLI, historically via `import
        # gateway.run`): paint the local panel when possible instead of a pending_approval that makes the agent look
        # "auto-blocked".
        if not _should_fall_through_to_cli_approval(
            is_cli=is_cli, approval_callback=approval_callback, notify_cb=notify_cb,
        ):
            if not spec.pending_keys:
                display_command, display_description = command, description
            return _pending_result(
                spec, session_key, command=display_command, description=display_description, pattern_key=pattern_key,
                pattern_keys=pattern_keys, body=pending_body, smart_denied=smart_denied, gateway=is_gateway,
                one_shot=one_shot,
            )

    # CLI interactive: single combined prompt, wrapped in the pre/post plugin hooks.
    prompt_command, prompt_description = command, description
    if spec.redact_cli:
        prompt_command = redact_approval_display(command)
        prompt_description = redact_approval_display(description)
    hook_kwargs = dict(command=prompt_command, description=prompt_description, pattern_key=pattern_key,
                       pattern_keys=list(pattern_keys), session_key=session_key, surface="cli")
    approval_context._fire_approval_hook("pre_approval_request", **hook_kwargs)
    choice = prompt_dangerous_approval(prompt_command, prompt_description, allow_permanent=allow_permanent,
                                       allow_session=not one_shot, smart_denied=smart_denied,
                                       approval_callback=approval_callback, why=why_text, kind=kind, jobs=jobs)
    approval_context._fire_approval_hook("post_approval_response", **hook_kwargs, choice=choice)
    if choice == "timeout":
        return deny(spec.cli_timeout, "timeout")
    if choice == "cancelled":
        # The prompt never reached a human (callback raised, no callback under prompt_toolkit, interrupted
        # read): fail closed, but do not attribute a refusal to the user (#22992).
        return deny(spec.gateway_refused, "cancelled",
                    reason="was not approved: the approval prompt could not be delivered or was not answered "
                           f"({getattr(choice, 'cause', 'no answer')})",
                    reason_addendum="", timeout_addendum=" Silence is not consent.", deny_reason=None)
    if choice == "deny":
        # No _record_denial(): the breaker counts consecutive guardian LLM
        # DENY verdicts, not deliberate human denials.
        return deny(spec.cli_denied, "denied")
    return grant(choice, getattr(choice, "include", None))


def _presence(approval_callback=None) -> tuple:
    """``(approval_callback, is_cli, is_gateway, is_ask)`` for the current context.

    Single-query ``-q`` and cron clear the presence trio: ``hermes chat -q`` exports
    HERMES_INTERACTIVE=1 for sudo prompts, and a gateway sets HERMES_EXEC_ASK=1 at startup and
    passes its environ to every external cron worker (#110932) — in neither can a human answer
    the card, so the gate must resolve from ``approvals.<ctx>_mode`` instead of parking on a
    pending approval. Unattended *platforms* keep ``is_ask`` only while a client on the session
    could actually answer: ``/v1/runs`` and streaming chat completions bridge an approval
    notifier (``approval.request`` → ``POST /v1/runs/{id}/approval``), so on api_server a
    registered notifier is the discriminator. webhook/msgraph_webhook turns run through the
    generic TurnRunner lane, which registers a notifier for *every* turn — but those adapters
    render no approval surface and the inbound lane has no reader, so there ``is_ask`` drops
    regardless and the unattended branch resolves from ``approvals.unattended_mode`` instead of
    parking an unanswerable card (#100532)."""
    approval_callback = _resolve_cli_approval_callback(approval_callback)
    is_cli, is_gateway = _is_interactive_cli(), _is_gateway_approval_context()
    is_ask = env_var_enabled("HERMES_EXEC_ASK")
    if _is_single_query_approval_context() or _is_cron_approval_context() or _is_unattended_turn_approval_context():
        is_cli = is_gateway = is_ask = False
    elif is_ask and _is_unattended_platform_approval_context() \
            and (_gateway_notify_cb(get_current_session_key()) is None
                 or _get_session_platform() in approval_context._NOTIFIER_BLIND_APPROVAL_PLATFORMS
                 or approval_context.is_api_turn_without_approver()):
        # start_gateway() sets HERMES_EXEC_ASK process-wide, so an api_server/webhook turn
        # inside that gateway still reads as "ask" here even though _is_gateway_approval_context()
        # already excluded the platform. /v1/runs and streaming chat register their notify
        # callback before the turn runs; a session with none has no surface that can resolve an
        # approval. webhook/msgraph_webhook are notifier-blind: the generic TurnRunner lane
        # registers one for every turn while the adapter has no ``send_exec_approval`` and the
        # POST -> 202 lane has no reader, so a registered callback there answers nothing either
        # — resolve from approvals.unattended_mode, never a pending no one can answer.
        is_ask = False
    return approval_callback, is_cli, is_gateway, is_ask


SCHEDULE_PATTERN_KEY = "cron_create"
_NO_SCHEDULE_CARD_SOURCES = frozenset({"kanban", "oneshot"})
# Platforms whose turns no one watches: cron runs and the batch runner's prompts.
_NO_SCHEDULE_CARD_PLATFORMS = frozenset({"cron", "batch"})


def schedule_card_skip_reason(*, platform: str | None = None, session_key: str | None = None,
                              live: bool = False, pattern_key: str = SCHEDULE_PATTERN_KEY) -> str | None:
    """Why a model-created job would be saved without a "Schedule this job?" card, or None when one is
    shown. The one answer both the gate (``tools/cronjob_tools.py``) and the proactive prompt line
    (``agent/system_prompt.py``) read, so the model is never pushed to create jobs where none asks.

    yolo and ``approvals.mode: off`` do not skip it: they waive command prompts, not consent to a job
    that acts later, unwatched. No card: no one can answer (cron, ``-q`` and
    other finite turns, kanban workers, unattended platforms including ``api_server``, whose stock
    OpenAI-compatible clients never answer an ``approval.request``); with *session_key*, the user
    already allowed *pattern_key* (new jobs; an edit's key is never granted); with *live* (the gate, inside the turn), no surface is bound to ask on.
    The prompt line is built once per session, so it reads only the session's fixed facts."""
    platform = platform or _get_session_platform()
    if platform in _NO_SCHEDULE_CARD_PLATFORMS or platform in approval_context._UNATTENDED_APPROVAL_PLATFORMS \
            or approval_context._no_user_can_answer() or _launch_source() in _NO_SCHEDULE_CARD_SOURCES:
        return "nobody can answer an approval here"
    if session_key is not None and is_approved(session_key, pattern_key):
        return "the user already allowed new jobs"
    if live and not _card_answerable():
        return "nobody can answer an approval here"
    return None


def ask_schedule_card(*, display_target: str, description: str, pattern_key: str, kind: str, once_only: bool,
                      jobs: list | None) -> dict:
    """Put one "Schedule this job?" / "Change this job?" card in front of the person and return the gate's
    result. Not ``_run_approval_gate``: yolo and ``approvals.mode: off`` waive command prompts, not consent
    to a job that acts later, unwatched; the caller has already checked ``schedule_card_skip_reason``."""
    approval_callback, is_cli, is_gateway, is_ask = _presence()
    return _human_decision(
        _ACTION_GATE, command=display_target, description=description, pattern_key=pattern_key,
        pattern_keys=[pattern_key], session_key=get_current_session_key(), approval_callback=approval_callback,
        is_cli=is_cli, is_gateway=is_gateway, is_ask=is_ask, kind=kind, once_only=once_only, jobs=jobs)


def _card_answerable() -> bool:
    """Whether the gate would put a card in front of someone now, by the branch ``_human_decision`` takes:
    a gateway/ask context needs a bound notifier (or the CLI panel it falls through to); without one the
    gate parks a pending approval nobody sees (a gateway ``/background`` task), so no card is shown."""
    approval_callback, is_cli, is_gateway, is_ask = _presence()
    if is_gateway or is_ask:
        return _gateway_notify_cb(get_current_session_key()) is not None or _should_fall_through_to_cli_approval(
            is_cli=is_cli, approval_callback=approval_callback, notify_cb=None)
    return is_cli


def _launch_source() -> str:
    """The gateway-frozen launch source of the running session (``kanban``, ``oneshot``, ``cli``...), or ''."""
    try:
        from gateway.session_policy import active_policy  # health: allow PLC0415 -- the gateway package is optional
    except ImportError:  # install without the gateway package
        return ""
    policy = active_policy()
    return policy.source if policy is not None else ""


def _run_approval_gate(
    *, pattern_key: str, description: str, display_target: str, approval_callback=None,
    subject: str = "", noun: str = "flagged actions",
    advice: str = "Find an alternative approach that avoids this action.",
    cron_deny_message: str = "", single_query_deny_message: str = "", unattended_deny_message: str = "",
    autoapprove_log_prefix: str, fail_closed_when_no_human: bool = False, no_human_block_message: str = "",
    pattern_keys: list[str] | None = None, require_human: bool = False, effect: dict | None = None, once_only=False,
    kind: str = "command",
) -> dict:
    """Shared human-approval gate for a flagged action (tool call or write): decision core for
    :func:`request_tool_approval` and the file-tool write gates.

    Order: yolo bypass → session-cache short-circuit → interactive/gateway/unattended branch →
    prompt → persistence. Input-shape checks (hardline, allowlist, pattern detection) are the
    caller's job. ``fail_closed_when_no_human``: a non-interactive, non-gateway context with no
    unattended context and no ask bridge BLOCKS instead of auto-approving, so a
    plugin-flagged action never runs ungated. An active unattended context resolves
    first: any deny blocks, and an approve (including ``single_query_mode: approve``)
    skips that fail-closed branch.
    Unattended deny text is ``ctx.block_message(subject, noun, advice)`` unless the caller passes
    an explicit ``*_deny_message`` (the file-tool write gates word their own). ``pattern_keys``
    (default ``[pattern_key]``) are what a session/always answer persists. ``require_human`` (an
    explicit ``approvals.tools: ask`` rule): neither yolo / mode=off nor an unattended approve-mode
    answers it, nor an automated callback marked ``_is_auto_approve``; only a person does, else it blocks.
    ``once_only`` skips the session-cache short-circuit and offers neither session nor always. ``kind``
    names the card the surfaces draw (``schedule`` for a scheduled job; default the command card).
    """
    # Hardline blocks are the caller's job BEFORE this gate, so yolo here only skips the recoverable approval layer.
    # ``approvals.mode: off`` is the third bypass source (the Desktop "Approvals: off" toggle writes it); the shell
    # guards honour it, so every action routed through this gate (computer_use, plugin rules, SSH-config writes,
    # dangerous-pattern prompts) must too, or "off" still prompts on those surfaces.
    if not require_human and _bypass_honoured(approval_context._get_approval_mode()):
        return _approved()
    session_key = get_current_session_key()
    # A once-only action is asked every time: no earlier session or always grant on its key covers it.
    if not once_only and is_approved(session_key, pattern_key):
        return _approved()

    approval_callback, is_cli, is_gateway, is_ask = _presence(approval_callback)
    # An automated answerer (``delegation.subagent_auto_approve``'s callback) is no human either.
    if require_human and (getattr(approval_callback, "_is_auto_approve", False)
                          or not (is_cli or is_gateway or is_ask)):
        return _blocked(no_human_block_message, pattern_key=pattern_key, description=description)
    if not is_cli and not is_gateway and not is_ask:
        log_args = (autoapprove_log_prefix, pattern_key, description)
        # Every unattended context resolves instantly — never a pending approval nobody can answer.
        # Any deny blocks, including one listed after an approve (#156677).
        deny_messages = {
            "single_query": single_query_deny_message, "cron": cron_deny_message,
            "unattended": unattended_deny_message,
        }
        contexts, denial = _unattended_scan()
        if denial is not None:
            message = deny_messages[denial.name]
            if not message and denial.name == "unattended":
                # Platform contexts keep the generic wording (historical shape).
                message = denial.block_message(
                    f"approval required ({description})", noun="flagged actions",
                    advice="Find an alternative approach that avoids this action.")
            elif not message:
                message = denial.block_message(subject, noun=noun, advice=advice)
            return _blocked(message, pattern_key=pattern_key, description=description)
        if any(ctx.name == "single_query" for ctx in contexts):
            # Keeps the single-query log line; the fail-closed branch below fires only
            # when no unattended context is active, and any deny already returned above.
            logger.warning("%s (pattern: %s): %s — single-query auto-approve "
                           "(approvals.single_query_mode: approve).", *log_args)
            return _approved()
        if not contexts and fail_closed_when_no_human:
            logger.warning("%s (pattern: %s): %s — no interactive user/gateway present; "
                           "BLOCKED (fail-closed). Set HERMES_INTERACTIVE or "
                           "HERMES_GATEWAY_SESSION to answer the prompt.", *log_args)
            return _blocked(no_human_block_message or (
                f"BLOCKED: approval required ({description}) but no "
                "interactive user or gateway is present to approve it."),
                pattern_key=pattern_key, description=description)
        logger.warning("%s (pattern: %s): %s — set HERMES_INTERACTIVE or "
                       "HERMES_GATEWAY_SESSION to require approval.", *log_args)
        return _approved()

    return _human_decision(
        _ACTION_GATE, command=display_target, description=description, pattern_key=pattern_key,
        pattern_keys=pattern_keys or [pattern_key], session_key=session_key,
        approval_callback=approval_callback, is_cli=is_cli, is_gateway=is_gateway, is_ask=is_ask, kind=kind,
        effect=effect, once_only=once_only,
    )


def _should_skip_container_guards(env_type: str, has_host_access: bool = False) -> bool:
    """True when the backend is isolated enough to skip dangerous-command prompts. Docker is the
    exception once host paths are bind-mounted: ``rm -rf /workspace`` then reaches host files."""
    if env_type == "docker":
        return not has_host_access
    if env_type in ("modal", "daytona", "vercel_sandbox"):
        return True
    # Plugin backends declare the same classification through the provider ABI (#94400);
    # fail-soft to False so an unknown or raising backend — or a raising registry
    # lookup — keeps the guards on rather than propagating out of the approval predicate.
    try:
        from agent.terminal_env_registry import provider_flag
        return bool(provider_flag(env_type, "skip_container_guards", False))
    except Exception:
        return False


def _user_deny_block(command: str) -> dict | None:
    """The operator's ``approvals.deny`` rules are documented as never bypassable — not by yolo,
    not by mode=off, and not by an isolated container either: they express intent about what the
    agent may DO, not what it can reach, so they are evaluated before the container fast path."""
    deny_pattern = _match_user_deny_rule(command)
    if deny_pattern is None:
        return None
    logger.warning("User deny rule %r blocked command: %s", deny_pattern, command[:200])
    return _user_deny_block_result(deny_pattern)


def _floor_block(command: str, *, sudo_guard: bool = False) -> dict | None:
    """Unconditional floors, BEFORE yolo / mode=off / cron approve-mode so no
    session-level setting can bypass them: hardline catastrophic commands,
    password-piping to ``sudo -S`` with no SUDO_PASSWORD configured (full guard
    only), the user's own approvals.deny rules ("never, even under yolo"), and
    deletion of the Python interpreter/venv this very runtime boots from (a
    delete the agent cannot walk back — the next start fails before any tool
    can run, #58748)."""
    from agent.runtime_self_protection import command_deletes_runtime

    is_hardline, hardline_desc = detect_hardline_command(command)
    if is_hardline:
        logger.warning("Hardline block: %s (command: %s)", hardline_desc, command[:200])
        return _hardline_block_result(hardline_desc, command)
    runtime_target = command_deletes_runtime(command)
    if runtime_target:
        logger.warning("Runtime self-delete block: %s (command: %s)", runtime_target, command[:200])
        return _hardline_block_result(f"recursive/any delete of {runtime_target}", command)
    if sudo_guard:
        is_sudo_guess, sudo_guess_desc = _check_sudo_stdin_guard(command)
        if is_sudo_guess:
            logger.warning("Sudo stdin guard block: %s (command: %s)", sudo_guess_desc, command[:200])
            return _sudo_stdin_block_result(sudo_guess_desc)
    return _user_deny_block(command)


def check_dangerous_command(command: str, env_type: str,
                            approval_callback=None,
                            has_host_access: bool = False) -> dict:
    """The terminal guard's verdict for a caller outside the terminal tool (a plugin running
    commands on another machine). Same floors, unattended modes and session grants as
    :func:`check_all_command_guards`, which it differs from only by never consuming the terminal
    tool's prepared batch verdict: a second entry point with looser rules is a bypass anyone can
    reach by calling it. Returns ``{"approved": True/False, "message": str or None, ...}``."""
    return _command_guards(command, env_type, approval_callback, has_host_access, use_prepared=False)


def request_tool_approval(tool_name: str, reason: str, *, rule_key: str = "", approval_callback=None,
                          effect=None) -> dict:
    """Escalate an arbitrary tool call to the human-approval gate.

    Entry point for a plugin ``pre_tool_call`` hook returning ``{"action": "approve", ...}``:
    it asks the SAME human gate as Tier-2 dangerous shell patterns (session/permanent
    allowlist, CLI prompt, gateway pending, once/session/always/deny, timeout fail-closed), so
    the LLM cannot skip it. Cron honors ``approvals.cron_mode``; any OTHER non-interactive
    context without an approval bridge fails CLOSED. ``rule_key`` controls the ``[a]lways``
    allowlist grain; when empty it is ``tool_name`` + a hash of ``reason`` so DISTINCT reasons
    on the same tool persist independently. Returns the ``check_dangerous_command`` result shape.

    ``effect`` (``tools/connectors/effects.py::Effect``) is what a connector call will do, read from
    its arguments: the card shows it, and its fingerprint joins the rule key, so a session or
    always grant covers only the same operation, recipients and account. An effect with no
    recipients read or no account known is approved one call at a time (``Effect.reusable``).
    """
    description = reason or f"Plugin requires approval for {tool_name}"
    if not rule_key:
        rule_key = f"{tool_name}:{hashlib.sha256(description.encode('utf-8')).hexdigest()[:12]}"
    grant_key = f"{rule_key}#{effect.fingerprint()}" if effect is not None else rule_key
    subject = f"Tool '{tool_name}' requires approval ({description})"
    # A plugin escalates when a person has to decide, so the unattended block offers neither another
    # route nor the approvals.<ctx>_mode: approve switch the agent could flip itself; it points at the
    # user (#132507). ``rule_key`` is read after the derivation above: the identity ``pattern_key`` carries.
    def plugin_deny(clause: str) -> str:
        return (f"BLOCKED: {subject} but {clause}. Plugin rule '{rule_key}' reserves this action for a "
                "human decision, so the block stands. Do not retry it by another route; ask the user "
                "how to proceed when they are available.")

    return _run_approval_gate(
        # Namespaced so plugin-rule approvals share the allowlist machinery without ever colliding with a real
        # command pattern key; the display target is a synthetic label for the display/allowlist layer.
        pattern_key=f"plugin_rule:{grant_key}", description=description,
        display_target=f"<{tool_name}> (plugin approval rule)", approval_callback=approval_callback,
        subject=subject,
        single_query_deny_message=plugin_deny(_SINGLE_QUERY_CTX.clause),
        cron_deny_message=plugin_deny(_CRON_CTX.clause),
        unattended_deny_message=plugin_deny(_unattended_clause()),
        autoapprove_log_prefix=f"plugin-escalated tool call '{tool_name}' in non-interactive non-gateway context",
        fail_closed_when_no_human=True,
        no_human_block_message=(f"BLOCKED: {subject} but no interactive user or gateway is present "
                                "to approve it. A plugin flagged this action for human confirmation."),
        effect=effect.to_wire() if effect is not None else None, once_only=effect is not None and not effect.reusable,
    )


# --- Combined pre-exec guard (floors + dangerous command detection) ------------------------------------------------

def _floor_verdict(command: str, env_type: str, has_host_access: bool) -> dict | None:
    """The final verdict no approval setting can change, or None to go on to the approval layers.
    An isolated container gets only the operator's deny rules (its isolation stands in for the
    floor); everywhere else the full floor runs."""
    if _should_skip_container_guards(env_type, has_host_access=has_host_access):
        return _user_deny_block(command) or _approved()
    return _floor_block(command, sudo_guard=True)


def check_preconfirmed_command_guards(command: str, env_type: str, has_host_access: bool = False) -> dict:
    """Guards for a command its caller already confirmed (``terminal_tool(force=True)``): a
    confirmation cannot outrank what YOLO and ``approvals.mode: off`` cannot, so the floor still
    applies, and so does the refusal of a command the hardline scan could not read to the end —
    the caller vouched for the command, not for what the guard could not see (#157918)."""
    if (floor := _floor_verdict(command, env_type, has_host_access)) is not None:
        return floor
    if hardline_scan_incomplete(command):
        return _scan_incomplete_block(_NO_REVIEWER_PRECONFIRMED)
    return _approved()


def check_all_command_guards(command: str, env_type: str,
                             approval_callback=None,
                             has_host_access: bool = False) -> dict:
    """Run all pre-exec security checks and return a single approval decision. Plugins that
    want to veto or escalate a command do it from ``pre_tool_call``.
    ``has_host_access``: a Docker sandbox with bind-mounted host paths takes the normal flow."""
    return _command_guards(command, env_type, approval_callback, has_host_access, use_prepared=True)


def _command_guards(command: str, env_type: str, approval_callback, has_host_access: bool, *,
                    use_prepared: bool) -> dict:
    if (floor := _floor_verdict(command, env_type, has_host_access)) is not None:
        return floor

    if use_prepared:
        # health: allow PLC0415 -- moved as-is from check_all_command_guards; the batch module reaches back into approval.gate
        from agent.terminal_approval_batch import consume_prepared_guard
        prepared = consume_prepared_guard(command, env_type, has_host_access)
        if prepared is not None:
            return prepared

    approval_mode = approval_context._get_approval_mode()
    # A command the hardline scan could not finish is human-only: no bypass, allowlist glob,
    # unattended approve-mode or guardian LLM approves it (see _human_decision).
    unread = hardline_scan_incomplete(command)
    if _bypass_honoured(approval_mode):
        return _scan_incomplete_block(_NO_REVIEWER_BYPASS) if unread else _approved()
    if not unread and _command_matches_permanent_allowlist(command):
        return _allowlisted(command)

    approval_callback, is_cli, is_gateway, is_ask = _presence(approval_callback)
    # Outside CLI/gateway/ask flows we never block on approvals: each
    # unattended context applies its configured deny/approve mode, else allow.
    if not is_cli and not is_gateway and not is_ask:
        if unread:
            return _scan_incomplete_block(_NO_REVIEWER_PRESENT)
        for ctx in _unattended_contexts():
            result = _unattended_deny(command, ctx)
            if result is not None:
                return result
        return _approved()

    session_key = get_current_session_key()
    findings = _command_findings(command)
    scopes = {key: _approval_scope(session_key, key) for key, _ in findings}
    pending = _pending_findings(findings, lambda key: scopes[key] is not None)
    if pending is None:
        return _approved_with_provenance(findings, scopes)
    keys, description = pending
    from tools.user_device.binding import current_machine_id  # health: allow PLC0415 -- breaks circular import with tools.terminal_tool
    if machine_id := current_machine_id():
        description = f"[machine: {machine_id}] {description}"
    # One combined prompt; a session/always answer persists every key in it.
    return _human_decision(
        _COMMAND_GATE, command=command, description=description,
        pattern_key=keys[0], pattern_keys=keys,
        session_key=session_key, approval_callback=approval_callback,
        why=lambda: _saved_choice_context(command, findings, scopes),
        # The guardian LLM never approves a command the scanners could not read to the end: a person must.
        # Key on the finding too (as _approval_scope does), so a detection-budget trip on a command the
        # hardline scan finished still reaches a human.
        is_cli=is_cli, is_gateway=is_gateway, is_ask=is_ask,
        smart=approval_mode == "smart" and not unread and _SCAN_INCOMPLETE_DESCRIPTION not in keys,
        runs_on=env_type, boundary=lambda: _boundary_for(env_type, has_host_access),
    )


def _boundary_for(env_type: str, has_host_access: bool) -> dict:
    """The card's boundary facts; the terminal config is read only where it holds them (containers),
    and a user-device route is checked live (the dispatch's own check can be minutes old by now)."""
    if env_type == "device":
        return boundary_facts(env_type, live=_device_availability())
    config = None
    if env_type == "docker":
        # health: allow PLC0415 -- tools.terminal_tool imports approval.gate at module scope
        from tools.terminal_tool import _get_env_config
        try:
            config = _get_env_config()
        except (ValueError, OSError):  # a bad config makes the listed facts unknown, never blocks the card
            logger.debug("approval: terminal config unreadable for boundary facts", exc_info=True)
    return boundary_facts(env_type, config, has_host_access=has_host_access)


def _device_availability() -> str:
    """``verified`` while the route of the ``device="user"`` call being guarded is connected and on,
    ``unavailable`` once it dropped or was withdrawn, ``unknown`` outside such a call."""
    # health: allow PLC0415 -- tools.user_device pulls in the tool registry; read only for a device card
    from tools.user_device.routes import current_call
    held = current_call.get()
    route = held.route if held is not None else None
    if route is None:
        return "unknown"
    return "verified" if not route.withdrawn and route.connected() else "unavailable"


_EXECUTE_CODE_DESCRIPTION = (
    "execute_code script execution. The script can spawn subprocesses or "
    "mutate files without passing through terminal command approval; approval is one-shot for this run."
)
_CODE_GATES = {
    "execute_code": (_EXECUTE_CODE_GATE, _EXECUTE_CODE_DESCRIPTION),
    "browser_exec": (_BROWSER_EXEC_GATE, (
        "browser_exec script execution. The script runs as Python on this host (never inside the "
        "terminal sandbox) and can spawn subprocesses or mutate files without passing through terminal "
        "command approval; approval is one-shot for this run.")),
}


def _is_local_viewer_turn() -> bool:
    """A local session's turn its viewer submitted, with that viewer there to answer: its frozen launch policy is
    local-interactive, the admission is the viewer's own prompt (not a plugin injection or another producer
    admission) and a viewer holding ``session:approve`` is attached now, it is not a delegate_task child (sync or
    async; they inherit the parent's policy), and the turn's approval notifier is registered under the bound
    session key. The notifier is registered for every session turn, so it only tells side tasks (their own task
    key, none registered) apart; it does not show anyone is attached."""
    from agent.delegation_context import is_delegated_child_process_context
    return (approval_context.is_local_interactive_session() and approval_context.is_viewer_turn_with_approver()
            and not is_delegated_child_process_context()
            and _gateway_notify_cb(get_current_session_key()) is not None)


def check_execute_code_guard(code: str | Callable[[], str], env_type: str, has_host_access: bool = False,
                             tool: str = "execute_code") -> dict:
    """Approve an execute_code script before its child process is spawned.

    ``tool="browser_exec"`` applies the same gate to browser_exec's harness script, which runs
    on this host whatever the terminal backend (pass ``env_type="local"``), under its own key.
    ``code`` may be a callable that builds the text to assess and show (browser_exec's code plus the
    workspace files its harness loads); it is called only where someone is asked (a person or the
    smart approver), never under a configured decision or an earlier grant, and may raise to refuse the call
    (#157913).

    The script can call ``subprocess``/``os.system``/``ctypes`` directly, none of which pass
    through ``terminal()`` / ``DANGEROUS_PATTERNS``; in gateway/ask contexts we fail closed by
    approving the script as a whole. Same dict contract as ``check_all_command_guards``.
    Documented limitation: a purely local non-interactive non-gateway session returns approved
    (the terminal auto-approve contract); the hardline floor still blocks catastrophic
    ``terminal()`` commands the script issues. Running arbitrary code headlessly without any
    approval surface is trusted-by-config (set a gateway/ask surface or ``approvals.cron_mode``
    to require approval). See #30882. When several unattended contexts are active, any
    deny blocks; an earlier approve does not waive a later one (#156677).
    """
    pattern_key = tool
    gate_spec, description = _CODE_GATES[tool]

    # Isolated backends already sandbox the child.
    if _should_skip_container_guards(env_type, has_host_access=has_host_access):
        return _approved()
    approval_mode = approval_context._get_approval_mode()
    if _bypass_honoured(approval_mode):
        return _approved()

    # (-q clears the presence flags, but its unattended context resolves first anyway.)
    approval_callback, is_cli, is_gateway, is_ask = _presence()
    # Nobody can approve arbitrary code in -q / cron / unattended sessions.
    # Every active context is consulted; any deny blocks (#156677). An unattended platform
    # whose ask bridge _presence kept is not consulted: a client on this session (/v1/runs)
    # can answer the card, so it is asked, as the terminal guards do, instead of deciding
    # from unattended_mode.
    contexts, denial = _unattended_scan(
        [ctx for ctx in _unattended_contexts() if not (ctx.name == "unattended" and is_ask)])
    if denial is not None:
        return _denied(
            f"BLOCKED: {tool} runs arbitrary local Python (including "
            "subprocess calls that bypass shell-string approval checks). " + denial.exec_tail,
            pattern_key=pattern_key, description=description, outcome="blocked", noun="code",
        )
    if contexts:
        return _approved()

    # Only gateway/ask contexts get the one-shot whole-script approval. In an interactive CLI the script's terminal()
    # calls are guarded per-call (context propagates into the RPC thread, #33057), so a whole-script prompt would fire
    # on every execute_code call. Ask-mode still takes this path even with INTERACTIVE set (how gateway/smart tests
    # and messaging ask-mode drive whole-script approval); when that leaks into a CLI with no notify callback, the
    # engine falls through to the CLI Dangerous Command panel instead of a silent pending_approval.
    # A gateway-run local CLI/TUI/Desktop session's own turns keep that interactive-CLI rule: the script's terminal()
    # calls reach the session's own prompt per call, so no whole-script prompt. Injected and automation turns keep the
    # gate (cron/-q resolved above; messaging/API unchanged).
    if (not is_gateway and not is_ask) or _is_local_viewer_turn():
        return _approved()

    session_key = get_current_session_key()
    # Without this, "Approve session" / "Always" choices are stored but never
    # consulted, so every execute_code call re-prompts (#39275).
    if is_approved(session_key, pattern_key):
        return _approved()

    # Built only past the early-return gates (a grant included) so common paths don't copy a potentially-large script
    # into this string, and a callable script is built only where someone is asked.
    script = code if isinstance(code, str) else code()
    command = f"{tool} <<'PY'\n{script}\nPY"

    # Smart mode: an APPROVE only suppresses the redundant whole-script prompt; the per-call terminal() guards still
    # run independently. The gateway renders the pending payload to Discord/Slack, so the script body is redacted for
    # display; the raw code is what gets assessed and run.
    from agent.redact import redact_approval_display
    return _human_decision(
        gate_spec, command=command, description=description, pattern_key=pattern_key,
        pattern_keys=[pattern_key], session_key=session_key,
        approval_callback=approval_callback, is_cli=is_cli, is_gateway=is_gateway, is_ask=is_ask,
        smart=approval_mode == "smart",
        pending_body=lambda: f"**Code:**\n```python\n{redact_approval_display(script)}\n```",
        runs_on=env_type, boundary=lambda: _boundary_for(env_type, has_host_access),
    )


# Load permanent allowlist from config on module import
load_permanent_allowlist()
