"""Turn leases for plugin side questions (``ctx.side_question``) and session forks
(``ctx.fork_session``, ``agent/plugin_session_fork.py``).

At turn finalization, when a loaded plugin holds the ``llm.side_question`` or ``llm.session_fork``
capability, the turn thread captures the request inputs the side call will replay and hands
``post_llm_call`` an opaque token. A token buys ONE side request (a question or a fork) shared by
every plugin that receives the hook: redemption pops the lease whether it succeeds or not. It expires after ``LEASE_TTL_SECONDS`` or
as soon as the parent agent starts its next turn. The captured ``contextvars`` context binds the
owning profile and secret scope on whatever thread redeems the token, and only a plugin context
of that same profile can redeem it. Unattended turns (cron jobs, delegated subagents) get no
token: nobody is there to read an answer bought with the main model's tokens.
"""

from __future__ import annotations

import logging
import secrets
import threading
import time
from dataclasses import dataclass
from typing import Any, Optional

from agent.side_question_request import SideQuestionCapture, ask_text_only, capture_turn

logger = logging.getLogger(__name__)

SIDE_QUESTION_CAPABILITY = "llm.side_question"
SESSION_FORK_CAPABILITY = "llm.session_fork"
# Either capability makes a turn worth capturing; the token backs whichever is redeemed first.
LEASE_CAPABILITIES = (SIDE_QUESTION_CAPABILITY, SESSION_FORK_CAPABILITY)
LEASE_TTL_SECONDS = 60.0
MAX_PROMPT_CHARS = 4096
DEFAULT_TIMEOUT_SECONDS = 15.0
MAX_TIMEOUT_SECONDS = 60.0


@dataclass(frozen=True)
class _Lease:
    capture: SideQuestionCapture
    expires_at: float
    home_key: str  # hermes_home_key() of the profile the turn ran under
    command: bool = False  # a slash command's lease: a new turn lease for the same turn keeps it


_leases: dict[str, _Lease] = {}
_lock = threading.Lock()


def _consented_plugin_loaded() -> bool:
    """True when a loaded, enabled plugin declares a lease capability AND it is granted."""
    from hermes_cli.plugin_capabilities import plugin_capability_granted
    from hermes_cli.plugins import get_plugin_manager

    return any(
        loaded.enabled
        and capability in loaded.manifest.capabilities
        and plugin_capability_granted(key, capability)
        for key, loaded in list(get_plugin_manager()._plugins.items())
        for capability in LEASE_CAPABILITIES
    )


def _purge_locked(now: float, agent: Any = None) -> None:
    """Drop expired leases, leases whose parent is gone, and (on a new turn lease) ``agent``'s older
    ones, except a slash command's lease taken in that same turn: it is still redeemable."""
    turn_id = getattr(agent, "_current_turn_id", None) if agent is not None else None
    for stale in [t for t, lease in _leases.items()
                  if lease.expires_at < now or (parent := lease.capture.parent_ref()) is None
                  or (parent is agent and not (lease.command and lease.capture.turn_id == turn_id))]:
        del _leases[stale]


def is_unattended_turn(agent: Any) -> bool:
    """A turn nobody is waiting on: a persistence-detached fork, a cron run, a delegated child."""
    return (getattr(agent, "_persist_disabled", False) or getattr(agent, "platform", None) == "cron"
            or getattr(agent, "_delegate_depth", 0) > 0)


# Sessions started by an event, not a person. ``api_server`` is not one: a person's chat client talks through it.
_EVENT_PLATFORMS = frozenset({"cron", "subagent", "webhook", "msgraph_webhook"})


def no_person_asked(agent: Any) -> bool:
    """A session whose request no person typed: cron, a webhook, a delegated child, a Kanban card, ``hermes -z``, or a run a
    Hermes turn launched. Unlike ``is_unattended_turn`` it leaves out persistence-detached forks: ``/btw`` is a person asking,
    and a same-model fork replays its parent's prompt. Frozen on *agent* at the first prompt build, so a rebuild outside the
    turn's scope answers the same (prompt cache)."""
    cached = getattr(agent, "_no_person_asked", None)
    if not isinstance(cached, bool):
        from agent.delegation_context import owned_kanban_task
        cached = (getattr(agent, "platform", None) in _EVENT_PLATFORMS or getattr(agent, "_delegate_depth", 0) > 0
                  or bool(owned_kanban_task()) or _scripted_turn())
        agent._no_person_asked = cached
    return cached


def _scripted_turn() -> bool:
    try:
        from gateway.session_finite import hermes_launched_turn, unattended_turn
    except ImportError:  # install without the gateway package
        return False
    return unattended_turn() or hermes_launched_turn()


def issue_command_token(agent: Any) -> Optional[str]:
    """Lease the live session ``agent``'s conversation as it stands now, for a plugin slash command
    (its handler's ``side_question_token`` keyword); None before the session's first turn, for an
    unattended agent, or when no consented plugin is loaded. Same lease rules as the turn's token
    (one request, 60 s, void once the next turn starts), but it leaves that turn's own token alone.
    A turn still running is trimmed to its last finished assistant reply when the lease is spent
    (``trim_snapshot_for_fork``), so the fork never replays half a tool round. Call it on the
    command's own context: the lease binds the profile and secret scope found there."""
    turn_id = getattr(agent, "_current_turn_id", None)
    if agent is None or not turn_id or not getattr(agent, "_cached_system_prompt", None):
        return None
    return issue_side_question_token(agent, list(getattr(agent, "_session_messages", None) or []), turn_id,
                                     replace_older=False)


def issue_side_question_token(
    agent: Any, messages: list[dict[str, Any]], turn_id: str, *, replace_older: bool = True,
) -> Optional[str]:
    """Capture the finished turn and lease it under a fresh token; None (nothing captured) for an
    unattended turn (fork, cron run, subagent) or when no consented plugin is loaded. Turn thread
    only: the captured context and profile are the turn's. ``replace_older`` drops ``agent``'s
    earlier leases (a new turn); a command lease keeps them."""
    from hermes_constants import hermes_home_key

    if is_unattended_turn(agent) or not _consented_plugin_loaded():
        return None
    capture = capture_turn(agent, messages, turn_id)
    token = secrets.token_urlsafe(24)
    now = time.monotonic()
    with _lock:
        # Drop this agent's older leases (a new turn) and every expired or orphaned one (each holds
        # a transcript), so the table holds one turn lease per live session agent plus the
        # command leases of the last 60 s.
        _purge_locked(now, agent if replace_older else None)
        _leases[token] = _Lease(capture, now + LEASE_TTL_SECONDS, hermes_home_key(), command=not replace_older)
    return token


def _redeemable(lease: Optional[_Lease], prompt: Any, max_prompt_chars: int = MAX_PROMPT_CHARS) -> Optional[str]:
    """Why the popped lease cannot be redeemed with ``prompt``, or None."""
    if lease is None:
        return "unknown_token"
    if time.monotonic() > lease.expires_at:
        return "expired"
    parent = lease.capture.parent_ref()
    if parent is None:
        return "parent_gone"
    if getattr(parent, "_current_turn_id", None) != lease.capture.turn_id:
        return "turn_moved_on"
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > max_prompt_chars:
        return "bad_prompt"
    return None


def lease_capture(token: Any) -> Optional[SideQuestionCapture]:
    """The frozen capture held by an active lease ``token``, or None (read-only; does not spend it)."""
    if not isinstance(token, str) or not token:
        return None
    with _lock:
        lease = _leases.get(token)
        return lease.capture if lease is not None else None


def lease_parent(token: Any, home: Any = None) -> Any:
    """The session agent behind an unexpired ``token`` of ``home``'s profile (the active one when
    omitted), or None; the lease stays unspent."""
    from hermes_constants import hermes_home_key

    with _lock:
        lease = _leases.get(token) if isinstance(token, str) else None
    if lease is None or lease.home_key != hermes_home_key(home) or time.monotonic() > lease.expires_at:
        return None
    return lease.capture.parent_ref()


def take_lease(
    token: Any, prompt: Any, *, plugin_id: str, home: Any = None, kind: str = "side_question",
    max_prompt_chars: int = MAX_PROMPT_CHARS,
) -> Optional[_Lease]:
    """Pop the lease behind ``token`` for one ``kind`` request with ``prompt``; the lease, or None.

    ``home`` is the redeeming plugin's profile home (the active one when omitted). A lease from
    another profile is refused and left for its owner; otherwise this call consumes it whatever
    the outcome."""
    from hermes_constants import hermes_home_key

    home_key = hermes_home_key(home)
    with _lock:
        lease = _leases.get(token) if isinstance(token, str) else None
        if lease is not None and lease.home_key != home_key:
            logger.info("%s plugin=%s outcome=rejected:other_profile", kind, plugin_id)
            return None
        if lease is not None:
            del _leases[token]
        _purge_locked(time.monotonic())
    reason = _redeemable(lease, prompt, max_prompt_chars)
    if reason is not None:
        logger.info("%s plugin=%s outcome=rejected:%s", kind, plugin_id, reason)
        return None
    return lease


def redeem_side_question(
    token: Any, prompt: Any, *, plugin_id: str, home: Any = None, timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> Optional[str]:
    """Spend the lease behind ``token`` on one text-only question; the answer or None (lease rules:
    :func:`take_lease`)."""
    lease = take_lease(token, prompt, plugin_id=plugin_id, home=home)
    if lease is None:
        return None
    try:
        timeout = float(timeout)
    except (TypeError, ValueError):
        timeout = DEFAULT_TIMEOUT_SECONDS
    # Clamp to (0, 60]; NaN and non-positive values fall back to the default.
    timeout = min(timeout, MAX_TIMEOUT_SECONDS) if timeout > 0 else DEFAULT_TIMEOUT_SECONDS
    # A copy: the captured Context may already be entered elsewhere, and entering one Context
    # on two threads at once raises.
    return lease.capture.context.copy().run(
        ask_text_only, lease.capture, prompt, plugin_id=plugin_id, timeout=timeout,
    )
