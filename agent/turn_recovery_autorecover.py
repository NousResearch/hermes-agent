"""Bounded post-exhaustion auto-recovery ladder for a pre-delivery turn (#85426, #107307).

Runs from ``settle_unrecovered_error`` once ``max_retries`` is spent AND the fallback chain has
nothing left to move to (fallback stays first). While the provider is only *temporarily* away
(5xx, overloaded/529, connect/read timeouts), or a rate limit resets within the ladder's reach, and no
answer text has reached the user yet, the turn parks with a visible countdown instead of ending in "API failed after N retries", then
re-enters the ordinary retry loop. Cycles: ``agent.auto_recovery_cycles`` (default 5) with a
jittered 15/30/60/60/60 s schedule (rate limits: 30/60/120/120/120 s, per call only); a provider ``Retry-After`` wins up to 120 s. Non-retryable
classes (auth, format, content policy, billing, entitlement) never enter, and an interrupt
cancels the wait cleanly. Overload-class errors use this same schedule — there is no separate
overload backoff path. With a store, the cycles are charged to the chat's durable outage budget
(``agent/provider_outage_budget.py``): one hour from the first cycle and the configured attempts,
shared by the chat's later turns and neither reset nor refilled by a gateway restart; one call
still runs at most the configured cycles. A failure with no HTTP status that the classifier reads
as connection-level (such as refused, reset or dropped, DNS, network unreachable) charges only
the call's own count: it may be this machine's own network, and spending the route's budget on it
would refuse a real provider outage on that route afterwards.

The ladder is sized for a provider that is briefly away, not for a machine that has lost its own
network: when the failure is a connect-class error with no HTTP response AND this route's first hop
(the configured proxy, else the ``base_url`` host) does not accept a TCP connection, the turn instead
waits for that hop to come back — polled after 5, 10, then every 15 s, each ±20% (each check, DNS
included, bounded to 2 s and abandoned on Stop; turns polling the same hop at once share one check),
no retry, cycle or durable budget spent — then resumes the SAME API call, staggered behind other
turns the same reconnect released (never past the wait's budget).
``agent.offline_wait_minutes`` (default 360, 0 = off) bounds the wait per API call.

With a backup provider still pending, the same wait runs BEFORE the switch, but only while no backup's
own first hop answers either: then the machine is offline and switching cannot help. A backup that
answers (at once, or later during the wait) is used exactly as without the wait.
"""

from __future__ import annotations

import logging
import random
import socket
import threading
import time
from typing import Any, Dict, Optional
from urllib.parse import urlsplit

from agent import retry_utils
from agent.error_classifier import FailoverReason, TRANSIENT_REASONS
from agent.turn_interrupt_exit import is_interrupt_requested

logger = logging.getLogger("agent.conversation_loop")

# Throttles clear by themselves too, unless they outlast the ladder (``_limit_outlasts_ladder``).
_LIMIT_REASONS = frozenset({FailoverReason.rate_limit, FailoverReason.upstream_rate_limit})
_LADDER_BASE_DELAY_S = 15.0
_LADDER_CAP_S = 60.0
# Rate limits recover on their own clock, not the overload schedule: a busier curve keeps a
# throttled key from being hammered back the moment it frees up.
_RATE_LIMIT_BASE_DELAY_S = 30.0
_RATE_LIMIT_CAP_S = 120.0
# A provider that names its own cooldown knows better than the schedule, within reason.
_RETRY_AFTER_CAP_S = 120.0

# How the user stops the wait on this surface; the ladder text must say so plainly.
_STOP_HINTS = {
    "cli": "press Esc to stop",
    "tui": "press Esc to stop",
    "desktop": "press Esc to stop",
    "api_server": "cancel the request to stop",
    "cron": "",
}
_DEFAULT_STOP_HINT = "send /stop to cancel"


def auto_recovery_cycles(agent: Any) -> int:
    """Configured ``agent.auto_recovery_cycles`` (0 disables the ladder)."""
    return max(int(getattr(agent, "_auto_recovery_cycles", 0) or 0), 0)


def _rate_limit_ladder_reach_seconds(cycles: int) -> float:
    """Un-jittered total wait of ``cycles`` rate-limit cycles: 450 s at the default 5."""
    return sum(
        min(_RATE_LIMIT_BASE_DELAY_S * (2 ** (c - 1)), _RATE_LIMIT_CAP_S)
        for c in range(1, cycles + 1)
    )


def ladder_wait_seconds(cycle: int, api_error: Any, *, reason: FailoverReason) -> float:
    """Wait before recovery ``cycle`` (1-based): jittered 15/30/60/60/60 s (rate limits 30/60/120/
    120/120 s), or the provider's ``Retry-After`` when present (honoured past the cap, up to 120 s)."""
    retry_after = retry_utils.provider_retry_after_seconds(api_error)
    if retry_after is not None:
        return min(retry_after, _RETRY_AFTER_CAP_S)
    base, cap = ((_RATE_LIMIT_BASE_DELAY_S, _RATE_LIMIT_CAP_S) if reason in _LIMIT_REASONS
                 else (_LADDER_BASE_DELAY_S, _LADDER_CAP_S))
    return retry_utils.jittered_backoff(cycle, base_delay=base, max_delay=cap, jitter_ratio=0.2)


def _stop_hint(agent: Any) -> str:
    return _STOP_HINTS.get(str(agent.platform or "").lower(), _DEFAULT_STOP_HINT)


def _answer_streamed(agent: Any) -> bool:
    """True once answer text reached the user (delivered text is never replayed by recovery)."""
    return agent._has_content_after_think_block(getattr(agent, "_current_streamed_assistant_text", "") or "")


def _limit_outlasts_ladder(agent: Any, api_error: Any) -> bool:
    """A limit to report now instead of sitting out: the provider names a reset past the ladder's reach
    (a plan window), a person is on the free model's long, service-wide cooldown (#134049), or this is a
    Kanban worker, whose board frees the slot and runs the card again after its own cooldown."""
    from agent.agent_runtime_helpers import extract_api_error_context
    from agent.credential_pool import _parse_absolute_timestamp
    from agent.delegation_context import owned_kanban_task
    from agent.turn_recovery import free_tier_cooldown_ends_turn
    # Claude words a weekly wall as a calendar date ("resets Nov 20, 3pm"), which only the second reader takes.
    reset_at = (_parse_absolute_timestamp(extract_api_error_context(api_error).get("reset_at"))
                or retry_utils.reset_instant_from_message(str(api_error)))
    if reset_at is not None and reset_at - time.time() > _rate_limit_ladder_reach_seconds(auto_recovery_cycles(agent)):
        return True
    return bool(owned_kanban_task()) or free_tier_cooldown_ends_turn(agent, api_error, agent.base_url)


def ladder_eligible(agent: Any, api_error: Any, classified: Any, messages: Any) -> bool:
    """True when the ladder may engage: cycles configured, a transient transport verdict or a limit it
    can outlast (auth, format, policy, billing, overflow ... are deterministic for this request), and no
    answer text streamed to the user yet (delivered text is never replayed by this path)."""
    if auto_recovery_cycles(agent) <= 0 or classified.reason not in TRANSIENT_REASONS | _LIMIT_REASONS:
        return False
    if classified.reason in _LIMIT_REASONS and (
        _limit_outlasts_ladder(agent, api_error)
        # A long answer's continuation: its first part is already on screen, only the accumulator was reset.
        or any(isinstance(m, dict) and m.get("_length_continuation_fragment") for m in messages)
    ):
        return False
    return not _answer_streamed(agent)


def ladder_notice(agent: Any, *, wait_s: float, cycle: int, total: int, limited: bool = False) -> str:
    hint = _stop_hint(agent)
    what = "Rate limited" if limited else "Provider temporarily unavailable"
    text = f"⏳ {what} — retrying automatically in {wait_s:.0f}s (cycle {cycle}/{total})"
    return f"{text}; {hint}" if hint else text


# Exception names (anywhere in the chain) meaning no HTTP exchange ever happened: the socket to the
# first hop never opened. Read timeouts are absent — a connection WAS made, so the network works.
_CONNECT_FAILURE_TYPES = frozenset({
    "ConnectError", "ConnectTimeout", "ProxyError", "APIConnectionError", "gaierror",
    "ConnectionRefusedError",
})
_DEFAULT_OFFLINE_WAIT_MINUTES = 360.0
_PROBE_TIMEOUT_S = 2.0
_DEFAULT_PORTS = {"http": 80, "https": 443, "socks5": 1080, "socks5h": 1080, "socks4": 1080}


def offline_wait_seconds() -> float:
    """``agent.offline_wait_minutes`` in seconds (default 360 min; 0 restores fail-after-ladder)."""
    try:
        from hermes_cli.config import load_config_readonly
        raw = ((load_config_readonly() or {}).get("agent") or {}).get(
            "offline_wait_minutes", _DEFAULT_OFFLINE_WAIT_MINUTES)
        return max(float(raw), 0.0) * 60.0
    except (TypeError, ValueError, OSError):
        logger.debug("offline_wait_minutes unreadable; using the default", exc_info=True)
        return _DEFAULT_OFFLINE_WAIT_MINUTES * 60.0


def is_connect_failure(api_error: Any) -> bool:
    """True when a connect-class error sits anywhere in the exception chain (the socket never opened)."""
    node, seen = api_error, set()
    while isinstance(node, BaseException) and id(node) not in seen:
        seen.add(id(node))
        if type(node).__name__ in _CONNECT_FAILURE_TYPES:
            return True
        node = node.__cause__ or node.__context__
    return False


def first_hop(agent: Any) -> Optional[tuple[str, int]]:
    """``(host, port)`` this route connects to first: the env proxy (honouring NO_PROXY) when one
    applies to ``base_url``, else the ``base_url`` host itself."""
    return _hop_for_url(str(agent.base_url or ""))


def _hop_for_url(base_url: str) -> Optional[tuple[str, int]]:
    from agent.process_bootstrap import _get_proxy_for_base_url
    target = _get_proxy_for_base_url(base_url) or base_url
    parts = urlsplit(target if "://" in target else f"//{target}")
    if parts.scheme and parts.scheme.lower() not in _DEFAULT_PORTS:
        return None  # not a TCP route (http+unix://, ...): nothing to probe
    try:
        port = parts.port or _DEFAULT_PORTS.get((parts.scheme or "https").lower(), 443)
    except ValueError:
        return None
    return (parts.hostname, port) if parts.hostname else None


def _backup_urls(entry: dict[str, Any]) -> list[str]:
    """Every endpoint the client of a ``fallback_providers`` entry might use, from config and stored logins alone
    (never the network: this runs while the machine may be offline). Which one it takes differs per provider, so
    all count: one that answers means the switch runs. Empty when none is known."""
    from agent.auxiliary_client import _normalize_aux_provider
    from hermes_cli import runtime_provider as rp
    from hermes_cli.auth import PROVIDER_REGISTRY
    from hermes_cli.auth_codex import _codex_base_url
    from hermes_cli.auth_declared_providers import provider_env_base_url
    from hermes_cli.auth_nous import _nous_inference_env_override
    from hermes_cli.runtime_provider_backends import pickable_login_urls
    from hermes_constants import OPENROUTER_BASE_URL
    name = str(entry.get("provider") or "").strip().lower()
    provider, model_cfg = _normalize_aux_provider(name), rp._get_model_config()
    named = rp._get_named_custom_provider(name, resolve_credentials=False) or {}
    urls = [entry.get("base_url"), named.get("base_url")]
    urls += pickable_login_urls(rp, provider, str(entry.get("model") or ""), model_cfg)
    if provider == _normalize_aux_provider(str(model_cfg.get("provider") or "")):
        urls.append(model_cfg.get("base_url"))
    if pconfig := PROVIDER_REGISTRY.get(provider):
        urls += [provider_env_base_url(pconfig), pconfig.inference_base_url]
    extra = {"openrouter": lambda: OPENROUTER_BASE_URL, "nous": _nous_inference_env_override, "openai-codex": _codex_base_url}
    urls.append(extra[provider]() if provider in extra else None)
    return [url for url in dict.fromkeys(str(url or "").strip() for url in urls) if url]


def _pending_backup_hops(agent: Any) -> list[tuple[str, int]]:
    """First hops of the backups not tried yet; empty when one cannot be told, so the switch runs as usual."""
    try:
        hops = [[_hop_for_url(url) for url in _backup_urls(entry)] or [None]
                for entry in agent._fallback_chain[agent._fallback_index:]]
    except Exception:  # health: allow BLE001 -- a config this preview cannot read must never stop the switch itself
        logger.debug("backup addresses unreadable; switching without the network wait", exc_info=True)
        return []
    flat = list(dict.fromkeys(hop for entry_hops in hops for hop in entry_hops))
    return [] if None in flat else [hop for hop in flat if hop]


def _connect_any(hop: tuple[str, int], deadline: float, outcome: list[bool]) -> None:
    """Connect to ``hop`` once before ``deadline``; appends the verdict to ``outcome``. Goes through
    ``socket.create_connection``, which hermes_bootstrap replaces with the Happy Eyeballs racer, so a
    blackholed IPv6 address cannot hide a working IPv4 one for the whole bound."""
    try:
        with socket.create_connection(hop, timeout=max(deadline - time.monotonic(), 0.01)):
            outcome.append(True)
            return
    except OSError:
        pass
    outcome.append(False)


_PROBE_SHARE_S = 1.0
# One probe worker per hop, shared by every turn in this process (keyed only by ``(host, port)``): a
# resolver stuck past the probe bound is waited on again by the next poll instead of stacking a fresh
# blocked thread every poll.
_PROBES: dict[tuple[str, int], tuple[threading.Thread, list[bool], float]] = {}
_PROBES_LOCK = threading.Lock()
_RECONNECT_SPACING_S = 0.5
_RECONNECT_STAGGER_CAP_S = 10.0
_RELEASES: dict[tuple[str, int], tuple[float, int]] = {}


def _prune_locked(now: float) -> None:
    for hop in [h for h, (w, _o, began) in _PROBES.items() if not w.is_alive() and now - began >= _PROBE_SHARE_S]:
        del _PROBES[hop]
    for hop in [h for h, (began, _n) in _RELEASES.items() if now - began > _RECONNECT_STAGGER_CAP_S]:
        del _RELEASES[hop]


def reconnect_delay(hop: tuple[str, int]) -> float:
    """Delay before this turn resumes, by its arrival order on ``hop`` in one release window: jittered
    ``_RECONNECT_SPACING_S`` slots wrapping every ``_RECONNECT_STAGGER_CAP_S``, measured from this turn's
    own arrival. The first arrival resumes at once."""
    with _PROBES_LOCK:
        now = time.monotonic()
        _prune_locked(now)
        began, released = _RELEASES.get(hop, (now, 0))
        _RELEASES[hop] = (began, released + 1)
    if released == 0:
        return 0.0
    slot = (released * _RECONNECT_SPACING_S) % _RECONNECT_STAGGER_CAP_S
    return min(slot + random.uniform(0.0, _RECONNECT_SPACING_S), _RECONNECT_STAGGER_CAP_S)


def poll_slice(polls: int) -> float:
    """Wait 4–6 s, then 8–12 s, then 12–18 s between checks."""
    return retry_utils.jittered_backoff(polls + 1, base_delay=4.0, max_delay=12.0, jitter_ratio=0.5)


def hop_reachable(agent: Any, hop: tuple[str, int], *, newer_than: Optional[float] = None) -> Optional[bool]:
    """Join an in-flight check or reuse a recent verdict newer than the last observation.
    On initial connection failure, reuse a finished failure but never a finished success.
    ``None`` when Stop (or a redirect) arrived first: the probe never holds the turn past it."""
    if is_interrupt_requested(agent):
        return None
    with _PROBES_LOCK:
        now = time.monotonic()
        _prune_locked(now)
        worker, outcome, began = _PROBES.get(hop, (None, [], now))
        reusable = began > newer_than if newer_than is not None else outcome == [False]
        if worker is None or (not worker.is_alive() and not reusable):
            outcome, began = [], now
            worker = threading.Thread(target=_connect_any, args=(hop, now + _PROBE_TIMEOUT_S, outcome),
                                      name="hermes-network-probe", daemon=True)
            _PROBES[hop] = (worker, outcome, began)
            worker.start()
    deadline = time.monotonic() + _PROBE_TIMEOUT_S
    while worker.is_alive() and time.monotonic() < deadline and not is_interrupt_requested(agent):
        worker.join(0.05)
    if is_interrupt_requested(agent):
        return None
    return bool(outcome and outcome[0])


def _announce_wait(agent: Any, hop: tuple[str, int], cap_s: float, waited: float) -> None:
    hint = _stop_hint(agent)
    notice = (f"🌐 Waiting for network — can't reach {hop[0]}:{hop[1]}. The turn continues by itself "
              f"when it's back (up to {cap_s / 60:.0f} min)")
    notice = f"{notice}; {hint}" if hint else notice
    agent._emit_diagnostic_status(notice)
    agent._emit_diagnostic_wait(notice)
    logger.warning("%sNetwork unreachable (%s:%s) — waiting for connectivity, budget %.0fs left %s",
                   agent.log_prefix, hop[0], hop[1], cap_s - waited, agent._client_log_context())


def wait_for_network(
    agent: Any, api_error: Any, classified: Any, _retry: Any, *, messages: Any,
    conversation_history: Any, api_call_count: int, before_fallback: bool = False,
) -> Optional[dict[str, Any]]:
    """Park the turn until the route's first hop accepts a connection again, then resume the same
    API call (``{"action": "continue"}``). ``None`` when this is not an offline failure (the hop
    answers, or the error carried an HTTP status), the wait is off, or its budget is spent — the
    ordinary ladder then decides. Stop/interrupt ends the wait at once, like the ladder's.
    A claimed native Telegram foreground turn's wait is recorded as read-only evidence for its whole span
    (``agent/turn_wait_evidence.py``) and dropped before any exit, the resumed call included.
    ``before_fallback``: a backup is pending, so ``None`` also when one of them answers."""
    cap_s = offline_wait_seconds()
    waited = _retry.offline_waited_s
    if (cap_s <= waited or classified.reason not in TRANSIENT_REASONS or classified.status_code is not None
            or not is_connect_failure(api_error) or _answer_streamed(agent)):
        return None
    hop = first_hop(agent)
    if hop is None:
        return None
    backups = _pending_backup_hops(agent) if before_fallback else []
    if before_fallback and (not backups or any(hop_reachable(agent, backup) for backup in backups)):
        return None
    reachable = hop_reachable(agent, hop)
    if reachable:
        return None
    from agent.turn_wait_evidence import wait_cleared, wait_started
    started = time.monotonic()  # recording the evidence is charged to the wait's own budget
    binding = wait_started(agent, remaining_s=cap_s - waited) if reachable is False else None
    try:
        return _await_hop(agent, hop, reachable, cap_s, waited, _retry, started=started, backups=backups, messages=messages,
                          conversation_history=conversation_history, api_call_count=api_call_count)
    finally:
        if binding is not None:
            wait_cleared(binding)


def _await_hop(agent: Any, hop: tuple[str, int], reachable: Optional[bool], cap_s: float, waited: float, _retry: Any,
               *, started: float, backups: list[tuple[str, int]], messages: Any, conversation_history: Any,
               api_call_count: int) -> Optional[dict[str, Any]]:
    from agent.turn_interrupt_exit import interruptible_backoff_sleep

    polls, announced = 0, False
    deadline, observed = started + cap_s - waited, started

    def park(seconds: float) -> Optional[dict[str, Any]]:
        interrupted = interruptible_backoff_sleep(
            agent, seconds, _retry, messages=messages, conversation_history=conversation_history,
            api_call_count=api_call_count, abort_message="Interrupt detected while waiting for network, aborting.",
            interrupt_text="Operation interrupted: waiting for the network to come back.",
            activity_label="waiting for network",
        )
        if interrupted is not None:
            return {"action": "return", "result": interrupted}
        return {"action": "break"} if _retry.restart_with_redirected_messages else None

    while not reachable:
        if reachable is False and not announced and not is_interrupt_requested(agent):
            announced = True
            _announce_wait(agent, hop, cap_s, waited)
        remaining = deadline - time.monotonic()
        if remaining <= 0:  # only the deadline ends the wait, never a zero interval
            break
        slice_s = min(poll_slice(polls), remaining)
        polls += 1
        agent._touch_activity(f"waiting for network ({time.monotonic() - started:.0f}s)")
        if (verdict := park(slice_s)) is not None:
            return verdict
        # The last poll ends at the limit and its check (bounded by the probe timeout) still decides: a hop
        # that answers resumes the call, because the ladder may have no cycles left and would end the turn
        # as a provider outage while the network is back. That check reuses no verdict from before the
        # limit (another turn's refusal may predate the hop's return); a check still running is joined.
        cutoff = deadline if time.monotonic() >= deadline else observed
        reachable = hop_reachable(agent, hop, newer_than=cutoff)
        if reachable is False and any(hop_reachable(agent, backup, newer_than=cutoff) for backup in backups):
            # Online again, or never offline: one last look at this route, else the backup takes over.
            reachable = hop_reachable(agent, hop, newer_than=time.monotonic())
            if reachable is False:
                _retry.offline_waited_s = min(waited + time.monotonic() - started, cap_s)
                return None
        observed = time.monotonic()
    if not reachable:
        _retry.offline_waited_s = cap_s
        agent._emit_diagnostic_status(f"🌐 Network wait limit reached after {cap_s / 60:.0f} min — giving up the wait.")
        return None
    stagger_s = reconnect_delay(hop)
    if 0 < stagger_s < deadline - time.monotonic() and (verdict := park(stagger_s)) is not None:
        return verdict
    elapsed = time.monotonic() - started
    # A check or a sleep can end past the limit; never record more than the budget as spent.
    _retry.offline_waited_s = min(waited + elapsed, cap_s)
    agent._emit_diagnostic_status(f"🌐 Network back after {elapsed:.0f}s — continuing.")
    logger.warning("%sNetwork back (%s:%s) after %.0fs — resuming the API call", agent.log_prefix, hop[0], hop[1], elapsed)
    return {"action": "continue"}


def auto_recover_after_exhaustion(
    agent: Any, api_error: Any, classified: Any, _retry: Any, *, messages: Any,
    conversation_history: Any, api_call_count: int,
) -> Optional[dict[str, Any]]:
    """Run one recovery cycle after retries + fallback exhausted. Returns ``{"action": "continue"}``
    when the wait completed (caller zeroes ``retry_count`` and re-enters the retry loop),
    ``{"action": "break"}`` when a steering correction arrived mid-wait, ``{"action": "return",
    "result": …}`` when the user interrupted, and ``None`` when the ladder does not apply or is spent."""
    from agent import provider_outage_budget as budget
    from agent.turn_interrupt_exit import interruptible_backoff_sleep

    offline = wait_for_network(
        agent, api_error, classified, _retry, messages=messages,
        conversation_history=conversation_history, api_call_count=api_call_count,
    )
    if offline is not None:
        return offline
    if not ladder_eligible(agent, api_error, classified, messages):
        return None
    total = auto_recovery_cycles(agent)
    # With a store the chat's durable outage budget caps the cycles too, and the notice counts its
    # attempts: a restart neither resets its deadline nor refills them. A connection-level failure with
    # no HTTP status charges nothing durable.
    connection = ((getattr(classified, "error_context", None) or {}).get("transport") == "connection"
                  and not classified.status_code)
    # Nor does a limit: the provider is up, and a spent budget would refuse a real outage for an hour.
    limited = classified.reason in _LIMIT_REASONS
    # The per-call counter caps this call's cycles in every mode, checked before a durable charge so a
    # spent call spends none of the chat's budget. It still gives up an open durable budget with no
    # attempts left or past its deadline, so a later Stop cannot refill it and its refusal hour runs from now.
    if _retry.auto_recovery_cycles_used >= total:
        spent = budget.close_spent_for_agent(agent)
        agent._emit_diagnostic_status(spent.refusal_notice() if spent is not None else (
            f"⏳ Automatic recovery gave up after {total} cycles — {'still rate limited' if limited else 'the provider is still unavailable'}."
        ))
        return None
    charged = None if connection or limited else budget.charge_for_agent(agent, total)
    if charged is not None and not charged.allowed:
        agent._emit_diagnostic_status(charged.refusal_notice())
        return None
    _retry.auto_recovery_cycles_used += 1
    if charged is not None:
        cycle, total = charged.record.attempt, charged.record.total_attempts
        wait_s = charged.capped_wait(ladder_wait_seconds(cycle, api_error, reason=classified.reason))
    else:
        cycle = _retry.auto_recovery_cycles_used
        wait_s = ladder_wait_seconds(cycle, api_error, reason=classified.reason)
    notice = ladder_notice(agent, wait_s=wait_s, cycle=cycle, total=total, limited=limited)
    # Durable line on every surface (CLI print, TUI status.update, gateway bubble, api_server SSE)
    # plus the live wait line (spinner / thinking.delta / activity heartbeat).
    agent._emit_diagnostic_status(notice)
    agent._emit_diagnostic_wait(notice)
    logger.warning(
        "%sProvider unavailable (%s) — auto-recovery cycle %d/%d, retrying in %.0fs %s",
        agent.log_prefix, classified.reason.value, cycle, total, wait_s, agent._client_log_context(),
    )
    interrupted = interruptible_backoff_sleep(
        agent, wait_s, _retry, messages=messages, conversation_history=conversation_history,
        api_call_count=api_call_count,
        abort_message="Interrupt detected during automatic recovery wait, aborting.",
        interrupt_text=f"Operation interrupted: waiting for the provider to recover (cycle {cycle}/{total}).",
        activity_label=f"auto-recovery wait ({cycle}/{total})",
    )
    if interrupted is not None:
        return {"action": "return", "result": interrupted}
    if _retry.restart_with_redirected_messages:
        return {"action": "break"}
    # A deadline reached while this process slept refuses the pending retry.
    if charged is not None and (refused := budget.recheck_for_agent(agent, charged)) is not None:
        agent._emit_diagnostic_status(refused.refusal_notice())
        return None
    return {"action": "continue"}
