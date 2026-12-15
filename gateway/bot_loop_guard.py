"""Sliding-window budget for bot-authored inbound messages.

``{PLATFORM}_ALLOW_BOTS`` only decides admission, so two Hermes profiles replying to each other never stop.
The guard counts admitted bot messages per conversation and drops further ones for ``cooldown_seconds``
once ``max_events`` land inside ``window_seconds``. Settings: config.yaml ``gateway.bot_loop_guard``.

The chain rules (``chain_admit``) end an exchange long before that budget: a human message starts a
new chain; each bot message after it is one hop and ``max_hops`` caps them; a bot repeating the same
text inside one chain is one hop, not a new ask; and with ``bot_replies_expect_reply`` false (the
default) a bot answering the reply this bot delivered to it is not answered again (#137027).

After a turn there fails on billing or authentication (``hold``), no bot message starts a turn in that
conversation until a human message arrives or a turn succeeds (or, for a limit with a reset time, until it resets):
every such turn would fail the same way (#143940). A rate-limit or overload failure is not an account wall:
it holds at most until the named reset (capped), or not at all when the failure says a retry can fix it and
names no reset, so a bot message can start a turn again without a human message.
"""

from __future__ import annotations

import hashlib
import logging
import math
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable, Deque, Dict, Hashable, Tuple

from hermes_time import deadline_clock

logger = logging.getLogger(__name__)

__all__ = ["BotLoopGuard", "BotLoopGuardSettings", "configured_bot_user", "load_settings", "settings_from_config"]

_TRUTHY = frozenset({"true", "1", "yes", "on"})
# Turn failures no retry fixes until someone fixes the account (agent.error_classifier.FailoverReason).
_HOLDING_FAILURE_REASONS = frozenset({"billing", "billing_unverified", "auth", "auth_permanent"})
# Transient provider capacity: wait for the named reset, or let the next message be the retry.
_TRANSIENT_HOLD_REASONS = frozenset({"rate_limit", "upstream_rate_limit", "overloaded"})
# A transient hold with no provider reset still expires, so a lost reset cannot lock the chat.
_TRANSIENT_HOLD_DEFAULT_SECONDS = 60.0
# Cap a named reset: a stale or wrongly parsed pool time must not hold a chat for hours.
_TRANSIENT_HOLD_MAX_SECONDS = 3600.0
_FALSY = frozenset({"false", "0", "no", "off"})


@dataclass(frozen=True)
class BotLoopGuardSettings:
    enabled: bool = True
    max_events: int = 20
    window_seconds: float = 300.0
    cooldown_seconds: float = 600.0
    max_hops: int = 4
    bot_replies_expect_reply: bool = False


def _as_bool(raw, default: bool) -> bool:
    if isinstance(raw, bool):
        return raw
    text = str(raw).strip().lower() if raw is not None else ""
    if text in _TRUTHY:
        return True
    if text in _FALSY:
        return False
    return default


def _as_positive(raw, default: float) -> float:
    if isinstance(raw, bool):
        return default
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return default
    return value if value > 0 else default


def _as_positive_int(raw, default: int) -> int:
    value = _as_positive(raw, 0.0)
    return int(value) if value >= 1 and value == int(value) else default


def settings_from_config(cfg) -> BotLoopGuardSettings:
    """Read ``gateway.bot_loop_guard`` from a loaded config dict. Unusable values keep the default."""
    from hermes_cli.config import cfg_get

    block = cfg_get(cfg, "gateway", "bot_loop_guard", default=None)
    if not isinstance(block, dict):
        return BotLoopGuardSettings()
    defaults = BotLoopGuardSettings()
    return BotLoopGuardSettings(
        enabled=_as_bool(block.get("enabled"), defaults.enabled),
        max_events=_as_positive_int(block.get("max_events"), defaults.max_events),
        window_seconds=_as_positive(block.get("window_seconds"), defaults.window_seconds),
        cooldown_seconds=_as_positive(block.get("cooldown_seconds"), defaults.cooldown_seconds),
        max_hops=_as_positive_int(block.get("max_hops"), defaults.max_hops),
        bot_replies_expect_reply=_as_bool(block.get("bot_replies_expect_reply"), defaults.bot_replies_expect_reply),
    )


def configured_bot_user(platform_config, user_id) -> bool:
    """Whether ``user_id`` is in the adapter's ``bot_users`` list (config.yaml platform ``extra``): the
    opt-in that marks a peer bot on a platform whose events carry no bot flag (Mattermost, Matrix,
    Signal, IRC, ...), so this guard and the bot-peer delivery rules engage for it (#137027)."""
    if user_id is None or user_id == "":
        return False
    configured = (getattr(platform_config, "extra", None) or {}).get("bot_users")
    if isinstance(configured, str):
        configured = configured.split(",")
    return isinstance(configured, (list, tuple, set)) and str(user_id) in {str(v).strip() for v in configured}


def load_settings() -> BotLoopGuardSettings:
    """Settings from the live config.yaml. Defaults when the config cannot be read."""
    try:
        from hermes_cli.config import load_config_readonly

        return settings_from_config(load_config_readonly())
    except Exception:
        return BotLoopGuardSettings()


class BotLoopGuard:
    """Per-conversation sliding window with a cooldown once the budget trips. Thread-safe.
    Settings are re-read on every call so a config.yaml edit takes effect without a restart."""

    def __init__(
        self,
        settings: Callable[[], BotLoopGuardSettings] = load_settings,
        clock: Callable[[], float] = deadline_clock,
    ) -> None:
        self._settings = settings
        self._clock = clock
        self._lock = threading.Lock()
        self._events: dict[Hashable, deque[float]] = {}
        self._cooldown_until: dict[Hashable, float] = {}
        self._last_sweep = 0.0
        self._chains: dict[Hashable, _Chain] = {}

    @property
    def tracked_conversations(self) -> int:
        with self._lock:
            return len(self._events)

    @property
    def tracking_chains(self) -> bool:
        """Whether any bot exchange is open, so a human message has a chain to reset."""
        return bool(self._chains)

    def blocked(self, conversation: Hashable) -> bool:
        """True while ``conversation`` is cooling down. Reads only, so callers may ask as often as they like."""
        if not self._settings().enabled:
            return False
        with self._lock:
            return self._cooldown_until.get(conversation, 0.0) > self._clock()

    def admit(self, conversation: Hashable) -> tuple[bool, str]:
        """Count one admitted bot-authored message for ``conversation``.
        Returns ``(allowed, state)``; state is ``disabled``, ``ok``, ``tripped`` (this message started the cooldown) or ``cooldown``."""
        settings = self._settings()
        if not settings.enabled:
            return True, "disabled"
        now = self._clock()
        with self._lock:
            self._sweep(now, settings)
            if self._cooldown_until.get(conversation, 0.0) > now:
                return False, "cooldown"
            events = self._events.setdefault(conversation, deque())
            cutoff = now - settings.window_seconds
            while events and events[0] <= cutoff:
                events.popleft()
            if len(events) >= settings.max_events:
                self._cooldown_until[conversation] = now + settings.cooldown_seconds
                events.clear()
                return False, "tripped"
            events.append(now)
            return True, "ok"

    def chain_admit(self, conversation: Hashable, sender: str, text: str, *, is_bot: bool) -> tuple[bool, str]:
        """Apply the chain rules to one admitted inbound message. Returns ``(allowed, state)``; state is
        ``disabled``, ``human`` (chain reset), ``ok``, ``held``, ``max_hops``, ``duplicate`` or ``reply_to_reply``."""
        settings = self._settings()
        if not settings.enabled:
            return True, "disabled"
        now = self._clock()
        with self._lock:
            self._sweep(now, settings)
            if not is_bot:
                self._chains.pop(conversation, None)
                return True, "human"
            chain = self._chains.get(conversation)
            if chain is not None and chain.held:
                if chain.held_until is None or now < chain.held_until:
                    return False, "held"
                chain = None  # the limit reset: this message starts a fresh chain
            if chain is None or now - chain.updated > settings.cooldown_seconds:
                chain = self._chains[conversation] = _Chain()
            chain.updated = now
            ask = (sender, hashlib.sha256(" ".join(str(text or "").split()).encode()).hexdigest())
            if ask in chain.asks:
                return False, "duplicate"
            if not settings.bot_replies_expect_reply and chain.replied_to == sender:
                return False, "reply_to_reply"
            if chain.hops >= settings.max_hops:
                return False, "max_hops"
            chain.hops += 1
            chain.asks.add(ask)
            return True, "ok"

    def settle_turn(self, conversation: Hashable, result) -> None:
        """A finished turn's result (``failed`` / ``failure_reason`` / ``failure_retryable`` / ``completed``):
        a billing or authentication failure no retry fixes holds the conversation, a rate-limit or overload
        failure holds only until its named reset (capped) and never permanently, a completed turn releases
        it, anything else (interrupted, deferred, other failures) leaves it alone."""
        result = result if isinstance(result, dict) else {}
        if not self._settings().enabled:
            return
        if result.get("completed") is True and not result.get("failed") and not result.get("interrupted"):
            self.release(conversation)
            return
        reason = result.get("failure_reason")
        retryable = result.get("failure_retryable") is True
        resets_at = result.get("failure_resets_at")
        if (not isinstance(resets_at, (int, float)) or isinstance(resets_at, bool)
                or not math.isfinite(resets_at)):
            resets_at = None
        if reason in _TRANSIENT_HOLD_REASONS:
            remaining = (resets_at - time.time()) if resets_at is not None else 0.0
            if remaining > 0 or not retryable:
                seconds = min(remaining, _TRANSIENT_HOLD_MAX_SECONDS) if remaining > 0 else _TRANSIENT_HOLD_DEFAULT_SECONDS
                if self.hold(conversation, seconds=seconds, reason=reason):
                    logger.info("Bot loop guard is holding %r for %.0fs after a %s failure.",
                                conversation, seconds, reason)
            return
        if reason in _HOLDING_FAILURE_REASONS and not retryable:
            if resets_at is None:
                self.hold(conversation, reason=reason)
                logger.info("Bot loop guard is holding %r after a %s failure: bot messages start no turn until a "
                            "human message arrives.", conversation, reason)
            elif (remaining := resets_at - time.time()) > 0:
                self.hold(conversation, seconds=remaining, reason=reason)
                logger.info("Bot loop guard is holding %r for %.0fs, until its %s limit resets.",
                            conversation, remaining, reason)

    def hold(self, conversation: Hashable, *, seconds: float | None = None, reason: str = "") -> bool:
        """A turn in ``conversation`` failed on billing or authentication: bot messages start no turn
        there until a human message or a succeeding turn (``release``) ends the hold, or, for a limit
        the provider says resets (``seconds``), until then. Without a reset time a permanent reason
        never times out: a retry cannot succeed until someone fixes the account. A transient reason
        (rate limit, overload) always expires: its named reset is capped and a missing reset uses a
        short default. Returns whether the hold was set."""
        if not self._settings().enabled:
            return False
        transient = reason in _TRANSIENT_HOLD_REASONS
        if transient:
            if seconds is None or not math.isfinite(seconds) or seconds <= 0:
                seconds = _TRANSIENT_HOLD_DEFAULT_SECONDS
            seconds = min(seconds, _TRANSIENT_HOLD_MAX_SECONDS)
        with self._lock:
            now = self._clock()
            chain = self._chains.setdefault(conversation, _Chain())
            if (transient and chain.held and chain.held_reason not in _TRANSIENT_HOLD_REASONS
                    and (chain.held_until is None or now < chain.held_until)):
                return False
            chain.held = True
            chain.held_until = None if seconds is None else now + seconds
            chain.held_reason = reason
            chain.updated = now
            return True

    def release(self, conversation: Hashable) -> None:
        """A turn in ``conversation`` succeeded, so the account works again: end any hold. A human
        message admitted while a failing turn still ran reset the chain before that failure held it."""
        with self._lock:
            chain = self._chains.get(conversation)
            if chain is not None and chain.held:
                del self._chains[conversation]

    def note_reply(self, conversation: Hashable, recipient: str) -> None:
        """Record that this bot's reply to bot ``recipient`` went out. Only a delivered reply makes the
        recipient's next message an answer to an answer: a message still waiting for its turn, or one
        the turn chose to leave unanswered, does not."""
        if not self._settings().enabled:
            return
        with self._lock:
            chain = self._chains.get(conversation)
            if chain is not None:
                chain.replied_to = recipient

    def _sweep(self, now: float, settings: BotLoopGuardSettings) -> None:
        """Drop idle conversations at most once per window so memory stays bounded."""
        if now - self._last_sweep < settings.window_seconds:
            return
        self._last_sweep = now
        idle_cutoff = now - settings.window_seconds
        for key in [k for k, dq in self._events.items() if not dq or dq[-1] <= idle_cutoff]:
            del self._events[key]
        for key in [k for k, until in self._cooldown_until.items() if until <= now]:
            del self._cooldown_until[key]
        for key in [k for k, chain in self._chains.items()
                    if not (chain.held and (chain.held_until is None or now < chain.held_until))
                    and now - chain.updated > settings.cooldown_seconds]:
            del self._chains[key]


class _Chain:
    """One bot-to-bot exchange since the last human message in a conversation."""
    __slots__ = ("asks", "held", "held_reason", "held_until", "hops", "replied_to", "updated")

    def __init__(self) -> None:
        self.held = False
        self.held_reason = ""
        self.held_until: float | None = None  # guard clock (counts suspend); None = until a human or a success
        self.hops = 0
        self.asks: set[tuple[str, str]] = set()
        self.replied_to: str = ""
        self.updated = 0.0
