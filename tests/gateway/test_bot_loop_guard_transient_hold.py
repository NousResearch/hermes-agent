"""A rate-limit or overload failure holds a bot conversation only until it resets.

The guard knew only account failures (billing, auth), which hold until a human writes. A
transient capacity failure now holds until its named reset (capped), or one minute when it is
not retryable and names none, and never shortens an account hold. Follow-up to #143940 / #162186.
"""

import time

import pytest

from gateway.bot_loop_guard import BotLoopGuard, BotLoopGuardSettings

CHAT = ("", "local", "local-test")


class Clock:
    """The guard's clock, separate from the wall clock the result fields use."""

    def __init__(self) -> None:
        self.now = 1_000_000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def guard(clock: Clock) -> BotLoopGuard:
    settings = BotLoopGuardSettings(max_events=20, window_seconds=60, cooldown_seconds=60)
    return BotLoopGuard(settings=lambda: settings, clock=clock)


def _bot_admitted(guard: BotLoopGuard) -> bool:
    return guard.chain_admit(CHAT, "bot-b", "status update", is_bot=True) == (True, "ok")


# --- the guard ----------------------------------------------------------------


def test_retryable_rate_limit_without_a_reset_does_not_hold(guard):
    guard.settle_turn(CHAT, {"failed": True, "failure_reason": "rate_limit", "failure_retryable": True})
    assert _bot_admitted(guard)


def test_named_reset_holds_until_then(clock, guard):
    guard.settle_turn(CHAT, {"failed": True, "failure_reason": "rate_limit", "failure_retryable": True,
                             "failure_resets_at": time.time() + 600})
    assert not _bot_admitted(guard)
    clock.advance(601)
    assert _bot_admitted(guard)


def test_named_reset_is_capped_at_an_hour(clock, guard):
    guard.settle_turn(CHAT, {"failed": True, "failure_reason": "rate_limit", "failure_retryable": True,
                             "failure_resets_at": time.time() + 10_000_000})
    assert not _bot_admitted(guard)
    clock.advance(3601)
    assert _bot_admitted(guard)


def test_non_retryable_capacity_failure_without_a_reset_holds_one_minute(clock, guard):
    guard.settle_turn(CHAT, {"failed": True, "failure_reason": "overloaded", "failure_retryable": False,
                             "failure_resets_at": time.time() - 1})
    clock.advance(59)
    assert not _bot_admitted(guard)
    clock.advance(1)
    assert _bot_admitted(guard)


@pytest.mark.parametrize("account_reason", ["billing", "billing_unverified", "auth", "auth_permanent"])
def test_rate_limit_never_shortens_an_account_hold(clock, guard, account_reason):
    guard.settle_turn(CHAT, {"failed": True, "failure_reason": account_reason, "failure_retryable": False})
    guard.settle_turn(CHAT, {"failed": True, "failure_reason": "rate_limit", "failure_retryable": True,
                             "failure_resets_at": time.time() + 30})
    clock.advance(10_000_000)
    assert not _bot_admitted(guard)
