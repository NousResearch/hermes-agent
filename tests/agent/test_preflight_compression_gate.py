"""Regression tests for issue #27405.

The preflight compression gate must trigger when *either* the message
count exceeds the protected ranges OR the cheap char-based token
estimate already crosses the configured threshold. Pre-fix, only the
message-count condition was checked, so a session with a small number
of huge messages would silently skip compression and eventually hit a
hard context-overflow error. #181570 adds the third signal: the provider's own count for
the last request, which alone can prove a short transcript is over the threshold when the
system prompt and tool schemas carry it there.
"""

import contextlib
from types import SimpleNamespace
from unittest.mock import patch

from agent.compaction.turn import turn_start
from agent.turn_context import _should_run_preflight_estimate


# Protected-range counts mirror the compressor defaults. THRESHOLD_TOKENS is an
# arbitrary test threshold passed explicitly into the helper — it is NOT the
# live runtime threshold (which is max(0.5*window, MINIMUM_CONTEXT_LENGTH) per
# model); the helper takes the threshold as a parameter so the tests are
# self-contained and independent of model metadata.
PROTECT_FIRST_N = 3
PROTECT_LAST_N = 20
THRESHOLD_TOKENS = 64_000


def _msg(content: str) -> dict:
    return {"role": "user", "content": content}


def test_few_messages_huge_content_triggers_gate():
    """The bug from #27405: 8 messages with one massive content blob."""
    # ~280K chars in one message ~= 70K tokens at 4 chars/token.
    big = "x" * 280_000
    messages = [_msg("hi")] * 7 + [_msg(big)]
    assert len(messages) <= PROTECT_FIRST_N + PROTECT_LAST_N + 1  # would fail old gate
    assert _should_run_preflight_estimate(
        messages, PROTECT_FIRST_N, PROTECT_LAST_N, THRESHOLD_TOKENS
    ) is True


def test_content_below_threshold_does_not_trigger():
    """A single message comfortably below the threshold (and few messages)
    must not trigger — the estimator stays under and the count gate is not
    tripped."""
    messages = [_msg("x" * ((THRESHOLD_TOKENS - 1000) * 4))]
    assert _should_run_preflight_estimate(
        messages, PROTECT_FIRST_N, PROTECT_LAST_N, THRESHOLD_TOKENS
    ) is False


# ── #181570: the provider's own count for the last request ──

_MEASURED = 37_985  # what the provider billed for the 19-row child request in the report


class _ReachedEstimate(Exception):
    """The gate admitted the turn, so the full preflight estimate was reached."""


def _gate_reaches_estimate(last_real_prompt_tokens: int) -> bool:
    """Drive turn start's preflight entry for a short transcript and report whether it got past the gate."""
    reached: list[str] = []

    def _estimate(*_args, **_kwargs) -> int:
        reached.append("estimate")
        raise _ReachedEstimate

    agent = SimpleNamespace(
        compression_enabled=True,
        context_compressor=SimpleNamespace(last_real_prompt_tokens=last_real_prompt_tokens),
    )
    out = SimpleNamespace(
        messages=[_msg("hi")] * 19, active_system_prompt="system", compressed=False, current_turn_user_idx=None,
    )
    plan = SimpleNamespace(
        protect_first_n=PROTECT_FIRST_N, protect_last_n=PROTECT_LAST_N,
        threshold_tokens=THRESHOLD_TOKENS, strategy="summary",
    )
    with patch("agent.compaction.route_plan.route_plan_for_agent", return_value=plan), patch(
        "agent.turn_context._preflight_request_tokens", _estimate
    ):
        with contextlib.suppress(_ReachedEstimate):
            turn_start._preflight_compression(agent, out, None, _msg("hi"), "task-id")
    return bool(reached)


def test_measured_prompt_over_threshold_opens_the_gate():
    """19 rows of tiny text against a 64K trigger: only the measured prompt can open it."""
    messages = [_msg("hi")] * 19
    assert len(messages) <= PROTECT_FIRST_N + PROTECT_LAST_N + 1
    assert _should_run_preflight_estimate(
        messages, PROTECT_FIRST_N, PROTECT_LAST_N, THRESHOLD_TOKENS
    ) is False  # no reading: the two old arms stay blind
    assert _should_run_preflight_estimate(
        messages, PROTECT_FIRST_N, PROTECT_LAST_N, THRESHOLD_TOKENS,
        real_prompt_tokens=THRESHOLD_TOKENS + _MEASURED,
    ) is True


def test_measured_prompt_under_threshold_keeps_the_gate_closed():
    """The signal only opens the gate: a provider count under the trigger changes nothing."""
    assert _should_run_preflight_estimate(
        [_msg("hi")] * 19, PROTECT_FIRST_N, PROTECT_LAST_N, THRESHOLD_TOKENS,
        real_prompt_tokens=THRESHOLD_TOKENS - 1,
    ) is False


def test_bool_is_not_a_measured_count():
    """``True`` compares as 1; a bool attribute must never be read as a token count."""
    assert _should_run_preflight_estimate([], PROTECT_FIRST_N, PROTECT_LAST_N, 1, real_prompt_tokens=True) is False


def test_turn_start_forwards_the_measured_prompt_to_the_gate():
    assert _gate_reaches_estimate(THRESHOLD_TOKENS + _MEASURED) is True


def test_turn_start_keeps_the_gate_shut_below_the_threshold():
    assert _gate_reaches_estimate(1_000) is False
