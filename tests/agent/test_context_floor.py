"""The below-floor context refusal keeps its own identity: a route misconfiguration, not a
conversation that outgrew its window.

The refusal's message says "context window", which the provider-error classifier reads as a
request overflow — sending the user to /compress and /new for a window the SERVER serves, and
dropping their message. These tests pin the typed refusal and the copy that names the real fix.
"""
from __future__ import annotations

from agent.context_floor import MINIMUM_CONTEXT_LENGTH, MinimumContextWindowError
from agent.error_classifier import classify_api_error
from agent.turn_failure_copy import SITE_FAILURE_CODES, site_copy


def _refusal(model: str = "Qwen4-35B-A3B-oQ4e-mtp", window: int = 32768) -> MinimumContextWindowError:
    return MinimumContextWindowError(
        f"Model {model} has a context window of {window:,} tokens, which is below the minimum "
        f"{MINIMUM_CONTEXT_LENGTH:,} required by Hermes Agent.  Start it with at least 64K context.",
        model=model, window=window, minimum=MINIMUM_CONTEXT_LENGTH,
        remedy="Start it with at least 64K context.",
    )


def test_refusal_is_not_classified_as_a_context_overflow():
    """The message says "context window", but the conversation is not too long — the server's
    window is. Compressing it cannot help, so the verdict must not ask for a compression."""
    classified = classify_api_error(
        _refusal(), provider="custom", model="Qwen4-35B-A3B-oQ4e-mtp")
    assert classified.reason.value == "context_window_too_small"
    assert classified.should_compress is False
    assert classified.retryable is False


def test_gateway_does_not_treat_the_refusal_as_an_overflow():
    """The overflow verdict drops the user's message instead of keeping it, so a route
    misconfiguration must never reach it."""
    from gateway.run_turn_context_overflow import is_context_overflow_exception

    assert is_context_overflow_exception(_refusal(), [], 0) is False


def test_copy_names_the_window_not_the_conversation():
    """The user must see the real cause and the real fix — not /compress and /new."""
    text = site_copy("context_window_too_small", model="Qwen4-35B-A3B-oQ4e-mtp", window=32768,
                     minimum=MINIMUM_CONTEXT_LENGTH, remedy="Start it with at least 64K context.")
    assert "32,768" in text and "64,000" in text
    assert "/compress" not in text and "/new" not in text
    assert "not a long conversation" in text
    assert "context_window_too_small" in SITE_FAILURE_CODES


def test_cli_init_failure_carries_the_same_copy():
    """The classic CLI builds the agent in-process, so its init copy must name the window too
    rather than the generic "couldn't start the model connection" lead."""
    from hermes_cli.cli_chat_error_copy import agent_init_failure_message

    text = agent_init_failure_message(_refusal())
    assert "32,768" in text and "not a long conversation" in text
    assert "/compress" not in text
