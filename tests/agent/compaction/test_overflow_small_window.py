"""A server window below Hermes' minimum is reported, never adopted or saved."""

from types import SimpleNamespace

import pytest

from agent.compaction.context_compressor import ContextCompressor
from agent.compaction.policy import stated_window
from agent.error_classifier import FailoverReason, classify_api_error
from agent.model_metadata import MINIMUM_CONTEXT_LENGTH, get_cached_context_length
from agent.turn_overflow import _adopt_provider_context_limit

_URL = "http://127.0.0.1:1234/v1"
_ERROR = (
    "The number of tokens to keep from the initial prompt is greater than the context length "
    "(n_keep: 999999 >= n_ctx: {n})"
)


@pytest.mark.parametrize("window,stated,adopted", [
    (262_144, 8192, None),
    (262_144, MINIMUM_CONTEXT_LENGTH, MINIMUM_CONTEXT_LENGTH),
    (32_768, 16_384, 16_384),  # LM Studio pinned below the minimum on purpose keeps adapting
])
def test_only_usable_windows_are_adopted_and_saved(window, stated, adopted):
    """Saving 8192 refused the model on every later start, even after a reload with more context. A pinned
    sub-minimum window shrinks for the session, but its number is not saved either."""
    notices = []
    agent = SimpleNamespace(
        model="local-m", base_url=_URL, provider="custom", api_key="", api_mode="chat_completions", log_prefix="",
        context_compressor=ContextCompressor(model="local-m", config_context_length=window, quiet_mode=True),
        _buffer_vprint=notices.append,
    )
    # ``_Recovery``'s surface: the overflow verdict sizes the full request through ``request_tokens()``.
    state = SimpleNamespace(agent=agent, approx_tokens=300_000, request_tokens=lambda: 300_000)
    assert _adopt_provider_context_limit(state, _ERROR.format(n=stated), window) == adopted
    assert agent.context_compressor.context_length == (adopted or window)
    assert get_cached_context_length("local-m", _URL) == (adopted if stated >= MINIMUM_CONTEXT_LENGTH else None)
    assert any(f"{stated:,}" in line for line in notices)


def test_every_readable_overflow_wording_reaches_recovery():
    """Recovery reads the window only from errors classified as an overflow."""
    from tests.agent.compaction.test_session_turn_wiring import _OVERFLOW_TEMPLATES

    for template in _OVERFLOW_TEMPLATES:
        error = RuntimeError(template.format(n=65_536))
        error.status_code = 400
        assert classify_api_error(error, provider="custom", model="m").reason is FailoverReason.context_overflow, template


@pytest.mark.parametrize("error", [
    "Your context length (90000 tokens) plus max_tokens (60000) exceeds what this model can hold",
    "The input exceeds maximum input length 100000 characters",
    "This request exceeds the limit of 100000 bytes; the context window is unaffected",
])
def test_unrelated_numbers_are_never_read_as_the_window(error):
    """The request's own size and a character or byte cap would shrink a larger real window for good."""
    assert stated_window(error) is None
