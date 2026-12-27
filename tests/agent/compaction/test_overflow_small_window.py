"""A server window below Hermes' minimum is reported, never adopted or saved."""

from types import SimpleNamespace

import pytest

from agent.context_compressor import ContextCompressor
from agent.model_metadata import MINIMUM_CONTEXT_LENGTH, get_cached_context_length
from agent.turn_overflow import _adopt_provider_context_limit

_URL = "http://127.0.0.1:1234/v1"
_ERROR = (
    "The number of tokens to keep from the initial prompt is greater than the context length "
    "(n_keep: 999999 >= n_ctx: {n})"
)


@pytest.mark.parametrize("stated,adopted", [(8192, None), (MINIMUM_CONTEXT_LENGTH, MINIMUM_CONTEXT_LENGTH)])
def test_only_usable_windows_are_adopted_and_saved(stated, adopted):
    """Saving 8192 refused the model on every later start, even after a reload with more context."""
    notices = []
    agent = SimpleNamespace(
        model="local-m", base_url=_URL, provider="custom", api_key="", api_mode="chat_completions", log_prefix="",
        context_compressor=ContextCompressor(model="local-m", config_context_length=262_144, quiet_mode=True),
        _buffer_vprint=notices.append,
    )
    state = SimpleNamespace(agent=agent, approx_tokens=300_000)
    assert _adopt_provider_context_limit(state, _ERROR.format(n=stated), 262_144) == adopted
    assert agent.context_compressor.context_length == (adopted or 262_144)
    assert get_cached_context_length("local-m", _URL) == adopted
    assert any(f"{stated:,}" in line for line in notices)
