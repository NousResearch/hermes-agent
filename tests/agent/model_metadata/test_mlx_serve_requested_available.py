"""mlx-serve's "Prompt exceeds maximum context length: N tokens requested, M available" quotes the PROMPT
size and the room free unified memory leaves right now. Neither is the model's window: caching one shrank
a 262K session step by step until compression gave up."""

import pytest

from agent.model_metadata import (
    get_context_length_from_provider_error,
    parse_available_output_tokens_from_error,
    parse_context_limit_from_error,
)


@pytest.mark.parametrize("msg", [
    "Prompt exceeds maximum context length: 83846 tokens requested, 65536 available",
    "Prompt exceeds maximum context length: 25662 tokens requested, 25600 available",
    "Prompt exceeds maximum context length: 41237 tokens requested, 870 available",
])
def test_mlx_serve_requested_available_is_not_a_window(msg):
    assert parse_context_limit_from_error(msg) is None
    assert get_context_length_from_provider_error(msg, 262144) is None
    # An input overflow (compress), not an output-cap clamp.
    assert parse_available_output_tokens_from_error(msg) is None


def test_other_context_errors_still_parse():
    assert parse_context_limit_from_error("This model's maximum context length is 32768 tokens") == 32768
    assert parse_context_limit_from_error("model output limit of 16384 tokens") is None
