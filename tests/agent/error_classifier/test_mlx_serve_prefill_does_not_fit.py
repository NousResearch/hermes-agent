"""mlx-serve refuses a prompt at prefill when free GPU memory cannot hold it (PrefillDoesNotFit). Its
"Reduce the prompt length" tail reads like a context overflow, but free memory decided it, so
compressing cannot help: it is a memory ceiling (overloaded: retry, then fall back)."""

from types import SimpleNamespace

import pytest

from agent.error_classifier import FailoverReason, classify_api_error


class MockAPIError(Exception):
    def __init__(self, message, status_code=None):
        super().__init__(message)
        self.status_code = status_code
        self.body = {}
        self.response = SimpleNamespace(headers={})


@pytest.mark.parametrize("message,status_code", [
    # Mid-stream (no status) with the full wording
    ("This prompt (18389 tokens) does not fit in GPU memory even after freeing the prefix cache: "
     "it requires ~2108MB GPU memory but only ~328MB is available. It was refused before any "
     "work started. Reduce the prompt length, lower --ctx-size, or free memory on the machine.", None),
    # As a 400 with the short wording
    ("This prompt (159398 tokens) does not fit in GPU memory even after freeing the prefix "
     "cache. Reduce the prompt length, lower --ctx-size, or free memory on the machine.", 400),
    # Only the error code survives
    ("responses error: PrefillDoesNotFit", None),
])
def test_prefill_does_not_fit_is_a_memory_ceiling(message, status_code):
    result = classify_api_error(MockAPIError(message, status_code), provider="custom")
    assert result.reason == FailoverReason.overloaded
    assert result.should_compress is False
    assert result.should_rotate_credential is False
