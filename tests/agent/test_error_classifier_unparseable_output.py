"""An error about output the model just generated is retried; a 400 about our request is not."""

import pytest

from agent.error_classifier import TRANSIENT_REASONS, classify_api_error


class _ApiError(Exception):
    def __init__(self, message, code):
        super().__init__(message)
        self.status_code = 400
        self.body = {"error": {"message": message, "type": "invalid_request_error", "code": code}}


@pytest.mark.parametrize("message,code,retried", [
    ("Failed to call a function. Please adjust your prompt. See 'failed_generation' for more details.",
     "tool_use_failed", True),
    ("Failed to call a function. Please adjust your prompt. See 'failed_generation' for more details.", None, True),
    ("Failed to call a function. {'failed_generation': 'if finish_reason == \"content_filter\": invalid_encrypted_content'}",
     "tool_use_failed", True),
    ("Malformed Qwen4 tool call: text outside a parameter", "invalid_parameter", True),
    ("The model produced output that does not match the expected peg-native format", None, True),
    ("Invalid schema for function 'read_file'", "invalid_function_parameters", False),
    ("invalid tool call arguments", None, False),
])
def test_only_unparseable_model_output_is_resampled(message, code, retried):
    error = _ApiError(message, code)
    verdict = classify_api_error(error, provider="custom", model="m")
    assert verdict.retryable is retried
    if retried:
        error.status_code = 500  # llama.cpp may send it as a server error
        verdict = classify_api_error(error, provider="custom", model="m")
        assert verdict.retryable
    # Never an outage: that would keep a model that always fails waiting for minutes.
    assert verdict.reason not in TRANSIENT_REASONS
