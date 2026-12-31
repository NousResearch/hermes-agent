"""Bedrock (botocore ``ClientError``) failures reach the shared classifier whole (#121294).

botocore keeps the HTTP status and the error text in a ``response`` dict, not in attributes. The
SDK-free stand-in mirrors that shape (boto3 is not in the unit-test environment); the real-SDK case
is ``tests/e2e/core/providers/test_native_bedrock_converse_faults.py``.
"""

import pytest

from agent.error_classifier import FailoverReason, classify_api_error
from run_agent import AIAgent


class ClientError(Exception):
    def __init__(self, message: str):
        self.response = {
            "Error": {"Code": "ValidationException", "Message": message},
            "ResponseMetadata": {"HTTPStatusCode": 400},
        }
        super().__init__(f"An error occurred (ValidationException) when calling the ConverseStream operation: {message}")


@pytest.mark.parametrize(
    ("message", "reason", "compress"),
    [
        ("malformed input request: #/messages/3: extraneous key [foo] is not permitted", FailoverReason.format_error, False),
        ("Input is too long for requested model.", FailoverReason.context_overflow, True),
    ],
)
def test_large_conversation_compresses_only_for_a_real_overflow(message, reason, compress):
    error = ClientError(message)
    result = classify_api_error(error, provider="bedrock", model="m", num_messages=100, approx_tokens=100_000)

    assert (result.status_code, result.reason, result.should_compress) == (400, reason, compress)
    assert AIAgent._summarize_api_error(error).startswith("HTTP 400: ")
