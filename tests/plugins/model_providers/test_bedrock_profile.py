"""A Bedrock outage can arrive as a ConverseStream error after HTTP headers (#153021)."""

from agent.error_classifier import TRANSIENT_REASONS, FailoverReason, classify_api_error


class StreamError(Exception):
    """The botocore EventStreamError response shape, without the optional SDK."""

    def __init__(self, code, message):
        super().__init__(message)
        self.response = {"Error": {"Code": code, "Message": message}}


def test_converse_stream_unavailable_enters_outage_recovery():
    error = StreamError("serviceUnavailableException", "Bedrock is unable to process your request.")
    verdict = classify_api_error(error, provider="bedrock")
    assert verdict.reason == FailoverReason.overloaded
    assert verdict.retryable and verdict.reason in TRANSIENT_REASONS
    assert classify_api_error(error, provider="openai").reason == FailoverReason.unknown


def test_converse_stream_validation_error_does_not_enter_outage_recovery():
    error = StreamError("validationException", "Invalid serviceUnavailableException field")
    assert classify_api_error(error, provider="bedrock").reason not in TRANSIENT_REASONS
