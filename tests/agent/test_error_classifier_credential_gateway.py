"""A credential gateway's "no credential for this host" is not a rejected key or sign-in.

Some setups put a credential-injecting gateway in front of the provider: Hermes holds a
placeholder key and the gateway adds the real one. When its vault has no credential for the
call, the gateway answers 401 with the top-level label ``{"error": "credential_not_found"}``.
That used to read as ``auth`` and tell the user to sign in again or run ``hermes setup``, which
cannot help: the key Hermes holds was never judged.
"""
import pytest

from agent.error_classifier import classify_api_error
from agent.turn_failure_copy import CREDENTIAL_GATEWAY_COPY, credential_gateway_missing, nonretryable_copy


class _APIError(Exception):
    def __init__(self, message, status_code, body):
        super().__init__(message)
        self.status_code = status_code
        self.body = body


GATEWAY_BODY = {
    "error": "credential_not_found",
    "message": "No credential for api.example.com. Connect it at https://gateway.example/connect",
}


def _gateway_error():
    return _APIError("Error code: 401 - " + str(GATEWAY_BODY), 401, GATEWAY_BODY)


@pytest.mark.parametrize("provider", ["anthropic", "openai-api", "openrouter"])
def test_gateway_missing_credential_is_flagged(provider):
    error = _gateway_error()
    assert classify_api_error(error, provider=provider).is_auth is True
    assert credential_gateway_missing(error) is True


@pytest.mark.parametrize("provider", ["anthropic", "openai-api"])
def test_copy_points_at_the_vault_and_repeats_nothing_from_the_gateway(provider):
    error = _gateway_error()
    result = classify_api_error(error, provider=provider)
    copy = nonretryable_copy(result, provider=provider, model="some-model", summary=str(error), api_error=error)
    assert copy == CREDENTIAL_GATEWAY_COPY
    for wrong in ("hermes auth", "hermes setup", "Sign in again", "API key", "gateway.example", "api.example.com"):
        assert wrong not in copy


@pytest.mark.parametrize(
    "body",
    [
        {"error": {"type": "authentication_error", "message": "invalid x-api-key"}},
        {"error": {"code": "credential_not_found", "message": "provider object, not the gateway label"}},
        {"type": "error", "error": {"type": "authentication_error", "message": "credential_not_found"}},
    ],
)
def test_a_provider_auth_error_keeps_the_normal_copy(body):
    error = _APIError("Error code: 401 - " + str(body), 401, body)
    result = classify_api_error(error, provider="anthropic")
    assert result.is_auth is True
    assert credential_gateway_missing(error) is False
    copy = nonretryable_copy(result, provider="anthropic", model="some-model", summary="invalid x-api-key", api_error=error)
    assert copy != CREDENTIAL_GATEWAY_COPY
    assert "Provider said: invalid x-api-key" in copy


def test_a_non_auth_failure_is_never_given_the_gateway_copy():
    error = _APIError("boom", 404, GATEWAY_BODY)
    result = classify_api_error(error, provider="anthropic")
    if not result.is_auth:
        copy = nonretryable_copy(result, provider="anthropic", model="some-model", summary="boom", api_error=error)
        assert copy != CREDENTIAL_GATEWAY_COPY


def test_no_error_object_means_no_gateway_verdict():
    assert credential_gateway_missing(None) is False
    assert credential_gateway_missing(ValueError("credential_not_found")) is False
