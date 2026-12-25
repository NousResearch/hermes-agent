"""Provider error wordings and structured fields that distinguish otherwise ambiguous responses."""

import pytest

from agent.error_classifier import FailoverReason, classify_api_error
from tests.agent.test_error_classifier import MockAPIError


class TestInvalidKeyAs400:
    """xAI and Google report a bad API key as HTTP 400, not 401; the credential is still the fault."""

    @pytest.mark.parametrize("message, body, provider", [
        ('Error code: 400 - {"code":"invalid-argument","error":"Incorrect API key provided. You can obtain '
         'an API key from https://console.x.ai."}',
         {"code": "invalid-argument", "error": "Incorrect API key provided."}, "xai"),
        ('Error code: 400 - {"error":{"code":400,"message":"API key not valid. Please pass a valid API key.",'
         '"status":"INVALID_ARGUMENT","details":[{"reason":"API_KEY_INVALID"}]}}',
         {"error": {"code": 400, "message": "API key not valid. Please pass a valid API key.",
                    "status": "INVALID_ARGUMENT", "details": [{"reason": "API_KEY_INVALID"}]}}, "gemini"),
    ])
    def test_400_invalid_key_rotates_like_401(self, message, body, provider):
        result = classify_api_error(MockAPIError(message, status_code=400, body=body), provider=provider)
        assert result.reason == FailoverReason.auth
        assert result.should_rotate_credential is True
        assert result.should_compress is False

    @pytest.mark.parametrize("message, body, provider", [
        ('Error code: 400 - {"code":"invalid-argument","error":"Unknown parameter: foo"}',
         {"code": "invalid-argument", "error": "Unknown parameter: foo"}, "xai"),
        # OpenRouter relaying the UPSTREAM's rejection of a BYOK key: the OpenRouter key itself is fine.
        ("Error code: 400 - Provider returned error",
         {"error": {"message": "Provider returned error", "code": 400, "metadata": {
             "raw": '{"error":{"message":"API key not valid. Please pass a valid API key."}}',
             "provider_name": "Google AI Studio"}}}, "openrouter"),
    ])
    def test_400_that_does_not_judge_this_key_does_not_rotate(self, message, body, provider):
        result = classify_api_error(MockAPIError(message, status_code=400, body=body), provider=provider)
        assert (result.reason, result.should_rotate_credential) == (FailoverReason.format_error, False)

    def test_native_gemini_list_body_key_rejection_rotates(self):
        """A list-wrapped JSON error body never reaches ``c.body``; the classifier must pick up the
        parsed ``error.details["reason"]`` attached by a native Gemini client and rotate."""
        body = [{"error": {"code": 400, "message": "Bad Request", "status": "INVALID_ARGUMENT", "details": [
            {"@type": "type.googleapis.com/google.rpc.ErrorInfo", "reason": "API_KEY_INVALID"}]}}]
        error = MockAPIError("Gemini HTTP 400 (INVALID_ARGUMENT): Bad Request", status_code=400, body=body)
        error.details = {"reason": "API_KEY_INVALID"}
        result = classify_api_error(error, provider="gemini")
        assert (result.reason, result.should_rotate_credential) == (FailoverReason.auth, True)

    @pytest.mark.parametrize("message, body, provider", [
        # LiteLLM proxy without a database cannot look up a virtual key (#150575).
        ("Error code: 400 - No connected db.", {"error": {"message": "No connected db.", "code": "400"}}, "custom"),
        ("Error code: 400 - No api key passed in.",
         {"error": {"message": "No api key passed in.", "type": "auth_error", "code": "400"}}, "custom"),
        # Gemini: only the structured ErrorInfo reason names the key; the message is generic (#150942).
        ("Gemini HTTP 400 (INVALID_ARGUMENT): Bad Request",
         {"error": {"code": 400, "message": "Bad Request", "status": "INVALID_ARGUMENT",
                    "details": [{"@type": "type.googleapis.com/google.rpc.ErrorInfo", "reason": "API_KEY_INVALID"}]}},
         "gemini"),
    ])
    def test_400_key_rejection_without_key_wording_rotates(self, message, body, provider):
        result = classify_api_error(MockAPIError(message, status_code=400, body=body), provider=provider)
        assert (result.reason, result.should_rotate_credential) == (FailoverReason.auth, True)


class TestInputLengthOverflowWordings:
    """DeepInfra and HF TGI word a context overflow without any 'input token(s)' / 'context length'
    phrase."""

    @pytest.mark.parametrize("status,message", [
        (400, 'Error code: 400 - {"detail":{"error":"requested input length 135000 exceeds maximum input length 131072"}}'),
        (400, 'Error code: 400 - {"error":{"message":"Input validation error: `inputs` tokens + `max_new_tokens` must '
              'be <= 131073. Given: 140000 `inputs` tokens and 4096 `max_new_tokens`","type":"invalid_request_error"}}'),
        # TGI/TEI answer validation errors with 422.
        (422, 'Input validation error: `inputs` must have less than 4096 tokens. Given: 5000'),
        (422, 'Input validation error: `inputs` tokens + `max_new_tokens` must be <= 16000. Given: 220616 `inputs` tokens'),
        # DashScope / Model Studio.
        (400, '<400> InternalError.Algo.InvalidParameter: Range of input length should be [1, 129024]'),
        # SiliconFlow code 20015.
        (400, 'Error code: 400 - {"code":20015,"message":"length of prompt_tokens (51353) must be less than '
              'max_seq_len (32768).","data":null}'),
    ])
    def test_input_length_rejection_compresses(self, status, message):
        result = classify_api_error(MockAPIError(message, status_code=status), provider="custom")
        assert result.reason == FailoverReason.context_overflow
        assert result.should_compress is True

    @pytest.mark.parametrize("status,message", [
        (422, 'Input validation error: `temperature` must be strictly positive'),
        (400, '<400> InvalidParameter: Range of top_p should be (0.0, 1.0]'),
    ])
    def test_sibling_validation_rejections_stay_format_errors(self, status, message):
        result = classify_api_error(MockAPIError(message, status_code=status), provider="custom")
        assert result.reason == FailoverReason.format_error


@pytest.mark.parametrize("code", ["invalid_type", "integer_below_min_value"])
@pytest.mark.parametrize("wrapped", [False, True])
def test_bad_max_tokens_is_not_a_prompt_overflow(code, wrapped):
    payload = {"message": "Invalid max_tokens", "code": code, "param": "max_tokens"}
    error = MockAPIError(payload["message"], status_code=400, body={"error": payload} if wrapped else payload)
    result = classify_api_error(error, provider="custom", approx_tokens=90000)
    assert (result.reason, result.should_compress, result.retryable) == (FailoverReason.format_error, False, False)


class TestOverflowByErrorCode:
    """A gateway that hides the provider's wording still names the overflow in ``error.code``."""

    @pytest.mark.parametrize("status", [400, None])
    @pytest.mark.parametrize("code", ["context_length_exceeded", "context_window_exceeded"])
    @pytest.mark.parametrize("message", ["request was rejected by the upstream gateway",
                                         "INVALID_REQUEST_BODY: request rejected by upstream"])
    def test_overflow_code_compresses_under_generic_message(self, status, code, message):
        body = {"error": {"message": message, "type": "invalid_request_error", "code": code}}
        error = MockAPIError(message, status_code=status, body=body)
        result = classify_api_error(error, provider="custom")
        assert (result.reason, result.should_compress) == (FailoverReason.context_overflow, True)

    def test_overflow_code_on_429_stays_a_rate_limit(self):
        body = {"error": {"message": "slow down", "code": "context_length_exceeded"}}
        result = classify_api_error(MockAPIError("slow down", status_code=429, body=body), provider="custom")
        assert (result.reason, result.should_compress) == (FailoverReason.rate_limit, False)


class TestStructured404:
    @pytest.mark.parametrize(
        "body",
        [
            pytest.param({"src": "llama-swap", "error": {
                "type": "invalid_request_error", "code": "not_found", "param": None,
                "message": "no router for requested model",
            }}, id="llama-swap-wire"),
            pytest.param({"type": "invalid_request_error", "code": "not_found", "param": None,
                          "message": "no router for requested model"}, id="llama-swap-sdk"),
            pytest.param({"error": {"code": "model_not_found", "message": "No match"}}, id="explicit-code"),
            pytest.param({"code": "invalid_model", "message": "No match"}, id="explicit-sdk-code"),
            pytest.param({"type": "invalid_request_error", "code": "not_found", "param": "model",
                          "message": "No match"}, id="model-param"),
            pytest.param({"error": {"type": "invalid_request_error", "param": "model",
                                    "message": "No match"}}, id="model-param-no-code"),
        ],
    )
    def test_404_structured_model_miss_falls_back_without_retry(self, body):
        result = classify_api_error(MockAPIError("Not Found", status_code=404, body=body), provider="custom")
        assert result.reason == FailoverReason.model_not_found
        assert result.retryable is False
        assert result.should_fallback is True

    @pytest.mark.parametrize(
        "status, fields, message, reason",
        [
            pytest.param(404, {"type": "invalid_request_error", "code": "not_found", "param": None},
                         "No route for /v1/chat/completions", FailoverReason.unknown, id="structured-wrong-path"),
            pytest.param(404, {"type": "invalid_request_error"},
                         "No match", FailoverReason.unknown, id="generic-type"),
            pytest.param(404, {"code": "not_found"}, "No match", FailoverReason.unknown, id="generic-code"),
            pytest.param(404, {"type": "invalid_request_error", "code": "not_found", "param": "file_id"},
                         "No match", FailoverReason.unknown, id="other-resource"),
            pytest.param(404, {"type": "invalid_request_error", "code": "route_not_found", "param": "model"},
                         "No match", FailoverReason.unknown, id="conflicting-code"),
            pytest.param(None, {"type": "invalid_request_error", "code": "not_found", "param": None},
                         "no router for requested model", FailoverReason.unknown, id="no-status"),
            pytest.param(503, {"type": "invalid_request_error", "code": "not_found", "param": None},
                         "no router for requested model", FailoverReason.overloaded, id="other-status"),
            pytest.param(404, {}, "no router for requested model", FailoverReason.unknown, id="prose-alone"),
            pytest.param(404, {"type": "invalid_request_error", "code": "not_found", "param": "model"},
                         "Insufficient credits", FailoverReason.billing, id="billing-precedence"),
        ],
    )
    def test_generic_not_found_preserves_existing_recovery(self, status, fields, message, reason):
        error = MockAPIError(message, status_code=status, body={"error": {**fields, "message": message}})
        result = classify_api_error(error, provider="custom")
        assert result.reason == reason
        if reason == FailoverReason.unknown:
            assert result.retryable is True
            assert result.should_fallback is False


class TestModelIdBetweenTheWords:
    """A server that names the missing model between "model" and "not found" matches no fixed phrase.
    llama-server's 400 is a row in ``test_error_classifier_observed.py``; this is Ollama's 404, which
    was retried as an unknown error."""

    def test_ollama_404_for_a_model_it_does_not_have_is_model_not_found(self):
        body = {"error": {"message": 'model "llama3.1-8b" not found, try pulling it first', "type": "api_error",
                          "param": None, "code": None}}
        error = MockAPIError(f"Error code: 404 - {body}", status_code=404, body=body)
        result = classify_api_error(error, provider="custom")
        assert (result.reason, result.retryable, result.should_fallback) == (FailoverReason.model_not_found, False, True)
