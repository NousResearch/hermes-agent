"""A 403 whose refusal is written in a script these phrase lists cannot match is not a bad key.

polza.ai relays its output moderator as ``403 FORBIDDEN`` with a Russian body, and it was reported
as a credential problem: ``_status_403`` falls through to the auth default whenever no English
phrase matches, and every list it consults is English (#159038). The same class covers any refusal
in a script Hermes cannot read — the number of providers × wordings × languages is unbounded, so a
longer list cannot close it.

The verdict changes, the recovery does not: ``provider_policy_blocked`` and ``auth`` are both
non-retryable with a fallback and without credential rotation, so nothing about the session moves.
Only the advice stops blaming a key that works. An ASCII body keeps the documented 403-as-auth
default, so no existing provider changes behaviour.
"""

import json

import httpx
import openai
import pytest

from agent.error_classifier import FailoverReason, classify_api_error

BASE_URL = "http://localhost:20128/v1"


class _APIError(Exception):
    """Simulates an SDK status error carrying an already-parsed JSON body."""

    def __init__(self, status_code, body):
        super().__init__(f"Error code: {status_code} - {json.dumps(body, ensure_ascii=False)}")
        self.status_code = status_code
        self.body = body


def _sdk_error(status_code, body):
    """The exception the OpenAI SDK raises for this response (it unwraps ``body["error"]``)."""
    response = httpx.Response(status_code, json=body, request=httpx.Request("POST", BASE_URL))
    return openai.OpenAI(api_key="test", base_url=BASE_URL)._make_status_error_from_response(response)


@pytest.fixture(params=[_APIError, _sdk_error], ids=["wrapped-body", "sdk"])
def make_error(request):
    return request.param


def _refusal(message, code="FORBIDDEN"):
    return {"error": {"code": code, "message": message, "trace_id": "4a93c158"}}


REFUSALS = {
    "russian": "Генерация отклонена модерацией: измените промпт или изображения",
    "chinese": "内容被过滤，请修改提示词",
    "arabic": "تم رفض المحتوى المرفق",
}


@pytest.mark.parametrize("message", REFUSALS.values(), ids=list(REFUSALS))
def test_non_latin_refusal_is_policy_blocked_not_a_bad_key(make_error, message):
    result = classify_api_error(
        make_error(403, _refusal(message)),
        provider="custom",
        model="deepseek/deepseek-v4.1-flash-1017",
        base_url="https://polza.ai/api/v1",
    )

    assert result.reason == FailoverReason.provider_policy_blocked
    # The recovery the auth default gave: fall back, never bench the credential.
    assert result.retryable is False
    assert result.should_fallback is True
    assert result.should_rotate_credential is False


@pytest.mark.parametrize("message", ["Access denied", "Forbidden", "You do not have access to this resource"])
def test_ascii_403_keeps_the_documented_auth_default(make_error, message):
    result = classify_api_error(make_error(403, _refusal(message)), provider="custom", model="gpt-5")

    assert result.reason == FailoverReason.auth


def test_typographic_english_body_keeps_the_auth_default(make_error):
    # Curly quotes and em dashes are non-ASCII code points but not letters: an English refusal that
    # happens to be typeset must not read as a language Hermes cannot parse.
    body = _refusal("Access to “premium” models denied — ask an admin")

    result = classify_api_error(make_error(403, body), provider="custom", model="gpt-5")

    assert result.reason == FailoverReason.auth


def test_credential_evidence_wins_over_the_script(make_error):
    # The rule covers refusals Hermes cannot read, not every 403 that happens to be translated.
    body = _refusal("Неверный ключ доступа: API key not valid")

    result = classify_api_error(make_error(403, body), provider="custom", model="gpt-5")

    assert result.reason == FailoverReason.auth


def test_structured_auth_code_in_a_non_latin_body_is_auth(make_error):
    body = _refusal("Ключ недействителен", code="invalid_api_key")

    result = classify_api_error(make_error(403, body), provider="custom", model="gpt-5")

    assert result.reason == FailoverReason.auth


def test_structured_permission_refusal_stays_policy_blocked(make_error):
    body = {"error": {"type": "permission_error", "code": "insufficient_quota", "message": "Not allowed"}}

    result = classify_api_error(make_error(403, body), provider="custom", model="gpt-5")

    assert result.reason == FailoverReason.provider_policy_blocked


def test_real_401_is_still_auth(make_error):
    body = {"error": {"message": "Incorrect API key provided: sk-...", "type": "invalid_request_error"}}

    result = classify_api_error(make_error(401, body), provider="openai", model="gpt-5")

    assert result.reason == FailoverReason.auth
