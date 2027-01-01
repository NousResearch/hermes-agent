"""A LiteLLM-style gateway answers a spent budget with 400, 422 or 429 depending on its release and config. All of
them mean the same: this key is out until the budget resets or is raised (#166122)."""

import json
import time
from types import SimpleNamespace

import httpx
import openai
import pytest

from agent.agent_runtime_helpers import extract_api_error_context, recover_with_credential_pool
from agent.auxiliary_client import _recover_provider_pool
from agent.credential_pool import _exhausted_until, load_pool
from agent.credential_pool_errors import TRANSIENT_BACKOFF_SECONDS
from agent.error_classifier import FailoverReason, classify_api_error
from agent.turn_recovery import _pool_error_context, nonretryable_client_error_result

SENTENCE = "Budget has been exceeded! Team=core Current cost: 52.1, Max budget: 50.0"


KEYS = ["saved-key-0000", "saved-key-0001", "saved-key-0002"]
HERE, ELSEWHERE = "http://gateway.test/v1", "http://other-gateway.test/v1"


def _save_keys(home, provider, *rows) -> None:
    """Save one key per row (what differs from a plain key of this gateway)."""
    (home / "config.yaml").write_text(json.dumps({"custom_providers": [{"name": "gw", "base_url": HERE}]}))
    (home / "auth.json").write_text(json.dumps({"version": 1, "credential_pool": {provider: [
        {"id": key, "label": key, "auth_type": "api_key", "source": "manual", "priority": i, "access_token": key,
         "base_url": HERE, **row} for i, (key, row) in enumerate(zip(KEYS, rows))]}}))


def _rests(provider) -> list[int]:
    """Seconds each saved key rests, as the next process reads it."""
    now = time.time()
    return [round((_exhausted_until(entry) or now) - now) for entry in load_pool(provider).entries()]


def _recover_turn(error, key, pool=None) -> bool:
    agent = SimpleNamespace(_credential_pool=pool or load_pool("custom:gw"), provider="custom", requested_provider="custom:gw",
                            base_url=HERE, model="m", api_key=key, _swap_credential=lambda entry: True)
    verdict = classify_api_error(error, provider="custom", model="m")
    return recover_with_credential_pool(
        agent, status_code=error.status_code, has_retried_429=False, classified_reason=verdict.reason,
        error_context=_pool_error_context(agent, verdict, extract_api_error_context(error)))[0]


def _recover_side_task(error, key) -> bool:
    return _recover_provider_pool("openai-api", error, failed_api_key=key, base_url=HERE,
                                  verdict=classify_api_error(error, provider="openai-api", model="m"))


def _refusal(status: int, **error) -> openai.APIStatusError:
    """The exception the OpenAI SDK raises for this answer (it unwraps ``body["error"]``)."""
    request = httpx.Request("POST", "http://gateway.test/v1/chat/completions")
    return openai.OpenAI(api_key="test")._make_status_error_from_response(
        httpx.Response(status, request=request, json={"error": error}))


@pytest.mark.parametrize("status, today", [
    (400, FailoverReason.format_error), (422, FailoverReason.format_error), (429, FailoverReason.rate_limit)])
def test_a_spent_gateway_budget_is_billing_whatever_its_status(status, today, tmp_path, monkeypatch):
    code = str(status)
    for error in (
        {"message": SENTENCE, "type": "budget_exceeded", "param": None, "code": code},
        {"message": "ExceededBudget: Key over 12h budget. Spend=3.4, Limit=3.0", "type": "budget_exceeded", "code": code},
        {"message": "LiteLLM Team: core, exceeded budget for model=gpt-5", "type": "budget_exceeded", "code": code},
        {"message": "Key over budget", "code": "budget_exceeded"},
        {"message": SENTENCE, "type": "invalid_request_error", "litellm_error_type": "budget_exceeded"},
        {"message": SENTENCE, "type": "api_error"},
    ):
        verdict = classify_api_error(_refusal(status, **error), provider="custom", model="m")
        assert (verdict.reason, verdict.retryable, verdict.should_rotate_credential, verdict.should_fallback) == (
            FailoverReason.billing, False, True, True), error
    # An ordinary refusal with the same status keeps its verdict, also when it quotes the sentence back.
    quoting = {"message": f"Invalid value for messages[0]: '{SENTENCE}'", "type": "invalid_request_error", "code": code}
    assert classify_api_error(_refusal(status, **quoting), provider="custom", model="m").reason is today
    # A raised budget must work on the next message: a key rests only while another one can take over, and briefly.
    # An ordinary billing refusal keeps its long rest on every key.
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    spent = _refusal(status, message="Budget limit exceeded for this key", type="budget_exceeded", code=code)
    unpaid = _refusal(402, message="Insufficient credits", code="402")
    brief = pytest.approx(TRANSIENT_BACKOFF_SECONDS[0], abs=5)
    for recover, provider in ((_recover_turn, "custom:gw"), (_recover_side_task, "openai-api")):
        _save_keys(tmp_path, provider, {}, {})
        assert [recover(spent, key) for key in KEYS[:2]] == [True, False]  # the second key is tried in the same turn
        assert _rests(provider) == [brief, 0]
        _save_keys(tmp_path, provider, {}, {})
        assert [recover(unpaid, key) for key in KEYS[:2]] == [True, False]
        assert min(_rests(provider)) > 3000
        # "Another one can take over" means at this gateway (a key may name none) and for this model.
        for rows, recovered, rests in (
            ([{}, {"base_url": ELSEWHERE}], False, [0, 0]),
            ([{"base_url": None}, {"base_url": ELSEWHERE}], False, [0, 0]),
            ([{}, {"base_url": ELSEWHERE}, {}], True, [brief, 0, 0]),
            ([{}, {"model_cooldowns": {"another-model": time.time() + 3000}}], True, [brief, 0]),
        ):
            _save_keys(tmp_path, provider, *rows)
            assert (recover(spent, KEYS[0]), _rests(provider)) == (recovered, rests), (provider, rows)
    # Two open chats on different keys, both spent: the second one sees that the first key already rests.
    for first, second in ((0, 1), (1, 0)):
        _save_keys(tmp_path, "custom:gw", {}, {})
        chats = [load_pool("custom:gw"), load_pool("custom:gw")]
        assert [_recover_turn(spent, KEYS[i], chat) for i, chat in zip((first, second), chats)] == [True, False]
        assert (_rests("custom:gw")[first], _rests("custom:gw")[second]) == (brief, 0)


class _Agent:
    log_prefix = ""
    verbose = False

    def _summarize_api_error(self, error):
        return f"HTTP {error.status_code}: {error.body['message']}"

    def __getattr__(self, name):  # status/persist/print helpers the terminal path calls
        return lambda *args, **kwargs: None


def test_the_reply_names_the_gateway_budget_and_offers_no_top_up():
    error = _refusal(422, message=SENTENCE, type="budget_exceeded", code="422")
    result = nonretryable_client_error_result(
        _Agent(), error, classify_api_error(error, provider="custom", model="m"), status_code=422, api_kwargs=None,
        api_messages=[], messages=[], conversation_history=None, api_call_count=1, approx_tokens=10,
        provider="custom", base_url="http://gateway.test/v1", model="m")
    reply = result["final_response"]
    assert "budget for this key is used up" in reply and SENTENCE in reply
    assert "credits" not in reply.lower() and not result.get("billing_block")
    assert result["failure_reason"] == "billing"
