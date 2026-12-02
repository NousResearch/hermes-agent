"""A 402 for a credit cap set on ONE model benches that model only, not the whole key.

Some OpenAI-compatible providers let a user cap each model's credits per billing period. Past the cap one answers
HTTP 402 ``type: model_credit_limit_reached`` and says the key's other models are not affected.
That is billing (never retried), but scoped to the model: the pool must keep the key usable for
every other model instead of exhausting it for an hour, and bench the capped model until the
reset the body names.
"""
import json
import time
import types
from datetime import UTC, datetime, timedelta
from unittest.mock import MagicMock

import pytest

from agent.agent_runtime_helpers import extract_api_error_context, recover_with_credential_pool
from agent.error_classifier import FailoverReason, classify_api_error
from agent.turn_recovery import _pool_error_context

BASE_URL = "https://llm.example/v1"
CAPPED = "big-model"
OTHER = "small-model"
KEY = "test-api-key"


class _Err(Exception):
    def __init__(self, status, body):
        self.status_code = status
        self.body = body
        self.response = types.SimpleNamespace(status_code=status, headers={}, text=json.dumps(body), json=lambda: body)
        self.message = f"Error code: {status} - {json.dumps(body)}"
        super().__init__(self.message)


def _reset(days=10):
    return (datetime.now(UTC) + timedelta(days=days)).replace(second=0, microsecond=0)


def _cap_402(reset, *, with_type=True):
    message = (
        f"You reached the 300-credit limit you set for {CAPPED} this period (312.4 used). "
        f"Raise or remove it at https://cloud.example/dashboard?limits={CAPPED}, or wait until "
        f"{reset:%Y-%m-%d %H:%M} UTC. Your other models are not affected."
    )
    error = {"message": message, "param": "", "code": "402"}
    if with_type:
        error["type"] = "model_credit_limit_reached"
    return _Err(402, {"error": error})


def _classify(err, model=CAPPED):
    return classify_api_error(err, provider="custom", model=model, base_url=BASE_URL)


def test_cap_is_non_retryable_billing_scoped_to_the_model_with_its_reset():
    reset = _reset()
    verdict = _classify(_cap_402(reset))
    assert verdict.reason == FailoverReason.billing
    assert not verdict.retryable and verdict.should_fallback and verdict.should_rotate_credential
    assert verdict.error_context["model_credit_limit"] is True
    assert verdict.error_context["reset_at"] == pytest.approx(reset.timestamp())


def test_the_providers_wording_alone_marks_the_cap():
    verdict = _classify(_cap_402(_reset(), with_type=False))
    assert verdict.reason == FailoverReason.billing and verdict.error_context["model_credit_limit"] is True


def test_a_reset_already_past_is_not_kept():
    verdict = _classify(_cap_402(_reset(days=-1)))
    assert verdict.error_context["model_credit_limit"] is True and "reset_at" not in verdict.error_context


def test_an_account_wide_402_is_unchanged():
    verdict = _classify(_Err(402, {"error": {"message": "Insufficient credits. Top up your credits.",
                                             "type": "insufficient_balance", "code": "insufficient_balance"}}))
    assert verdict.reason == FailoverReason.billing and not verdict.retryable
    assert "model_credit_limit" not in verdict.error_context


@pytest.fixture
def pool(tmp_path, monkeypatch):
    home = tmp_path / "hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    import hermes_constants
    hermes_constants._default_hermes_root_memo = None  # type: ignore[attr-defined]
    (home / "auth.json").write_text(json.dumps({"version": 1}))
    import hermes_yaml as yaml
    (home / "config.yaml").write_text(yaml.safe_dump({
        "custom_providers": [{"name": "Llm.example", "base_url": BASE_URL, "api_key": KEY}],
        "model": {"provider": "custom", "base_url": BASE_URL, "default": OTHER},
    }))
    from agent.credential_pool import load_pool
    return load_pool("custom:llm.example")


def _recover(pool, err):
    """Drive the production path: classifier verdict -> turn recovery's pool context -> pool rotation."""
    verdict = _classify(err)
    entry = pool.entries()[0]
    agent = types.SimpleNamespace(
        provider="custom", model=CAPPED, base_url=BASE_URL, api_key=KEY, _credential_pool=pool,
        _credential_pool_entry_id=entry.id, _swap_credential=MagicMock(return_value=True),
    )
    context = _pool_error_context(agent, verdict, extract_api_error_context(err))
    return recover_with_credential_pool(
        agent, status_code=402, has_retried_429=False, classified_reason=verdict.reason, error_context=context,
    )


def test_cap_benches_only_the_capped_model_until_the_stated_reset(pool):
    reset = _reset()
    assert pool.select(model=OTHER) is not None

    # Sole key: nothing to rotate to, so the caller falls back; the key itself stays healthy.
    assert _recover(pool, _cap_402(reset)) == (False, False)

    entry = pool.entries()[0]
    assert entry.last_status is None
    assert set(entry.model_cooldowns) == {CAPPED}
    assert entry.model_cooldowns[CAPPED] == pytest.approx(reset.timestamp())
    assert pool.select(model=OTHER) is not None
    assert pool.select(model=CAPPED) is None


def test_an_account_wide_402_still_benches_the_key(pool):
    err = _Err(402, {"error": {"message": "Insufficient credits. Top up your credits.",
                               "type": "insufficient_balance", "code": "insufficient_balance"}})
    _recover(pool, err)
    entry = pool.entries()[0]
    assert entry.last_status == "exhausted" and not entry.model_cooldowns
    assert pool.select(model=OTHER) is None
    assert entry.last_status_at <= time.time()
