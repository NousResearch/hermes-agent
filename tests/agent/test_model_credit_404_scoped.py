"""A zero-credit Nous credential answers 404 ``insufficient_credits_for_paid_model`` for a
paid model.

That refusal is about the model, not the key: a ``:free`` model on the same credential keeps
serving, so the pool must bench only (credential, model) and rotate to the next credential for
that model. Reproduced the shipped bug: after the 404 the entry was ``exhausted`` (1 h) and the
free model was benched with it.
"""
import json
import types

import pytest

from agent.error_classifier import FailoverReason, classify_api_error

PAID_MODEL = "google/gemini-3.6-flash"
FREE_MODEL = "upstage/solar-mini-4-5:free"
TOKENS = ("tok-account-a", "tok-account-b")


class _Err(Exception):
    def __init__(self, status, body):
        self.status_code = status
        self.body = body
        self.response = types.SimpleNamespace(
            status_code=status, headers={}, text=json.dumps(body), json=lambda: body,
        )
        self.message = f"Error code: {status} - {json.dumps(body)}"
        super().__init__(self.message)


def _credit_404():
    return _Err(404, {
        "status": 404,
        "message": (
            f"Model '{PAID_MODEL}' requires available credits. Your account balance is too "
            "low to use paid models — add credits at https://portal.nousresearch.com or "
            "pick a free model."
        ),
        "code": "insufficient_credits_for_paid_model",
    })


@pytest.fixture
def pool(tmp_path, monkeypatch):
    root = tmp_path / "hermes-root"
    root.mkdir()
    (tmp_path / "fakehome").mkdir()
    monkeypatch.setenv("HOME", str(tmp_path / "fakehome"))
    monkeypatch.setenv("HERMES_HOME", str(root))
    import hermes_constants
    hermes_constants._default_hermes_root_memo = None  # type: ignore[attr-defined]
    (root / "auth.json").write_text(json.dumps({"credential_pool": {"nous": [
        {"id": f"cred-{i}", "label": f"acct-{i}", "auth_type": "oauth", "priority": i,
         "source": "manual", "access_token": tok, "refresh_token": f"rt-{i}",
         "expires_at_ms": 4_000_000_000_000}
        for i, tok in enumerate(TOKENS)
    ]}}))
    from agent.credential_pool import load_pool
    return load_pool("nous")


def test_credit_404_verdict_is_model_scoped_billing():
    verdict = classify_api_error(_credit_404(), provider="nous", model=PAID_MODEL)
    assert verdict.reason == FailoverReason.billing
    assert verdict.should_rotate_credential
    assert verdict.should_fallback and not verdict.retryable
    assert verdict.error_context.get("model_credit_unavailable") is True


def test_credit_404_benches_only_the_paid_model_and_keeps_free_model(pool):
    from agent.credential_pool_model_cooldowns import pool_failure_reason

    verdict = classify_api_error(_credit_404(), provider="nous", model=PAID_MODEL)
    assert pool.select(model=PAID_MODEL).id == "cred-0"
    next_entry = pool.mark_exhausted_and_rotate(
        status_code=404,
        error_context={"message": "Model requires available credits",
                       "status_code": 404, "model_credit_unavailable": True},
        failure_reason=pool_failure_reason(
            verdict.reason, verdict.error_context, verdict.billing_unverified
        ),
        credential_id="cred-0", model=PAID_MODEL,
    )
    assert next_entry is not None and next_entry.id == "cred-1"
    first = pool.entries()[0]
    assert first.last_status is None  # credential-wide state untouched
    assert set(first.model_cooldowns) == {PAID_MODEL}
    # The free model on the very same key still serves: no credential-wide bench.
    assert pool.select(model=FREE_MODEL).id == "cred-0"
    # A per-model selection for the paid model falls through to the next credential.
    assert pool.select(model=PAID_MODEL).id == "cred-1"
