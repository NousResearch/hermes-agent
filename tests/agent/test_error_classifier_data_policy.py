"""A Nous 403 ``data_policy_denied`` is deterministic for this context: no retry, no rotation, no fallback."""

from agent.error_classifier import FailoverReason, classify_api_error


class _ForbiddenError(Exception):
    def __init__(self, body):
        super().__init__("Forbidden")
        self.status_code = 403
        self.body = body


def test_403_data_policy_denied_never_retries_or_falls_back():
    body = {"error": {"code": "data_policy_denied", "type": "data_policy_denied", "message": "No endpoint qualifies.",
                      "requirement": ["no_training"], "sources": ["request"], "suggested_action": "switch_model"}}
    result = classify_api_error(_ForbiddenError(body), provider="nous")
    assert result.reason == FailoverReason.data_policy_denied
    assert (result.retryable, result.should_fallback, result.should_rotate_credential) == (False, False, False)


def test_data_policy_copy_names_a_way_out_and_never_compress():
    from types import SimpleNamespace

    from agent.turn_failure_copy import nonretryable_copy

    def copy(model):
        return nonretryable_copy(SimpleNamespace(reason=FailoverReason.data_policy_denied), provider="nous",
                                 model=model, summary="No endpoint qualifies.")

    paid, free = copy("some/model"), copy("stepfun/step-3.7-flash:free")
    assert "'some/model'" in paid and "/model" in paid and "/new" in paid
    assert "/billing upgrade" in free and "/new" in free and "/model" not in free
    assert "/compress" not in paid + free


def test_limit_reset_line_only_explains_a_limit():
    import time
    from types import SimpleNamespace

    from agent.turn_recovery import _stamp_limit_reset

    agent = SimpleNamespace(_extract_api_error_context=lambda _e: {"reset_at": time.time() + 600})
    refused = {"final_response": "refused"}
    _stamp_limit_reset(refused, agent, Exception(), SimpleNamespace(reason=FailoverReason.data_policy_denied))
    limited = {"final_response": "slow down"}
    _stamp_limit_reset(limited, agent, Exception(), SimpleNamespace(reason=FailoverReason.rate_limit))
    assert refused == {"final_response": "refused"}
    assert "failure_resets_at" in limited and "Limit resets at" in limited["final_response"]
