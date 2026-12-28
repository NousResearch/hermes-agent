"""A 401 whose body reports an auth edge's own upstream failure never judged the credential.

openai-codex answered ``401: authentication failed (status=503): {"error":"Too many concurrent
requests"}`` under load, and ``... (status=503): upstream connect error ...`` during an outage, on a
healthy login. Read as ``auth`` it printed "sign in again", redeemed the single-use refresh token and
benched the pool entry; the same request seconds later succeeds.
"""
from unittest.mock import MagicMock

import pytest

from agent.error_classifier import FailoverReason, classify_api_error
from agent.turn_recovery import TurnRetryState, recover_after_classification

_R = FailoverReason
_CONCURRENCY = '401: authentication failed (status=503): {"error":"Too many concurrent requests"}'
_OUTAGE = (
    "authentication failed (status=503): upstream connect error or disconnect/reset before headers. "
    "retried and the latest reset reason: remote connection failure"
)


class _APIError(Exception):
    def __init__(self, message, status_code=401, body=None):
        super().__init__(message)
        self.status_code = status_code
        self.body = body


@pytest.mark.parametrize("message, body, expected", [
    # The auth edge relays its upstream's status: the wrapped status picks the verdict.
    (_CONCURRENCY, None, _R.overloaded),
    ("401: authentication failed (status=529): Overloaded", None, _R.overloaded),
    ('authentication failed (status=429): {"error":"Too many requests"}', None, _R.rate_limit),
    ("401: Failed to authenticate (status: 504): Gateway Timeout", None, _R.timeout),
    ("Authentication Failed (STATUS=500): bad gateway", None, _R.server_error),
    ("authentication failed (status=502)", None, _R.server_error),
    (_OUTAGE, None, _R.timeout),
    ("Unauthorized", {"error": {"message": _CONCURRENCY}}, _R.overloaded),
    ("Unauthorized", {"error": {"message": "Too many concurrent requests"}}, _R.overloaded),
    # A credential verdict stays one, wrapper or not.
    ("Unauthorized", None, _R.auth),
    ("Incorrect API key provided", None, _R.auth),
    ("authentication failed (status=401)", None, _R.auth),
    ("authentication failed (status=5000)", None, _R.auth),
    ("authentication failed (status=503): api key revoked", None, _R.auth),
    ("substatus=503: invalid token", None, _R.auth),
    ("Your authentication token has been invalidated.", {"error": {"code": "token_invalidated"}}, _R.auth),
])
def test_401_verdict_follows_what_the_auth_edge_actually_judged(message, body, expected):
    result = classify_api_error(_APIError(message, body=body), provider="openai-codex")
    assert result.reason == expected
    assert result.is_auth is (expected == _R.auth)
    assert result.retryable is (expected != _R.auth)


@pytest.mark.parametrize("message, refreshes", [(_CONCURRENCY, False), (_OUTAGE, False), ("Unauthorized", True)])
def test_only_a_judged_401_redeems_the_refresh_token(monkeypatch, message, refreshes):
    for rung in ("_recover_welcome_tier", "_clamp_to_affordable_budget", "_reject_all_turns"):
        monkeypatch.setattr(f"agent.turn_recovery.{rung}", lambda *a, **k: False)
    agent = MagicMock(api_mode="codex_responses", provider="openai-codex", _credential_pool=None)
    agent._recover_with_credential_pool.return_value = (False, False)
    agent._try_refresh_codex_client_credentials.return_value = True
    error = _APIError(message)
    classified = classify_api_error(error, provider="openai-codex")
    recovered, _ = recover_after_classification(
        agent, error, classified, TurnRetryState(), status_code=401, error_context={}, messages=[],
        api_messages=[],
    )
    assert recovered is refreshes
    assert agent._try_refresh_codex_client_credentials.called is refreshes
