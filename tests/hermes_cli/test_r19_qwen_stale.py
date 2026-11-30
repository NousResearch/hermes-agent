"""Round-18 F5: the subscription endpoint can surface an expired bearer as
PROXY_TOKEN_EXPIRED wrapped in a non-401 status. The profile must recognize that
signature so turn_api_error's stale-credential self-heal engages; the inherited base
no-op returns False and the gate never fires.
"""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agent.client_lifecycle import ClientLifecycleMixin
from agent.error_classifier import classify_api_error
from agent.turn_api_error import settle_unrecovered_error


def _profile():
    from providers import get_provider_profile
    profile = get_provider_profile("qwen-subscription")
    assert profile is not None
    return profile


@pytest.mark.parametrize("status", [400, 500, None])
def test_stale_signature_recognized_on_non_401(status):
    profile = _profile()
    msg = '{"code":"PROXY_TOKEN_EXPIRED","retryable":false}'
    assert profile.is_stale_credential_error(status_code=status, message=msg) is True


@pytest.mark.parametrize("status", [400, 500])
def test_unrelated_message_not_stale(status):
    profile = _profile()
    assert profile.is_stale_credential_error(
        status_code=status, message="Unsupported parameter: 'max_tokens'") is False


def test_literal_401_left_to_refresh_hook():
    profile = _profile()
    assert profile.is_stale_credential_error(
        status_code=401, message="PROXY_TOKEN_EXPIRED") is False


class _Err(Exception):
    def __init__(self, status_code, message):
        super().__init__(message)
        self.status_code = status_code
        self.response = None
        self.body = {"error": {"message": message, "type": "invalid_request_error"}}


class _Agent:
    log_prefix = ""
    verbose = False
    provider = "qwen-subscription"
    base_url = "https://api.qwen.ai/compatible-mode/v1"
    api_key = "stale-token"
    _fallback_chain = [object()]
    _fallback_index = 0
    _credential_pool = None
    _try_refresh_provider_runtime_credentials = (
        ClientLifecycleMixin._try_refresh_provider_runtime_credentials
    )

    def __init__(self):
        self.activated = []

    def _has_pending_fallback(self):
        return True

    def _try_activate_fallback(self, **kwargs):
        self.activated.append(True)
        return True

    def _replace_primary_openai_client(self, *, reason):
        return True

    def __getattr__(self, name):
        return lambda *args, **kwargs: None


def _settle(profile, err, status):
    agent = _Agent()
    retry = SimpleNamespace(
        provider_stale_refresh_attempted=False, primary_recovery_attempted=False)
    with patch("agent.conversation_loop._credential_refresh_profile", lambda a: profile):
        verdict = settle_unrecovered_error(
            agent, api_error=err,
            classified=classify_api_error(err, provider=agent.provider), _retry=retry,
            status_code=status, error_msg=str(err), is_context_length_error=False,
            is_rate_limited=False, _is_zai_coding_overload=False,
            _provider=agent.provider, _base=agent.base_url, _model="qwen4-max",
            messages=[], api_messages=[], api_kwargs={}, active_system_prompt="",
            conversation_history=None, approx_tokens=10, retry_count=0, max_retries=3,
            compression_attempts=0, api_call_count=1,
        )
    return agent, verdict


def test_wired_stale_refresh_engages_for_proxy_token_expired(monkeypatch):
    profile = _profile()
    monkeypatch.setattr(profile, "refresh_runtime_credentials",
                        lambda *, reason, rejected_token=None: ("fresh-token", None))
    err = _Err(400, "PROXY_TOKEN_EXPIRED: the subscription bearer expired")
    agent, verdict = _settle(profile, err, 400)
    assert verdict.action == "continue"
    assert agent.api_key == "fresh-token"
    assert agent.activated == []  # self-heal on the same provider, not fallback


def test_wired_unrelated_error_walks_fallback(monkeypatch):
    profile = _profile()
    monkeypatch.setattr(profile, "refresh_runtime_credentials",
                        lambda *, reason, rejected_token=None: ("fresh-token", None))
    err = _Err(400, "Unsupported parameter: 'max_tokens'")
    agent, verdict = _settle(profile, err, 400)
    assert verdict.action == "break"
    assert agent.activated == [True]
    assert agent.api_key == "stale-token"
