"""Auxiliary tasks can use the Qwen CLI subscription credential, and the aux 401 wiring
forwards the refused bearer to the refresh hook and rebuilds the retry with the refreshed token.

Three layers: (1a) a non-strict profile with no custom transport falls through to the standard
OpenAI client; (1b) the ladder and fallback call sites forward failed_api_key unconditionally;
(1c) the rebuilt same-provider retry re-resolves the refreshed shared file instead of re-pinning
the route-time bearer snapshot. Token material is authored as variables so the hermetic fixtures
keep the values intact.
"""

from __future__ import annotations

import json
import time
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest
from openai import AuthenticationError

from agent import auxiliary_client as aux
from hermes_cli.auth_qwen_subscription import (
    QWEN_SUBSCRIPTION_AUTH_BASE_URL,
    QWEN_SUBSCRIPTION_BASE_URL,
    QWEN_SUBSCRIPTION_CLIENT_ID,
)
from providers import get_provider_profile


@pytest.fixture
def sub_env(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    path = tmp_path / ".qwen" / "subscription_credentials.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr("hermes_cli.auth._qwen_subscription_auth_path", lambda: path)
    aux._evict_cached_clients("qwen-subscription")
    return path


def _write_login(path, *, access, refresh):
    now_ms = int(time.time() * 1000)
    path.write_text(
        json.dumps(
            {
                "revision": "11111111-2222-3333-4444-555555555555",
                "baseUrl": QWEN_SUBSCRIPTION_AUTH_BASE_URL,
                "clientId": QWEN_SUBSCRIPTION_CLIENT_ID,
                "tokens": {
                    "access_token": access,
                    "refresh_token": refresh,
                    "token_type": "Bearer",
                    "scope": "model:invoke profile:read",
                    "expires_in": 3600,
                    "expiresAt": now_ms + 3600 * 1000,
                },
                "models": ["qwen4-max"],
            }
        ),
        encoding="utf-8",
    )


def test_aux_client_resolves_end_to_end(sub_env):
    access = "synthetic-access-token"
    _write_login(sub_env, access=access, refresh="synthetic-refresh-token")
    client, _model = aux.resolve_provider_client(
        "qwen-subscription", "qwen4-max", False,
        explicit_api_key=access, explicit_base_url=QWEN_SUBSCRIPTION_BASE_URL,
    )
    assert client is not None  # not the (None, None) dead-end
    assert getattr(client, "api_key", "") == access


def _recording_profile(monkeypatch):
    profile = get_provider_profile("qwen-subscription")
    assert profile is not None
    seen = {}

    def rec(*, reason, rejected_token=None):
        seen["rejected"] = rejected_token
        seen["reason"] = reason
        return ("minted-access-token", QWEN_SUBSCRIPTION_BASE_URL)

    monkeypatch.setattr(profile, "refresh_runtime_credentials", rec)
    return seen


def _auth_error():
    return AuthenticationError(
        "Invalid API key",
        response=httpx.Response(
            401, request=httpx.Request("POST", QWEN_SUBSCRIPTION_BASE_URL + "/chat/completions")
        ),
        body={},
    )


def test_ladder_forwards_refused_bearer(sub_env, monkeypatch):
    refused = "refused-bearer"
    _write_login(sub_env, access=refused, refresh="synthetic-refresh-token")
    seen = _recording_profile(monkeypatch)
    route = SimpleNamespace(
        client=SimpleNamespace(api_key=refused), task="compression", tag="",
        resolved_provider="qwen-subscription", base_info=QWEN_SUBSCRIPTION_BASE_URL,
        resolved_model="qwen4-max", final_model="qwen4-max", main_runtime=None,
    )
    failure = aux.aux_errors.Failure(_auth_error(), aux.aux_errors.classify_attempt(_auth_error(), "qwen-subscription"))
    retry = aux._ladder_credential_rungs(failure, route, {}, False)
    step = next(retry)
    retry.close()
    assert step.kind == "retry_same_provider"
    assert seen["rejected"] == refused


def test_fallback_forwards_refused_bearer(sub_env, monkeypatch):
    refused = "refused-bearer"
    _write_login(sub_env, access=refused, refresh="synthetic-refresh-token")
    seen = _recording_profile(monkeypatch)
    destination = SimpleNamespace(
        provider="qwen-subscription", base_url=QWEN_SUBSCRIPTION_BASE_URL,
        model="qwen4-max", api_mode="chat_completions",
    )
    from agent.auxiliary_fallback_recovery import candidate_ladder
    client = SimpleNamespace(api_key=refused)
    ladder = candidate_ladder(
        client, {}, destination, lambda p, c, m, base_url=None: (destination, {}),
        task="compression", fb_label="qwen-subscription", async_mode=False,
        provider="qwen-subscription", pins=(QWEN_SUBSCRIPTION_BASE_URL, True),
    )
    step = next(ladder)
    assert step.kind == "attempt"
    failure = aux.aux_errors.Failure(
        _auth_error(), aux.aux_errors.classify_attempt(_auth_error(), "qwen-subscription"))
    with patch.object(aux, "_get_cached_client", lambda *a, **k: (None, None)):
        with pytest.raises(StopIteration) as stop:
            ladder.send((None, failure, ()))
    assert stop.value.value is None
    assert seen == {"reason": "auxiliary_unauthorized", "rejected": refused}


def test_rebuilt_retry_carries_refreshed_token(sub_env):
    new_token = "refreshed-access-token"
    refused = "refused-bearer"
    # The shared file already holds the refreshed token; the route-time snapshot is the refused one.
    _write_login(sub_env, access=new_token, refresh="synthetic-refresh-token")
    aux._evict_cached_clients("qwen-subscription")
    retry_client, _retry_kwargs, _provider = aux._prepare_same_provider_retry(
        task="compression", resolved_provider="qwen-subscription", resolved_model="qwen4-max",
        resolved_base_url=QWEN_SUBSCRIPTION_BASE_URL, resolved_api_key=refused,
        resolved_api_mode="chat_completions", main_runtime=None, final_model="qwen4-max",
        messages=[], temperature=None, max_tokens=None, tools=None, effective_timeout=30.0,
        effective_extra_body={}, reasoning_config=None, async_mode=False,
    )
    assert retry_client is not None
    assert getattr(retry_client, "api_key", "") == new_token
