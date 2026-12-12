"""The relay 403 bodies as their reporters transcribed them, not as a body built to match.

``RELAY_BLIP`` in ``tests/agent/test_403_transient_retry.py`` already spells out the plain wrapper
prose the webui report shows. What a hand-built body cannot add is the shape the Windows desktop
report shows — the same wrapper behind an ``Error from provider (Console Go):`` prefix — or where
the wording came from at all. Both envelopes here are transcribed from #117869, with the
transcription rules recorded in the fixture, and each one is driven through the real classifier and
the real credential-pool recovery helper.

The field failure in #117869 was the opposite of that: an auth verdict that benched the sole
credential and ended the turn on attempt 1.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent.agent_runtime_helpers import extract_api_error_context, recover_with_credential_pool
from agent.credential_pool import CredentialPool, PooledCredential
from agent.error_classifier import FailoverReason, classify_api_error

RELAY_ENVELOPES = json.loads(
    (Path(__file__).resolve().parents[1] / "fixtures" / "opencode_go_403_relay_envelopes.json")
    .read_text(encoding="utf-8")
)["envelopes"]


class _MockAPIError(Exception):
    """An OpenAI-SDK-shaped error carrying status + body."""

    def __init__(self, message, status_code=None, body=None):
        super().__init__(message)
        self.status_code = status_code
        self.body = body or {}


class _Agent:
    """Session stand-in: real pool + real recovery helper, no client build."""

    _fallback_activated = False
    _fallback_index = 0

    def __init__(self, pool, provider, model, base_url):
        self._credential_pool = pool
        self.provider = provider
        self.model = model
        self.base_url = base_url
        self._primary_runtime = {"provider": provider, "model": model, "base_url": base_url}
        entry = pool.entries()[0]
        self.api_key = entry.runtime_api_key
        self._credential_pool_entry_id = entry.id

    def _swap_credential(self, entry):
        self.api_key = entry.runtime_api_key
        self._credential_pool_entry_id = entry.id
        return True

    def _is_entitlement_failure(self, error_context, status_code):
        return False


def _sole_entry_pool(provider, base_url):
    entry = PooledCredential.from_dict(provider, {
        "id": "relay403", "label": f"{provider}-sub", "auth_type": "api_key", "priority": 0,
        "access_token": "***", "base_url": base_url, "source": "manual",
    })
    return CredentialPool(provider=provider, entries=[entry])


@pytest.mark.parametrize("envelope", RELAY_ENVELOPES, ids=[e["id"] for e in RELAY_ENVELOPES])
def test_captured_relay_envelope_is_a_transient_blip(envelope):
    """A captured body, not a paraphrase of one: transient upstream failure, key left alone.

    ``provider``, ``model`` and ``base_url`` come from the envelope's own route fields, so the
    context that classifies and the pool that gets mutated cannot drift apart.
    """
    provider, model, base_url = envelope["provider"], envelope["model"], envelope["base_url"]
    error = _MockAPIError("Forbidden", status_code=envelope["status_code"], body=envelope["body"])

    verdict = classify_api_error(error, provider=provider, model=model, base_url=base_url)
    context = extract_api_error_context(error)
    assert verdict.reason == FailoverReason.overloaded
    assert verdict.retryable is True
    assert verdict.should_rotate_credential is False
    assert context["reason"] == "server_error", "the raw word the relay body carried"

    pool = _sole_entry_pool(provider, base_url)
    recovered, _ = recover_with_credential_pool(
        _Agent(pool, provider, model, base_url), status_code=envelope["status_code"],
        has_retried_429=False, classified_reason=verdict.reason, error_context=context,
        billing_unverified=False,
    )

    entry = pool.entries()[0]
    assert recovered is False, "the overloaded verdict must skip credential recovery"
    assert entry.last_status is None, "the entry was never written to"
    assert entry.last_error_code is None
    assert entry.last_error_reason is None, "the body's 'server_error' never became a pool verdict"
    assert entry.failure_reason is None
    assert pool.has_available(model=model) is True, "the credential is still selectable"
