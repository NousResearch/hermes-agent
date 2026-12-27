# Copyright 2025 Nous Research (Licensed under the Apache License, Version 2.0)
"""Mid-run credential rotation never rebinds a session to a same-provider entry for another endpoint.

A mixed ``openai`` pool (public api.openai.com key + Azure resource key) is legitimately shared with
an Azure-bound child (#68237). ``_swap_credential`` adopts the entry's base_url, so rotating the
Azure session onto the public entry on a 429 would send its traffic — and the public key — to the
wrong host. Rotation must be vetoed exactly like a rotation that yields nothing.
"""

import time
from dataclasses import replace

import pytest

from agent.agent_runtime_helpers import recover_with_credential_pool
from agent.credential_pool import DEAD_MANUAL_PRUNE_TTL_SECONDS, STATUS_DEAD, CredentialPool, PooledCredential
from hermes_constants import get_hermes_home

_AZURE = "https://res.cognitiveservices.azure.com/openai/v1"
_PUBLIC = "https://api.openai.com/v1"


def _entry(eid, url):
    return PooledCredential(provider="openai", id=eid, label=eid, auth_type="api_key", priority=0,
                            source=f"env:{eid}", access_token=f"key-{eid}", base_url=url)


class _AzureChild:
    """Session bound to the Azure entry of a mixed pool; real pool + real recovery helper."""

    provider = "openai"
    model = "gpt-5.4"
    base_url = _AZURE
    _fallback_activated = False

    def __init__(self, pool):
        self._credential_pool = pool
        self._credential_pool_entry_id = "az"
        self.api_key = "key-az"

    def _swap_credential(self, entry):
        self.api_key = entry.runtime_api_key
        self.base_url = entry.base_url
        self._credential_pool_entry_id = entry.id
        return True

    def _is_entitlement_failure(self, error_context, status_code):
        return False


@pytest.mark.parametrize("sibling", [
    pytest.param(_entry("pub", _PUBLIC), id="other-endpoint"),
    pytest.param(replace(_entry("empty", _AZURE), access_token=""), id="empty-key"),
    pytest.param(replace(_entry("blank", _AZURE), auth_type="oauth", access_token=" "), id="blank-oauth"),
    pytest.param(replace(_entry("alias", _AZURE), access_token="key-az"), id="same-key"),
])
def test_first_long_429_keeps_the_only_usable_endpoint_key_selectable(sibling):
    pool = CredentialPool("openai", [_entry("az", _AZURE), sibling])
    agent = _AzureChild(pool)

    recover_with_credential_pool(
        agent, status_code=429, has_retried_429=False, error_context={"reset_at": time.time() + 600},
    )

    selected = pool.select(model=agent.model, endpoint_url=_AZURE)
    assert selected is not None and selected.id == "az"


def test_first_long_429_does_not_write_the_store_to_prune_a_dead_sibling():
    now = time.time()
    dead = replace(_entry("old", _AZURE), source="manual", last_status=STATUS_DEAD,
                   last_status_at=now - DEAD_MANUAL_PRUNE_TTL_SECONDS - 1)
    agent = _AzureChild(CredentialPool("openai", [_entry("az", _AZURE), dead]))

    recover_with_credential_pool(
        agent, status_code=429, has_retried_429=False, error_context={"reset_at": now + 600},
    )

    assert not (get_hermes_home() / "auth.json").exists()


def test_rotation_on_mixed_pool_never_rebinds_to_an_entry_for_another_endpoint():
    pool = CredentialPool("openai", [_entry("az", _AZURE), _entry("pub", _PUBLIC)])
    agent = _AzureChild(pool)

    recovered, _ = recover_with_credential_pool(
        agent, status_code=429, has_retried_429=True, error_context={"message": "Rate limit"},
    )

    assert recovered is False
    assert (agent.api_key, agent.base_url, agent._credential_pool_entry_id) == ("key-az", _AZURE, "az")
    # The failed Azure entry is still benched; only the swap onto the wrong host was refused.
    assert next(e for e in pool.entries() if e.id == "az").last_status == "exhausted"


# ---------------------------------------------------------------------------
# OpenCode Zen/Go Anthropic-routed /v1 endpoint equivalence (#177271)
# ---------------------------------------------------------------------------


def _opencode_entry(eid, url, provider="opencode-go", priority=0):
    return PooledCredential(
        provider=provider, id=eid, label=eid, auth_type="api_key", priority=priority,
        source="manual", access_token=f"sk-{eid}", base_url=url,
    )


class _OpenCodeAnthropicSession:
    """Anthropic-routed OpenCode session whose base_url had its trailing /v1 stripped."""

    _fallback_activated = False

    def __init__(self, pool, *, provider="opencode-go", model="claude-haiku-5-5", base_url="https://opencode.ai/zen/go"):
        self.provider = provider
        self.model = model
        self.base_url = base_url
        self.api_mode = "anthropic_messages"
        self._credential_pool = pool
        self._credential_pool_entry_id = "k1"
        self.api_key = "sk-k1"

    def _swap_credential(self, entry):
        self.api_key = entry.runtime_api_key
        self.base_url = entry.base_url
        self._credential_pool_entry_id = entry.id
        return True

    def _is_entitlement_failure(self, error_context, status_code):
        return False


@pytest.mark.parametrize("provider,entry_url,session_url", [
    pytest.param("opencode-go", "https://opencode.ai/zen/go/v1", "https://opencode.ai/zen/go", id="go-official-v1-to-stripped"),
    pytest.param("opencode-go", "https://opencode.ai/zen/go", "https://opencode.ai/zen/go/v1", id="go-official-stripped-to-v1"),
    pytest.param("opencode-go", "https://OPENCODE.AI:443/zen/go/v1/", "https://opencode.ai/zen/go/", id="go-official-case-port-slash"),
    pytest.param("opencode-go", "http://127.0.0.1:8787/v1", "http://127.0.0.1:8787", id="go-localhost-proxy"),
    pytest.param("opencode-go", "http://127.0.0.1:8787/v1/", "http://127.0.0.1:8787/", id="go-localhost-proxy-slashes"),
    pytest.param("opencode-go", "http://127.0.0.1:8787/proxy/v1", "http://127.0.0.1:8787/proxy", id="go-proxy-subpath"),
    pytest.param("opencode-go", "http://127.0.0.1:8787/v1?env=dev", "http://127.0.0.1:8787?env=dev", id="go-proxy-same-query"),
    pytest.param("opencode-zen", "https://opencode.ai/zen/v1", "https://opencode.ai/zen", id="zen-official"),
    pytest.param("opencode-zen", "http://127.0.0.1:8787/v1", "http://127.0.0.1:8787", id="zen-localhost-proxy"),
    pytest.param("opencode-go-bridge", "https://proxy.example/zen/go/v1", "https://proxy.example/zen/go", id="custom-family-slug"),
    pytest.param("custom:opencode-go-bridge", "https://proxy.example/zen/go/v1", "https://proxy.example/zen/go", id="legacy-custom-family"),
    pytest.param("my-oc-proxy", "https://opencode.ai/zen/go/v1", "https://opencode.ai/zen/go", id="custom-name-on-opencode-host"),
])
def test_opencode_entry_serves_v1_stripped_endpoint(provider, entry_url, session_url):
    from agent.credential_pool import credential_pool_entry_serves_endpoint

    entry = _opencode_entry("k2", entry_url, provider=provider)
    assert credential_pool_entry_serves_endpoint(entry, session_url) is True


@pytest.mark.parametrize("provider,entry_url,session_url", [
    pytest.param("opencode-go", "https://opencode.ai/zen/go/v1", "https://evil.example/zen/go", id="different-host"),
    pytest.param("opencode-go", "https://opencode.ai/zen/go/v1", "https://opencode.ai/zen", id="go-vs-zen-stripped"),
    pytest.param("opencode-go", "https://opencode.ai/zen/go/v1", "https://opencode.ai/zen/v1", id="go-vs-zen-v1"),
    pytest.param("opencode-go", "https://opencode.ai/zen/go/v1", "https://opencode.ai/other/v1", id="different-path"),
    pytest.param("opencode-go", "http://127.0.0.1:9999/v1", "http://127.0.0.1:8888", id="different-port"),
    pytest.param("opencode-go", "https://proxy.example/zen/go/v1", "http://proxy.example/zen/go", id="different-scheme"),
    pytest.param("opencode-go", "http://127.0.0.1:8787/v1?a=1", "http://127.0.0.1:8787?a=2", id="different-query"),
    pytest.param("opencode-go", "http://127.0.0.1:8787/v1", "http://127.0.0.1:8787/v1/v1", id="double-v1"),
    pytest.param("opencode-go", "http://127.0.0.1:8787/v1", "http://127.0.0.1:8787/v10", id="non-segment-v10"),
    pytest.param("openai", "https://api.openai.com/v1", "https://api.openai.com", id="non-opencode-openai-strict"),
    pytest.param("deepseek", "http://127.0.0.1:8787/v1", "http://127.0.0.1:8787", id="non-opencode-proxy-strict"),
    pytest.param("opencode-go", "http://127.0.0.1:8787", "http://127.0.0.1:8787/v1", id="custom-proxy-no-reverse-v1"),
    pytest.param("opencode-zen", "http://127.0.0.1:8787", "http://127.0.0.1:8787/v1", id="zen-custom-proxy-no-reverse-v1"),
])
def test_endpoint_isolation_rejects_mismatched_host_port_scheme_path_and_non_opencode(provider, entry_url, session_url):
    from agent.credential_pool import credential_pool_entry_serves_endpoint

    entry = _opencode_entry("k2", entry_url, provider=provider)
    assert credential_pool_entry_serves_endpoint(entry, session_url) is False


@pytest.mark.parametrize("provider,entry_url,session_url", [
    pytest.param("opencode-go", "https://opencode.ai/zen/go/v1", "https://opencode.ai/zen/go", id="go-official"),
    pytest.param("opencode-go", "http://127.0.0.1:8787/v1", "http://127.0.0.1:8787", id="go-localhost-proxy"),
    pytest.param("opencode-zen", "https://opencode.ai/zen/v1", "https://opencode.ai/zen", id="zen-official"),
])
def test_opencode_anthropic_session_rotates_to_sibling_on_429_and_401(provider, entry_url, session_url):
    pool = CredentialPool(provider, [
        _opencode_entry("k1", entry_url, provider=provider, priority=0),
        _opencode_entry("k2", entry_url, provider=provider, priority=1),
    ])
    agent = _OpenCodeAnthropicSession(pool, provider=provider, base_url=session_url)

    recovered, has_retried = recover_with_credential_pool(
        agent, status_code=429, has_retried_429=True, error_context={"message": "Rate limit"},
    )

    assert (recovered, has_retried) == (True, False)
    assert (agent.api_key, agent._credential_pool_entry_id) == ("sk-k2", "k2")

    # First-429 long-wait fast-rotate also recognizes the sibling via _idle_sibling.
    pool_long = CredentialPool(provider, [
        _opencode_entry("k1", entry_url, provider=provider, priority=0),
        _opencode_entry("k2", entry_url, provider=provider, priority=1),
    ])
    agent_long = _OpenCodeAnthropicSession(pool_long, provider=provider, base_url=session_url)
    recovered_long, _ = recover_with_credential_pool(
        agent_long, status_code=429, has_retried_429=False, error_context={"reset_at": time.time() + 600},
    )
    assert recovered_long is True
    assert agent_long._credential_pool_entry_id == "k2"

    # Auth failure (401) also rotates to the sibling key.
    pool_401 = CredentialPool(provider, [
        _opencode_entry("k1", entry_url, provider=provider, priority=0),
        _opencode_entry("k2", entry_url, provider=provider, priority=1),
    ])
    agent_401 = _OpenCodeAnthropicSession(pool_401, provider=provider, base_url=session_url)
    recovered_401, _ = recover_with_credential_pool(
        agent_401, status_code=401, has_retried_429=False, error_context={"message": "Unauthorized"},
    )
    assert recovered_401 is True
    assert agent_401._credential_pool_entry_id == "k2"


@pytest.mark.parametrize("k1_url,k2_url,session_url", [
    pytest.param("https://opencode.ai/zen/go/v1", "https://evil.example/zen/go/v1", "https://opencode.ai/zen/go", id="foreign-host"),
    pytest.param("https://opencode.ai/zen/go/v1", "https://opencode.ai/zen/v1", "https://opencode.ai/zen/go", id="zen-vs-go"),
    pytest.param("http://127.0.0.1:8888/v1", "http://127.0.0.1:9999/v1", "http://127.0.0.1:8888", id="foreign-port"),
])
def test_opencode_rotation_still_vetoes_foreign_endpoint_sibling(k1_url, k2_url, session_url):
    pool = CredentialPool("opencode-go", [
        _opencode_entry("k1", k1_url, priority=0),
        _opencode_entry("k2", k2_url, priority=1),
    ])
    agent = _OpenCodeAnthropicSession(pool, base_url=session_url)

    recovered, _ = recover_with_credential_pool(
        agent, status_code=429, has_retried_429=True, error_context={"message": "Rate limit"},
    )

    assert recovered is False
    assert (agent.api_key, agent.base_url, agent._credential_pool_entry_id) == ("sk-k1", session_url, "k1")


def test_opencode_pool_select_choose_and_peek_match_anthropic_stripped_url():
    from agent.auxiliary_openai_url import _to_openai_base_url

    pool = CredentialPool("opencode-go", [_opencode_entry("k1", "https://opencode.ai/zen/go/v1")])
    assert pool.select(model="claude-haiku-5-5", endpoint_url="https://opencode.ai/zen/go").id == "k1"
    assert pool.choose(model="claude-haiku-5-5", endpoint_url="https://opencode.ai/zen/go", as_called=_to_openai_base_url).id == "k1"
    assert pool.peek(model="claude-haiku-5-5", endpoint_url="https://opencode.ai/zen/go").id == "k1"
    assert pool.choose(model="claude-haiku-5-5", endpoint_url="https://opencode.ai/zen", as_called=_to_openai_base_url) is None


@pytest.mark.parametrize("provider,requested_provider,entry_provider,entry_url,session_url", [
    pytest.param("opencode-go", "opencode-go", "opencode-go", "https://opencode.ai/zen/go/v1", "https://opencode.ai/zen/go", id="official"),
    pytest.param("opencode-go", "opencode-go", "opencode-go", "http://127.0.0.1:8787/v1", "http://127.0.0.1:8787", id="localhost-proxy"),
    pytest.param("custom", "Custom:opencode-go-bridge", "custom:opencode-go-bridge", "https://proxy.example/zen/go/v1", "https://proxy.example/zen/go", id="mixed-case-custom-family"),
    pytest.param("custom", "my-relay", "my-relay", "https://opencode.ai/zen/go/v1", "https://opencode.ai/zen/go", id="custom-name-on-opencode-host"),
])
def test_swap_credential_keeps_opencode_anthropic_base_url_stripped_and_follows_swap(
    monkeypatch, provider, requested_provider, entry_provider, entry_url, session_url,
):
    from unittest.mock import MagicMock

    from run_agent import AIAgent

    followed = []
    monkeypatch.setattr("agent.client_lifecycle._follow_swap", lambda _ag, old, new: followed.append((old, new)))

    agent = AIAgent.__new__(AIAgent)
    agent.provider = provider
    agent.requested_provider = requested_provider
    agent.model = "claude-haiku-5-5"
    agent.api_mode = "anthropic_messages"
    agent.base_url = agent._anthropic_base_url = session_url
    agent.api_key = agent._anthropic_api_key = "sk-k1"
    agent._anthropic_client = MagicMock()
    agent._build_direct_anthropic_client = MagicMock(return_value=MagicMock())
    agent._anthropic_oauth_flag = MagicMock(return_value=False)

    swapped = agent._swap_credential(_opencode_entry("k2", entry_url, provider=entry_provider, priority=1))

    assert swapped is True
    assert agent.api_key == "sk-k2"
    assert agent.base_url == session_url
    assert agent._anthropic_base_url == session_url
    assert followed == [("sk-k1", "sk-k2")]
