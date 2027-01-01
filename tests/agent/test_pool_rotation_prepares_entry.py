"""A credential-pool rotation installs the key AND endpoint the provider profile prepares (#61746).

A first pick runs the profile's ``prepare_pool_entry`` (``runtime_provider.choose_pool_key``): a
provider whose rows hold a raw secret exchanges it there and moves the row to the account's own
endpoint (an Enterprise Copilot seat). A 401/429 rotation (``_swap_credential``) skipped that step, so
the session sent the raw secret to the row's stale public URL.
"""

from unittest.mock import MagicMock

import pytest

from agent.credential_pool import AUTH_TYPE_API_KEY, PooledCredential
from providers.base import ProviderProfile

PUBLIC = "https://api.public.example"
ACCOUNT = "https://api.enterprise.example"


class _ExchangingProfile(ProviderProfile):
    """Exchanges a raw row secret for a runtime token bound to the account's endpoint."""

    def prepare_pool_entry(self, entry, api_key):
        if not api_key.startswith("raw-"):
            return api_key
        entry.access_token, entry.base_url = "tok-" + api_key[4:], ACCOUNT
        return entry.access_token


def _agent(provider: str):
    from run_agent import AIAgent

    agent = AIAgent.__new__(AIAgent)
    agent.model, agent.provider, agent.api_mode = "m-1", provider, "chat_completions"
    agent.base_url, agent.api_key = PUBLIC, "tok-first"
    agent._client_kwargs = {"api_key": "tok-first", "base_url": PUBLIC}
    agent._apply_client_headers_for_base_url = MagicMock()
    agent._replace_primary_openai_client = MagicMock(return_value=True)
    return agent


def _row(provider: str) -> PooledCredential:
    return PooledCredential.from_dict(provider, {
        "id": "seat-2", "label": "seat-2", "auth_type": AUTH_TYPE_API_KEY, "source": "manual",
        "access_token": "raw-second", "base_url": PUBLIC})


@pytest.fixture
def profiles(monkeypatch):
    import providers
    table = {"exchanging": _ExchangingProfile(name="exchanging", base_url=PUBLIC),
             "plain": ProviderProfile(name="plain", base_url=PUBLIC)}
    monkeypatch.setattr(providers, "get_provider_profile", lambda name: table.get(name))


def test_rotation_installs_the_prepared_token_on_the_accounts_endpoint(profiles):
    agent = _agent("exchanging")

    assert agent._swap_credential(_row("exchanging")) is True
    assert (agent.api_key, agent.base_url) == ("tok-second", ACCOUNT)
    assert agent._client_kwargs["api_key"] == "tok-second"
    assert agent._client_kwargs["base_url"] == ACCOUNT


def test_a_profile_without_preparation_keeps_the_row_as_stored(profiles):
    agent = _agent("plain")

    assert agent._swap_credential(_row("plain")) is True
    assert (agent.api_key, agent.base_url) == ("raw-second", PUBLIC)
