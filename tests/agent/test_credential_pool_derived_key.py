"""An API-key pool row whose request bearer is derived from it (a provider exchanges a durable token for a
short-lived one): the bearer never reaches auth.json, and a 401 renews it instead of benching the row."""

from __future__ import annotations

import pytest

import providers
from providers.base import ProviderProfile

from agent.credential_pool import AUTH_TYPE_API_KEY, STATUS_EXHAUSTED, PooledCredential, load_pool
from hermes_cli.auth import read_credential_pool

PROVIDER = "example-derived"


class _DerivingProfile(ProviderProfile):
    renewals: list = []
    next_bearer: object = "bearer-2"

    def prepare_pool_entry(self, entry, api_key):
        entry.derived_api_key = "bearer-1"
        return entry.derived_api_key

    def renew_pool_key(self, entry):
        self.renewals.append(entry.access_token)
        if isinstance(self.next_bearer, Exception):
            raise self.next_bearer
        return self.next_bearer


@pytest.fixture
def profile():
    registered = _DerivingProfile(name=PROVIDER, base_url="https://example.invalid/v1", auth_type="api_key")
    registered.renewals = []
    providers.register_provider(registered)
    load_pool(PROVIDER).add_entry(PooledCredential(
        provider=PROVIDER, id="abc123", label="acme", auth_type=AUTH_TYPE_API_KEY, priority=0,
        source="manual:example_device", access_token="durable-grant", base_url="https://example.invalid/v1"))
    yield registered
    providers._REGISTRY.pop(PROVIDER, None)
    providers._PROVIDER_LIST_CACHE = None


def _dispatch(profile):
    """Select the row and prepare it, as runtime resolution does."""
    pool = load_pool(PROVIDER)
    entry = pool.select()
    assert profile.prepare_pool_entry(entry, entry.runtime_api_key) == "bearer-1"
    return pool, entry


def _saved_row():
    (row,) = read_credential_pool(PROVIDER)
    return row


def test_derived_bearer_is_never_saved(profile):
    pool, entry = _dispatch(profile)
    assert entry.runtime_api_key == "bearer-1"
    pool.mark_exhausted_and_rotate(status_code=429, api_key_hint="bearer-1", credential_id=entry.id)

    row = _saved_row()
    assert row["last_status"] == STATUS_EXHAUSTED  # the row was written ...
    assert row["access_token"] == "durable-grant"  # ... and still holds the grant
    assert "derived_api_key" not in row and "bearer-1" not in str(row)


def test_401_renews_the_bearer_instead_of_benching_the_row(profile):
    pool, entry = _dispatch(profile)

    renewed = pool.try_refresh_matching(api_key_hint="bearer-1", credential_id=entry.id)

    assert renewed is not None and renewed.runtime_api_key == "bearer-2"
    assert profile.renewals == ["durable-grant"]
    assert _saved_row()["access_token"] == "durable-grant"
    assert load_pool(PROVIDER).select() is not None  # a new process can still use the login


@pytest.mark.parametrize("answer", [None, "bearer-1", RuntimeError("exchange refused")],
                         ids=["nothing", "same-bearer", "raises"])
def test_row_is_benched_when_nothing_new_can_be_derived(profile, answer):
    profile.next_bearer = answer
    pool, entry = _dispatch(profile)

    assert pool.try_refresh_matching(api_key_hint="bearer-1", credential_id=entry.id) is None

    assert _saved_row()["last_status"] == STATUS_EXHAUSTED
    assert _saved_row()["access_token"] == "durable-grant"


def test_capped_episode_does_not_renew_again(profile):
    pool, entry = _dispatch(profile)

    assert pool.try_refresh_matching(api_key_hint="bearer-1", credential_id=entry.id, allow_post=False) is None

    assert profile.renewals == []
