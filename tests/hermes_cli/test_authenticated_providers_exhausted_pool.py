"""Regression test for #45759.

An all-exhausted credential pool holds entries but no *usable* credential.
``list_authenticated_providers`` must not treat such a provider as
authenticated -- otherwise an aggregator whose quota is spent gets matched
during no-provider ``/model`` resolution, wins the model name, and sticks as
the session provider (the "sticky provider fallback pollution" bug).
"""

import json
import os
import time

import pytest


def _store_exhausted_opencode_pool():
    """A real auth store whose opencode-go pool holds one entry, spent until an hour from now.

    Real state, not a patched ``load_pool``: a module first imported while such a patch is live
    (``hermes_cli.runtime_provider`` binds ``load_pool`` by name at import) keeps the fake for
    the rest of the process, so a later file's runtime resolution got this file's pool.
    """
    from hermes_constants import get_hermes_home

    now = time.time()
    entry = {"id": "x", "label": "spent", "auth_type": "api_key", "priority": 0, "source": "manual",
             "access_token": "sk-opencode-test", "last_status": "exhausted", "last_status_at": now,
             "last_error_code": 429, "last_error_reset_at": now + 3600}
    (get_hermes_home() / "auth.json").write_text(
        json.dumps({"version": 1, "providers": {}, "credential_pool": {"opencode-go": [entry]}}),
        encoding="utf-8")


@pytest.fixture(autouse=True)
def _strip_provider_env(monkeypatch):
    """Don't let real provider keys in the environment authenticate providers
    through a different code path than the pool gate under test."""
    for key in list(os.environ):
        if "OPENCODE" in key or key.endswith("_API_KEY"):
            monkeypatch.delenv(key, raising=False)


def test_exhausted_pool_provider_is_not_authenticated():
    """The fix: an exhausted pool is NOT authenticated. Fails on main, where
    the gate accepted any stored pool entry regardless of usability."""
    from hermes_cli.model_switch import get_authenticated_provider_slugs

    _store_exhausted_opencode_pool()
    slugs = get_authenticated_provider_slugs(current_provider="alibaba")
    assert "opencode-go" not in slugs


def test_opaque_legacy_pool_value_stays_visible():
    """Legacy token-style auth-store values have no parsed pool entries."""
    from hermes_cli.model_switch_providers import _credential_pool_is_usable
    from hermes_constants import get_hermes_home

    (get_hermes_home() / "auth.json").write_text(
        json.dumps({"version": 1, "credential_pool": {"opencode-go": "legacy-token"}}), encoding="utf-8")
    assert _credential_pool_is_usable("opencode-go", raw_pool_present=True)


def test_picker_shows_exhausted_pool_provider():
    """The interactive picker must include providers whose credential pool
    entries are all exhausted, so the user can still switch to a different
    model under the same provider."""
    from hermes_cli.model_switch_providers import list_picker_providers

    _store_exhausted_opencode_pool()
    providers = list_picker_providers(
        current_provider="alibaba",
        user_providers={},
        custom_providers=[],
    )
    slugs = [p["slug"] for p in providers]
    assert "opencode-go" in slugs, (
        "Picker must show exhausted-pool providers so the user can select "
        "a different model under the same provider"
    )
