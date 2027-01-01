"""A normal picker open (``cached_only=True``) finds pricing after a backend restart.

#131240: the pricing catalog cache is process-local, so every backend restart left the
first picker open unpriced. The disk persistence must serve the picker's real read
seam — ``get_pricing_for_provider(..., cached_only=True)`` — not only direct
``_cached_catalog`` reads, for every provider the picker prices: a cold process must
find the entry under the key the previous process wrote (the provider-key map is
process-local too, and nous/novita/deepinfra keys are resolved dynamically).
"""

from __future__ import annotations

import time

import pytest

import hermes_cli.inventory as inv
import hermes_cli.models_pricing as mp


@pytest.fixture(autouse=True)
def _isolated_disk_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(mp, "_disk_cache_path", lambda: tmp_path / "pricing-cache.json")
    mp._pricing_cache.clear()
    mp._pricing_cache_retry_after.clear()
    mp._disk_cache_checked.clear()
    mp._pricing_provider_cache_keys.clear()
    yield
    mp._pricing_cache.clear()
    mp._pricing_cache_retry_after.clear()
    mp._disk_cache_checked.clear()
    mp._pricing_provider_cache_keys.clear()


# Captured before the autouse fixture patches it: the home-scoping test needs the
# real resolver (it must follow get_hermes_home(), not the fixture's tmp file).
_REAL_DISK_CACHE_PATH = mp._disk_cache_path


def _restart_process_caches() -> None:
    """Simulate a backend restart: every process-local pricing map goes cold."""
    mp._pricing_cache.clear()
    mp._pricing_cache_retry_after.clear()
    mp._disk_cache_checked.clear()
    mp._pricing_provider_cache_keys.clear()


def _login(monkeypatch, api_key: str, base: str, expires_at: str | None = None) -> None:
    """Put *api_key* into the Nous auth state the cache-only path reads (local state
    only — no token refresh), so a cold picker can name the entry the previous process
    persisted under this credential. *expires_at* simulates a runtime key nearing rotation."""
    monkeypatch.setattr("hermes_cli.auth._load_auth_store", lambda: {})
    monkeypatch.setattr(
        "hermes_cli.auth._load_provider_state",
        lambda _store, _provider: {
            "agent_key": api_key,
            "inference_base_url": base,
            "agent_key_expires_at": expires_at,
        },
    )
    monkeypatch.setattr(mp, "get_cached_nous_inference_base_url", lambda: base)


def test_nous_picker_read_finds_the_persisted_catalog_after_a_restart(monkeypatch):
    """The nous cache key is dynamic (base + credential fingerprint), so the cold
    process must resolve the persisted entry without the process-local key map."""
    base = "https://inference.example.test"
    _login(monkeypatch, "sk-test", base)
    catalog = {"nous/model-a": {"prompt": "0", "completion": "0"}}
    key = base + mp._pricing_auth_fingerprint("sk-test")
    mp._cache_catalog(key, catalog, ttl_seconds=300.0)

    _restart_process_caches()

    pricing = mp.get_pricing_for_provider("nous", cached_only=True)
    assert pricing == catalog, "a normal picker open after a restart must find the persisted nous catalog"


def test_nous_expired_policy_catalog_is_not_resurrected(monkeypatch):
    """The persisted Nous catalog is the org's policy allowlist; an expired entry
    must not answer a restart-warmed picker read."""
    base = "https://inference.example.test"
    _login(monkeypatch, "sk-test", base)
    key = base + mp._pricing_auth_fingerprint("sk-test")
    now = time.time()
    monkeypatch.setattr(time, "time", lambda: now)
    mp._cache_catalog(key, {"nous/revoked": {"prompt": "1"}}, ttl_seconds=300.0)

    _restart_process_caches()
    monkeypatch.setattr(time, "time", lambda: now + 301.0)
    try:
        assert mp.get_pricing_for_provider("nous", cached_only=True) == {}
    finally:
        monkeypatch.undo()


def test_rotated_credential_does_not_read_the_previous_account_catalog(monkeypatch):
    """The cold picker read names the ACTIVE credential's entry exactly: a rotated-away
    account's persisted catalog never answers, and an unknown credential stays pending
    for the prewarm to persist under the new key."""
    base = "https://inference.example.test"
    old_catalog = {"nous/old-account": {"prompt": "1", "completion": "1"}}
    new_catalog = {"nous/new-account": {"prompt": "2", "completion": "2"}}
    mp._cache_catalog(base + mp._pricing_auth_fingerprint("sk-old"), old_catalog, ttl_seconds=300.0)
    mp._cache_catalog(base + mp._pricing_auth_fingerprint("sk-new"), new_catalog, ttl_seconds=300.0)

    _login(monkeypatch, "sk-new", base)
    _restart_process_caches()
    assert mp.get_pricing_for_provider("nous", cached_only=True) == new_catalog

    _login(monkeypatch, "sk-rotated", base)
    _restart_process_caches()
    pricing = mp.get_pricing_for_provider("nous", cached_only=True)
    assert pricing == {}, "neither the previous nor the rotated-away credential's catalog may answer"
    assert "nous/old-account" not in pricing and "nous/new-account" not in pricing


def test_expired_agent_key_leaves_the_persisted_catalog_pending(monkeypatch):
    """An agent key past its expiry is about to rotate, so the next fetch lands under a
    NEW key; the cold read stays empty instead of resurrecting the old entry."""
    base = "https://inference.example.test"
    key = base + mp._pricing_auth_fingerprint("sk-test")
    mp._cache_catalog(key, {"nous/model": {"prompt": "1", "completion": "1"}}, ttl_seconds=300.0)

    _login(monkeypatch, "sk-test", base, expires_at="2020-01-01T00:00:00Z")
    _restart_process_caches()
    assert mp.get_pricing_for_provider("nous", cached_only=True) == {}


def test_openrouter_picker_read_finds_the_persisted_catalog_after_a_restart():
    catalog = {"openrouter/auto": {"prompt": "0.000001", "completion": "0"}}
    mp._cache_catalog("https://openrouter.ai/api", catalog)

    _restart_process_caches()

    assert mp.get_pricing_for_provider("openrouter", cached_only=True) == catalog


def test_novita_picker_read_finds_the_persisted_catalog_after_a_restart(monkeypatch):
    monkeypatch.setenv("NOVITA_BASE_URL", "https://api.novita.example.test/openai/v1")
    catalog = {"novita/model": {"prompt": "0.000001", "completion": "0"}}
    mp._cache_catalog("https://api.novita.example.test/openai/v1", catalog)

    _restart_process_caches()

    assert mp.get_pricing_for_provider("novita", cached_only=True) == catalog


def test_deepinfra_picker_read_finds_the_persisted_catalog_after_a_restart(monkeypatch):
    """DeepInfra's derived pricing must survive a restart like every other priced
    provider's, instead of depending on the process-local raw catalog cache."""
    monkeypatch.setattr(
        "hermes_cli.models._deepinfra_catalog_url",
        lambda: ("https://api.deepinfra.example.test#anon", "https://api.deepinfra.example.test/models?q"),
        raising=False,
    )
    catalog = {"deepinfra/model": {"prompt": "0.0000001", "completion": "0"}}
    mp._cache_catalog("https://api.deepinfra.example.test#anon", catalog)

    _restart_process_caches()

    assert mp.get_pricing_for_provider("deepinfra", cached_only=True) == catalog


def test_kilocode_picker_read_finds_the_persisted_catalog_after_a_restart(monkeypatch):
    """KiloCode's cold read resolves its static scope itself, like the other static
    providers, instead of depending on the process-local key map."""
    monkeypatch.setenv("KILOCODE_BASE_URL", "https://kilo.example.test/v1")
    key = mp._kilo_pricing_scope()
    assert key == "https://kilo.example.test"
    catalog = {"kilo/model": {"prompt": "0.000001", "completion": "0"}}
    mp._cache_catalog(key, catalog)

    _restart_process_caches()

    assert mp.get_pricing_for_provider("kilocode", cached_only=True) == catalog


def test_one_profile_s_disk_miss_does_not_suppress_another_profile_s_lookup(monkeypatch, tmp_path):
    """The disk one-shot set is keyed on the Hermes home: the backend multiplexes
    profiles, so one profile's miss must not suppress another profile's lookup of
    the same key."""
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    # The autouse fixture points _disk_cache_path at a shared tmp file; the real
    # resolver (which follows get_hermes_home()) is the whole point of this test.
    monkeypatch.setattr(mp, "_disk_cache_path", _REAL_DISK_CACHE_PATH)

    key = mp._OPENROUTER_PRICING_BASE
    catalog_a = {"a/model": {"prompt": "1", "completion": "1"}}
    token_a = set_hermes_home_override(str(tmp_path / "home-a"))
    try:
        mp._cache_catalog(key, catalog_a)
        # Restart-cold memory (the one-shot set is deliberately left alone throughout).
        mp._pricing_cache.clear()
        mp._pricing_cache_retry_after.clear()

        token_b = set_hermes_home_override(str(tmp_path / "home-b"))
        try:
            # Home B holds nothing: this miss is recorded for (home B, key) only.
            assert mp._cached_catalog(key) is None
        finally:
            reset_hermes_home_override(token_b)

        # Back under home A: its lookup still happens despite home B's recorded miss.
        assert mp._cached_catalog(key) == catalog_a
    finally:
        reset_hermes_home_override(token_a)
        mp._pricing_cache.clear()
        mp._pricing_cache_retry_after.clear()


def test_cold_picker_payload_prices_restart_warmed_rows_and_keeps_cold_nous_entitlement_fail_closed(monkeypatch):
    """End to end through the real picker payload: rows price from what the previous
    process persisted (openrouter, kilocode), while a cold Nous entitlement keeps that
    row locked — prices and tier unknown must never render fail-open."""
    base = "https://inference.example.test"
    _login(monkeypatch, "sk-test", base)
    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    monkeypatch.setenv("KILOCODE_BASE_URL", "https://kilo.example.test/v1")

    # What the previous process persisted, under the keys the real lookups resolve.
    mp._cache_catalog(
        base + mp._pricing_auth_fingerprint("sk-test"),
        {"nous/paid": {"prompt": "0.000002", "completion": "0.00001"},
         "nous/free": {"prompt": "0", "completion": "0"}},
        ttl_seconds=300.0,
    )
    mp._cache_catalog(
        mp._OPENROUTER_PRICING_BASE,
        {"vendor/paid": {"prompt": "0.000001", "completion": "0"},
         "vendor/free": {"prompt": "0", "completion": "0"}},
    )
    mp._cache_catalog(mp._kilo_pricing_scope(), {"kilo/model": {"prompt": "0", "completion": "0"}})

    rows = [
        {"slug": "nous", "name": "Nous", "models": ["nous/paid", "nous/free"], "total_models": 2,
         "is_current": True, "is_user_defined": False, "source": "built-in"},
        {"slug": "openrouter", "name": "OpenRouter", "models": ["vendor/paid", "vendor/free"], "total_models": 2,
         "is_current": False, "is_user_defined": False, "source": "built-in"},
        {"slug": "kilocode", "name": "Kilo Code", "models": ["kilo/model"], "total_models": 1,
         "is_current": False, "is_user_defined": False, "source": "built-in"},
    ]
    monkeypatch.setattr("hermes_cli.model_switch.list_authenticated_providers", lambda **_kwargs: rows)
    monkeypatch.setattr(inv, "_moa_provider_row", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(inv, "_apply_capabilities", lambda _rows, **_kwargs: None)
    monkeypatch.setattr(inv, "_apply_featured", lambda _rows, **_kwargs: None)
    monkeypatch.setattr(inv, "_strip_aggregator_overlaps", lambda _rows: None)
    monkeypatch.setattr(inv, "_pricing_prewarm_threads", {})
    monkeypatch.setattr(inv, "_prewarm_pricing_async", lambda *_args, **_kwargs: None)
    monkeypatch.setattr("hermes_cli.models.get_cached_nous_free_tier", lambda: None)
    monkeypatch.setattr(
        "hermes_cli.models.partition_nous_models_by_tier",
        lambda ids, _pricing, _free_tier: (list(ids), []),
    )

    _restart_process_caches()

    payload = inv.build_model_options_payload(
        inv.ConfigContext(
            current_provider="nous",
            current_model="nous/paid",
            current_base_url="",
            user_providers={},
            custom_providers=[],
        )
    )
    by_slug = {row.get("slug"): row for row in payload["providers"]}

    openrouter = by_slug["openrouter"]
    assert openrouter["pricing"]["vendor/paid"]["input"] == "$1.00"
    assert openrouter["pricing"]["vendor/free"]["free"] is True

    kilocode = by_slug["kilocode"]
    assert kilocode["pricing"]["kilo/model"]["free"] is True

    nous = by_slug["nous"]
    assert nous["free_tier_pending"] is True
    assert nous["unavailable_models"] == ["nous/paid", "nous/free"]
    assert "pricing" not in nous
