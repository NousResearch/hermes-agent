"""Plugin metadata contracts for persisted slot counts and native price rows."""

from __future__ import annotations

import json

import pytest

from hermes_cli import auth, models_pricing
from hermes_constants import reset_hermes_home_override, set_hermes_home_override


def test_slot_inventory_counts_custom_routes_and_skips_empty(tmp_path, monkeypatch):
    home = tmp_path / "primary"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    store = home / "auth.json"
    store.write_text(json.dumps({
        "credential_pool": {
            "custom:work": [{"label": "fixture-a"}, {"label": "fixture-b"}],
            "openai-codex": [],
        },
        "providers": {},
    }))
    before = store.read_bytes()

    assert auth.configured_credential_slot_counts() == {"custom:work": 2}
    assert store.read_bytes() == before


def test_slot_inventory_follows_profile_wins_fallback(tmp_path, monkeypatch):
    env_home = tmp_path / "env"
    profile_home = tmp_path / "profile"
    env_home.mkdir()
    profile_home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(env_home))
    env_store = env_home / "auth.json"
    env_store.write_text(json.dumps({"credential_pool": {
        "openai": [{"id": "borrowed"}],
        "shared": [{"id": "global-row"}],
    }}))
    profile_store = profile_home / "auth.json"
    profile_store.write_text(json.dumps({"credential_pool": {
        "gemini": [{"id": "owned"}],
        "shared": [{"id": "p1"}, {"id": "p2"}],
    }}))
    before = env_store.read_bytes(), profile_store.read_bytes()

    override = set_hermes_home_override(profile_home)
    try:
        # Profile rows win per route; the env root fills only missing routes.
        assert auth.configured_credential_slot_counts() == {
            "gemini": 1, "shared": 2, "openai": 1}
        # A missing fallback store is fine: the profile stands alone.
        env_store.unlink()
        assert auth.configured_credential_slot_counts() == {
            "gemini": 1, "shared": 2}
    finally:
        reset_hermes_home_override(override)
    assert profile_store.read_bytes() == before[1]


def test_slot_inventory_rejects_malformed_shapes(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    store = home / "auth.json"
    # A store Hermes's own loader reads as credential-bearing is strictly
    # validated; a store it normalises to empty (no well-formed sections)
    # stays empty, consistent with every other Hermes reader.
    malformed = [
        {"credential_pool": ["not-a-dict"], "providers": {}},
        {"credential_pool": {"openai": {"not": "a-list"}}},
        {"credential_pool": {"openai": [{"id": "ok"}]}, "providers": ["not-a-dict"]},
        {"credential_pool": {}, "providers": {"nous": "not-a-dict"}},
    ]
    for shape in malformed:
        store.write_text(json.dumps(shape))
        with pytest.raises(ValueError, match="Malformed Hermes credential inventory"):
            auth.configured_credential_slot_counts()


def test_slot_inventory_rejects_unreadable_global_store(tmp_path, monkeypatch):
    env_home = tmp_path / "env"
    profile_home = tmp_path / "profile"
    env_home.mkdir()
    profile_home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(env_home))
    env_store = env_home / "auth.json"
    env_store.write_text("{")
    (profile_home / "auth.json").write_text(json.dumps(
        {"credential_pool": {"gemini": [{"id": "owned"}]}}))

    override = set_hermes_home_override(profile_home)
    try:
        # The profile is healthy but global-only routes are unknowable: raise
        # rather than certify the profile inventory as complete.
        with pytest.raises(ValueError, match="Unreadable Hermes credential inventory"):
            auth.configured_credential_slot_counts()
    finally:
        reset_hermes_home_override(override)
    # Read-only: corrupt bytes untouched, nothing quarantined or created.
    assert env_store.read_text() == "{"
    assert sorted(p.name for p in env_home.iterdir()) == ["auth.json"]


def test_slot_inventory_counts_singleton_only_routes_structurally(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    store = home / "auth.json"
    store.write_text(json.dumps({
        "credential_pool": {"openai": [{"id": "row"}]},
        "providers": {
            "nous": {"access_token": "fixture-token", "auth_type": "oauth"},
            "openai": {"access_token": "fixture-mirror"},
            "hollow": {},
        },
    }))

    # Pool rows win (no double count for openai); a stored singleton state
    # counts one slot without validity assessment; empty states are omitted.
    assert auth.configured_credential_slot_counts() == {"openai": 1, "nous": 1}


def test_slot_inventory_withholds_per_profile_fallback_like_the_helper(
        tmp_path, monkeypatch):
    """Agent-CLI (external_process) logins belong to one profile: root rows and
    root singleton states never evidence them under a named profile — exactly
    as read_credential_pool withholds them. The carve-out is fallback-only:
    profile-owned rows still count."""
    import types

    from hermes_cli import auth_plugin_providers as ap

    real_lookup = ap.registry_lookup

    def lookup(slug):
        if slug in ("agent-cli-fixture", "agent-cli-single"):
            return types.SimpleNamespace(auth_type="external_process")
        return real_lookup(slug)

    monkeypatch.setattr(ap, "registry_lookup", lookup)
    env_home = tmp_path / "env"
    profile_home = tmp_path / "profile"
    env_home.mkdir()
    profile_home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(env_home))
    (env_home / "auth.json").write_text(json.dumps({
        "credential_pool": {
            "agent-cli-fixture": [{"id": "root-1"}, {"id": "root-2"}],
            "plain": [{"id": "borrowed"}],
        },
        "providers": {
            "agent-cli-single": {"access_token": "fixture-root"},
            "plain-single": {"access_token": "fixture-root"},
        },
    }))
    (profile_home / "auth.json").write_text(json.dumps({"credential_pool": {
        "agent-cli-fixture": [{"id": "owned"}],
    }}))

    override = set_hermes_home_override(profile_home)
    try:
        assert auth.configured_credential_slot_counts() == {
            "agent-cli-fixture": 1, "plain": 1, "plain-single": 1}
        # Parity with the documented helper on every route shape above.
        assert auth.read_credential_pool("agent-cli-fixture") == [{"id": "owned"}]
        assert auth.read_credential_pool("plain") == [{"id": "borrowed"}]
        assert auth.read_credential_pool("agent-cli-single") == []
    finally:
        reset_hermes_home_override(override)


def test_slot_inventory_does_not_create_or_copy_auth_store(tmp_path, monkeypatch):
    home = tmp_path / "metadata-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    assert auth.configured_credential_slot_counts() == {}
    assert list(home.iterdir()) == []
    target = home / "auth.json"
    target.write_text("{")
    with pytest.raises(ValueError, match="Unreadable Hermes credential inventory"):
        auth.configured_credential_slot_counts()
    assert list(home.iterdir()) == [target]
    assert target.read_text() == "{"


def test_native_price_metadata_preserves_rates_and_only_exposes_price_fields(monkeypatch):
    requests = []

    def get_pricing(provider, *, cached_only):
        requests.append((provider, cached_only))
        return {
            "lab/model": {"prompt": "0", "completion": "0.0000001200",
                          "input_cache_read": "0.0000000006", "input_cache_write": 0,
                          "private": "bookkeeping",
                          "original": {"prompt": "0.00000008", "completion": "0.00000030",
                                       "input_cache_read": "0.000000002", "private": "bookkeeping"}},
            "lab/invalid": {"prompt": "0", "completion": "1", "input_cache_read": "invalid"},
            "lab/invalid-list": {"prompt": 0, "completion": "1",
                                 "original": {"prompt": "Infinity", "completion": "1"}},
            "lab/invalid-write": {"prompt": 0, "completion": "1", "input_cache_write": -1},
        }

    monkeypatch.setattr(models_pricing, "get_pricing_for_provider", get_pricing)
    expected = {
        "lab/model": {"prompt": 0, "completion": 0.00000012, "input_cache_read": 0.0000000006,
                      "input_cache_write": 0, "original": {"prompt": 0.00000008, "completion": 0.00000030,
                                   "input_cache_read": 0.000000002}},
        "lab/invalid-list": {"prompt": 0, "completion": 1},
        "lab/invalid-write": {"prompt": 0, "completion": 1},
    }
    assert models_pricing.get_native_model_pricing("nous") == expected
    assert models_pricing.get_native_model_pricing("nous", cached_only=False) == expected
    assert requests == [("nous", True), ("nous", False)]


def test_native_price_selection_matches_exact_models_and_can_skip_a_fetch(monkeypatch):
    fetch = []
    rate = {"prompt": 1, "completion": 2, "input_cache_write": 3}

    def get_pricing(provider, *, cached_only):
        fetch.append((provider, cached_only))
        return {"org/model": rate, "other/model": rate, "model": rate}

    monkeypatch.setattr(models_pricing, "get_pricing_for_provider", get_pricing)
    assert models_pricing.get_native_model_pricing("nous", model_ids=["org/model", "missing"]) == {
        "org/model": rate,
    }
    assert models_pricing.get_native_model_pricing("nous", model_ids=[], cached_only=False) == {}
    assert fetch == [("nous", True)]


def test_native_price_capability_distinguishes_custom_route_identity(monkeypatch):
    def no_fetch(*args, **kwargs):
        pytest.fail("capability checks must never fetch prices")

    monkeypatch.setattr(models_pricing, "get_pricing_for_provider", no_fetch)
    assert models_pricing.supports_native_pricing("nous")
    assert not models_pricing.supports_native_pricing("custom:nous")
    assert not models_pricing.supports_native_pricing("unrecognised-provider")
