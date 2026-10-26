"""``canonical_custom_identity`` must return the durable config-key identity.

A keyed ``providers:`` entry's identity is its config key, not its display
name — ``custom_provider_slug`` encodes that, and the endpoint- and
model-based recovery sources both honour it. The configured-provider fallback
built its slug from whatever string the caller had, so a display name that
differs from its key healed to ``custom:<display-name>``: a second identity
for the same endpoint that no longer matches what persistence and routing
store.

Both spellings match the entry (``_get_named_custom_provider`` accepts
either), so the test asserts they converge on one identity rather than
asserting any particular spelling is rejected.
"""

from __future__ import annotations

import json
import os

import psutil
import pytest

from hermes_cli import runtime_provider as rp

PROVIDER_KEY = "my-endpoint"
DISPLAY_NAME = "My Endpoint Display"
BASE_URL = "https://example.invalid/v1"
MODEL = "cool-model-1"

CANONICAL = f"custom:{PROVIDER_KEY}"


@pytest.fixture
def keyed_provider_config(monkeypatch):
    """A ``providers:`` entry whose display name differs from its config key."""
    config = {
        "providers": {
            PROVIDER_KEY: {
                "name": DISPLAY_NAME,
                "api": BASE_URL,
                "api_key": "sk-test",
                "default_model": MODEL,
                "models": [MODEL],
            }
        }
    }
    monkeypatch.setattr(rp, "load_config", lambda *a, **k: config)
    monkeypatch.setattr("hermes_cli.config.load_config", lambda *a, **k: config)
    monkeypatch.setattr(rp, "_get_model_config", dict)
    return config


def test_display_name_heals_to_the_config_key_identity(keyed_provider_config):
    """The regression: the display-name spelling must not mint a second identity."""
    assert rp.canonical_custom_identity(config_provider=DISPLAY_NAME) == CANONICAL


def test_config_model_provider_display_name_heals_too(keyed_provider_config, monkeypatch):
    """Same path reached through ``config.model.provider`` rather than an argument."""
    monkeypatch.setattr(rp, "_get_model_config", lambda: {"provider": DISPLAY_NAME})
    assert rp.canonical_custom_identity() == CANONICAL


def test_config_key_spelling_still_resolves(keyed_provider_config):
    """The spelling that already worked keeps working."""
    assert rp.canonical_custom_identity(config_provider=PROVIDER_KEY) == CANONICAL


def test_requested_identity_keeps_the_live_endpoint_contract(keyed_provider_config):
    """A requested route still beats a model or configured provider from another endpoint."""
    keyed_provider_config["providers"]["other"] = {
        "api": "https://other.invalid/v1", "models": ["other-model"],
    }
    assert rp.canonical_custom_identity(
        base_url=BASE_URL, requested=CANONICAL, config_provider="custom:other", model="other-model",
    ) == CANONICAL
    # A stale request whose entry moved cannot send its new credential to the old endpoint.
    assert rp.canonical_custom_identity(
        base_url=BASE_URL, requested="custom:other", config_provider="custom:other", model="other-model",
    ) == CANONICAL


def test_delegation_keeps_an_existing_named_runtime():
    """An explicit current identity inherits its live bundle without catalog re-resolution."""
    from types import SimpleNamespace
    from tools.delegate_tool_config import _resolve_delegation_credentials

    parent = SimpleNamespace(
        provider="custom", requested_provider=CANONICAL, model=MODEL,
        base_url=BASE_URL, request_overrides={"extra_body": {"route": "live"}},
    )
    assert _resolve_delegation_credentials({}, parent) == {
        "model": None, "provider": None, "base_url": None, "api_key": None, "api_mode": None,
        "request_overrides": {"extra_body": {"route": "live"}},
    }


def test_all_recovery_sources_agree_on_one_identity(keyed_provider_config):
    """Endpoint, model and configured-provider recovery must not disagree.

    Three sources feeding the same session-identity slot is only safe while
    they agree; a divergent one silently splits an endpoint in two.
    """
    by_url = rp.canonical_custom_identity(base_url=BASE_URL)
    by_model = rp.canonical_custom_identity(model=MODEL)
    by_config = rp.canonical_custom_identity(config_provider=DISPLAY_NAME)

    assert {by_url, by_model, by_config} == {CANONICAL}


def test_unconfigured_candidate_still_returns_none(keyed_provider_config):
    """Fail-closed contract: never invent an identity resolution can't honour."""
    assert rp.canonical_custom_identity(config_provider="not-a-configured-entry") is None


def test_legacy_unkeyed_entry_keeps_its_name_identity(monkeypatch):
    """``custom_providers:`` entries have no key, so the name stays the identity."""
    config = {
        "custom_providers": [
            {
                "name": "Legacy Endpoint",
                "base_url": "https://legacy.invalid/v1",
                "api_key": "sk-legacy",
                "models": ["legacy-model"],
            }
        ]
    }
    monkeypatch.setattr(rp, "load_config", lambda *a, **k: config)
    monkeypatch.setattr("hermes_cli.config.load_config", lambda *a, **k: config)
    monkeypatch.setattr(rp, "_get_model_config", dict)

    assert rp.canonical_custom_identity(config_provider="Legacy Endpoint") == "custom:legacy-endpoint"


RELAY_URL = "https://relay.example.invalid/api/anthropic"
RELAY_MODEL = "glm-5.3-flash"


@pytest.fixture
def two_scopes_one_model(monkeypatch):
    """Two accounts on one relay: same endpoint AND the same model id, one ``key_env`` each.

    Neither signal the recovery paths lean on can tell them apart — only the configured name can,
    which is why that name must survive the lookup instead of being re-derived from the URL."""
    config = {
        "providers": {
            "glm-flash": {
                "api": RELAY_URL,
                "key_env": "GLM_FLASH_KEY",
                "default_model": RELAY_MODEL,
                "models": [RELAY_MODEL],
            },
            "glm-flash-echo": {
                "api": RELAY_URL,
                "key_env": "GLM_FLASH_ECHO_KEY",
                "default_model": RELAY_MODEL,
                "models": [RELAY_MODEL],
            },
        }
    }
    monkeypatch.setattr(rp, "load_config", lambda *a, **k: config)
    monkeypatch.setattr("hermes_cli.config.load_config", lambda *a, **k: config)
    monkeypatch.setattr(rp, "_get_model_config", dict)
    return config


def test_configured_candidate_keeps_its_own_identity(two_scopes_one_model):
    """Regression: the candidate was resolved to an entry and then thrown away in favour of a
    base_url lookup, which answers the FIRST scope on a shared endpoint. Asking for the second
    scope healed to the first one — and billed its key (#118285)."""
    assert rp.canonical_custom_identity(config_provider="glm-flash-echo") == "custom:glm-flash-echo"
    assert rp.canonical_custom_identity(config_provider="glm-flash") == "custom:glm-flash"


def test_ambiguous_model_lets_the_configured_provider_decide(two_scopes_one_model, monkeypatch):
    """Silence from the weak signal must fall through to the signal that does name a scope; only
    entries with an endpoint compete, so a settings block listing the model never silences it."""
    monkeypatch.setattr(rp, "_get_model_config", lambda: {"provider": "glm-flash-echo"})
    assert rp.canonical_custom_identity(model=RELAY_MODEL) == "custom:glm-flash-echo"

    del two_scopes_one_model["providers"]["glm-flash-echo"]
    two_scopes_one_model["providers"]["openai"] = {"models": [RELAY_MODEL]}
    assert rp.find_custom_provider_identity_by_model(RELAY_MODEL) == "custom:glm-flash"
@pytest.mark.parametrize("owned,expected", [(True, "llamacpp"), (False, CANONICAL)])
def test_managed_endpoint_identity_respects_ownership(
    keyed_provider_config, tmp_path, monkeypatch, owned, expected
):
    """Only a live owned endpoint outranks an unrelated configured model."""
    managed_url = "http://127.0.0.1:18434/v1"
    process = psutil.Process(os.getpid())
    owner = process.parent()
    assert owner is not None
    state_file = tmp_path / "server.json"
    state_file.write_text(
        json.dumps({
            "base_url": managed_url, "pid": process.pid if owned else 0,
            "create_time": process.create_time(), "executable": process.exe(),
            "owner_pid": owner.pid, "owner_create_time": owner.create_time(),
        }),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "hermes_cli.local_runtime.supervisor.state_path", lambda: state_file
    )

    assert rp.canonical_custom_identity(
        base_url=managed_url + "/", config_provider=PROVIDER_KEY, model=MODEL
    ) == expected


class TestIsRoutableProvider:
    """``is_routable_provider`` gates session-resume fallback: a persisted
    provider name that no longer resolves (renamed/removed) must be detected
    so recovery falls back instead of failing agent init with
    "Unknown provider '<name>'".
    """

    def test_empty_auto_and_builtin_are_routable(self, keyed_provider_config):
        assert rp.is_routable_provider(None) is True
        assert rp.is_routable_provider("") is True
        assert rp.is_routable_provider("auto") is True
        assert rp.is_routable_provider("openrouter") is True

    def test_bare_custom_is_not_routable(self, keyed_provider_config):
        # The resolved billing class, not a routable identity — restore
        # paths must heal it (canonical_custom_identity) or fall back.
        assert rp.is_routable_provider("custom") is False

    def test_registered_names_are_routable(self, keyed_provider_config):
        assert rp.is_routable_provider(PROVIDER_KEY) is True
        assert rp.is_routable_provider(CANONICAL) is True

    def test_stale_name_is_not_routable(self, keyed_provider_config):
        # Same endpoint family, but the OLD slug no longer matches any
        # configured entry — the regression this gate exists for.
        assert rp.is_routable_provider("stale-endpoint") is False
        assert rp.is_routable_provider("custom:stale-endpoint") is False

    def test_legacy_unkeyed_name_is_routable(self, monkeypatch):
        config = {
            "custom_providers": [
                {
                    "name": "Legacy Endpoint",
                    "base_url": "https://legacy.invalid/v1",
                    "api_key": "sk-legacy",
                    "models": ["legacy-model"],
                }
            ]
        }
        monkeypatch.setattr(rp, "load_config", lambda *a, **k: config)
        monkeypatch.setattr("hermes_cli.config.load_config", lambda *a, **k: config)
        monkeypatch.setattr(rp, "_get_model_config", dict)

        assert rp.is_routable_provider("legacy-endpoint") is True
        assert rp.is_routable_provider("custom:legacy-endpoint") is True
        assert rp.is_routable_provider("Legacy Endpoint") is True


def test_model_beats_ambiguous_shared_base_url(monkeypatch):
    """Disjoint model catalogs disambiguate providers sharing one gateway."""
    shared = "https://shared.invalid/v1"
    config = {
        "custom_providers": [
            {
                "name": "ark",
                "base_url": shared,
                "api_key": "sk-ark",
                "model": "model-a-default",
                "models": {"model-a-default": {}},
            },
            {
                "name": "newapi",
                "base_url": shared,
                "api_key": "sk-newapi",
                "model": "model-b-default",
                "models": {"model-b-current": {}, "model-b-default": {}},
            },
        ]
    }
    monkeypatch.setattr(rp, "load_config", lambda *a, **k: config)
    monkeypatch.setattr("hermes_cli.config.load_config", lambda *a, **k: config)

    assert rp.find_custom_provider_identity(shared) == "custom:ark"
    assert (
        rp.canonical_custom_identity(
            base_url=shared,
            config_provider="custom:ark",
            model="model-b-current",
        )
        == "custom:newapi"
    )


def test_keyed_model_beats_shared_base_url_and_keeps_provider_key(monkeypatch):
    """Keyed providers retain their config key when model and URL disagree."""
    shared = "https://shared.invalid/v1"
    config = {
        "providers": {
            "provider-a": {
                "name": "Provider A",
                "api": shared,
                "api_key": "sk-a",
                "default_model": "model-a",
                "models": ["model-a"],
            },
            "provider-b": {
                "name": "Provider B",
                "api": shared,
                "api_key": "sk-b",
                "default_model": "model-b",
                "models": ["model-b"],
            },
        }
    }
    monkeypatch.setattr(rp, "load_config", lambda *a, **k: config)
    monkeypatch.setattr("hermes_cli.config.load_config", lambda *a, **k: config)

    assert rp.find_custom_provider_identity(shared) == "custom:provider-a"
    assert (
        rp.canonical_custom_identity(
            base_url=shared,
            config_provider="custom:provider-a",
            model="model-b",
        )
        == "custom:provider-b"
    )
