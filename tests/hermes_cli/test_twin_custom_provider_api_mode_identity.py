"""Twin ``providers:`` entries sharing base_url + model with different ``api_mode`` (#169791).

When two named custom-provider entries share ``base_url`` and both serve the same model,
differing only in ``api_mode`` (for example, a chat-completions entry and a responses entry
on the same LiteLLM endpoint), bare-``custom`` identity recovery must not silently pick
whichever entry comes first in config order:

1. Explicit caller-supplied provider / ``held`` wins over configured defaults.
2. Otherwise prefer ``model.provider``, then the entry whose ``api_mode`` matches ``model.api_mode``.
3. If matched entries disagree on the wire and nothing configured prefers one, refuse recovery
   (return ``None`` and log a warning) rather than guessing the wrong transport.
4. Entries that agree on the wire keep first-match behaviour (wire-safe).
"""

from __future__ import annotations

import logging

import pytest

from hermes_cli import runtime_provider as rp
from hermes_cli.runtime_provider_custom import (
    _endpoint_identity,
    canonical_custom_identity,
    empty_provider_identity,
    find_custom_provider_identity,
    find_custom_provider_identity_by_model,
    routed_custom_identity,
    session_provider_identity,
)

FLEET_URL = "http://192.168.11.56:4000/v1"
MODEL = "muse-ember-1.1"


def _twin_providers(*, second_key: str = "api_mode") -> dict:
    return {
        "fleet": {
            "name": "Fleet Router",
            "base_url": FLEET_URL,
            "api_key": "sk-fleet-chat",
            "model": MODEL,
            "models": {MODEL: {"context_length": 1048576}},
        },
        "fleet-responses": {
            "name": "Fleet Responses",
            "base_url": FLEET_URL,
            "api_key": "sk-fleet-responses",
            second_key: "codex_responses",
            "model": MODEL,
            "models": {MODEL: {"context_length": 1048576}},
        },
    }


def _patch_config(monkeypatch, config: dict) -> None:
    monkeypatch.setattr(rp, "load_config", lambda *a, **k: config)
    monkeypatch.setattr("hermes_cli.config.load_config", lambda *a, **k: config)
    model_cfg = config.get("model") if isinstance(config.get("model"), dict) else {}
    monkeypatch.setattr(rp, "_get_model_config", lambda: dict(model_cfg))
    monkeypatch.setattr(rp, "_try_resolve_from_custom_pool", lambda *a, **k: None)


def test_configured_default_provider_wins_over_first_twin(monkeypatch):
    """Issue #169791 reproduction: model.provider=fleet-responses selects custom:fleet-responses."""
    config = {
        "model": {
            "provider": "fleet-responses",
            "default": MODEL,
            "api_mode": "codex_responses",
        },
        "providers": _twin_providers(),
    }
    _patch_config(monkeypatch, config)

    assert find_custom_provider_identity_by_model(MODEL) == "custom:fleet-responses"
    assert find_custom_provider_identity(FLEET_URL) == "custom:fleet-responses"
    assert _endpoint_identity(FLEET_URL) == "custom:fleet-responses"
    assert routed_custom_identity(FLEET_URL, MODEL) == "custom:fleet-responses"
    assert empty_provider_identity(FLEET_URL, MODEL) == "custom:fleet-responses"
    assert canonical_custom_identity(base_url=FLEET_URL, model=MODEL) == "custom:fleet-responses"
    assert session_provider_identity("custom", "custom", FLEET_URL, MODEL) == "custom:fleet-responses"


@pytest.mark.parametrize("second_key", ["api_mode", "transport"])
def test_configured_api_mode_disambiguates_when_model_provider_is_bare(monkeypatch, second_key):
    """When model.provider is bare/unset, model.api_mode selects the matching wire entry."""
    config = {
        "model": {
            "provider": "custom",
            "default": MODEL,
            "api_mode": "codex_responses",
        },
        "providers": _twin_providers(second_key=second_key),
    }
    _patch_config(monkeypatch, config)

    assert find_custom_provider_identity_by_model(MODEL) == "custom:fleet-responses"
    assert find_custom_provider_identity(FLEET_URL) == "custom:fleet-responses"
    assert routed_custom_identity(FLEET_URL, MODEL) == "custom:fleet-responses"
    assert empty_provider_identity(FLEET_URL, MODEL) == "custom:fleet-responses"
    assert canonical_custom_identity(base_url=FLEET_URL, model=MODEL) == "custom:fleet-responses"


def test_explicit_caller_or_held_wins_over_configured_defaults(monkeypatch):
    """Explicit caller-supplied provider / held entry beats both model.provider and model.api_mode."""
    config = {
        "model": {
            "provider": "fleet-responses",
            "default": MODEL,
            "api_mode": "codex_responses",
        },
        "providers": _twin_providers(),
    }
    _patch_config(monkeypatch, config)

    assert routed_custom_identity(FLEET_URL, MODEL, config=config, held="custom:fleet") == "custom:fleet"
    assert canonical_custom_identity(base_url=FLEET_URL, model=MODEL, config_provider="fleet") == "custom:fleet"
    assert canonical_custom_identity(base_url=FLEET_URL, model=MODEL, requested="custom:fleet") == "custom:fleet"
    assert canonical_custom_identity(model=MODEL, config_provider="fleet") == "custom:fleet"


def test_ambiguous_wire_twins_refuse_recovery_and_log_warning(monkeypatch, caplog):
    """When matched twins disagree on api_mode and nothing configured prefers one, refuse recovery."""
    config = {
        "model": {"default": MODEL},
        "providers": _twin_providers(),
    }
    _patch_config(monkeypatch, config)

    with caplog.at_level(logging.WARNING, logger="hermes_cli.runtime_provider"):
        assert find_custom_provider_identity(FLEET_URL) is None
        assert find_custom_provider_identity_by_model(MODEL) is None
        assert _endpoint_identity(FLEET_URL) is None
        assert routed_custom_identity(FLEET_URL, MODEL) is None
        assert empty_provider_identity(FLEET_URL, MODEL) is None
        assert canonical_custom_identity(base_url=FLEET_URL, model=MODEL) is None
        assert session_provider_identity("custom", "custom", FLEET_URL, MODEL) == "custom"

    warnings = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert warnings
    assert any("disagree on api_mode" in msg and "custom:fleet" in msg and "custom:fleet-responses" in msg for msg in warnings)


def test_ambiguous_wire_twins_do_not_fall_through_to_unrelated_model_provider(monkeypatch):
    """Wire ambiguity on base_url refuses recovery instead of falling back to an unrelated provider."""
    providers = _twin_providers()
    providers["other"] = {
        "base_url": "http://10.0.0.99:4000/v1",
        "api_key": "sk-other",
        "model": "other-model",
    }
    config = {
        "model": {"provider": "other", "default": "other-model"},
        "providers": providers,
    }
    _patch_config(monkeypatch, config)

    assert canonical_custom_identity(base_url=FLEET_URL, model=MODEL) is None


def test_same_wire_twins_keep_first_match_behaviour(monkeypatch):
    """Entries that agree on api_mode are wire-safe and retain first-match behaviour."""
    config = {
        "model": {},
        "providers": {
            "fleet-a": {
                "base_url": FLEET_URL,
                "api_key": "sk-a",
                "model": MODEL,
                "models": {MODEL: {}},
            },
            "fleet-b": {
                "base_url": FLEET_URL,
                "api_key": "sk-b",
                "model": MODEL,
                "models": {MODEL: {}},
            },
        },
    }
    _patch_config(monkeypatch, config)

    assert find_custom_provider_identity(FLEET_URL) == "custom:fleet-a"
    assert routed_custom_identity(FLEET_URL, MODEL) == "custom:fleet-a"
    assert canonical_custom_identity(base_url=FLEET_URL, model=MODEL) == "custom:fleet-a"


def test_tui_gateway_resolve_agent_model_runtime_keeps_responses_wire(monkeypatch):
    """End-to-end through tui_gateway.server._resolve_agent_model_runtime: bare custom resolves codex_responses."""
    from tui_gateway import server

    config = {
        "model": {
            "provider": "fleet-responses",
            "default": MODEL,
            "api_mode": "codex_responses",
        },
        "providers": _twin_providers(),
    }
    _patch_config(monkeypatch, config)

    model, runtime = server._resolve_agent_model_runtime(
        {"model": MODEL, "provider": "custom", "base_url": FLEET_URL},
        None,
    )
    assert model == MODEL
    assert runtime["requested_provider"] == "custom:fleet-responses"
    assert runtime["api_mode"] == "codex_responses"
    assert runtime["source"] == "custom_provider:Fleet Responses"
