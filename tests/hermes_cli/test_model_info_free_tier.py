"""/api/model/info names the model a new session runs on, including on the Nous free tier.

Desktop seeds the new-chat composer pill from this route before any session exists. A fresh
install keeps the example config's ``model.default`` (``anthropic/claude-opus-4.6``, provider
``auto``) while the claimed welcome trial routes every session to ``nous/welcome``
(``anon_auth.pin_model_for_route``), so echoing the config painted "Opus 4.6" until the first
reply's ``session.info`` corrected it.
"""

from __future__ import annotations

import pytest

from hermes_cli.config import load_config, save_config
from tests.hermes_cli.anon_portal import claimed_trial, install_portal

# What a fresh install's config.yaml carries: cli-config.yaml.example's model section.
_EXAMPLE_MODEL = {"default": "anthropic/claude-opus-4.6", "provider": "auto",
                  "base_url": "https://openrouter.ai/api/v1"}


@pytest.fixture
def free_tier_install(monkeypatch, tmp_path):
    for var in ("OPENROUTER_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "NOUS_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    import agent.model_metadata as metadata
    monkeypatch.setattr(metadata, "get_model_context_length", lambda *a, **k: 0)
    install_portal(monkeypatch, tmp_path)
    claimed_trial(monkeypatch)


def _write_model(model: dict) -> None:
    config = load_config()
    config["model"] = model
    save_config(config)


def test_a_fresh_free_tier_install_reports_the_welcome_model(free_tier_install):
    from hermes_cli.web_routers.models import get_model_info

    _write_model(_EXAMPLE_MODEL)

    info = get_model_info()

    assert (info["model"], info["provider"]) == ("nous/welcome", "nous")


def test_an_explicit_provider_beside_the_free_tier_keeps_its_model(free_tier_install, monkeypatch):
    from hermes_cli.web_routers.models import get_model_info

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    _write_model(dict(_EXAMPLE_MODEL, provider="openrouter"))

    info = get_model_info()

    assert (info["model"], info["provider"]) == ("anthropic/claude-opus-4.6", "openrouter")
