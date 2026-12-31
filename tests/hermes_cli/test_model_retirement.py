"""A retired configured Codex model is named at startup and in `hermes doctor`, with how to switch."""
from __future__ import annotations

import pytest


@pytest.mark.parametrize("provider", ["openai-api", "anthropic", ""])
def test_startup_skips_model_normalization_for_providers_without_retirements(provider, monkeypatch):
    from hermes_cli.model_retirement import warn_retired_models_at_startup

    def unexpected_normalization(*args, **kwargs):
        pytest.fail("Startup should not load the model catalog for an unrelated provider")

    monkeypatch.setattr("hermes_cli.model_normalize.normalize_model_for_provider", unexpected_normalization)
    warn_retired_models_at_startup({"model": {"provider": provider, "default": "gpt-5.5"}})


@pytest.mark.parametrize(("provider", "model", "retired"), [
    ("openai-codex", "gpt-5.5", True),
    ("chatgpt", "openai/gpt-5.4-900k", True),
    ("openai-codex", "openai:gpt-5.5", True),
    ("openai-api", "gpt-5.5", False),  # API keys are not affected by the ChatGPT-sign-in retirement
])
def test_retired_codex_primary_warns_at_startup_and_in_doctor(provider, model, retired, capsys):
    import hermes_cli.main as cli_main
    from hermes_constants import get_hermes_home
    from hermes_cli.doctor_config import _check_retired_primary_model

    config_path = get_hermes_home() / "config.yaml"
    config_path.write_text(f"model:\n  provider: {provider}\n  default: {model}\n", encoding="utf-8")
    before = config_path.read_text(encoding="utf-8-sig")

    cli_main._warn_retired_xai_models()
    startup = capsys.readouterr().err
    finding = _check_retired_primary_model(False)

    assert ("hermes model" in startup) is retired
    assert len(finding.manual_issues) == (1 if retired else 0)
    if retired:
        assert model in startup and "HTTP 400" in startup
        assert "hermes model" in finding.manual_issues[0]
    assert config_path.read_text(encoding="utf-8-sig") == before


def test_no_shipped_moa_slot_names_a_retired_model():
    """Every MoA slot Hermes ships (schema default and the normalizer's fallback) must answer."""
    from hermes_cli.config import DEFAULT_CONFIG
    from hermes_cli.model_retirement import model_retirement
    from hermes_cli.moa_config import normalize_moa_config

    presets = [*DEFAULT_CONFIG["moa"]["presets"].values(), *normalize_moa_config({})["presets"].values()]
    slots = [slot for preset in presets for slot in (*preset["reference_models"], preset["aggregator"])]
    assert slots
    assert [s for s in slots if model_retirement(s["provider"], s["model"])] == []


def test_migration_moves_a_saved_retired_moa_codex_advisor_only():
    """A config.yaml that saved the old gpt-5.5 Codex advisor gets the replacement on migrate;
    the API-route gpt-5.5 and every other slot are left as the user wrote them."""
    import hermes_yaml as yaml
    from hermes_cli.config import migrate_config
    from hermes_cli.model_retirement import model_retirement
    from hermes_constants import get_hermes_home

    old = [{"provider": "openai-codex", "model": "gpt-5.5", "enabled": False},
           {"provider": "openrouter", "model": "openai/gpt-5.5", "enabled": True}]
    aggregator = {"provider": "openrouter", "model": "anthropic/claude-opus-4.8"}
    config_path = get_hermes_home() / "config.yaml"
    config_path.write_text(yaml.safe_dump({"_config_version": 55, "moa": {"presets": {
        "default": {"reference_models": old, "aggregator": aggregator},
        "mine": {"reference_models": {"provider": "chatgpt", "model": "openai/gpt-5.5"}, "aggregator": aggregator},
        "hand": {"reference_models": '[{"provider": "openai-codex", "model": "gpt-5.5"}]', "aggregator": aggregator},
    }}}), encoding="utf-8")

    migrate_config(interactive=False, quiet=True)

    presets = yaml.safe_load(config_path.read_text(encoding="utf-8"))["moa"]["presets"]
    assert presets["default"]["reference_models"] == [
        {"provider": "openai-codex", "model": "gpt-6.1-sol", "enabled": False}, old[1]]
    # The loader also accepts a single mapping and a JSON string; both are rewritten too.
    assert presets["mine"]["reference_models"] == [{"provider": "chatgpt", "model": "gpt-6.1-sol"}]
    assert presets["hand"]["reference_models"] == [{"provider": "openai-codex", "model": "gpt-6.1-sol"}]
    assert model_retirement("openai-codex", "gpt-6.1-sol") is None


def test_migration_moves_the_flat_moa_advisor_the_runtime_resolves():
    """A flat v55 ``moa:`` block beside ``presets: {}`` is the preset the runtime runs: after
    migrate and a fresh load, the resolved advisor is the replacement, not retired gpt-5.5."""
    import hermes_yaml as yaml
    from hermes_cli.config import load_config, migrate_config
    from hermes_cli.moa_config import resolve_moa_preset
    from hermes_constants import get_hermes_home

    config_path = get_hermes_home() / "config.yaml"
    config_path.write_text(yaml.safe_dump({"_config_version": 55, "moa": {
        "presets": {},
        "reference_models": [{"provider": "openai-codex", "model": "gpt-5.5"},
                             {"provider": "openrouter", "model": "openai/gpt-5.5"}],
        "aggregator": {"provider": "openrouter", "model": "anthropic/claude-opus-4.8"}}}), encoding="utf-8")

    migrate_config(interactive=False, quiet=True)

    resolved = resolve_moa_preset(load_config()["moa"])["reference_models"]
    assert [(s["provider"], s["model"]) for s in resolved] == [
        ("openai-codex", "gpt-6.1-sol"), ("openrouter", "openai/gpt-5.5")]
