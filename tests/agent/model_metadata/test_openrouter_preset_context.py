"""Context-window resolution for ``<model>@preset/<slug>`` OpenRouter ids."""

from unittest.mock import patch

from agent.model_metadata import get_model_context_length, save_provider_context_length

_CATALOG = {
    "x-ai/grok-4.6": {"context_length": 2_000_000},
    "thinkingmachines/inkling:free": {"context_length": 64_000},
    "anthropic/claude-fable-5.2": {"context_length": 1_000_000},
}
_URL = "https://openrouter.ai/api/v1"


@patch("agent.models_dev.lookup_models_dev_context", return_value=None)
@patch("agent.model_metadata.fetch_model_metadata", return_value=_CATALOG)
def test_preset_matches_base_and_preserves_real_sku(mock_fetch, mock_models_dev):
    def resolve(model):
        return get_model_context_length(model, provider="openrouter")

    assert resolve("x-ai/grok-4.6@preset/fable-google") == 2_000_000
    assert resolve("x-ai/grok-4.6:nitro@preset/fable-google") == 2_000_000
    assert resolve("thinkingmachines/inkling:free@preset/fable-google") == 64_000
    # Bare and malformed presets do not match catalog entries.
    assert resolve("@preset/fable-google") != 2_000_000
    assert resolve("x-ai/grok-4.6@preset/a/b") != 2_000_000


@patch("agent.models_dev.lookup_models_dev_context", return_value=None)
@patch("agent.model_metadata.fetch_model_metadata", return_value=_CATALOG)
def test_provider_reported_limit_for_a_preset_survives_reload(
    mock_fetch, mock_models_dev
):
    """The overflow path persists under the full preset id; the next resolution must read it
    back without shrinking the base model's window."""
    preset = "anthropic/claude-fable-5.2@preset/small-endpoint"
    save_provider_context_length(preset, _URL, 200_000, "openrouter")

    assert (
        get_model_context_length(preset, base_url=_URL, provider="openrouter")
        == 200_000
    )
    assert (
        get_model_context_length(
            "anthropic/claude-fable-5.2", base_url=_URL, provider="openrouter"
        )
        == 1_000_000
    )
