"""GPT-6.3 Astra on Amazon Bedrock (generally available 2026-12-11).

AWS card (model-card-openai-gpt-6-3-astra): the bare ``openai.gpt-6.3-astra`` is served by bedrock-mantle
(us-east-1 only); bedrock-runtime takes only the ``us.`` / ``global.`` cross-Region profiles. Max output
130,000 tokens; 1,050,000-token context window like the other GPT-6 cards.
"""
from __future__ import annotations

import pytest

BARE = "openai.gpt-6.3-astra"
PROFILES = ["us.openai.gpt-6.3-astra", "global.openai.gpt-6.3-astra"]


@pytest.fixture(autouse=True)
def _fresh_bedrock_state():
    from agent import bedrock_adapter
    bedrock_adapter.reset_client_cache()
    yield
    bedrock_adapter.reset_client_cache()


@pytest.mark.parametrize("model_id", [BARE, *PROFILES])
def test_every_id_form_is_a_bedrock_openai_model(model_id):
    from agent.bedrock_adapter import is_openai_bedrock_model
    assert is_openai_bedrock_model(model_id) is True


def test_bare_id_rides_mantle_and_profiles_ride_converse():
    from agent.bedrock_adapter import bedrock_openai_uses_mantle
    assert bedrock_openai_uses_mantle(BARE) is True
    assert not any(bedrock_openai_uses_mantle(p) for p in PROFILES)


@pytest.mark.parametrize("model_id", [BARE, *PROFILES])
def test_resolves_to_the_card_window(model_id):
    from agent.bedrock_adapter import get_bedrock_context_length
    assert get_bedrock_context_length(model_id, probe=False) == 1_050_000


def test_mantle_only_id_is_offered_although_discovery_never_lists_it():
    from agent.bedrock_adapter import merge_bedrock_openai_model_ids
    assert BARE in merge_bedrock_openai_model_ids(["us.anthropic.claude-sonnet-5"])


def test_static_bedrock_catalog_lists_it():
    from hermes_cli.models_catalog_static import _PROVIDER_MODELS
    assert BARE in _PROVIDER_MODELS["bedrock"]
