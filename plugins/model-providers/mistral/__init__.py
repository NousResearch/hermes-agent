"""Mistral AI provider profile — OpenAI-compatible chat/completions at api.mistral.ai."""

from providers import register_provider
from providers.base import ProviderProfile

# The only curated list for this provider: agentic picks that lead the picker and stand in when the
# live catalog is unreachable. La Plateforme also hosts Z.ai and DeepSeek open models.
_CURATED_MODELS = (
    "mistral-large-latest", "zai-glm-5-3", "deepseek-v4-1-flash-1017",
    "mistral-medium-latest", "mistral-small-latest",
    "mistral-5-flash", "mistral-5-nano",
)

mistral = ProviderProfile(
    name="mistral",
    aliases=("mistralai", "mistral-ai"),
    catalog_aliases=True,
    display_name="Mistral AI",
    description="Mistral AI direct API (Mistral Large/Medium/Small, Codestral, Voxtral)",
    signup_url="https://console.mistral.ai/",
    env_vars=("MISTRAL_API_KEY", "MISTRAL_BASE_URL"),
    base_url="https://api.mistral.ai/v1",
    auth_type="api_key",
    default_aux_model="mistral-small-latest",
    static_models=_CURATED_MODELS,
    fallback_models=_CURATED_MODELS,
)

register_provider(mistral)
