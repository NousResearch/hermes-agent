"""GMI Cloud provider profile."""

from hermes_cli.version_info import hermes_user_agent
from providers import register_provider
from providers.base import LazyHeaders, ProviderProfile

gmi = ProviderProfile(
    name="gmi", aliases=("gmi-cloud", "gmicloud"), display_name="GMI Cloud",
    description="GMI Cloud — multi-model direct API (slash-form model IDs)",
    signup_url="https://www.gmicloud.ai/", env_vars=("GMI_API_KEY", "GMI_BASE_URL"),
    base_url="https://api.gmi-serving.com/v1", auth_type="api_key", models_dev_id="gmicloud",
    relay_aware_catalog=True,  # its fetcher reads model.base_url via resolve_api_key_provider_credentials
    # Attribution so GMI can identify Hermes Agent traffic.
    default_headers=LazyHeaders({"User-Agent": lambda: hermes_user_agent("HermesAgent")}),
    default_aux_model="google/gemini-3.1-flash-lite-preview",
    fallback_models=(
        "zai-org/GLM-5.1-FP8", "deepseek-ai/DeepSeek-V3.2", "moonshotai/Kimi-K2.5",
        "google/gemini-3.1-flash-lite-preview", "anthropic/claude-sonnet-5", "anthropic/claude-sonnet-4.6",
        "openai/gpt-5.4",
    ),
)

register_provider(gmi)
