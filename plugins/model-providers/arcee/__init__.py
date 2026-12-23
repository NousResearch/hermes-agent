"""Arcee AI provider profile."""

from providers import ApiEndpoint, ModelProvider

ModelProvider(
    name="arcee", aliases=("arcee-ai", "arceeai"),
    transport=ApiEndpoint("https://api.arcee.ai/api/v1", env_vars=("ARCEEAI_API_KEY",)),
).register()
