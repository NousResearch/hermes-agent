"""Request shaping and route checks at the auxiliary client boundary."""

import re

from openai import AsyncOpenAI, OpenAI

from agent.models_dev import list_provider_models
from agent.transports.chat_completions import ChatCompletionsTransport


def prepare_chat_messages(client, kwargs: dict) -> dict:
    """Sanitize actual Chat Completions SDK requests, not native adapter replay.

    Auxiliary and MoA callers can retain a prepared request before the virtual
    transport sanitizes its copy. The resolved SDK client identifies the wire;
    native Messages/Responses adapters must retain their reasoning sidecars.
    """
    if not isinstance(client, (OpenAI, AsyncOpenAI)) or "messages" not in kwargs:
        return kwargs
    from agent.reasoning_carriers import shape_wire_carriers

    base_url = str(getattr(client, "base_url", "") or "")
    messages = ChatCompletionsTransport().convert_messages(
        shape_wire_carriers(kwargs["messages"], model=kwargs.get("model"), base_url=base_url),
        model=kwargs.get("model"), base_url=base_url,
    )
    return {**kwargs, "messages": messages}


def relay_chat_metadata(metadata: dict) -> dict:
    """Relay metadata for an auxiliary attempt.

    Relay intercepts ``client.chat.completions.create``, so it decodes a chat-completions
    request even when the adapter speaks Responses or Messages to its provider.
    """
    return {**metadata, "api_mode": "chat_completions"}


def video_auto_route_matches_model(
    provider: str, model: str, main_provider: str, main_model: str,
) -> bool:
    """Keep overrides bound to the active route or a matching provider catalog."""
    if provider == main_provider:
        if model == main_model:
            return True
        # OpenRouter is already the user's active backend. Its wire IDs are vendor/model,
        # not provider-switch directives; accept them without requiring a warm local catalog.
        if provider == "openrouter" and re.fullmatch(r"[a-z0-9][a-z0-9._-]*/[a-z0-9][a-z0-9._:-]*", model):
            return True
    # A custom endpoint does not inherit a public provider's catalog.
    return provider != "custom" and not provider.startswith("custom:") and model in list_provider_models(
        provider, allow_network=False,
    )
