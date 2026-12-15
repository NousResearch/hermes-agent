"""Message hygiene at the resolved auxiliary client boundary."""

from openai import AsyncOpenAI, OpenAI

from agent import local_inference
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


def prepare_attempt(client, kwargs: dict, provider, context: dict | None) -> dict:
    """One auxiliary attempt's request for ``client``: refused before anything is sent when
    ``privacy.local_inference_only`` is on, for this process or the session being served, and
    ``client`` calls off this machine (every retry, recovery rung and fallback passes here with its
    own client), else :func:`prepare_chat_messages`. ``context`` is the caller's relay call context."""
    context = context or {}
    local_inference.check_client(client, provider or context.get("provider"), kwargs.get("model"),
                                 task=context.get("task"))
    return prepare_chat_messages(client, kwargs)


def relay_chat_metadata(metadata: dict) -> dict:
    """Relay metadata for an auxiliary attempt.

    Relay intercepts ``client.chat.completions.create``, so it decodes a chat-completions
    request even when the adapter speaks Responses or Messages to its provider.
    """
    return {**metadata, "api_mode": "chat_completions"}
