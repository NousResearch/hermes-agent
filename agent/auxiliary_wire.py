"""Message hygiene at the resolved auxiliary client boundary."""

from openai import AsyncOpenAI, OpenAI

from agent.message_sanitization import RC, reapply_reasoning_echo, reasoning_replay_route
from agent.transports.chat_completions import ChatCompletionsTransport


def prepare_chat_messages(client, kwargs: dict, *, provider: str | None = None) -> dict:
    """Sanitize actual Chat Completions SDK requests, not native adapter replay.

    Auxiliary and MoA callers can retain a prepared request before the virtual
    transport sanitizes its copy. The resolved SDK client identifies the wire;
    native Messages/Responses adapters must retain their reasoning sidecars.
    """
    if not isinstance(client, (OpenAI, AsyncOpenAI)) or "messages" not in kwargs:
        return kwargs
    from agent.reasoning_carriers import shape_wire_carriers

    route = dict(model=kwargs.get("model"), base_url=str(getattr(client, "base_url", "") or ""), provider=provider)
    shaped = shape_wire_carriers(kwargs["messages"], **route)
    replay = reasoning_replay_route("chat_completions", provider, kwargs.get("model"), route["base_url"])
    if replay.pad:
        # A must-echo route answers 400 to an assistant turn without reasoning_content; the main loop pads its own
        # turns. Pad copies (shaping hands back the caller's dicts for rows it did not change), before conversion
        # drops the ``reasoning`` text the field is filled from.
        shaped = [dict(m) if m.get("role") == "assistant" and not m.get(RC) else m for m in shaped]
        reapply_reasoning_echo([m for m in shaped if not m.get(RC)], replay.pad, replay.carriers)
    messages = ChatCompletionsTransport().convert_messages(shaped, **route)
    return {**kwargs, "messages": messages}


def relay_chat_metadata(metadata: dict) -> dict:
    """Relay metadata for an auxiliary attempt.

    Relay intercepts ``client.chat.completions.create``, so it decodes a chat-completions
    request even when the adapter speaks Responses or Messages to its provider.
    """
    return {**metadata, "api_mode": "chat_completions"}
