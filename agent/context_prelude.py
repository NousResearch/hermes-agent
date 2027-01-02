"""What a session's model receives ahead of the conversation, for ``session.context_inspect``. Reads only."""

from __future__ import annotations

import json
from typing import Any, Sequence


def sent_system_prompt(agent: Any) -> str:
    """The system text a resident agent sends: its cached prompt plus the ephemeral tier (personality,
    ``agent.system_prompt``, launch-time skills), joined by the function each request uses
    and, on a Claude sign-in, with the identity and names that route rewrites. '' until the agent has built
    its prompt (its first turn)."""
    from agent.turn_context import effective_system_prompt
    cached = getattr(agent, "_cached_system_prompt", None)
    if not cached:
        return ""
    text = effective_system_prompt(agent, cached)
    if getattr(agent, "api_mode", None) == "anthropic_messages" and getattr(agent, "_is_anthropic_oauth", False) is True:
        from agent.anthropic_adapter import claude_code_system
        text = "\n\n".join(block["text"] for block in claude_code_system(text))
    return text


def sent_tools(agent: Any) -> list[dict]:
    """A resident agent's tool definitions, with the ones its current turn adds ([] without an agent)."""
    from agent.turn_surface_tools import request_tools
    return list(request_tools(agent, getattr(agent, "tools", None)) or [])


def context_prelude(system_prompt: str | None, tools: Sequence[dict], *, source: str) -> dict[str, Any]:
    """What the model receives ahead of the conversation (``session.context_inspect``): the system
    prompt text as sent and one row per tool definition, each with its chars/4 estimate. *source* is
    ``live`` (the resident agent's cached prompt), ``stored`` (the session row's frozen prompt and
    tools pin) or ``none`` (no prompt built yet)."""
    from agent.model_metadata import estimate_tokens_rough
    rows = []
    for tool in tools or ():
        fn = tool.get("function") if isinstance(tool, dict) else None
        if isinstance(fn, dict) and fn.get("name"):
            rows.append({"name": str(fn["name"]), "description": str(fn.get("description") or ""),
                         "parameters": fn.get("parameters"), "tokens": estimate_tokens_rough(json.dumps(tool, ensure_ascii=False))})
    text = system_prompt or ""
    return {"source": source, "system_prompt": text, "system_prompt_tokens": estimate_tokens_rough(text) if text else 0,
            "tools": rows}
