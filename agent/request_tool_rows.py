"""Tool rows of one outgoing request: results without an id dropped, stored calls projected onto the route.

A module of its own: a process left open across ``hermes update`` keeps ``agent.wire_projection``,
``agent.message_sanitization`` and ``agent.reasoning_params`` in memory, and files it imports later must not ask
those for a name or keyword they do not have.
"""

import logging
from collections.abc import Callable
from typing import Any

logger = logging.getLogger(__name__)


def drop_results_without_ids(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop tool results with a missing/empty tool_call_id. Kept explicit (not left to the
    positional walk) for its own log line and so the final-chokepoint guarantee holds for
    callers skipping ``repair_message_sequence``."""
    kept = [
        m for m in messages
        if not (m.get("role") == "tool" and not (m.get("tool_call_id") or "").strip())
    ]
    if len(kept) != len(messages):
        logger.debug(
            "Pre-call sanitizer: dropped %d tool result(s) with missing/empty tool_call_id",
            len(messages) - len(kept),
        )
    return kept


def tool_call_projection(agent: Any) -> Callable[[dict], None]:
    """The in-place projection for the messages of ONE request: Codex Responses fields go (strict Chat
    Completions APIs answer 400/422 to them), and so does ``extra_content`` (Gemini thought_signature) unless the
    route reads it. New call dicts are built, so the stored history keeps every field for a later fallback.

    Whether the route keeps signatures is the same for every message of a request, and asking re-checks the
    provider registry on disk, so it is asked once, at the first message with tool calls."""
    strip: frozenset[str] | None = None

    def project(message: dict) -> None:
        nonlocal strip
        calls = message.get("tool_calls")
        if not isinstance(calls, list) or not calls or not agent._should_sanitize_tool_calls():
            return
        if strip is None:
            strip = _stripped_fields(agent)
        message["tool_calls"] = [{k: v for k, v in call.items() if k not in strip} if isinstance(call, dict) else call
                                 for call in calls]
    return project


def _stripped_fields(agent: Any) -> frozenset[str]:
    from agent.transports.chat_completions import RESPONSES_TOOL_CALL_FIELDS, _model_consumes_thought_signature

    model = agent.model
    if agent.provider == "moa":
        # The preset name does not identify the model that signed the call.
        slot = getattr(getattr(agent, "client", None), "last_aggregator_slot", None)
        model = (slot or {}).get("model") or model
    keeps_signature = _model_consumes_thought_signature(model, agent.base_url, agent.provider)
    return frozenset(RESPONSES_TOOL_CALL_FIELDS if keeps_signature else RESPONSES_TOOL_CALL_FIELDS | {"extra_content"})
