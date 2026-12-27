"""Route-aware projection of stored tool calls onto an outgoing message copy."""

from collections.abc import Callable
from typing import Any


def tool_call_projection(agent: Any) -> Callable[[dict], None]:
    """The in-place projection for the messages of ONE request.

    Whether the route keeps tool-call signatures is the same for every message of a request, and asking
    re-checks the provider registry on disk, so it is asked once, at the first message with tool calls."""
    keep_signature: bool | None = None

    def project(message: dict) -> None:
        nonlocal keep_signature
        if not message.get("tool_calls") or not agent._should_sanitize_tool_calls():
            return
        if keep_signature is None:
            keep_signature = _route_keeps_signature(agent)
        agent._sanitize_tool_calls_for_strict_api(message, keep_signature=keep_signature)
    return project


def _route_keeps_signature(agent: Any) -> bool:
    from agent.transports.chat_completions import _model_consumes_thought_signature

    model = agent.model
    if agent.provider == "moa":
        # The preset name does not identify the model that signed the call.
        slot = getattr(getattr(agent, "client", None), "last_aggregator_slot", None)
        model = (slot or {}).get("model") or model
    return _model_consumes_thought_signature(model, agent.base_url, agent.provider)
