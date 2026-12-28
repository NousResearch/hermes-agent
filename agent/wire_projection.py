"""Route-aware projection of stored tool calls onto an outgoing message copy."""

from typing import Any


def project_tool_calls(agent: Any, message: dict) -> None:
    if not message.get("tool_calls") or not agent._should_sanitize_tool_calls():
        return
    model = agent.model
    if agent.provider == "moa":
        # The preset name does not identify the model that signed the call.
        slot = getattr(getattr(agent, "client", None), "last_aggregator_slot", None)
        model = (slot or {}).get("model") or model
    agent._sanitize_tool_calls_for_strict_api(
        message, model=model, base_url=agent.base_url, provider=agent.provider,
    )
