"""Route-aware projection of stored tool calls onto an outgoing message copy."""

from typing import Any


def acting_model(agent: Any) -> str:
    """The model that answers: under a MoA preset its aggregator, whose name ``agent.model`` does not carry."""
    if agent.provider != "moa":
        return agent.model
    slot = getattr(getattr(agent, "client", None), "last_aggregator_slot", None)
    return (slot or {}).get("model") or agent.model


def project_tool_calls(agent: Any, message: dict) -> None:
    if not message.get("tool_calls") or not agent._should_sanitize_tool_calls():
        return
    agent._sanitize_tool_calls_for_strict_api(
        message, model=acting_model(agent), base_url=agent.base_url, provider=agent.provider,
    )
