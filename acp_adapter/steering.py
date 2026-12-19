"""The negotiated ACP steering extension, shared by the standalone and gateway ACP agents.

An agent advertises ``_meta.steering.supported`` in its ``initialize`` response. A client may then
send ``_session/steering`` with ``{"sessionId", "prompt", "_meta": {"steering": {"idleBehavior"}}}``
to put guidance into the turn that is running. The answer is one of:

* ``{"outcome": "injected"}``: the running turn took the guidance.
* ``{"outcome": "promptRequired", "reason": "noRunningTurn"}``: nothing live could take it, so the
  client sends the text as an ordinary ``session/prompt``.

Hermes never starts a turn from this method (``startedNewTurn``), so the only idle behavior it
honours is ``promptRequired``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import acp

# The SDK hands an extension method to ``ext_method`` without its leading underscore.
STEERING_METHOD = "session/steering"
IDLE_PROMPT_REQUIRED = "promptRequired"

INITIALIZE_META: dict[str, Any] = {"steering": {"supported": True}}


def steering_injected() -> dict[str, Any]:
    return {"outcome": "injected"}


def steering_prompt_required() -> dict[str, Any]:
    return {"outcome": "promptRequired", "reason": "noRunningTurn"}


def is_steering_method(method: str) -> bool:
    return method in (STEERING_METHOD, f"_{STEERING_METHOD}")


@dataclass(frozen=True)
class SteeringRequest:
    session_id: str
    text: str
    idle_behavior: str | None


def parse_steering(params: dict[str, Any]) -> SteeringRequest:
    """Validate ``_session/steering`` params; raises an ACP ``invalid_params`` error."""

    def invalid(reason: str) -> acp.RequestError:
        return acp.RequestError.invalid_params({"reason": reason})

    session_id = params.get("sessionId")
    if not isinstance(session_id, str) or not session_id:
        raise invalid("sessionId must be a non-empty string")

    blocks = params.get("prompt")
    if not isinstance(blocks, list) or not blocks:
        raise invalid("prompt must be a non-empty list of content blocks")
    parts: list[str] = []
    for block in blocks:
        if not isinstance(block, dict) or block.get("type") != "text" or not isinstance(block.get("text"), str):
            raise invalid("steering accepts text content blocks only")
        parts.append(block["text"])
    text = "\n".join(parts).strip()
    if not text:
        raise invalid("steering text is empty")

    meta = params.get("_meta")
    steering = meta.get("steering") if isinstance(meta, dict) else None
    idle = steering.get("idleBehavior") if isinstance(steering, dict) else None
    if idle is not None and not isinstance(idle, str):
        raise invalid("idleBehavior must be a string")
    return SteeringRequest(session_id=session_id, text=text, idle_behavior=idle)


def idle_answer(request: SteeringRequest) -> dict[str, Any]:
    """The answer when no turn is running: only ``promptRequired`` (or no preference) is honoured."""
    if request.idle_behavior not in (None, IDLE_PROMPT_REQUIRED):
        raise acp.RequestError.invalid_params(
            {"reason": f"unsupported idleBehavior {request.idle_behavior!r}; use {IDLE_PROMPT_REQUIRED!r}"}
        )
    return steering_prompt_required()
