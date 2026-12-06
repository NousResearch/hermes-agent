"""Per-turn readiness for a chat served by a plugin local engine.

The resolver readies an engine model (start the server, make GPU room, load) when it builds a
runtime, but TUI and Desktop build an agent's runtime once and keep the agent: between two turns
another chat's llama.cpp model may have ejected this one, or the user may have stopped the engine.
So every turn of an engine chat asks the engine again, at the point where ``pre_llm_call`` hooks fire
(``agent/turn_context.py``), which every surface runs. ``ensure_ready`` is cheap when the model is
ready. A llama.cpp or any other agent makes no engine call.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from agent.local_engine_registry import BUILTIN, split_model_id
from hermes_cli.runtime_provider_custom import LocalRuntimeUnavailableError

logger = logging.getLogger(__name__)


class EngineTurnUnavailable(LocalRuntimeUnavailableError):
    """The turn's plugin engine can't serve it now; carries the resolver's message and retry verdict."""


def _served_engine_model(agent: Any) -> Optional[tuple[str, str]]:
    """``(engine, model_id)`` when this agent's runtime came from a plugin engine: the engine route is
    provider ``custom`` requested as the Local provider, with a model qualified by a registered engine."""
    if str(getattr(agent, "provider", "") or "").strip().lower() != "custom":
        return None
    engine_name, model_id = split_model_id(str(getattr(agent, "model", "") or ""))
    if engine_name == BUILTIN:
        return None
    from hermes_cli.local_runtime.endpoint import LLAMACPP_ALIASES

    requested = str(getattr(agent, "requested_provider", "") or "").strip().lower()
    return (engine_name, model_id) if requested in LLAMACPP_ALIASES else None


def ready_engine_for_turn(agent: Any) -> None:
    """Ready the plugin engine serving ``agent``'s model and adopt a moved endpoint.

    Raises :class:`EngineTurnUnavailable` with the resolver's sentence (``EngineBusy`` retryable)."""
    served = _served_engine_model(agent)
    if served is None:
        return
    from hermes_cli.runtime_provider_custom import _resolve_engine_runtime, _rp

    try:
        runtime = _resolve_engine_runtime(_rp(), *served, agent.requested_provider, None)
    except LocalRuntimeUnavailableError as exc:
        raise EngineTurnUnavailable(str(exc), retryable=exc.retryable) from exc
    except Exception:  # health: allow BLE001 -- an engine plugin bug must not break the turn; the request reports it
        logger.warning("local engine %s readiness check failed", served[0], exc_info=True)
        return
    base_url, api_key = str(runtime["base_url"]).rstrip("/"), runtime["api_key"]
    if base_url != str(agent.base_url or "").rstrip("/") or api_key != agent.api_key:
        # Same adoption path as a refreshed credential: kwargs + shared client rebuilt together.
        if agent._adopt_openai_credentials(api_key, base_url, reason="local_engine_endpoint"):
            logger.info("local engine %s now serves %s at %s", served[0], agent.model, agent.base_url)


def engine_unavailable_result(agent: Any, exc: LocalRuntimeUnavailableError,
                              conversation_history: Optional[list]) -> dict[str, Any]:
    """The failed turn a down engine ends with: no request was sent and the user row is not persisted,
    as when the resolver refuses the turn before it starts (the gateway's resolution failure)."""
    from agent.agent_runtime_helpers import note_turn_persisted
    from agent.turn_failure_copy import stamp_failure

    note_turn_persisted(agent)  # clears the tripwire note_turn_start set; this early exit skips the persist funnel
    text = f"⚠️ {exc}"
    return stamp_failure({"final_response": text, "messages": list(conversation_history or []), "api_calls": 0,
                          "completed": False, "failed": True, "error": str(exc)}, exc.error_code, exc.retryable)
