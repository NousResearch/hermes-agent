"""One provider call of an iteration-limit summary, under the policies that gate ordinary calls."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any


def managed_summary_call(agent: Any, api_request_id: str, request: dict[str, Any], callback: Callable[[dict], Any],
                         *, retry_count: int) -> Any:
    from agent import relay_llm, request_pacing
    from hermes_cli.middleware import _safe_copy, llm_execution_middleware_active, run_llm_execution_middleware

    def send(next_request):
        provider = str(getattr(agent, "provider", "") or "provider")
        with request_pacing.auxiliary_turn(agent, next_request.get("model"), provider) as turn:
            reply = turn.reply = relay_llm.execute_current(
                next_request, callback,
                name=provider, model_name=str(getattr(agent, "model", "") or ""),
                metadata={"api_mode": str(getattr(agent, "api_mode", "") or "chat_completions"),
                    "api_request_id": api_request_id, "call_role": "iteration_summary", "retry_count": retry_count},
                defer_logical_completion=True,
            )
        return reply

    def send_checked(next_request):
        if agent.api_mode == "codex_responses":  # a middleware may have changed the request
            from agent.codex_responses_adapter import drops_replay_item_ids

            next_request = agent._get_transport().preflight_kwargs(
                next_request, allow_stream=False, drop_replay_item_ids=drops_replay_item_ids(agent.base_url),
                sanitize_harmony_tokens=agent._is_codex_backend(),
            )
        return send(next_request)

    if not llm_execution_middleware_active():
        return send(request)

    def own_copy():
        # Field by field: one that cannot be deep-copied must not leave the messages shared.
        return {key: _safe_copy(value) for key, value in request.items()}

    # Terminal summaries must not bypass policies that gate ordinary provider calls. The retry sends the same
    # request again, so each attempt gets its own copy: a middleware may edit it in place.
    return run_llm_execution_middleware(
        own_copy(), send_checked, original_request=own_copy(),
        task_id=getattr(agent, "_current_task_id", "") or "", turn_id=getattr(agent, "_current_turn_id", "") or "",
        api_call_count=getattr(agent, "_api_call_count", 0), middleware_trace=[],
        api_request_id=api_request_id, session_id=getattr(agent, "session_id", "") or "",
        platform=getattr(agent, "platform", "") or "", model=agent.model,
        provider=agent.provider, base_url=getattr(agent, "base_url", ""), api_mode=agent.api_mode,
    )
