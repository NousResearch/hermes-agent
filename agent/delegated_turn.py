"""Delegated-runtime turn envelope: turn lease lifecycle and narrow epilogue.

Split from ``agent/conversation_loop.py`` (facade size cap), which re-exports
the entrypoints so callers and tests keep one import surface. Logs under the
``agent.conversation_loop`` logger so log consumers keep one source.
"""

from __future__ import annotations

import importlib
import logging
import queue
from typing import Any, Optional

logger = logging.getLogger("agent.conversation_loop")


def _turn_cwd(agent: Any) -> Optional[str]:
    """Turn cwd: a non-empty ``session_cwd``, else the scoped session cwd.

    Does not call ``resolve_agent_cwd`` (that falls back to the process cwd).
    """
    cwd = getattr(agent, "session_cwd", None)
    if isinstance(cwd, str):
        stripped = cwd.strip()
        if stripped:
            return stripped
    from agent.runtime_cwd import scoped_session_cwd

    fallback = scoped_session_cwd()
    if not isinstance(fallback, str):
        return None
    fallback = fallback.strip()
    return fallback or None


def _turn_project(agent: Any) -> Optional[str]:
    """Return the turn project. This path has no turn-scoped project reader."""
    del agent
    return None


def _drain_delegate_task_completions(agent: Any, turn_id: Any) -> None:
    """Mark this parent's still-undelivered delegate completions for ``turn_id``.

    Synchronous. Does not wait on children, start a model call, or append a
    transcript row. Already-delivered rows are left untouched. Missing state
    is a no-op.
    """
    pending = getattr(agent, "_pending_delegate_completions", None)
    if not pending:
        return
    session_id = getattr(agent, "session_id", None)
    for item in pending:
        if not isinstance(item, dict):
            continue
        if item.get("turn_id") != turn_id:
            continue
        if item.get("delivered"):
            continue
        if "parent_session_id" in item and item.get("parent_session_id") != session_id:
            continue
        item["delivered"] = True


def _delegated_epilogue(agent: Any, s: Any, delegated_result: Any) -> None:
    """Fire ``post_llm_call`` and drain delegate completions for a returned turn.

    Does not finalize, persist a second assistant row, compress, review, or
    issue a side-question token. Hook and drain errors are logged and swallowed.
    A detached fork skips the hook and still drains.
    """
    import agent.conversation_loop as cl

    if not getattr(agent, "_persist_disabled", False):
        try:
            from agent.turn_finalizer import _invoke_hook_safely

            _invoke_hook_safely(
                "post_llm_call",
                logger,
                session_id=agent.session_id,
                task_id=s.effective_task_id,
                turn_id=s.turn_id,
                user_message=s.original_user_message,
                assistant_response=delegated_result.get("final_response"),
                conversation_history=list(delegated_result.get("messages") or s.messages),
                model=agent.model,
                platform=getattr(agent, "platform", None),
                side_question_token=None,
                review_signals=None,
            )
        except Exception as exc:
            logger.warning("post_llm_call hook failed: %s", exc, exc_info=True)
    try:
        cl._drain_delegate_task_completions(agent, s.turn_id)
    except Exception as exc:
        logger.warning("delegate completion drain failed: %s", exc, exc_info=True)


def _stdio_lease_push(agent: Any, lease: Any, *, clear: bool) -> None:
    """Enqueue one lease frame. A missing bridge or a full queue returns."""
    try:
        uds = importlib.import_module("agent.transports.delegated_mcp_uds")
    except ImportError:
        return
    push = getattr(uds, "enqueue_lease_frame", None)
    if not callable(push):
        return
    try:
        push(agent, lease, clear=clear)
    except queue.Full:
        return


def _notify_stdio_lease_set(agent: Any, lease: Any) -> None:
    """Enqueue a lease_set frame. A missing bridge or a full queue returns."""
    _stdio_lease_push(agent, lease, clear=False)


def _notify_stdio_lease_clear(agent: Any, lease: Any) -> None:
    """Enqueue a lease_clear frame. Errors other than a full queue propagate."""
    _stdio_lease_push(agent, lease, clear=True)


def _delegated_runtime_turn(agent: Any, s: Any, spec: Any) -> Optional[dict[str, Any]]:
    """Issue one delegated MCP lease, run the runtime turn, then revoke.

    Fallback activation returns None so the generic loop retries the same user
    turn and finalizes it. The narrow epilogue runs only when the runtime
    returned a result and fallback did not activate. The lease slot is cleared
    and the lease revoked on every exit, including exceptions.
    """
    import agent.conversation_loop as cl

    lease = None
    try:
        host_id = "stdio"
        if spec.lease_host_id is not None:
            host_id = spec.lease_host_id(agent)
        from agent.delegated_mcp_scope import issue_lease

        lease = issue_lease(
            agent,
            turn_id=str(s.turn_id),
            host_id=host_id,
            project=cl._turn_project(agent),
            cwd=cl._turn_cwd(agent),
        )
        agent._delegated_mcp_lease = lease
        cl._notify_stdio_lease_set(agent, lease)
        delegated_result = spec.run_turn(
            agent,
            user_message=s.user_message,
            original_user_message=s.original_user_message,
            messages=s.messages,
            effective_task_id=s.effective_task_id,
            should_review_memory=s._should_review_memory,
            turn_id=s.turn_id,
        )
        activate = spec.activate_fallback
        if activate is not None and activate(agent, delegated_result):
            s.api_call_count = int(delegated_result.get("api_calls") or 0)
            s.active_system_prompt = cl._sync_failover_system_message(
                agent, None, s.active_system_prompt,
            )
            return None
        cl._delegated_epilogue(agent, s, delegated_result)
        return delegated_result
    finally:
        agent._delegated_mcp_lease = None
        if lease is not None:
            try:
                try:
                    cl._notify_stdio_lease_clear(agent, lease)
                except Exception:
                    logger.exception("delegated mcp lease_clear failed")
            finally:
                from agent.delegated_mcp_scope import revoke_lease

                revoke_lease(lease.token)


def _codex_app_server_turn(agent: Any, s: Any) -> Optional[dict[str, Any]]:
    """Backwards-compatible wrapper dispatching to the registered ``codex_app_server`` runtime."""
    import agent.conversation_loop as cl
    from agent.delegated_runtime import get_delegated_runtime

    spec = get_delegated_runtime("codex_app_server")
    return cl._delegated_runtime_turn(agent, s, spec) if spec is not None else None
