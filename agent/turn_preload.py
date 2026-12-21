"""Preload post-LLM turn modules before the first API call.

A running turn (such as a held kanban worker) can outlive an in-place source upgrade while waiting
on its first model response. A function-level import that first runs when the response returns then
loads the newer file against older ``agent.*`` modules already in ``sys.modules``, and can fail
with ``ImportError`` on a newly added symbol (the turn-loop twin of
``gateway.run_bootstrap.preload_stop_path_modules``).
"""
from __future__ import annotations

import functools
import importlib
import logging

logger = logging.getLogger("agent.conversation_loop")

POST_LLM_TURN_MODULES = (
    "agent.rate_limit_tracker",
    "agent.context_pin",
    "agent.transports.video_read",
    "agent.tool_call_batches",
    "agent.tool_attempts",
    "agent.tool_executor",
    "agent.terminal_approval_batch",
    "agent.tool_executor_deadline",
    "agent.turn_finite_completions",
    "agent.completion_notices.awaiting",
    "agent.completion_notices.rendering",
    "agent.verification_stop",
    "agent.verify_hooks",
    "agent.kanban_stop",
    "agent.prompt_suggestion",
    "agent.reply_delivery",
    "gateway.session_finite",
    "terminal_backends.process_registry",
    "tools.process_registry_wait_policy",
)


@functools.cache
def preload_turn_completion_modules() -> None:
    """Import every post-LLM turn module once while the files on disk still match this process."""
    for name in POST_LLM_TURN_MODULES:
        try:
            importlib.import_module(name)
        except Exception:  # health: allow BLE001 -- the turn proceeds and imports lazily if reached
            logger.warning(
                "Turn-completion module %s did not import before the first API call; an in-place upgrade "
                "mid-turn may read it from disk",
                name,
                exc_info=True,
            )
