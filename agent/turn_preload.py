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
    "agent.compaction.context_accounting",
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

# Function-level imports a first turn reaches before its request, heaviest first. Without the boot warm-up the
# first chat after a gateway start pays for them one by one (~80 ms, a quarter of it the native ``nemo_relay``).
FIRST_TURN_MODULES = (
    "nemo_relay",
    "agent.agent_init",
    "agent.chat_completion_helpers",
    "gateway.stream_consumer",
    "agent.subagent_lifecycle",
    "agent.title_generator",
    "agent.system_prompt",
    "agent.bedrock_adapter",
    "agent.anthropic_adapter",
    "agent.transports.chat_completions",
    "agent.side_question_lease",
    "agent.reasoning_timeouts",
    "agent.relay_llm",
    "agent.turn_facade_lease",
    "agent.vault_backends.unlock",
    "gateway.session_cli_turn",
    "gateway.session_ingress",
    "gateway.session_managed_worker",
    "gateway.status_phrases",
    "hermes_cli.profile_distribution",
    "tools.message_agent_tool",
    "unittest.mock",
)


def preload_first_turn_modules() -> None:
    """Import what a first turn imports, and nothing else: no agent, session, credential or config is touched.

    Turns may run at the same time: the gateway's inbound gate holds back platform messages, not API-server
    requests. Each import takes that module's import lock, as two concurrent first turns already do."""
    for name in FIRST_TURN_MODULES:
        try:
            if name == "nemo_relay":  # its native code can crash the process: only this loader checks first
                from agent.relay_runtime import _load_nemo_relay

                _load_nemo_relay()
            else:
                importlib.import_module(name)
        except Exception:  # health: allow BLE001 -- optional or broken: the turn imports it lazily and reports it
            logger.debug("First-turn module %s did not preload", name, exc_info=True)
    preload_turn_completion_modules()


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


def warm_shared_transport(base_url: str) -> None:
    """Build the process-shared HTTP transport a turn on *base_url* mounts, which loads its CA bundle (~20 ms).
    Opens no connection. ``verify`` is resolved as the turn resolves it (the provider's TLS settings, then
    ``SSL_CERT_FILE``): the transport is keyed by it, so any other value would warm one no turn uses."""
    from agent.model_metadata_http import resolve_verify
    from agent.process_bootstrap import build_keepalive_http_client
    build_keepalive_http_client(base_url, verify=resolve_verify(base_url))


def finish_boot_warmup() -> None:
    """Off-gate tail of the gateway warm-up: turns may already be running. The caller binds the launch profile,
    whose config and skills the auto-load lookup reads."""
    from agent.process_bootstrap import warm_openai_sdk
    from agent.skill_commands import warm_auto_load_lookup
    warm_openai_sdk()
    try:
        warm_auto_load_lookup()
    except Exception:  # health: allow BLE001 -- best effort: the first chat parses what is missing
        logger.debug("Auto-load skill lookup warm-up failed", exc_info=True)
    try:
        from agent.i18n import t
        t("display.thinking_verbs")  # every turn's first model call reads it; parsing the catalog takes ~30 ms
    except Exception:  # health: allow BLE001 -- best effort: the first turn parses it
        logger.debug("Text catalog warm-up failed", exc_info=True)
