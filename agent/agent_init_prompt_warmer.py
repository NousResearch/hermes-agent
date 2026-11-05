"""The opt-in prompt warmer, the last step of agent init, and the first turn's reuse of its prompt.

Split out of ``agent/agent_init.py``.
"""

from __future__ import annotations

import logging

from agent.memory_provider import spawn_context_thread

logger = logging.getLogger("run_agent")


def _start_prompt_warmer(agent) -> None:
    """Opt-in prompt warmer: a profile exposing prompt_warmer_enabled / warm_prompt_cache may prime the
    server's prompt cache with the session preamble. Must be the LAST init step so the preamble matches the
    first turn's build. Daemon thread: a cold llama-swap model can take minutes to load, and session start
    must not block."""
    try:
        from providers import resolve_provider_profile
        profile = resolve_provider_profile(agent.provider, getattr(agent, "requested_provider", None))
        enabled_fn = getattr(profile, "prompt_warmer_enabled", None)
        warm_fn = getattr(profile, "warm_prompt_cache", None)
        if not (callable(enabled_fn) and callable(warm_fn)
                and enabled_fn(base_url=agent.base_url, model=agent.model)):
            return
        # Apply the (normally lazy) terminal.* config -> env bridge now so the prebuild is byte-identical to
        # the first turn's build; otherwise the identity gate in conversation_loop rejects it as cwd drift.
        try:
            from hermes_cli.config import apply_terminal_config_to_env
            apply_terminal_config_to_env()
        except Exception:
            logger.debug("prompt warmer: terminal config bridge failed", exc_info=True)
        from agent.prompt_refresh import requested_epoch
        # Read before the build, like the first turn's own build: a refresh request recorded after this
        # read makes conversation_loop build fresh instead of reusing this prompt.
        agent._warm_prebuilt_epoch = requested_epoch(agent)
        warm_system_prompt = agent._build_system_prompt(None)
        # conversation_loop reuses this exact string on the first turn (identity-gated, consumed one-shot).
        agent._warm_prebuilt_system_prompt = warm_system_prompt
        spawn_context_thread(
            warm_fn,
            kwargs={"base_url": agent.base_url, "model": agent.model, "system_prompt": warm_system_prompt,
                    "tools": getattr(agent, "tools", None),
                    "reasoning_config": getattr(agent, "reasoning_config", None)},
            name="llamacpp-prompt-warmer",
        ).start()
    except Exception:
        logger.debug("prompt warmer skipped", exc_info=True)


def take_prebuilt_prompt(agent, system_message, built_for_this_surface, refresh_epoch, matches_runtime) -> str | None:
    """The warmer's prebuilt system prompt when the first turn may send it verbatim, so it sends exactly the
    warmed string; None builds fresh. Gated on the runtime-identity check of the DB-restore path
    (``matches_runtime``), on the tools pin leaving ``tools[]`` as this surface built it and on no refresh
    request since the prebuild read its epoch. Consumed one-shot."""
    prebuilt = getattr(agent, "_warm_prebuilt_system_prompt", None)
    if prebuilt is None:
        return None
    agent._warm_prebuilt_system_prompt = None
    if not (isinstance(prebuilt, str) and prebuilt and system_message is None and matches_runtime(agent, prebuilt)):
        return None
    from agent.tool_snapshot import agent_tool_names
    if agent_tool_names(agent) != built_for_this_surface or getattr(agent, "_warm_prebuilt_epoch", 0) != refresh_epoch:
        return None
    return prebuilt
