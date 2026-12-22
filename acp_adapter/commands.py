"""Headless slash commands for ACP sessions (``/help``, ``/model``, ``/compress`` ...)."""

from __future__ import annotations

import contextlib
import contextvars
import logging
from collections import Counter
from typing import Any

from acp.schema import AvailableCommand, AvailableCommandsUpdate, UnstructuredCommandInput

from acp_adapter.session import SessionState, _expand_acp_enabled_toolsets

logger = logging.getLogger("acp_adapter.server")


def _estimate_tokens(history: list, agent: Any, system_prompt: str | None = None, tools: Any = None) -> int:
    """Rough request-token estimate over history + system prompt + tool schemas."""
    from agent.model_metadata import estimate_request_tokens_rough

    if system_prompt is None:
        system_prompt = getattr(agent, "_cached_system_prompt", "") or ""
    if tools is None:
        tools = getattr(agent, "tools", None) or None
    return estimate_request_tokens_rough(history, system_prompt=system_prompt, tools=tools)


def _queue_prompt(state: SessionState, text: str) -> int:
    with state.runtime_lock:
        state.queued_prompts.append(text)
        return len(state.queued_prompts)


# Commands that mutate shared turn state must not run beside a live turn or beside each
# other: slash dispatch happens on a worker thread while the turn iterates state.history and
# reads agent._session_db, so clearing, rebinding, or swapping state.agent underneath
# run_conversation tears the running turn. Gateway parity: all three are idle-only there.
# The command_op flag is held for the whole handler so a turn cannot claim the session in
# the check-then-act window (the /compress LLM call and /model agent rebuild take seconds).
_MID_TURN_BLOCKED_COMMANDS = frozenset({"reset", "compress", "model", "retry", "undo", "title"})


class SlashCommandsMixin:
    """Slash-command surface for ``HermesACPAgent``; relies on ``_conn``, ``_send``, ``_schedule_soon``,
    ``session_manager`` and ``_switch_model`` from the host class."""

    # name -> (help text, advertised description, input hint)
    _COMMANDS: dict[str, tuple[str, str, str | None]] = {
        "help": ("Show available commands", "List available commands", None),
        "model": (
            "Show or change current model",
            "Show current model and provider, or switch models",
            "model name to switch to",
        ),
        "tools": ("List available tools", "List available tools with descriptions", None),
        "context": ("Show conversation context info", "Show conversation message counts by role", None),
        "reset": ("Clear conversation history", "Clear conversation history", None),
        "compress": ("Compress conversation context", "Compress conversation context", None),
        "retry": ("Retry the last message", "Retry the last message", None),
        "undo": ("Back up user turns", "Back up user turns and remove them from the conversation", "number of turns (default 1)"),
        "title": ("Set or show the session title", "Set or show the session title", "title"),
        "steer": (
            "Inject guidance into the currently running agent turn",
            "Inject guidance into the currently running agent turn",
            "guidance for the active turn",
        ),
        "queue": (
            "Queue a prompt to run after the current turn finishes",
            "Queue a prompt to run after the current turn finishes",
            "prompt to run next",
        ),
        "version": ("Show Hermes version", "Show Hermes version", None),
    }


    @classmethod
    def _available_commands(cls) -> list[AvailableCommand]:
        return [
            AvailableCommand(name=name, description=desc, input=UnstructuredCommandInput(hint=hint) if hint else None)
            for name, (_help, desc, hint) in cls._COMMANDS.items()
        ]

    async def _send_available_commands_update(self, session_id: str) -> None:
        """Advertise supported slash commands to the connected ACP client."""
        if not self._conn:
            return
        update = AvailableCommandsUpdate(
            session_update="available_commands_update", available_commands=self._available_commands()
        )
        await self._send(session_id, update, fail_msg="Failed to advertise ACP slash commands for session %s")

    def _schedule_available_commands_update(self, session_id: str) -> None:
        self._schedule_soon(lambda: self._send_available_commands_update(session_id))

    def _handle_slash_command(self, text: str, state: SessionState) -> str | None:
        """Dispatch a slash command; ``None`` for unknown ones so they fall through to the LLM."""
        parts = text.split(maxsplit=1)
        cmd = parts[0].lstrip("/").lower()
        args = parts[1].strip() if len(parts) > 1 else ""

        if cmd not in self._COMMANDS:
            return None
        from hermes_cli.observability.shared_metrics_events import record_slash_command
        record_slash_command(command=cmd, surface="acp")
        mutating = cmd in _MID_TURN_BLOCKED_COMMANDS
        if mutating:
            with state.runtime_lock:
                if state.closed:
                    return "Session is closed."
                if state.is_running or state.command_op:
                    return (f"⏳ Session is busy; /{cmd} only works while the session is "
                            "idle. Wait for the current response or cancel first.")
                state.command_op = True
                state.turn_idle.clear()
        handler = getattr(self, f"_cmd_{cmd}")

        # Handlers run outside the per-turn cwd-pinning context. ``/compress``
        # and ``/model`` REBUILD the system prompt, so unpinned they'd bake the Hermes install tree
        # into the persisted cached prompt. Pin inside a fresh context: no leak, no teardown.
        def _dispatch() -> str | None:
            try:
                from agent.runtime_cwd import set_session_cwd

                set_session_cwd(state.cwd)
            except Exception:
                logger.debug("Could not pin ACP session cwd for slash command", exc_info=True)
            return handler(args, state)

        try:
            return contextvars.copy_context().run(_dispatch)
        except Exception as e:
            logger.error("Slash command /%s error: %s", cmd, e, exc_info=True)
            return f"Error executing /{cmd}: {e}"
        finally:
            if mutating:
                with state.runtime_lock:
                    run_deferred = state.release(clear_command=True)
                if run_deferred:
                    try:
                        state.shutdown_memory()
                    except Exception:
                        logger.warning(
                            "Deferred memory shutdown failed after /%s on ACP session %s",
                            cmd,
                            state.session_id,
                            exc_info=True,
                        )

    def _cmd_help(self, args: str, state: SessionState) -> str:
        lines = ["Available commands:", ""]
        lines.extend(f"  /{cmd:10s}  {desc}" for cmd, (desc, _adv, _hint) in self._COMMANDS.items())
        lines.extend(["", "Unrecognized /commands are sent to the model as normal messages."])
        return "\n".join(lines)

    def _cmd_model(self, args: str, state: SessionState) -> str:
        if not args:
            model = state.model or getattr(state.agent, "model", "unknown")
            provider = getattr(state.agent, "provider", None) or "auto"
            return f"Current model: {model}\nProvider: {provider}"

        current_provider, target_provider, new_model = self._switch_model(state, args)
        provider_label = getattr(state.agent, "provider", None) or target_provider or current_provider or "openrouter"
        logger.info("Session %s: model switched to %s", state.session_id, new_model)
        return f"Model switched to: {new_model}\nProvider: {provider_label}"

    def _cmd_tools(self, args: str, state: SessionState) -> str:
        try:
            from tools.schemas import get_tool_definitions
            from types import SimpleNamespace
            from agent.memory_manager_tools import inject_memory_provider_tools

            toolsets = _expand_acp_enabled_toolsets(getattr(state.agent, "enabled_toolsets", None))
            tools = get_tool_definitions(
                enabled_toolsets=toolsets,
                disabled_toolsets=getattr(state.agent, "disabled_toolsets", None),
                quiet_mode=True,
            )
            tool_view = SimpleNamespace(
                tools=list(tools or []),
                valid_tool_names={t.get("function", {}).get("name") for t in tools or [] if isinstance(t, dict)},
                enabled_toolsets=toolsets,
                disabled_toolsets=getattr(state.agent, "disabled_toolsets", None),
                _memory_manager=getattr(state.agent, "_memory_manager", None),
            )
            inject_memory_provider_tools(tool_view)
            tools = tool_view.tools
            if not tools:
                return "No tools available."
            lines = [f"Available tools ({len(tools)}):"]
            for t in tools:
                name = (t.get("function") or {}).get("name", "?")
                desc = (t.get("function") or {}).get("description", "")
                if len(desc) > 80:
                    desc = desc[:77] + "..."
                lines.append(f"  {name}: {desc}")
            return "\n".join(lines)
        except Exception as e:
            return f"Could not list tools: {e}"

    def _cmd_context(self, args: str, state: SessionState) -> str:
        """Show ACP session context pressure and compression guidance."""
        n_messages = len(state.history)
        roles = Counter(msg.get("role", "unknown") for msg in state.history)

        agent = state.agent
        model = state.model or getattr(agent, "model", "")
        provider = getattr(agent, "provider", None) or "auto"
        compressor = getattr(agent, "context_compressor", None)
        context_length = int(getattr(compressor, "context_length", 0) or 0)
        threshold_tokens = int(getattr(compressor, "threshold_tokens", 0) or 0)

        try:
            approx_tokens = _estimate_tokens(state.history, agent)
        except Exception:
            logger.debug("Could not estimate ACP context usage", exc_info=True)
            approx_tokens = 0

        if threshold_tokens <= 0 and context_length > 0:
            threshold_tokens = int(context_length * 0.80)

        lines = [
            f"Conversation: {n_messages} messages" if n_messages else "Conversation is empty (no messages yet).",
            f"  user: {roles.get('user', 0)}, assistant: {roles.get('assistant', 0)}, "
            f"tool: {roles.get('tool', 0)}, system: {roles.get('system', 0)}",
        ]
        if model:
            lines.append(f"Model: {model}")
        lines.append(f"Provider: {provider}")

        if approx_tokens > 0 and context_length > 0:
            usage_pct = (approx_tokens / context_length) * 100
            lines.append(f"Context usage: ~{approx_tokens:,} / {context_length:,} tokens ({usage_pct:.1f}%)")
        elif approx_tokens > 0:
            lines.append(f"Context usage: ~{approx_tokens:,} tokens")

        if threshold_tokens > 0 and approx_tokens > 0:
            threshold_pct = (threshold_tokens / context_length) * 100 if context_length > 0 else 0
            pct_note = f", {threshold_pct:.0f}%" if threshold_pct else ""
            if approx_tokens >= threshold_tokens:
                lines.append(f"Compression: due now (threshold ~{threshold_tokens:,}{pct_note}). Run /compress.")
            else:
                remaining = max(threshold_tokens - approx_tokens, 0)
                lines.append(f"Compression: ~{remaining:,} tokens until threshold (~{threshold_tokens:,}{pct_note}).")
        elif threshold_tokens > 0:
            lines.append(f"Compression threshold: ~{threshold_tokens:,} tokens")

        lines.append(
            "Auto-compaction is disabled (compression.enabled: false); /compress still compresses manually."
            if getattr(agent, "compression_enabled", True) is False
            else "Tip: run /compress to compress manually before the threshold."
        )
        return "\n".join(lines)

    def _cmd_reset(self, args: str, state: SessionState) -> str:
        state.history.clear()
        from agent.prepared_compaction import forget_for_agent
        forget_for_agent(state.agent)  # /reset ends the chat: drop its prepared summary and the saved copy
        try:
            reset_session_state = getattr(state.agent, "reset_session_state", None)
            if callable(reset_session_state):
                reset_session_state()
        except Exception:
            logger.warning("ACP session state reset failed for %s", state.session_id, exc_info=True)
            return "Conversation history cleared. Agent session state reset failed; see logs."
        finally:
            self.session_manager.save_session(state.session_id)
        return "Conversation history cleared."

    def _cmd_compress(self, args: str, state: SessionState) -> str:
        """``/compress [here [N] | <focus>] [--preview] [--aggressive]`` through the shared core."""
        from agent.conversation_compression import finalize_context_engine_compression_notification
        from agent.conversation_compression_manual import (
            AGGRESSIVE_UNSUPPORTED, compress_now, parse_compress_args, render_compress_result)

        if not state.history:
            return "Nothing to compress — conversation is empty."
        agent = state.agent
        # No compression_enabled gate: it only disables *automatic* compaction (CLI/gateway parity).
        if not hasattr(agent, "_compress_context"):
            return "Context compression not available for this agent."
        request = parse_compress_args(args)
        if request.aggressive:
            return AGGRESSIVE_UNSUPPORTED
        original_session_db = getattr(agent, "_session_db", None)
        original_persistence = getattr(agent, "persistence", None)
        try:
            # Stable ACP session id: suppress _compress_context's SQLite session split.
            agent._session_db = agent.persistence = None
            result = compress_now(
                agent, state.history, request, system_message=getattr(agent, "_cached_system_prompt", "") or "",
                task_id=state.session_id)
        except Exception as e:
            return f"Compression failed: {e}"
        finally:
            agent._session_db, agent.persistence = original_session_db, original_persistence
        if result.status != "compressed":
            return "\n".join(render_compress_result(result))
        state.history = result.after_messages
        self.session_manager.save_session(state.session_id)
        finalize_context_engine_compression_notification(agent, committed=True)
        return (
            f"Context compressed: {len(result.before_messages)} -> {len(state.history)} messages\n"
            f"~{result.before_tokens:,} -> ~{result.after_tokens:,} tokens"
        )

    def _rewind(self, state: SessionState, turns: int, *, require_retryable: bool = False):
        from hermes_cli.cli_session_mixin import _user_turn_indices

        if not state.history:
            return None, "Conversation is empty."
        indices = _user_turn_indices(state.history)
        if not indices:
            return None, "Conversation has no user messages."
        turns = min(max(turns, 1), len(indices))
        target = len(indices) - turns
        try:
            outcome = state.agent._session_db.rewind_user_turn(
                state.session_id, target, warm_history=list(state.history),
                require_retryable=require_retryable,
            )
        except Exception as exc:
            return None, f"Could not rewind conversation: {exc}"
        state.history = outcome.prefix
        memory_manager = getattr(state.agent, "_memory_manager", None)
        if memory_manager is not None:
            with contextlib.suppress(Exception):
                memory_manager.on_session_switch(
                    state.session_id, parent_session_id="", reset=False, rewound=True
                )
        self.session_manager.save_session(state.session_id)
        return outcome, None

    def _cmd_retry(self, args: str, state: SessionState) -> str:
        outcome, error = self._rewind(state, 1, require_retryable=True)
        if error:
            return error
        text = outcome.live_text
        if not text:
            return "The last message cannot be retried."
        _queue_prompt(state, text)
        return "Retrying the last message."

    def _cmd_undo(self, args: str, state: SessionState) -> str:
        try:
            turns = max(1, int(args)) if args else 1
        except ValueError:
            return f"Usage: /undo [N] (invalid count: {args!r})"
        outcome, error = self._rewind(state, turns)
        if error:
            return error
        return f"Undid {outcome.rewound_count or turns} user turn(s)."

    def _cmd_title(self, args: str, state: SessionState) -> str:
        db = getattr(state.agent, "_session_db", None)
        if not db:
            return "Session storage is unavailable."
        if not args:
            session = db.get_session(state.session_id)
            return f"Title: {session.get('title') or '(untitled)'}" if session else "Session not found."
        from hermes_state import SessionDB
        try:
            title = SessionDB.sanitize_title(args)
        except ValueError as exc:
            return str(exc)
        if not title:
            return "Title is empty after cleanup."
        try:
            if db.get_session(state.session_id) is None:
                db.create_session(
                    session_id=state.session_id,
                    source="acp",
                    model=str(state.model or getattr(state.agent, "model", "") or "") or None,
                    model_config={"cwd": state.cwd},
                    cwd=state.cwd or None,
                )
            if not db.set_session_title(state.session_id, title):
                return "Session not found."
        except ValueError as exc:
            return str(exc)
        return f"Title set: {title}"

    def _cmd_steer(self, args: str, state: SessionState) -> str:
        steer_text = args.strip()
        if not steer_text:
            return "Usage: /steer <guidance>"

        if state.is_running and hasattr(state.agent, "steer"):
            try:
                if state.agent.steer(steer_text):
                    preview = steer_text[:80] + ("..." if len(steer_text) > 80 else "")
                    return f"⏩ Steer queued for the active turn: {preview}"
            except Exception as exc:
                logger.warning("ACP steer failed for session %s: %s", state.session_id, exc)
                return f"⚠️ Steer failed: {exc}"

        return f"No active turn — queued for the next turn. ({_queue_prompt(state, steer_text)} queued)"

    def _cmd_queue(self, args: str, state: SessionState) -> str:
        queued_text = args.strip()
        if not queued_text:
            return "Usage: /queue <prompt>"
        return f"Queued for the next turn. ({_queue_prompt(state, queued_text)} queued)"

    def _cmd_version(self, args: str, state: SessionState) -> str:
        from hermes_cli.version_info import get_version_info

        return f"Hermes Agent v{get_version_info().derived_version}"
