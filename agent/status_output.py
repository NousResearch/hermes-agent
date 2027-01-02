"""User-facing status / warning / notice plumbing for ``AIAgent``.

Safe printing, quiet-mode gating, deduped context-overflow warnings, and the buffered retry
chatter that is shown only when every retry/fallback is exhausted.
Extracted from ``run_agent.py``; every method resolves through ``AIAgent``'s MRO unchanged.
"""
import logging
import sys

from agent.i18n import t
from agent.compaction.attempt import RAPID_REFILL_REASON
from agent.credits_tracker import AgentNotice
from agent.compaction.ui.display import summary_blocked_by_data_policy
from agent.notice_clear import deliver_notice_clear
from agent.session_activity import ActivityProvenance

# Same logger name as the origin module so log records / caplog filters are unchanged.
logger = logging.getLogger("run_agent")


def deliver_kept_startup_notices(agent) -> None:
    """Hand *agent*'s turn the notices a migration kept for the home (a gateway start, a CLI resolution, an
    agent's own start, in any process) when someone sees them: the CLI's print sink or a driver's
    ``notice_callback``. A cron run, subagent, curator, kanban worker or background fork leaves them in the
    home for the next such turn: claiming them there would drop them. A turn a whole group or channel reads
    (``_shared_chat_turn``, set by the messaging gateway) leaves the ones that ask nothing of anyone."""
    from agent.agent_init_plugin_deps import warn_dependency_blocked_plugins
    from agent.side_question_lease import is_unattended_turn
    watched = not (getattr(agent, "suppress_status_output", False) or is_unattended_turn(agent)) and (
        (getattr(agent, "platform", None) or "cli") == "cli" or bool(getattr(agent, "notice_callback", None)))
    # Decided here, not at init: a gateway hygiene agent gets its platform and a background-review fork
    # its _persist_disabled after construction, so at init they look like the user's chat agent.
    # A callback proves that a turn is watched, not that its audience owns the home.
    local = getattr(agent, "platform", None) in ("cli", "desktop", "tui")
    watched = watched and getattr(agent, "_may_claim_home_notices", local) is True
    warn_dependency_blocked_plugins(say=(lambda message: agent._emit_startup_warning(message)) if watched else None)
    if not watched:
        return
    from agent.compaction.ui.display import offer_codex_native_compaction
    offer_codex_native_compaction(agent)
    from hermes_cli.left_core_migration import claim_kept_notices
    for message in claim_kept_notices(shared=getattr(agent, "_shared_chat_turn", False)):
        agent._emit_startup_warning(message)


class StatusOutputMixin:
    """Status/warning/notice emission and retry-chatter buffering (see module docstring)."""

    def _safe_print(self, *args, diagnostic: bool = False, **kwargs):
        """Print that swallows broken pipes / closed stdout (headless stdout can vanish mid-session);
        routes through ``self._print_fn`` so the CLI can inject an ANSI-aware renderer."""
        if getattr(self, "_mute_notification_reply", False):
            return
        if diagnostic and not self._warning_presentation_enabled():
            return
        try:
            (self._print_fn or print)(*args, **kwargs)
        except (OSError, ValueError):
            pass

    def _vprint(self, *args, force: bool = False, diagnostic: bool = False, **kwargs):
        """Verbose print — suppressed while tokens are streaming (allowed during tool execution) and after
        the main response; ``force=True`` bypasses both. ``suppress_status_output`` (``hermes chat -q``) wins."""
        if getattr(self, "suppress_status_output", False):
            return
        if diagnostic and not self._warning_presentation_enabled():
            return
        if force or not (getattr(self, "_mute_post_response", False) or (self._has_stream_consumers() and not self._executing_tools)):
            self._safe_print(*args, **kwargs)

    def _should_start_quiet_spinner(self) -> bool:
        """True when quiet-mode spinner output has a safe sink (``_print_fn`` or a real TTY); a raw spinner
        on a non-TTY stdout can corrupt protocol streams (ACP JSON-RPC)."""
        if self._print_fn is not None:
            return True
        try:
            return bool(sys.stdout.isatty())
        except (AttributeError, ValueError, OSError):
            return False

    def _should_emit_quiet_tool_messages(self) -> bool:
        """True when quiet-mode tool summaries should print directly (CLI, no callback owns rendering);
        ``suppress_status_output`` always wins so ``[tool]``/``[done]`` never land in captured stdout.

        ``suppress_status_output`` (the strict machine-readable mode used by ``hermes chat -Q``) always
        wins: those flows neutralize the rendering callbacks, and without this gate the "no callback owns
        rendering" fallback would print ``[tool]``/``[done]`` spinner lines into the captured stdout it
        exists to keep clean (#93220).
        """
        if getattr(self, "suppress_status_output", False):
            return False
        return self.quiet_mode and not self.tool_progress_callback and getattr(self, "platform", "") == "cli"

    def _call_callback(self, name: str, *args, origin: str) -> None:
        """Invoke ``self.<name>(*args)`` if set, swallowing errors — a driver callback must never break the loop."""
        cb = getattr(self, name, None)
        if cb:
            try:
                cb(*args)
            except Exception:
                logger.debug("%s error in %s", name, origin, exc_info=True)

    def _emit_status_kind(self, kind: str, message: str, *, origin: str) -> None:
        """Print to the CLI (``_vprint(force=True)``) and forward to ``status_callback(kind, message)``. Never raises."""
        from gateway.warning_notifications import is_warning_status
        try:
            if not is_warning_status(kind, message) or self._warning_presentation_enabled():
                self._vprint(f"{self.log_prefix}{message}", force=True)
        except Exception:
            pass
        self._call_callback("status_callback", kind, message, origin=origin)

    def _warning_presentation_enabled(self) -> bool:
        from gateway.warning_notifications import warning_notifications_enabled
        try:
            return warning_notifications_enabled(
                getattr(self, "_notification_platform", getattr(self, "platform", "cli")),
                getattr(self, "_notification_config", None),
            )
        except Exception:
            # A presentation preference must never turn a recoverable notice into a failed turn.
            return True

    def _emit_diagnostic_status(self, message: str) -> None:
        """A diagnostic on the lifecycle rail, without changing legacy formatting."""
        from gateway.warning_notifications import DiagnosticText
        # A finer producer class (TerminalFailureText) stays: the gateway filter reads it.
        self._emit_status(message if isinstance(message, DiagnosticText) else DiagnosticText(message))

    def _emit_status(self, message: str) -> None:
        """Emit a lifecycle status message (CLI + gateway ``status_callback``)."""
        self._emit_status_kind("lifecycle", message, origin="_emit_status")

    def _emit_warning(self, message: str) -> None:
        """Emit a user-visible warning for degraded side paths where the turn continues but the user must know."""
        self._emit_status_kind("warn", message, origin="_emit_warning")

    def _emit_startup_warning(self, message: str) -> None:
        """A warning raised during ``__init__`` that the user must see (e.g. a memory provider that
        could not be recovered). The CLI prints it; a CLI session the gateway hosts (``hermes chat``) has
        no viewer sink outside a turn, so a line raised then waits for the next one. Other drivers get
        a sticky warn ``AgentNotice``: Desktop renders notices but no warn-kind ``status.update``, and the
        messaging gateway wires its callbacks per turn, after init, so a notice raised before then waits
        for :meth:`_replay_startup_warnings` on the first turn."""
        message = message.strip()
        if (getattr(self, "platform", None) or "cli") == "cli":
            if getattr(self, "_gateway_session_key", None) and getattr(self, "_print_fn", None) is None:
                self._pending_startup_prints = [*getattr(self, "_pending_startup_prints", ()), message]
                return
            self._emit_warning(message)
            return
        import zlib

        from agent.credits_tracker import AgentNotice

        key = f"startup-warning.{zlib.crc32(message.encode()):08x}"
        level = "success" if message.startswith("✓") else "warn"  # a recovered provider is good news
        notice = AgentNotice(text=message, level=level, kind="sticky", key=key, id=key)
        if getattr(self, "notice_callback", None):
            self._emit_notice(notice)
        else:
            self._pending_startup_notices = [*getattr(self, "_pending_startup_notices", ()), notice]

    def _replay_startup_warnings(self) -> None:
        prints = getattr(self, "_pending_startup_prints", None)
        if prints:
            self._pending_startup_prints = []
            for message in prints:
                self._emit_warning(message)
        pending = getattr(self, "_pending_startup_notices", None)
        if pending and getattr(self, "notice_callback", None):
            self._pending_startup_notices = []
            for notice in pending:
                self._emit_notice(notice)

    def _warn_context_overflow_blocked(self, reason: str, preflight_tokens: int, threshold_tokens: int) -> None:
        """Warn (deduped on the block *kind* — ``cooldown`` / ``ineffective`` — not the countdown string;
        cleared by ``_clear_context_overflow_warn``) when context is over the threshold but compression is blocked."""
        _warn_kind = (reason or "unknown").split(":", 1)[0]
        _refill = getattr(getattr(self, "context_compressor", None), "_refill_watch", None)
        if _warn_kind == RAPID_REFILL_REASON and _refill is not None:
            # Once per trip, not per blocked turn: overflow recovery re-arms the generic dedup.
            if (msg := _refill.take_warning(threshold_tokens)) is not None:
                self._touch_activity(f"compression blocked ({reason})", provenance=ActivityProvenance.AGENT_COMPRESSION_COOLDOWN)  # ty: ignore[missing-attribute]  # AIAgent mixin
                self._emit_warning(msg)
            return
        _warn_key = ("ctx_overflow_blocked", _warn_kind)
        if getattr(self, "_last_ctx_overflow_warn", None) == _warn_key:
            return
        self._last_ctx_overflow_warn = _warn_key
        from agent.compaction.conversation_compression import CONTEXT_OVERFLOW_BLOCKED_WARNING_TEMPLATE

        # cooldown + anti-thrash (ineffective) are both "compression blocked".
        if _warn_kind in ("cooldown", "ineffective"):
            self._touch_activity(f"compression blocked ({reason})", provenance=ActivityProvenance.AGENT_COMPRESSION_COOLDOWN)
        # The refusal's own warning already named the compression-model setting; "/compress to retry" is refused again.
        if summary_blocked_by_data_policy(getattr(getattr(self, "context_compressor", None), "_last_summary_error", None)):
            return
        self._emit_warning(CONTEXT_OVERFLOW_BLOCKED_WARNING_TEMPLATE.format(
            tokens=preflight_tokens, threshold=threshold_tokens, reason=reason,
        ))

    def _warn_uncompressed_context_overflow(self, preflight_tokens: int, context_length: int) -> None:
        """Deduped warning when uncompressed context exceeds the model limit; points the user at /compact.

        When compression is explicitly disabled (compression.enabled: false), long sessions can grow past
        the model context window with no compression to shrink them (#89297). Surface an actionable warning
        so the user knows to run /compact or enable compression.
        """
        _warn_key = ("uncompressed_ctx_overflow", context_length)
        if getattr(self, "_last_ctx_overflow_warn", None) != _warn_key:
            self._last_ctx_overflow_warn = _warn_key
            self._emit_warning(t("display.notice.uncompressed_context_overflow",
                                 tokens=f"{preflight_tokens:,}", context_length=f"{context_length:,}"))

    def _clear_context_overflow_warn(self) -> None:
        """Reset the blocked-overflow warning dedup so it can re-fire on the next blocked turn."""
        self._last_ctx_overflow_warn = None

    def _emit_notice(self, notice: AgentNotice) -> None:
        """Fire a structured ``AgentNotice`` to the active driver (TUI / CLI). The annotation is the
        contract the plugin host uses to rebuild a notice a hosted provider sent over the wire."""
        self._call_callback("notice_callback", notice, origin="_emit_notice")

    def _emit_notice_clear(self, key: str, *, scope: str | None = None) -> None:
        """Clear a previously-fired sticky notice by ``key``; ``scope`` names what ended
        (``NotificationClearPayload.scope``: ``session`` | ``account``). Never raises."""
        cb = getattr(self, "notice_clear_callback", None)
        if cb is None:
            return
        try:
            deliver_notice_clear(cb, key, scope)
        except Exception:
            logger.debug("notice_clear_callback error in _emit_notice_clear", exc_info=True)

    def _emit_wait_notice(self, text: str) -> None:
        """Rewrite the live status line (CLI spinner, TUI ``thinking.delta``, gateway activity)
        so long provider waits are not an anonymous spinner."""
        self._touch_activity(text)
        self._call_callback("thinking_callback", text, origin="_emit_wait_notice")

    def _emit_diagnostic_wait(self, text: str) -> None:
        from gateway.warning_notifications import DiagnosticText
        self._emit_wait_notice(DiagnosticText(text))

    # ── Buffered retry/fallback status: shown only when every retry/fallback is exhausted, dropped on
    # success. Backend logs are unaffected (every site still logs). ──

    def _buffer_retry_message(self, kind: str, message: str) -> None:
        """Buffer a retry/fallback line as ``(kind, text)`` until we know whether the turn recovered.

        ``kind`` is ``"status"`` (replays via ``_emit_status``), ``"vprint"`` (``_vprint(force=True)``) or
        ``"warn"`` (``_emit_warning``).
        """
        buf = getattr(self, "_retry_status_buffer", None)
        if buf is None:
            buf = self._retry_status_buffer = []
        buf.append((kind, message))

    def _buffer_status(self, message: str) -> None:
        self._buffer_retry_message("status", message)

    def _buffer_diagnostic_status(self, message: str) -> None:
        from gateway.warning_notifications import DiagnosticText
        self._buffer_status(DiagnosticText(message))

    def _buffer_vprint(self, message: str) -> None:
        self._buffer_retry_message("vprint", message)

    def _clear_status_buffer(self) -> None:
        """Drop buffered retry messages — call on successful recovery."""
        buf = getattr(self, "_retry_status_buffer", None)
        if buf:
            buf.clear()

    def _emit_pending_fallback_notice(self) -> None:
        """Surface a fallback switch decided before the turn (the primary's credentials failed while the
        agent was built) at turn start, before the fallback answers. In-turn switches announce themselves
        when they happen (``fallback_notice.announce_fallback_switch``). Emitted once, then cleared."""
        notice = getattr(self, "_pending_fallback_notice", None)
        if not notice:
            return
        # Clear before emitting so a (swallowed) callback error can't leave a stale re-emit.
        self._pending_fallback_notice = None
        from agent.fallback_notice import announce_fallback_switch
        for item in notice if isinstance(notice, list) else [notice]:
            announce_fallback_switch(self, item)

    def _flush_status_buffer(self) -> None:
        """Emit buffered retry messages — call on terminal failure so the user sees what was tried."""
        # A pre-turn switch notice was already shown at turn start; never repeat it after a failure.
        self._pending_fallback_notice = None
        buf = getattr(self, "_retry_status_buffer", None)
        if not buf:
            return
        # Drain first so a callback exception doesn't double-emit.
        messages = list(buf)
        buf.clear()
        replay = {"status": self._emit_status, "warn": self._emit_warning}
        for kind, msg in messages:
            try:
                if kind in replay:
                    replay[kind](msg)
                else:
                    if self._warning_presentation_enabled():
                        self._vprint(f"{self.log_prefix}{msg}", force=True)
            except Exception:
                pass
