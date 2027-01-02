"""/interrupt <prompt> (alias /now) gateway slash-command handlers.

Kept out of ``gateway/slash_commands.py`` (file-line ratchet): only the running turn is
stopped, queued follow-ups stay queued, and the replacement is admitted ahead of them.
"""
from __future__ import annotations

import logging

from gateway.platforms.event import MessageEvent

logger = logging.getLogger("gateway.run")


class GatewayInterruptCommandsMixin:
    """`/interrupt` handlers for GatewayRunner."""

    async def _hm_cmd_interrupt(self, event: MessageEvent, source, _quick_key: str):
        """Idle `/interrupt <prompt>`: there is no run to stop, so send the payload as a turn."""
        return self._hm_send_payload_as_turn(  # ty: ignore[missing-attribute]  # GatewayRunner mixin
            event, "Usage: /interrupt <prompt>"
        )

    def _enqueue_fifo_ahead(self, session_key: str, queued_event: MessageEvent, adapter) -> None:
        """Put a command's turn at the head of a session's pending queue (/interrupt's replacement):
        the event already staged in the slot moves to the front of the overflow FIFO, so it still
        runs, in arrival order, right after ``queued_event``."""
        pending_slot = getattr(adapter, "_pending_messages", None) if adapter is not None else None
        if pending_slot is None:
            return
        existing = pending_slot.get(session_key)
        if existing is not None and existing is not queued_event:
            overflow = self._session_state(session_key).conversation.queued_events  # ty: ignore[missing-attribute]  # GatewayRunner mixin
            if existing not in overflow:
                overflow.insert(0, existing)
        pending_slot[session_key] = queued_event
        queued_event._gateway_accepted = True
        queued_event._mute_exempt = True

    async def _busy_interrupt_command(self, event: MessageEvent, quick_key: str, source):
        """`/interrupt <prompt>` (alias `/now`): stop the running turn and send the prompt next.

        Stops only the running turn: queued follow-ups stay queued, and the replacement runs ahead
        of them (``intent='redirect'`` on the session authority, head of the in-process pending
        queue). Active subagents or context compression demote it to a plain queued prompt and the
        reply says so explicitly (issue #36032)."""
        from gateway.run import _AGENT_PENDING_SENTINEL, _INTERRUPT_REASON_STOP
        from gateway.run_busy import _busy_accepted
        from gateway.run_compression_hold import compression_active_for_decision
        prompt_text = event.get_command_args().strip()
        if not prompt_text:
            return "Usage: /interrupt <prompt>"
        state = self._peek_session_state(quick_key)  # ty: ignore[missing-attribute]  # GatewayRunner mixin
        running_agent = state.turn.agent if state else None
        if running_agent is _AGENT_PENDING_SENTINEL:
            return "Agent is still starting — /interrupt can be used once it's running."
        adapter = self._delivery_adapter_for(source)  # ty: ignore[missing-attribute]  # GatewayRunner mixin
        # Subagent protection: an interrupt cascades through ``_active_children`` and aborts
        # in-flight delegate_task work. Compression protection: an interrupt would start a new turn
        # on the pre-rotation parent while compression rotates the id away (#56391).
        demoted = None
        if self._agent_has_active_subagents(running_agent):  # ty: ignore[missing-attribute]  # GatewayRunner mixin
            demoted = "The running agent has active subagents, so it was not interrupted."
        elif await compression_active_for_decision(self, quick_key) is not False:
            demoted = "Context compression is active, so the running turn was not interrupted."
        await _busy_accepted()
        if demoted is not None:
            ack = demoted + " The prompt was queued for the next turn."
            logger.info("INTERRUPT for session %s demoted to queue: %s", quick_key, demoted)
            if adapter is not None:
                replacement = self._queued_turn_event(  # ty: ignore[missing-attribute]  # GatewayRunner mixin
                    event, prompt_text, has_media=False
                )
                replacement.allow_gateway_control = False
                if await self._queue_command_turn(  # ty: ignore[missing-attribute]  # GatewayRunner mixin
                    quick_key, event, replacement, adapter, ack
                ):
                    return None  # its commit sends the reply
            return ack
        event.accept_interrupt()  # past admission and slash access: the adapter may cancel the turn
        self._hm_drop_held_input(event)  # ty: ignore[missing-attribute]  # GatewayRunner mixin
        ack = "Interrupted — replacement prompt loaded for the next turn."
        queued = False
        if adapter is not None:
            replacement = self._queued_turn_event(  # ty: ignore[missing-attribute]  # GatewayRunner mixin
                event, prompt_text, has_media=False
            )
            replacement.allow_gateway_control = False
            if self._command_turn_admitted(replacement, quick_key):  # ty: ignore[missing-attribute]  # GatewayRunner mixin
                # Session authority: the durable row is admitted with intent='redirect', which
                # claim_session_input picks before every already-queued row; those rows stay queued.
                replacement._admit_intent = "redirect"  # ty: ignore[missing-attribute]  # read by SessionAuthority._admit_native
                queued = await self._queue_command_turn(  # ty: ignore[missing-attribute]  # GatewayRunner mixin
                    quick_key, event, replacement, adapter, ack
                )
            else:
                replacement._mute_exempt = True
                self._enqueue_fifo_ahead(quick_key, replacement, adapter)
        # Stop the claimed turn only, after the replacement is admitted (so the drain can never
        # claim an older queued row ahead of it). Queued rows stay queued; detached background
        # delegations keep running, as with any busy-time correction.
        await self._hm_stop_owner_turn(  # ty: ignore[missing-attribute]  # GatewayRunner mixin
            quick_key, arrival=getattr(event, "_relay_arrival", None), cancel_queued=False
        )
        await self._interrupt_and_clear_session(  # ty: ignore[missing-attribute]  # GatewayRunner mixin
            quick_key,
            source,
            interrupt_reason=_INTERRUPT_REASON_STOP,
            invalidation_reason="interrupt_command",
            preserve_pending_input=True,
            interrupt_background_delegations=False,
        )
        if queued:
            return None  # its commit sends the reply
        logger.info("INTERRUPT for session %s — replacement prompt queued", quick_key)
        return ack
