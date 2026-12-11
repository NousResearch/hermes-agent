"""Recovery commands for routes held by compression exhaustion.

The native reset/rehome worker orders the primary route commit before moving accepted
messages, and fences the destination until cleanup finishes. Normal reset ordering stays
in slash_commands_session.
"""
from __future__ import annotations

import asyncio
import logging

from gateway.session_automation import move_route_wakes, reset_and_rehome_messages
from gateway.session_compression_pause import pause_notice, wake_recovered

logger = logging.getLogger(__name__)


async def reset_paused(runner, event, entry) -> str:
    key, source = entry.session_key, event.source
    try:
        fresh = await runner._hmwa_rotate_exhausted_session(entry, key, source)
    except Exception:
        logger.warning("Paused reset failed before recovery completed", exc_info=True)
        return "Recovery failed. " + pause_notice()
    event._compression_recovered = True
    event.accept_interrupt()
    await runner._fire_session_reset_hooks(source, key, entry.session_id, fresh.session_id)
    await runner._fire_plugin_session_reset(source, key, entry.session_id, fresh.session_id)
    header = "Started a new conversation after compression exhaustion."
    if event.get_command_args().strip():
        header = await runner._reset_titled_header(header, fresh.session_id, event.get_command_args().strip())
    wake_recovered(runner, key, source)
    return header


def _switch_paused(runner, source, entry, target_id):
    """The native topic conflict protocol, inside the ordered route/rehome worker."""
    fresh = runner.session_store.switch_session(
        entry.session_key, target_id, expected_session_id=entry.session_id, preserve_prompt_pin=False,
        clear_compression_pause=True)
    if fresh is None:
        raise RuntimeError("paused route moved before resume")
    try:
        if not runner._bind_telegram_topic_if_route_holds(source, fresh, reason="resume-command"):
            raise RuntimeError("resume route changed during topic publication")
    except ValueError:
        runner.session_store.restore_route(entry, expected_session_id=target_id)
        raise
    return fresh


async def resume_paused(runner, source, entry, target_id, name) -> str:
    """Called only after native target authorization, different-target and topic-conflict checks."""
    key = entry.session_key
    with runner._telegram_topic_publication(source):
        try:
            fresh, release = await reset_and_rehome_messages(
                runner, key, entry.session_id, transition=lambda: _switch_paused(runner, source, entry, target_id))
        except Exception:
            logger.warning("Paused resume failed; accepted input remains held", exc_info=True)
            return "Recovery failed. " + pause_notice()
        try:
            await move_route_wakes(runner, key, entry.session_id)
            queued = list(runner._overflow_queue(key) or ())
            runner._release_running_agent_state(key)
            runner._clear_conversation_scope(key, reason="resume")
            runner._session_state(key).conversation.queued_events.extend(queued)
            await runner.async_session_store.set_model_override(key, None)
            runner._evict_cached_agent(key)
        finally:
            release()
    await runner._rename_telegram_topic_after_switch(source, fresh, name)
    wake_recovered(runner, key, source)
    return f"Resumed {name}. Compression pause cleared; accepted follow-ups will continue."
