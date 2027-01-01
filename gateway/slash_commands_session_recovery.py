"""Recovery commands for routes held by compression exhaustion.

The native reset/rehome worker orders the primary route commit before moving accepted
messages, and fences the destination until cleanup finishes. Normal reset ordering stays
in slash_commands_session.
"""
from __future__ import annotations

import asyncio
import logging

from gateway.session_automation import move_route_wakes, reset_and_rehome_messages
from gateway.session_compression_pause import evict_after_recovery, pause_notice, wake_recovered

logger = logging.getLogger(__name__)


async def reset_paused(runner, event, entry):
    key, source, old_id = entry.session_key, event.source, entry.session_id
    with runner._telegram_topic_publication(source):
        try:
            fresh, release = await reset_and_rehome_messages(
                runner, key, old_id, transition=lambda: runner.session_store.reset_session(key, paused_id=old_id))
        except Exception:
            logger.warning("Paused reset failed before recovery completed", exc_info=True)
            return "Recovery failed. " + pause_notice()
        if fresh is None:
            return "Conversation changed during recovery. Please retry."
        try:
            event._compression_recovered = True
            event.accept_interrupt()
            await move_route_wakes(runner, key, old_id)
            await runner._bind_topic_after_reset(source, fresh)
            steer = runner._take_steer_before_eviction(key, source, event)
            queued = list(runner._overflow_queue(key) or ())
            await runner._teardown_for_reset(key, entry)
            runner._session_state(key).conversation.queued_events.extend(queued)
            runner._queue_steer_after_eviction(key, source, steer)
        finally:
            release()
    wake_recovered(runner, key, source)
    return await runner._reset_reply(event, key, old_id, fresh, True, 0)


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


def _resume_rollback(runner, source, entry, target_id):
    """Capture the old binding before switching. A failed FIFO move must not leave the
    topic pointing at the rejected target, or the next binding heal undoes the rollback."""
    if not runner._is_telegram_topic_lane(source):
        return None
    from persistence.gateway.routing import TopicRestore

    store, db = runner.session_store, runner.persistence
    profile = runner._telegram_topic_profile_name(source)
    lane = dict(profile_name=profile, chat_id=str(source.chat_id), thread_id=str(source.thread_id))
    prior = db.routing.get_topic_binding(**lane)
    if prior:
        if prior.session_key != entry.session_key or prior.user_id != str(source.user_id):
            raise RuntimeError("topic changed before paused resume")
        # A recovered child can own the route before the next turn heals its parent binding.
        if (prior.session_id not in (entry.session_id, target_id)
                and db.lineage.tip(prior.session_id) != entry.session_id):
            raise RuntimeError("topic changed before paused resume")

    def rollback():
        current = db.routing.get_topic_binding(**lane)
        if not current or current.session_id != target_id or (prior and prior.session_id == target_id):
            store.restore_route(entry, expected_session_id=target_id)
            return
        if store.topic_restore_storage(entry.session_key, db):
            topic = TopicRestore(profile, lane["chat_id"], lane["thread_id"], str(source.user_id),
                                 target_id, mode=prior.managed_mode if prior else None,
                                 binding_id=prior.session_id if prior else None)
            store.restore_route(entry, expected_session_id=target_id, undo_topic=(db, topic))
        elif store.restore_route(entry, expected_session_id=target_id):
            # /resume also supports a separate profile store. Compare both owners
            # independently there; never delete a later bind or disable topic mode.
            if prior:
                db.routing.bind_topic(**lane, session_key=entry.session_key, user_id=prior.user_id,
                                      session_id=prior.session_id, managed_mode=prior.managed_mode,
                                      expected_session_id=target_id)
            else:
                db.routing.delete_topic_binding(**lane, undo_first_bind=target_id)

    return rollback


async def resume_paused(runner, source, entry, target_id, authority, local_owner):
    """Called only after native target authorization, different-target and topic-conflict checks."""
    key = entry.session_key
    with runner._telegram_topic_publication(source):
        try:
            rollback = await asyncio.to_thread(_resume_rollback, runner, source, entry, target_id)
            fresh, release = await reset_and_rehome_messages(
                runner, key, entry.session_id, transition=lambda: _switch_paused(runner, source, entry, target_id),
                rollback=rollback)
        except Exception:
            logger.warning("Paused resume failed; accepted input remains held", exc_info=True)
            return None
        try:
            await move_route_wakes(runner, key, entry.session_id)
            if local_owner is not None and authority is not None:
                from gateway.session_route_recovery import follow_hand_off
                follow_hand_off(authority, source, key, authority.logical_owner(target_id), local_owner)
            queued = list(runner._overflow_queue(key) or ())
            runner._release_running_agent_state(key)
            runner._clear_conversation_scope(key, reason="resume")
            runner._session_state(key).conversation.queued_events.extend(queued)
            from agent.shell_hooks import cancel_session
            await asyncio.to_thread(cancel_session, (entry.session_id,))
            await runner.async_session_store.set_model_override(key, None)
            evict_after_recovery(runner, key, source)
        finally:
            release()
    wake_recovered(runner, key, source)
    return fresh
