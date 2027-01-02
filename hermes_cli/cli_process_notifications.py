"""CLI notification ownership, structured queueing and last-moment consumption."""


def _watch_notice(event: dict, text: str):
    """A single watch match or watch notice: typed, so no surface paints it as the user's words."""
    from agent.completion_notices.rendering import TimelineNotification
    from agent.notification_presentation import diagnostic_process_event
    return TimelineNotification(text, text, "internal_notification",
                                "diagnostic" if diagnostic_process_event(event) else "result")


class CLIProcessNotificationsMixin:
    def _owns_process_notification(self, event: dict) -> bool:
        """Whether this session owns a delegation event (pre-compression keys resolve to their continuation; fail closed)."""
        event_key = str(event.get("session_key") or "")
        current_key = str(getattr(self, "session_id", "") or "")
        if not event_key or not current_key:
            return False
        if event_key == current_key:
            return True
        try:
            session_db = getattr(self, "_session_db", None)
            resolved_key = (
                session_db.resolve_resume_session_id(event_key) if session_db is not None else event_key
            ) or event_key
        except Exception:
            resolved_key = event_key
        return str(resolved_key) == current_key

    def _background_notifications_suppressed(self) -> bool:
        """Whether ``display.background_process_notifications`` is ``off`` for this CLI session.

        The key gates the gateway's completion injection (#9290) but the CLI drain never consulted
        it, so the documented ``off`` escape hatch silently did nothing here (#123114). Mirrors the
        gateway semantics: events are still drained, claimed and acknowledged — only the
        turn-starting injection is suppressed."""
        try:
            from cli import CLI_CONFIG
            mode = str((CLI_CONFIG.get("display") or {}).get("background_process_notifications") or "").strip().lower()
        except Exception:
            return False
        return mode == "off"

    def _drain_process_notifications(self, consumer: str) -> None:
        from hermes_cli.gateway_tools_notify import gateway_store, queue_admitted_turn
        store = gateway_store(self)
        if store is not None:
            # The process registry and its delivery claims live in the gateway, which admits the
            # notification turn itself; this viewer only paints it (IPS-086).
            queue_admitted_turn(self, store)
            return
        from terminal_backends.process_registry import process_registry
        from agent.subagents.background import claim_event_delivery, complete_event_delivery
        from agent.completion_notices.rendering import (
            HEARTBEAT_DISPLAY_KIND, OPT_IN_WAKE_TYPES, ProcessNotificationBatch, TimelineNotification,
            WAKE_NOTICE_KINDS, group_process_notifications, heartbeat_display_text)

        claimed = []
        for event, text in process_registry.drain_notifications(
            session_key=getattr(self, "session_id", "") or "", owns_event=self._owns_process_notification,
        ):
            claim = claim_event_delivery(event, consumer)
            if claim is None:
                continue
            claimed.append((event, text))
            complete_event_delivery(event, claim)
        if self._background_notifications_suppressed():
            # Subagent results and async_rewake hook wakes are not process notifications: they still land.
            claimed = [(event, text) for event, text in claimed if event.get("type") in OPT_IN_WAKE_TYPES]
        for notifications in group_process_notifications(claimed):
            event, text = notifications[0]
            evt_type = event.get("type", "completion")
            if len(notifications) > 1 or evt_type == "completion" or event.get("input_wait"):
                pending = ProcessNotificationBatch(notifications)
            elif evt_type == "heartbeat":
                pending = TimelineNotification(text, heartbeat_display_text(event), HEARTBEAT_DISPLAY_KIND)
            elif (kind := WAKE_NOTICE_KINDS.get(evt_type)) is not None:
                pending = TimelineNotification(text, kind.title(event), kind.display_kind)
            elif evt_type == "async_delegation":
                pending = TimelineNotification.for_delegation(text, event)
            else:
                pending = _watch_notice(event, text)
            self._pending_input.put(pending)

    def _tui_unwrap_input(self, user_input):
        """Unwrap ``_VoiceInputMessage`` / ``_SeededQueryMessage`` -> ``(text_or_tuple, is_voice_input, is_seeded_query)``."""
        from cli import _VoiceInputMessage, _SeededQueryMessage
        from terminal_backends.process_registry import process_registry
        from agent.completion_notices.rendering import (
            PROCESS_COMPLETE_DISPLAY_KIND, ProcessNotificationBatch, TimelineNotification)
        from hermes_cli.cli_loops_mixin import GoalReminder
        if isinstance(user_input, GoalReminder):
            user_input = user_input.resolve(self._get_goal_manager())  # ty: ignore[missing-attribute]  # CLILoopsMixin
        if isinstance(user_input, ProcessNotificationBatch):
            rendered = user_input.render(process_registry)
            event = user_input.notifications[0][0]
            if rendered and len(user_input.notifications) == 1 and event.get("input_wait"):
                user_input = _watch_notice(event, rendered)
            else:
                user_input = rendered and TimelineNotification(
                    rendered, user_input.display_text(process_registry), PROCESS_COMPLETE_DISPLAY_KIND)
        # Voice-transcribed messages arrive wrapped in a sentinel so only genuine STT output gets the voice
        # prefix (#65827).
        is_voice_input = isinstance(user_input, _VoiceInputMessage)
        if is_voice_input:
            user_input = user_input.text
        is_seeded_query = isinstance(user_input, _SeededQueryMessage)
        if is_seeded_query:
            from hermes_cli.gateway_tools_notify import arm_adopted
            arm_adopted(self, user_input)
            user_input = (user_input.text, user_input.images) if user_input.images else user_input.text
        return user_input, is_voice_input, is_seeded_query

