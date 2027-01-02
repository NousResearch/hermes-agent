"""Session activity shared by platform adapters, independent of transport."""


def supports_automation_typing(adapter: object) -> bool:
    """Only an explicit opt-in permits typing without inbound processing hooks."""
    return getattr(adapter, "supports_automation_typing", False) is True


class SessionActivityMixin:
    # Some adapters need inbound processing hooks to retire their typing cards.
    supports_automation_typing: bool = False

    def has_background_work(self, session_key: str) -> bool:
        """Whether this canonical session key owns live completion-producing work.

        Read in-memory state only: no process probing or profile/config lookup.
        Foreground turns and silent servers are not included. This query does
        not transfer ownership or interrupt work.
        """
        if not session_key:
            return False
        from agent.subagents.background import has_live_for_session
        from terminal_backends.process_registry import process_registry

        return (has_live_for_session(session_key=session_key)
                or process_registry.has_completion_work_for_session(session_key))
