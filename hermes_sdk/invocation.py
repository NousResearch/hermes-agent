"""Values supplied by Hermes, never by the model."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from .services import Choice, Services, SessionService


@dataclass(frozen=True, slots=True, kw_only=True)
class _Invocation:
    _services: Services | None = field(default=None, repr=False)
    _session: SessionService | None = field(default=None, repr=False)

    @property
    def services(self) -> Services:
        """The serving profile's services. Raises `RuntimeError` when none are bound."""
        if self._services is None:
            raise RuntimeError("No profile services bound to this invocation")
        return self._services

    @property
    def session(self) -> SessionService:
        """The chat behind this call. Raises `RuntimeError` when there is none."""
        if self._session is None:
            raise RuntimeError("No session bound to this invocation")
        return self._session


@dataclass(frozen=True, slots=True)
class ToolCall(_Invocation):
    """The calling chat and its optional task. A task can change within one chat.

    Outside a chat the session ID is empty. Without a task, `task_id` is `None`.
    `conversation_id` stays the same when compression moves a chat to a new session ID.
    `user_task` is the user's request the agent is working on. Each is `None` when the caller gave none.
    """

    session_id: str
    task_id: str | None = None
    conversation_id: str | None = field(default=None, kw_only=True)
    user_task: str | None = field(default=None, kw_only=True)
    _interrupted: Callable[[], bool] = field(default=bool, repr=False, kw_only=True)

    @property
    def interrupted(self) -> bool:
        """Whether the caller has requested this tool to stop."""
        return self._interrupted()


@dataclass(frozen=True, slots=True)
class HookContext(_Invocation):
    """Identity of the plugin receiving the event."""

    plugin_id: str


@dataclass(frozen=True, slots=True)
class CommandContext(_Invocation):
    """The surface and session that submitted a slash command."""

    session_id: str
    session_key: str
    platform: str
    source: str

    def ask_choice(self, title: str, choices: Sequence[Choice]) -> str | None:
        """Ask the person who typed the command to pick one choice and return its value.

        Returns `None` when they cancel or this surface cannot ask; then reply with how to choose
        by typing the command's arguments. Call it from a synchronous handler.
        """
        return self.session.ask(title, choices)
