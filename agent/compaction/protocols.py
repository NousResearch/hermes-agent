"""Narrow, typed role contracts compaction reads off the objects it is handed.

Compaction runs against three hosts it does not own: the agent driving the turn (``PreflightHost``), the
legacy session store bound beside the compressor (``CompactionStoreHost``) and the surfaces that show
progress to the user (``DisplayHost``). Each role is the union of single-capability protocols, so a call
site checks for exactly the one capability it uses, a partial host keeps every capability it does have,
and ty checks the call that follows the check.

Store capabilities are method-only and are judged on the class (``class_provides``), never the instance:
the old ``getattr(type(session_db), name, None)`` probes ignored instance attributes, and a test double's
auto-created attributes still do not count. Agent capabilities are judged on the instance with
``isinstance``, as the ``getattr(agent, name, None)`` probes they replace were.

Importing this module loads only the standard library, so a process that outlived ``hermes update`` can
import it beside any older copy of the modules that use it.
"""

from __future__ import annotations

from typing import Any, Optional, Protocol, TypeGuard, TypeVar, runtime_checkable

__all__ = [
    "ActivitySink",
    "CompactionStoreHost",
    "CompressionTipReader",
    "ConversationLoader",
    "CooldownClearer",
    "CooldownRecorder",
    "CooldownRowReader",
    "CooldownRowRestorer",
    "DisplayHost",
    "LockHolderReader",
    "MessageRoleReader",
    "OrphanReopener",
    "PreflightHost",
    "RewrittenRowReader",
    "SessionBound",
    "SessionRowReader",
    "StatusSink",
    "WarningSink",
    "class_provides",
]

_Role = TypeVar("_Role")


def class_provides(obj: object, role: type[_Role]) -> TypeGuard[_Role]:
    """Whether the class of ``obj`` implements the method-only ``role`` (instance attributes do not count)."""
    return issubclass(type(obj), role)


# --- CompactionStoreHost: the legacy session store, read where no writer interface is bound ----------------


@runtime_checkable
class CooldownRowReader(Protocol):
    def get_compression_failure_cooldown_row(self, session_id: str) -> dict[str, Any]: ...


@runtime_checkable
class CooldownRowRestorer(Protocol):
    def restore_compression_failure_cooldown_row(self, session_id: str, snapshot: dict[str, Any]) -> None: ...


@runtime_checkable
class CooldownRecorder(Protocol):
    def record_compression_failure_cooldown(
        self, session_id: str, cooldown_until: float, error: Optional[str]
    ) -> None: ...


@runtime_checkable
class CooldownClearer(Protocol):
    def clear_compression_failure_cooldown(self, session_id: str) -> None: ...


@runtime_checkable
class SessionRowReader(Protocol):
    def get_session(self, session_id: str) -> Optional[dict[str, Any]]: ...


@runtime_checkable
class OrphanReopener(Protocol):
    def reopen_orphaned_compression_session(self, session_id: str) -> bool: ...


@runtime_checkable
class CompressionTipReader(Protocol):
    def get_compression_tip(self, session_id: str) -> Optional[str]: ...


@runtime_checkable
class ConversationLoader(Protocol):
    def get_messages_as_conversation(self, session_id: str) -> list[dict[str, Any]]: ...


@runtime_checkable
class LockHolderReader(Protocol):
    def get_compression_lock_holder(self, session_id: str) -> Optional[str]: ...


@runtime_checkable
class MessageRoleReader(Protocol):
    def get_message_role(self, session_id: str, message_id: int) -> Optional[str]: ...


@runtime_checkable
class RewrittenRowReader(Protocol):
    def rewritten_held_row_ids(self, session_id: str, messages: list[dict[str, Any]]) -> Any: ...


@runtime_checkable
class CompactionStoreHost(
    CooldownRowReader, CooldownRowRestorer, CooldownRecorder, CooldownClearer, SessionRowReader, OrphanReopener,
    CompressionTipReader, ConversationLoader, LockHolderReader, MessageRoleReader, RewrittenRowReader, Protocol,
):
    """Every session-store call compaction persistence makes when no writer interface is bound."""


# --- DisplayHost: what compaction reports to the user while it runs ------------------------------------------


@runtime_checkable
class ActivitySink(Protocol):
    def _touch_activity(self, desc: str, **kwargs: Any) -> None: ...


@runtime_checkable
class WarningSink(Protocol):
    def _emit_warning(self, message: str) -> None: ...


@runtime_checkable
class StatusSink(Protocol):
    def _emit_status(self, message: str) -> None: ...


@runtime_checkable
class DisplayHost(ActivitySink, WarningSink, StatusSink, Protocol):
    """Activity stamps, warnings and status lines compaction emits through the agent."""


# --- PreflightHost: the agent a turn's compaction preflight and recovery read --------------------------------


@runtime_checkable
class SessionBound(Protocol):
    session_id: str
    _session_db: Any


@runtime_checkable
class PreflightHost(SessionBound, Protocol):
    """The route and budget a turn's preflight sizes compaction against."""

    model: str
    provider: str
    platform: Optional[str]
    context_compressor: Any
