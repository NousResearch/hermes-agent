"""`Services.sessions` and `SessionService` chat I/O: the `ctx.sessions` host facade and its SDK adapters.

Every `HostSessions` method answers plain data, so a hosted plugin reaches it by method call. Reads and deletes open
the plugin's own profile store; chat operations read the session bound in the calling context.
"""

import hmac
import json
import secrets
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from pathlib import Path
from typing import TYPE_CHECKING

from .adapters import _ensure_active, _rebuilt

if TYPE_CHECKING:
    from cron.execution_identity import CronExecution
    from persistence_assembly import Persistence, ProfileScope

    from hermes_cli.plugins_context import PluginContext
    from hermes_sdk.services import (
        Choice,
        PostedMessage,
        SessionHit,
        SessionInfo,
        SessionMessage,
        SessionOrigin,
        SessionService,
        SessionUsage,
    )
    from .activation import Registrar

JsonRecord = dict[str, object]

_MAX_ROWS = 100


def _window(limit: int, name: str = "limit") -> int:
    if type(limit) is not int or not 1 <= limit <= _MAX_ROWS:
        raise ValueError(f"{name} must be an integer between 1 and {_MAX_ROWS}")
    return limit


def _text(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[object] = content
        return "\n".join(
            str(part["text"]) for part in parts if isinstance(part, dict) and part.get("type") == "text" and "text" in part
        )
    return ""


class HostSessions:
    """Session reads, deletion and chat I/O bound to one plugin in its owning profile."""

    def __init__(self, ctx: "PluginContext", home: Callable[[], Path]) -> None:
        self._ctx = ctx
        self._home = home
        self._receipt_key = secrets.token_bytes(32)

    def _scope(self) -> "ProfileScope | None":
        from persistence_assembly import profile_scope, store_exists

        scope = profile_scope(home=self._home())
        return scope if store_exists(scope) else None

    def _reader(self, scope: "ProfileScope") -> AbstractContextManager["Persistence"]:
        from persistence_assembly import open_persistence_reader

        return open_persistence_reader(scope.profile_dir)

    def list_sessions(self, limit: int = 20, offset: int = 0) -> list[JsonRecord]:
        from persistence.conversation.sessions import (
            INTERNAL_LISTING_SOURCES,
            SessionOrder,
            SessionQuery,
            SessionWindow,
        )

        _window(limit)
        if type(offset) is not int or offset < 0:
            raise ValueError("offset must be a non-negative integer")
        scope = self._scope()
        if scope is None:
            return []
        query = SessionQuery(exclude_sources=INTERNAL_LISTING_SOURCES, order=SessionOrder.LAST_ACTIVE)
        with self._reader(scope) as reader:
            entries = [
                entry
                for entry in reader.sessions.list_sessions(
                    query, SessionWindow(limit, offset), compact_rows=True, include_preview=False
                )
                if reader.sessions.owns_session(entry.session.session_id)
            ]
        return [
            {
                "session_id": str(entry.session.session_id),
                "source": entry.session.source,
                "title": entry.session.title,
                "model": entry.session.model,
                "started_at": entry.session.started_at,
                "last_active": entry.last_active,
                "message_count": entry.session.message_count,
            }
            for entry in entries
        ]

    def transcript(self, session_id: str, limit: int | None = None) -> list[JsonRecord]:
        from persistence.conversation.messages import TranscriptRead, TranscriptView
        from persistence.core.identity import SessionId

        if limit is not None:
            _window(limit)
        scope = self._scope()
        if scope is None:
            return []
        request = TranscriptRead(view=TranscriptView.DISPLAY, limit=limit, latest=limit is not None)
        with self._reader(scope) as reader:
            if not reader.sessions.owns_session(SessionId(session_id)):
                return []
            rows = reader.messages.read_transcript(SessionId(session_id), request)
        return [
            {"role": row.role, "text": _text(row.content), "timestamp": row.timestamp, "tool_name": row.tool_name}
            for row in rows
        ]

    def usage(self, session_id: str) -> JsonRecord | None:
        from persistence.core.identity import SessionId

        scope = self._scope()
        if scope is None:
            return None
        with self._reader(scope) as reader:
            if not reader.sessions.owns_session(SessionId(session_id)):
                return None
            record = reader.sessions.get(SessionId(session_id))
        if record is None:
            return None
        cost = record.actual_cost_usd if record.actual_cost_usd is not None else record.estimated_cost_usd
        return {
            "session_id": str(record.session_id),
            "model": record.model,
            "api_calls": record.api_call_count,
            "input_tokens": record.input_tokens,
            "output_tokens": record.output_tokens,
            "cache_read_tokens": record.cache_read_tokens,
            "cache_write_tokens": record.cache_write_tokens,
            "reasoning_tokens": record.reasoning_tokens,
            "cost_usd": cost,
        }

    def search(self, query: str, limit: int = 20) -> list[JsonRecord]:
        from persistence.conversation.sessions import INTERNAL_LISTING_SOURCES

        _window(limit)
        scope = self._scope()
        if scope is None or not query.strip():
            return []
        with self._reader(scope) as reader:
            found = reader.search.search_messages(
                query,
                exclude_sources=INTERNAL_LISTING_SOURCES,
                limit=limit,
                fields=("session_id", "role", "snippet", "timestamp"),
            )
            owned = {sid for sid in {hit.session_id for hit in found} if sid and reader.sessions.owns_session(sid)}
            hits = [hit for hit in found if hit.session_id in owned]
        return [
            {
                "session_id": str(hit.session_id),
                "role": hit.role or "",
                "snippet": hit.snippet or "",
                "timestamp": hit.timestamp,
            }
            for hit in hits
        ]

    def delete(self, session_id: str) -> list[str]:
        from gateway.session_ingress_media import native_inputs_root
        from persistence import SessionWriteGuarded
        from persistence.core.identity import SessionId
        from persistence_assembly import open_persistence
        from session_retention import after_sessions_removed

        from hermes_cli.plugins_loader import _plugin_home_scope

        scope = self._scope()
        if scope is None:
            return []
        target = SessionId(session_id)
        with _plugin_home_scope(scope.profile_dir):
            store = open_persistence(scope)
            try:
                if not store.sessions.owns_session(target):
                    return []
                try:
                    removed = store.sessions.delete(
                        target, refuse_guarded=True, media_root=str(native_inputs_root())
                    )
                except SessionWriteGuarded as guarded:
                    raise PermissionError(
                        f"Session {session_id} is in use by a running turn or compression"
                    ) from guarded
                after_sessions_removed(
                    store,
                    scope.profile_dir,
                    removed,
                    reason="delete",
                    primary=session_id,
                    sessions_dir=scope.profile_dir / "sessions",
                )
            finally:
                store.close()
        return [str(removed_id) for removed_id in removed]

    def identity(self) -> JsonRecord:
        from gateway.session_context import NON_MESSAGING_SESSION_SURFACES, bound_session_env, bound_session_key

        platform = bound_session_env("HERMES_SESSION_PLATFORM")
        chat_id = bound_session_env("HERMES_SESSION_CHAT_ID")
        origin: JsonRecord | None = None
        if chat_id and platform.strip().lower() not in NON_MESSAGING_SESSION_SURFACES:
            origin = {
                "platform": platform,
                "chat_id": chat_id,
                "chat_type": bound_session_env("HERMES_SESSION_CHAT_TYPE"),
                "thread_id": bound_session_env("HERMES_SESSION_THREAD_ID"),
                "user_id": bound_session_env("HERMES_SESSION_USER_ID"),
                "user_name": bound_session_env("HERMES_SESSION_USER_NAME"),
            }
        return {"key": bound_session_key(), "origin": origin}

    def _receipt(self, message_id: str) -> str:
        """Bind editing to this activation, conversation and message without retaining handles."""
        from gateway.session_context import bound_session_env, bound_session_key

        address = [bound_session_key(), bound_session_env("HERMES_SESSION_PLATFORM"),
                   bound_session_env("HERMES_SESSION_CHAT_ID"), bound_session_env("HERMES_SESSION_THREAD_ID")]
        return hmac.digest(self._receipt_key, json.dumps([address, message_id]).encode(), "sha256").hex()

    def _posted(self, ok: bool, message_id: object, error: object) -> JsonRecord:
        receipt = self._receipt(str(message_id)) if ok and message_id is not None else ""
        return {"ok": ok, "message_id": message_id, "error": error, "receipt": receipt}

    def post(self, text: str) -> JsonRecord:
        handle = self._ctx.post_message(str(text))
        return self._posted(handle.ok, handle.message_id, handle.error)

    def edit(self, message_id: str, text: str, receipt: str) -> JsonRecord:
        from hermes_cli.plugin_messages import edit_bound

        if not hmac.compare_digest(self._receipt(message_id), receipt):
            return self._posted(False, None, "not_owned")
        result = edit_bound(self._ctx, message_id, str(text))
        return self._posted(bool(result.get("ok")), result.get("message_id"), result.get("error"))

    def ask(self, question: str, choices: Sequence[Mapping[str, str]]) -> str | None:
        return self._ctx.ask_choice(str(question), [dict(choice) for choice in choices])

    def inject(self, text: str) -> bool:
        from gateway.session_context import bound_session_key

        return self._ctx.inject_message(str(text), session_key=bound_session_key() or None)


class _Sessions:
    def __init__(self, ctx: "Registrar", check: Callable[[], None]) -> None:
        self._ctx = ctx
        self._check = check

    def list(self, *, limit: int = 20, offset: int = 0) -> "tuple[SessionInfo, ...]":
        from hermes_sdk.services import SessionInfo

        self._check()
        rows = self._ctx.sessions.list_sessions(limit, offset)
        return tuple(_rebuilt(SessionInfo, row) for row in rows)

    def transcript(
        self, session_id: str, *, limit: int | None = None
    ) -> "tuple[SessionMessage, ...]":
        from hermes_sdk.services import SessionMessage

        self._check()
        rows = self._ctx.sessions.transcript(session_id, limit)
        return tuple(_rebuilt(SessionMessage, row) for row in rows)

    def usage(self, session_id: str) -> "SessionUsage | None":
        from hermes_sdk.services import SessionUsage

        self._check()
        row = self._ctx.sessions.usage(session_id)
        return None if row is None else _rebuilt(SessionUsage, row)

    def search(self, query: str, *, limit: int = 20) -> "tuple[SessionHit, ...]":
        from hermes_sdk.services import SessionHit

        self._check()
        rows = self._ctx.sessions.search(query, limit)
        return tuple(_rebuilt(SessionHit, row) for row in rows)

    def delete(self, session_id: str) -> tuple[str, ...]:
        self._check()
        return tuple(str(removed) for removed in self._ctx.sessions.delete(session_id))


def bind_session(
    ctx: "Registrar",
    session_id: str,
    cwd: Callable[[], str],
    surface: Callable[[], str],
    cron: "Callable[[], CronExecution | None]",
    *,
    is_disposed: Callable[[], bool] | None = None,
) -> "SessionService":
    """The session a call serves. Chat operations run on the host in the calling context."""
    from hermes_sdk.services import PostedMessage, SessionOrigin, SessionService

    check = _ensure_active(is_disposed)

    def identity() -> "tuple[str, SessionOrigin | None]":
        check()
        answer = ctx.sessions.identity()
        origin = answer.get("origin")
        return str(answer.get("key") or ""), None if origin is None else _rebuilt(SessionOrigin, origin)

    def posted(answer: Mapping[str, object]) -> "PostedMessage":
        message_id = answer.get("message_id")
        error = answer.get("error")

        def edit(mid: str, text: str) -> "PostedMessage":
            check()
            return posted(ctx.sessions.edit(mid, text, str(answer.get("receipt", ""))))

        return PostedMessage(
            bool(answer.get("ok")),
            None if message_id is None else str(message_id),
            None if error is None else str(error),
            edit,
        )

    def post(text: str) -> "PostedMessage":
        check()
        return posted(ctx.sessions.post(text))

    def ask(question: str, choices: "Sequence[Choice]") -> str | None:
        check()
        offered = [
            {"value": c.value, "label": c.label, "description": c.description}
            for c in choices
        ]
        answer = ctx.sessions.ask(question, offered)
        return None if answer is None else str(answer)

    def inject(text: str) -> bool:
        check()
        return bool(ctx.sessions.inject(text))

    return SessionService(session_id, cwd, surface, cron, identity, post, ask, inject)
