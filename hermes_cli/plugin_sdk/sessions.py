"""`Services.sessions` and `SessionService` chat I/O: the `ctx.sessions` host facade and its SDK adapters.

Every `HostSessions` method answers plain data, so a hosted plugin reaches it by method call. Reads and deletes open
the plugin's own profile store; chat operations read the session bound in the calling context.
"""

import hmac
import json
import logging
import secrets
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

from .adapters import _ensure_active, _names, _rebuilt, _sdk_error

if TYPE_CHECKING:
    from cron.execution_identity import CronExecution
    from persistence.conversation.messages import TranscriptRow, TranscriptView as StoredView
    from persistence.conversation.sessions import SessionListEntry, SessionRecord
    from persistence.core.identity import SessionId
    from persistence_assembly import Persistence, ProfileScope

    from hermes_cli.plugins_context import PluginContext
    from hermes_sdk.services import (
        Choice,
        ClientInfo,
        ClientPresence,
        OriginalMessage,
        PostedMessage,
        SessionHit,
        SessionInfo,
        SessionMessage,
        SessionOrigin,
        SessionService,
        SessionUsage,
        TranscriptView,
    )
    from .activation import Registrar

logger = logging.getLogger("hermes_cli.plugins")

JsonRecord = dict[str, object]

_MAX_ROWS = 100
_SCAN_PAGE = 20  # rows read back at a time while looking for a shown message
_ACTIVE_CLIENTS_RULE = ("gateway-wide client presence is available only to plugins bundled with Hermes or "
                        "installed from the Hermes plugin catalog at tier verified or official")


def _window(limit: int, name: str = "limit") -> int:
    if type(limit) is not int or not 1 <= limit <= _MAX_ROWS:
        raise ValueError(f"{name} must be an integer between 1 and {_MAX_ROWS}")
    return limit


def _skip(offset: int) -> int:
    if type(offset) is not int or offset < 0:
        raise ValueError("offset must be a non-negative integer")
    return offset


def _view(view: str) -> "StoredView":
    from persistence.conversation.messages import TranscriptView

    if view not in ("display", "active"):
        raise ValueError("view must be 'display' or 'active'")
    return TranscriptView(view)


def _info(record: "SessionRecord", last_active: float | None, preview: str | None = None) -> JsonRecord:
    return {
        "session_id": str(record.session_id),
        "source": record.source,
        "title": record.title,
        "model": record.model,
        "started_at": record.started_at,
        "last_active": last_active,
        "message_count": record.message_count,
        "tool_call_count": record.tool_call_count or 0,
        "transcript_revision": record.transcript_revision or 0,
        "parent_session_id": str(record.parent_session_id) if record.parent_session_id else None,
        "ended_at": record.ended_at,
        "preview": preview,
    }


def _listed(reader: "Persistence", entry: "SessionListEntry", include_preview: bool) -> JsonRecord:
    """A compressed conversation is listed under its newest session but keeps its first one's parent, which
    the sidebar nests by. The plugin gets the newest session's own parent, as `get` answers."""
    row = _info(entry.session, entry.last_active, entry.preview if include_preview else None)
    if entry.lineage_root_id is not None and (tip := reader.sessions.list_row(entry.session.session_id)):
        row["parent_session_id"] = str(tip.parent_session_id) if tip.parent_session_id else None
    return row


def _message(row: "TranscriptRow") -> JsonRecord:
    return {
        "role": row.role,
        "text": _text(row.content),
        "timestamp": row.timestamp,
        "tool_name": row.tool_name,
        "message_uid": row.message_uid,
        "compressed_summary": row.compressed_summary,
        "message_id": str(int(row.id)),
    }


def _original(row: "TranscriptRow") -> JsonRecord:
    # Only fields needed to verify a citation. Never expose the whole storage record.
    return {
        "message_uid": row.message_uid,
        "role": row.role,
        "content": row.content,
        "api_content": row.api_content,
        "tool_calls": row.tool_calls,
        "tool_call_id": row.tool_call_id,
        "tool_name": row.tool_name,
        "effect_disposition": row.effect_disposition,
    }


def _shown(row: "TranscriptRow") -> JsonRecord | None:
    """The message as a chat shows it, or `None` for a row it does not: the same rules, in the same order, as
    the gateway's history projection. A summary is unwrapped first, since one marked hidden can hold a question."""
    from session_rules.turns import (
        STEER_DISPLAY_KIND,
        describe_skill_invocation,
        project_compaction_message_for_display,
        steer_display_text,
        withheld_prompt_text,
    )

    shown = project_compaction_message_for_display(row.as_wire_row())
    if shown is None or row.role == "session_meta" or shown.get("display_kind") == "hidden":
        return None
    content = shown.get("content")
    text = _text(content)
    if row.role == "user":
        if text.lstrip().startswith("[System:"):  # reserved for notices to the model
            return None
        steer = steer_display_text(shown) if shown.get("display_kind") == STEER_DISPLAY_KIND else None
        text = steer or withheld_prompt_text(shown) or text
        text = describe_skill_invocation(text, separator=" ") or text  # "/work fix it", not the skill's body
    media = isinstance(content, list) and any(isinstance(part, dict) and part.get("type") != "text" for part in content)
    if not text.strip() and not media and row.role != "tool":
        return None
    return {**_message(row), "text": text}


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
        from persistence.core.errors import StoreUnavailable
        from persistence_assembly import profile_scope, store_exists, store_location

        home = self._home()
        with self._store_errors():
            try:
                scope = profile_scope(home=home)
                if store_exists(scope):
                    return scope
                # Since Python 3.14 an unreadable folder also reads as "no store": only a missing file is one.
                store = store_location(scope)
                if store is None:
                    return None
                store.stat()
                return scope
            except FileNotFoundError:
                return None
            except OSError as error:
                raise StoreUnavailable(str(error)) from error

    @contextmanager
    def _store_errors(self) -> Iterator[None]:
        """A failing store reaches the plugin as one SDK error, without the path or schema it names."""
        from hermes_sdk.services import SessionStoreError
        from persistence.core.errors import AuthorityRefusal, PersistenceError

        try:
            yield
        except AuthorityRefusal:  # a refused delete, already a ValueError callers handle
            raise
        except PersistenceError as error:
            logger.warning("Plugin %s: the session store failed: %s", self._ctx.plugin_id, error)
            raise SessionStoreError("The profile's session store is unavailable") from None

    @contextmanager
    def _reader(self, scope: "ProfileScope") -> Iterator["Persistence"]:
        from persistence_assembly import open_persistence_reader

        with self._store_errors(), open_persistence_reader(scope.profile_dir) as reader:
            yield reader

    def get(self, session_id: str) -> JsonRecord | None:
        from persistence.core.identity import SessionId

        scope = self._scope()
        if scope is None:
            return None
        target = SessionId(session_id)
        with self._reader(scope) as reader:
            record = reader.sessions.get(target) if reader.sessions.owns_session(target) else None
            return None if record is None else _info(record, reader.sessions.last_active(target))

    def lineage(self, session_id: str) -> list[str]:
        from persistence.core.identity import SessionId

        scope = self._scope()
        if scope is None:
            return []
        target = SessionId(session_id)
        with self._reader(scope) as reader:
            if not reader.sessions.owns_session(target):
                return []
            return [str(sid) for sid in reader.lineage.rotation_lineage(target) if reader.sessions.owns_session(sid)]

    def list_sessions(
        self,
        limit: int = 20,
        offset: int = 0,
        sources: Sequence[str] | None = None,
        exclude_sources: Sequence[str] = (),
        include_archived: bool = False,
        include_hidden: bool = False,
        include_internal: bool = False,
        include_preview: bool = False,
    ) -> list[JsonRecord]:
        from persistence.conversation.sessions import (
            INTERNAL_LISTING_SOURCES,
            SessionOrder,
            SessionQuery,
            SessionWindow,
        )

        _window(limit)
        _skip(offset)
        scope = self._scope()
        if scope is None or (sources is not None and not sources):  # the store reads an empty filter as none
            return []
        query = SessionQuery(
            sources=None if sources is None else tuple(sources),
            exclude_sources=(*(() if include_internal else INTERNAL_LISTING_SOURCES), *exclude_sources),
            order=SessionOrder.LAST_ACTIVE,
            include_archived=include_archived,
            include_hidden=include_hidden,
        )
        with self._reader(scope) as reader:
            return [
                _listed(reader, entry, include_preview)
                for entry in reader.sessions.list_sessions(
                    query, SessionWindow(limit, offset), compact_rows=True, include_preview=include_preview
                )
                if reader.sessions.owns_session(entry.session.session_id)
            ]

    def transcript(
        self, session_id: str, limit: int | None = None, offset: int = 0, view: str = "display"
    ) -> list[JsonRecord]:
        from persistence.conversation.messages import TranscriptRead
        from persistence.core.identity import SessionId

        if limit is not None:
            _window(limit)
        newest = _skip(offset) > 0 or limit is not None
        request = TranscriptRead(view=_view(view), limit=limit, offset=offset, latest=newest)
        scope = self._scope()
        if scope is None:
            return []
        with self._reader(scope) as reader:
            if not reader.sessions.owns_session(SessionId(session_id)):
                return []
            return [_message(row) for row in reader.messages.read_transcript(SessionId(session_id), request)]

    def original_messages(self, session_id: str, message_uids: Sequence[str]) -> list[JsonRecord]:
        from persistence.core.identity import SessionId

        if isinstance(message_uids, str) or not isinstance(message_uids, Sequence) or not 1 <= len(message_uids) <= _MAX_ROWS:
            raise ValueError(f"message_uids must contain 1 to {_MAX_ROWS} distinct UIDs")
        if (any(not isinstance(uid, str) or not uid.strip() for uid in message_uids)
                or len(set(message_uids)) != len(message_uids)):
            raise ValueError("message_uids must be distinct nonempty strings")
        scope = self._scope()
        if scope is None:
            return []
        target = SessionId(session_id)
        with self._reader(scope) as reader, reader.messages.read_snapshot() as consistent:
            if not reader.sessions.owns_session(target):
                return []
            segments = reader.lineage.resume_lineage_ids(target)
            if not all(reader.sessions.owns_session(sid) for sid in segments if sid != target):
                return []
            found = reader.messages.read_originals(segments, message_uids)
            if not consistent() or any(uid not in found for uid in message_uids):
                return []
            return [_original(found[uid]) for uid in message_uids]

    def last_messages(self, session_ids: Sequence[str], roles: Sequence[str] | None = None) -> dict[str, JsonRecord]:
        from persistence.core.identity import SessionId

        wanted = dict.fromkeys(session_ids)
        if len(wanted) > _MAX_ROWS:
            raise ValueError(f"session_ids must name at most {_MAX_ROWS} sessions")
        scope = self._scope()
        if scope is None or not wanted or (roles is not None and not roles):
            return {}
        found: dict[str, JsonRecord] = {}
        with self._reader(scope) as reader:
            for session_id in wanted:
                target = SessionId(session_id)
                message = self._last_shown(reader, target, roles) if reader.sessions.owns_session(target) else None
                if message is not None:
                    found[session_id] = message
        return found

    @classmethod
    def _last_shown(cls, reader: "Persistence", session_id: "SessionId", roles: Sequence[str] | None) -> JsonRecord | None:
        """A freshly compressed session can hold nothing but its summary: its earlier segments answer then."""
        found = cls._newest(reader, session_id, roles)
        if found is not None:
            return found
        segments = reader.lineage.resume_lineage_ids(session_id)
        if len(segments) < 2 or not all(reader.sessions.owns_session(segment) for segment in segments):
            return None
        return cls._newest(reader, session_id, roles, include_lineage=True)

    @staticmethod
    def _newest(
        reader: "Persistence", session_id: "SessionId", roles: Sequence[str] | None, *, include_lineage: bool = False
    ) -> JsonRecord | None:
        from persistence.conversation.messages import TranscriptRead, TranscriptView

        # Tool output is most of a long transcript's bytes: the store cuts it when no tool row can be the answer.
        cut = None if roles is None or "tool" in roles else 1
        cursor, limit = None, 1 if roles is None else _SCAN_PAGE  # any role: the newest row is usually the answer
        while True:
            page = reader.messages.read_transcript_page(session_id, TranscriptRead(
                view=TranscriptView.DISPLAY, limit=limit, latest=True, before_cursor=cursor,
                include_lineage=include_lineage, tool_preview_chars=cut,
            ))
            for row in reversed(page.rows):
                if (roles is None or row.role in roles) and (message := _shown(row)) is not None:
                    return message
            if page.next_cursor is None:
                return None
            cursor, limit = page.next_cursor, _SCAN_PAGE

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
        with _plugin_home_scope(scope.profile_dir), self._store_errors():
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

    def record_delivery(
        self, text: str, title: str | None = None, scheduled: bool = False, platform: str | None = None
    ) -> JsonRecord:
        from .delivery_record import record

        return record(self._ctx, self._home(), text, title, scheduled, platform)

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
        return {"key": bound_session_key(), "origin": origin, "platform": platform}

    def kanban_task(self) -> str | None:
        """Read here because a plugin host process does not carry the worker's own environment."""
        from agent.delegation_context import owned_kanban_task

        return owned_kanban_task() or None

    def active_clients(self) -> list[JsonRecord]:
        """Gateway-wide presence spans profiles, so it needs a reviewed install and names no client or connection."""
        from hermes_cli.plugins_cmd_catalog import login_backend_provenance_error
        from hermes_cli.plugins_loader import _plugin_home_scope

        with _plugin_home_scope(self._home()):  # the install record of the profile owning the plugin
            refusal = login_backend_provenance_error(self._ctx.manifest, rule=_ACTIVE_CLIENTS_RULE)
        if refusal:
            raise PermissionError(refusal)
        fields = ("kind", "idle_seconds", "basis", "can_alert")
        return [{field: client[field] for field in fields} for client in self._ctx.active_clients()]

    def cli_prefix(self) -> str:
        from hermes_cli.plugins_loader import _plugin_home_scope
        from hermes_constants import profile_cli_selector

        with _plugin_home_scope(self._home()):
            return f"hermes {profile_cli_selector()}".rstrip()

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


def _store_error() -> AbstractContextManager[None]:
    from hermes_sdk.services import SessionStoreError

    return _sdk_error(SessionStoreError)


class _Sessions:
    def __init__(self, ctx: "Registrar", check: Callable[[], None]) -> None:
        self._ctx = ctx
        self._check = check

    def get(self, session_id: str) -> "SessionInfo | None":
        from hermes_sdk.services import SessionInfo

        self._check()
        with _store_error():
            row = self._ctx.sessions.get(session_id)
        return None if row is None else _rebuilt(SessionInfo, row)

    def lineage(self, session_id: str) -> tuple[str, ...]:
        self._check()
        with _store_error():
            return tuple(self._ctx.sessions.lineage(session_id))

    def list(
        self,
        *,
        limit: int = 20,
        offset: int = 0,
        sources: Sequence[str] | None = None,
        exclude_sources: Sequence[str] | None = None,
        include_archived: bool = False,
        include_hidden: bool = False,
        include_internal: bool = False,
        include_preview: bool = False,
    ) -> "tuple[SessionInfo, ...]":
        from hermes_sdk.services import SessionInfo

        self._check()
        with _store_error():
            rows = self._ctx.sessions.list_sessions(
                limit, offset,
                sources=None if sources is None else _names(sources), exclude_sources=_names(exclude_sources or ()),
                include_archived=include_archived, include_hidden=include_hidden,
                include_internal=include_internal, include_preview=include_preview,
            )
        return tuple(_rebuilt(SessionInfo, row) for row in rows)

    def transcript(
        self, session_id: str, *, limit: int | None = None, offset: int = 0, view: "TranscriptView" = "display"
    ) -> "tuple[SessionMessage, ...]":
        from hermes_sdk.services import SessionMessage

        self._check()
        with _store_error():
            rows = self._ctx.sessions.transcript(session_id, limit, offset=offset, view=view)
        return tuple(_rebuilt(SessionMessage, row) for row in rows)

    def original_messages(self, session_id: str, message_uids: Sequence[str]) -> "tuple[OriginalMessage, ...]":
        from hermes_sdk.services import OriginalMessage

        self._check()
        with _store_error():
            rows = self._ctx.sessions.original_messages(session_id, message_uids)
        return tuple(_rebuilt(OriginalMessage, row) for row in rows)

    def last_messages(
        self, session_ids: Sequence[str], *, roles: Sequence[str] | None = None
    ) -> "dict[str, SessionMessage]":
        from hermes_sdk.services import SessionMessage

        self._check()
        with _store_error():
            rows = self._ctx.sessions.last_messages(_names(session_ids), None if roles is None else _names(roles))
        return {session_id: _rebuilt(SessionMessage, row) for session_id, row in rows.items()}

    def usage(self, session_id: str) -> "SessionUsage | None":
        from hermes_sdk.services import SessionUsage

        self._check()
        with _store_error():
            row = self._ctx.sessions.usage(session_id)
        return None if row is None else _rebuilt(SessionUsage, row)

    def search(self, query: str, *, limit: int = 20) -> "tuple[SessionHit, ...]":
        from hermes_sdk.services import SessionHit

        self._check()
        with _store_error():
            rows = self._ctx.sessions.search(query, limit)
        return tuple(_rebuilt(SessionHit, row) for row in rows)

    def delete(self, session_id: str) -> tuple[str, ...]:
        self._check()
        with _store_error():
            return tuple(str(removed) for removed in self._ctx.sessions.delete(session_id))

    def record_delivery(
        self, text: str, *, title: str | None = None, scheduled: bool = False, platform: str | None = None
    ) -> "SessionInfo":
        from hermes_sdk.services import SessionInfo

        self._check()
        with _store_error():
            return _rebuilt(SessionInfo, self._ctx.sessions.record_delivery(text, title, scheduled, platform))


class _HostFacts:
    """The running call's facts, each read by Hermes in the calling context."""

    def __init__(self, ctx: "Registrar", check: Callable[[], None]) -> None:
        self._ctx = ctx
        self._check = check

    def source(self) -> str:
        self._check()
        return self._ctx.session_source()

    def platform(self) -> str:
        self._check()
        return str(self._ctx.sessions.identity().get("platform") or "")

    def fork_origin(self) -> str:
        self._check()
        return self._ctx.fork_origin()

    def turn_origin(self) -> str | None:
        self._check()
        return self._ctx.turn_origin()

    def turn_client(self) -> "ClientInfo | None":
        from hermes_sdk.services import ClientInfo

        self._check()
        client = self._ctx.turn_client()
        return None if client is None else _rebuilt(ClientInfo, client)

    def viewers(self) -> "tuple[ClientPresence, ...]":
        from hermes_sdk.services import ClientPresence

        self._check()
        return tuple(_rebuilt(ClientPresence, viewer) for viewer in self._ctx.session_viewers())

    def active_clients(self) -> "tuple[ClientPresence, ...]":
        from hermes_sdk.services import ClientPresence

        self._check()
        return tuple(_rebuilt(ClientPresence, client) for client in self._ctx.sessions.active_clients())

    def webhook_delivery_platforms(self) -> tuple[str, ...] | None:
        self._check()
        return self._ctx.webhook_delivery_platforms()

    def in_delegated_child(self, include_subprocesses: bool) -> bool:
        self._check()
        return bool(self._ctx.in_delegated_child(include_subprocesses=include_subprocesses))

    def kanban_task_id(self) -> str | None:
        self._check()
        return self._ctx.sessions.kanban_task()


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

    return SessionService(session_id, cwd, surface, cron, identity, post, ask, inject, _HostFacts(ctx, check))
