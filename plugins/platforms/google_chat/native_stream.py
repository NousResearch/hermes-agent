"""Native streamed replies (``spaces.streamMessages``) for Google Chat.

A stream is opened under the user's message with a progress label, grows as text arrives and is committed into
an ordinary message. One stream carries one text block, like the edited preview it replaces: the block before a
tool call is committed on its own, and the next block opens the next stream. Whatever Chat refuses goes back to
the edited preview; nothing here may lose or repeat text.

https://developers.google.com/workspace/chat/stream-messages
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import re
import time
from collections.abc import Awaitable, Callable
from typing import Any, Optional
from urllib.parse import urlencode, urljoin
from weakref import WeakValueDictionary

from gateway.platforms.base import BasePlatformAdapter, SendResult
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run_config_loaders import draft_streaming_enabled

from .threads import _TYPING_CONSUMED_SENTINEL, _meta_card_key, _thread_body

logger = logging.getLogger("gateway.platforms.google_chat")

_MESSAGE_RE = re.compile(r"^(spaces/[^/]+)/messages/[^/]+$")
_PROGRESS_MAX = 250
_UPDATE_GAP_S = 1.0  # documented: 1 append/patch per second per stream
_SPACE_GAP_S = 0.2  # and 5 per second per space
_KEEPALIVE_S = 240.0  # an idle stream expires after 10 minutes
_EXPIRY_S = 540.0  # idle this long, a closed stream expired; sooner, our own commit closed it
_REFUSED_S = 600.0  # how long a space that refused a stream is left alone
_REMEMBERED = 256


class _StreamError(Exception):
    """A ``streamMessages`` call that failed. ``status`` is None when no answer came back, so it may have been
    carried out. Holds no text of the cause, which can carry a proxy URL with its secret."""

    def __init__(self, status: Optional[int], why: str) -> None:
        super().__init__(str(status or why))
        self.status = status


def _failed(why: object, retry_after: Optional[float] = None) -> SendResult:
    return SendResult(success=False, error=f"native stream: {why}", retry_after=retry_after)


def cancelled_stream(envelope: dict[str, Any]) -> Optional[tuple[str, dict[str, Any]]]:
    """``(stream name, user)`` when the event is a click on a streamed reply's Stop button."""
    chat = envelope.get("chat") or {}
    payload = chat.get("systemCommandPayload") or (envelope if envelope.get("type") == "SYSTEM_COMMAND" else {})
    name = ((payload.get("systemCommandMetadata") or {}).get("cancelStream") or {}).get("streamMessage")
    return (name, chat.get("user") or envelope.get("user") or {}) if name else None


@dataclasses.dataclass(eq=False)
class _Stream:
    name: str
    token: str
    ref: str  # the user message it was opened under; only its sender sees Stop
    anchor: str  # the user message the reply is for: another one when a follow-up took over the marker
    asker: Any = None  # SessionSource of the turn it was opened for
    draft_id: Optional[int] = None
    text: str = ""  # what the open stream shows
    base: str = ""  # what an expired stream before it left on screen as a message
    touched: float = dataclasses.field(default_factory=time.monotonic)
    next_update: float = 0.0
    stopped_by: set[str] = dataclasses.field(default_factory=set)

    def rest(self, text: str) -> str:
        return text.removeprefix(self.base)


class NativeStreams:
    """The open streams of one adapter, one per card key (space + thread). Every operation on a key runs alone and
    to its end even when the caller is cancelled: an answer that is not read loses the token of the next call."""

    def __init__(self, call: Callable[..., Awaitable[dict[str, Any]]], label: Callable[[], str],
                 post: Callable[[str, str], Awaitable[Any]]) -> None:
        self._request, self._label, self._post = call, label, post  # post(card key, text): an ordinary message
        self._open: dict[str, _Stream] = {}
        self._locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()
        self._tasks: set[asyncio.Task] = set()
        self._refused: dict[str, float] = {}  # space → left alone until
        self._space_next: dict[str, float] = {}
        self._answered: dict[str, None] = {}  # user messages whose marker already became a message
        self._askers: dict[str, Any] = {}  # user message → SessionSource of its turn

    async def _alone(self, key: str, op: Callable[[], Awaitable[Any]]) -> Any:
        lock = self._locks.setdefault(key, asyncio.Lock())

        async def run() -> Any:
            async with lock:
                return await op()
        task = asyncio.ensure_future(run())
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return await asyncio.shield(task)

    @staticmethod
    def _remember(store: dict[str, Any], key: str, value: Any) -> None:
        store[key] = value
        while len(store) > _REMEMBERED:
            store.pop(next(iter(store)))

    def note_asker(self, event: MessageEvent) -> None:
        if event.message_id and event.source is not None:
            self._remember(self._askers, event.message_id, event.source)

    def asker(self, stream: _Stream) -> Any:
        return stream.asker or self._askers.get(stream.ref)

    def accepts(self, space: str) -> bool:
        return time.monotonic() >= self._refused.get(space, 0.0)

    def get(self, key: str) -> Optional[_Stream]:
        return self._open.get(key)

    def detach(self, key: str) -> Optional[_Stream]:
        """Untrack the stream (any thread, no IO); the caller settles it."""
        return self._open.pop(key, None)

    def by_name(self, name: str) -> Optional[_Stream]:
        return next((s for s in self._open.values() if s.name == name), None)

    # -- API calls -------------------------------------------------------------
    async def _call(self, *request: Any, **query: str) -> dict[str, Any]:
        try:
            return await self._request(*request, **query)
        except Exception as exc:
            raise _StreamError(getattr(getattr(exc, "resp", None), "status", None), type(exc).__name__) from exc

    async def _create(self, key: str, anchor: str) -> _Stream:
        """Open a stream that shows only the progress label. Text always follows in a second call: if this answer
        is lost the stream cannot be closed, and an empty one leaves nothing behind when it expires."""
        space = anchor.split("/messages/")[0]
        try:
            made = await self._patiently("POST", f"{space}/streamMessages", {
                "referencedMessage": anchor, "progressText": self._label()[:_PROGRESS_MAX], "markupSyntax": "MARKUP_SYNTAX_CHAT"})
        except _StreamError as exc:
            if (exc.status or 500) < 500 and exc.status != 429:
                self._remember(self._refused, space, time.monotonic() + _REFUSED_S)
            raise
        if not made.get("name"):
            raise _StreamError(None, "no stream name")
        stream = self._open[key] = _Stream(made["name"], made.get("nextChunkToken", ""), anchor, anchor, self._askers.get(anchor))
        return stream

    async def _patiently(self, *request: Any, **query: str) -> dict[str, Any]:
        """Repeat only what the quota turned away; any other failure may already have been carried out."""
        for wait in (1.0, 2.0, 4.0):
            try:
                return await self._call(*request, **query)
            except _StreamError as exc:
                if exc.status != 429:
                    raise
                await asyncio.sleep(wait)
        return await self._call(*request, **query)

    async def _write(self, s: _Stream, text: str, call: Callable[..., Awaitable[dict[str, Any]]]) -> None:
        """Make the stream show ``text``: append what is new, or replace the content when it was rewritten."""
        s.next_update = time.monotonic() + _UPDATE_GAP_S
        if text.startswith(s.text):
            made = await call("POST", f"{s.name}:appendStreamMessageContent",
                              {"chunkToken": s.token, "streamContentChunks": [{"text": text[len(s.text):]}]})
        else:
            made = await call("PATCH", s.name, {"nextChunkToken": s.token, "streamContentChunks": [{"text": text}]},
                              updateMask="streamContentChunks")
        s.token, s.text, s.touched = made.get("nextChunkToken", ""), text, time.monotonic()

    async def discard(self, s: _Stream) -> bool:
        """Delete a stream. False when Chat had already closed it, so what it showed is a message now. This is also
        how a call whose answer was lost is settled: deleting needs no token."""
        for wait in (1.0, 2.0, None):
            try:
                await self._call("DELETE", s.name)
                return True
            except _StreamError as exc:
                if exc.status in (400, 404):
                    return False
                if wait is None:
                    logger.warning("[GoogleChat] could not close a streamed message; it ends by itself within 10 minutes")
                    return True
                await asyncio.sleep(wait)
        return True

    async def _commit(self, s: _Stream, text: str) -> tuple[Optional[SendResult], str]:
        """Close the stream as a message holding ``text``: ``(result, "")``, or ``(None, text still to be sent)``."""
        text = s.rest(text)
        expired = time.monotonic() - s.touched > _EXPIRY_S
        try:
            if s.text and not text.startswith(s.text):
                await asyncio.sleep(max(0.0, s.next_update - time.monotonic()))
                await self._write(s, text, self._patiently)
            body: dict[str, Any] = {"chunkToken": s.token}
            if new := text[len(s.text):]:
                body["streamContentChunks"] = [{"text": new}]
            made = await self._patiently("POST", f"{s.name}:commit", body)
            return SendResult(success=True, message_id=(made.get("message") or {}).get("name")), ""
        except _StreamError as exc:
            logger.info("[GoogleChat] streamed reply not committed (%s)", exc)
            expired = expired or 400 <= (exc.status or 0) < 500  # refused, so it was not our commit that closed it
        if await self.discard(s):
            return None, text
        if expired:
            text = text.removeprefix(s.text)
        else:
            text = ""  # only our own commit can have closed it: the answer to it was lost
        return (None, text) if text.strip() else (SendResult(success=True, message_id=s.name), "")  # the message's own id is unknown

    # -- operations --------------------------------------------------------------
    async def begin(self, key: str, anchor: str) -> bool:
        """Show the working marker as an empty stream; False when the caller should post its own."""
        async def op() -> bool:
            if key in self._open or anchor in self._answered:
                return True
            if not self.accepts(anchor.split("/messages/")[0]):
                return False
            try:
                await self._create(key, anchor)
            except _StreamError as exc:
                logger.info("[GoogleChat] native stream not opened (%s); using a message", exc)
                return False
            return True
        return await self._alone(key, op)

    async def update(self, key: str, anchor: str, draft_id: int, text: str) -> SendResult:
        """Show ``text``, the whole block so far, in the reply's stream."""
        async def op() -> SendResult:
            s, space, now = self._open.get(key), anchor.split("/messages/")[0], time.monotonic()
            if s is not None and s.text and s.anchor != anchor:
                return _failed("another reply is streaming in this thread")
            if s is not None and s.text and s.draft_id != draft_id:
                await self._settle(key, self.detach(key))
                s = None
            try:
                if s is None:
                    s = await self._create(key, anchor)
                s.anchor, s.draft_id = anchor, draft_id
                if s.rest(text) == s.text:
                    return SendResult(success=True)
                wait = max(s.next_update, self._space_next.get(space, 0.0)) - now
                if wait > 0:
                    return SendResult(success=True, raw_response={"skipped": True}, retry_after=wait)
                self._remember(self._space_next, space, now + _SPACE_GAP_S)
                await self._write(s, s.rest(text), self._call)
                return SendResult(success=True)
            except _StreamError as exc:
                if exc.status == 429:
                    return _failed("rate limited", retry_after=2.0)
                return await self._recover(key, s, exc, text)
        return await self._alone(key, op)

    async def _recover(self, key: str, s: Optional[_Stream], exc: Exception, text: str) -> SendResult:
        """After a failed update: a stream that expired goes on in a new one below; anything else ends native
        streaming for the reply, with the open stream removed so its text is not on screen twice."""
        logger.info("[GoogleChat] native stream update failed (%s)", exc)
        self.detach(key)
        if s is None or await self.discard(s):
            return _failed(exc)
        try:
            fresh = await self._create(key, s.anchor)
            fresh.draft_id, fresh.base = s.draft_id, s.base + s.text
            if rest := fresh.rest(text):
                await self._write(fresh, rest, self._patiently)
            return SendResult(success=True)
        except _StreamError as again:
            if (broken := self.detach(key)) is not None:
                await self.discard(broken)
            return _failed(again)

    def claims(self, key: str, reply_to: Optional[str], metadata: Optional[dict[str, Any]]) -> bool:
        """Whether a send becomes the open stream. While it shows only the marker any send does, as with a marker
        message; once it has text only the reply itself, never a /status answer or a notice sent meanwhile."""
        s, md = self._open.get(key), metadata or {}
        if s is None or not s.text:
            return s is not None
        return not md.get("_interim_send") and s.anchor in (md.get("reply_to_message_id"), reply_to if md.get("notify") else None)

    async def finish(self, key: str, text: str, *, keep_shown: bool = False) -> tuple[Optional[SendResult], str]:
        """Commit the open stream as ``text``; the second value is what the caller still has to send. With
        ``keep_shown`` a stream that already shows more than ``text`` is committed as it stands."""
        async def op() -> tuple[Optional[SendResult], str]:
            if (s := self.detach(key)) is None:
                return None, text
            for message in (s.ref, s.anchor):
                self._remember(self._answered, message, None)
            shown = s.base + s.text
            return await self._commit(s, shown if keep_shown and shown.startswith(text) else text)
        return await self._alone(key, op)

    async def _settle(self, key: str, s: Optional[_Stream]) -> None:
        if s is not None and s.text:
            _, unsent = await self._commit(s, s.base + s.text)
            if unsent:
                await self._post(key, unsent)
        elif s is not None:
            await self.discard(s)

    async def close(self, key: str, stream: Optional[_Stream] = None) -> None:
        """End a stream nobody will finish: keep the text it shows, or remove a bare marker."""
        async def op() -> None:
            await self._settle(key, stream or self.detach(key))
        await self._alone(key, op)

    async def close_all(self) -> None:
        await asyncio.gather(*(self.close(key) for key in list(self._open)), return_exceptions=True)

    async def keep_alive(self, key: str) -> None:
        async def op() -> None:
            s = self._open.get(key)
            if s is None or time.monotonic() - s.touched < _KEEPALIVE_S:
                return
            s.touched = time.monotonic()  # a failure shows up at the next update, which can settle it
            try:
                made = await self._call("PATCH", s.name, {"nextChunkToken": s.token, "progressText": self._label()[:_PROGRESS_MAX]},
                                        updateMask="progressText")
                s.token = made.get("nextChunkToken", "")
            except _StreamError as exc:
                logger.debug("[GoogleChat] native stream keep-alive failed (%s)", exc)
        await self._alone(key, op)


class NativeStreamMixin(BasePlatformAdapter):
    """The gateway's draft-streaming seam on ``GoogleChatAdapter``."""

    _streams: NativeStreams
    _chat_api: Any
    _typing_messages: dict[str, str]
    _typing_turns: dict[str, MessageEvent]
    _typing_card_inflight: dict[str, asyncio.Event]
    gateway_runner: Any
    MAX_MESSAGE_LENGTH: int
    _new_authed_http: Callable[[], Any]

    async def _create_message(self, chat_id: str, body: dict[str, Any]) -> SendResult:
        raise NotImplementedError

    async def _stream_call(self, method: str, path: str, body: Optional[dict[str, Any]] = None, **query: str) -> dict[str, Any]:
        """One ``streamMessages`` request through the client's own request class, transport and endpoint. The API
        description bundled with google-api-python-client does not have the resource yet."""
        from googleapiclient.http import HttpRequest
        from googleapiclient.model import JsonModel
        uri = urljoin(self._chat_api._baseUrl, f"v1/{path}") + (f"?{urlencode(query)}" if query else "")
        request = HttpRequest(self._new_authed_http(), JsonModel().response, uri, method=method,
                              body=None if body is None else json.dumps(body), headers={"content-type": "application/json"})
        return await asyncio.to_thread(request.execute)

    def supports_draft_streaming(self, chat_type: Optional[str] = None, metadata: Optional[dict[str, Any]] = None,
                                 chat_id: Optional[str] = None) -> bool:
        """Chat posts a streamed reply in the thread of the user's message, so only replies that belong in a thread
        are streamed: in a DM without sessions it would hide the answer under the question."""
        return bool((metadata or {}).get("thread_id")) and self._streams.accepts(chat_id or "")

    def status_metadata_for_turn(self, chat_id: str, anchor: str, metadata: Optional[dict]) -> Optional[dict]:
        """``helpers.typing_metadata_for_turn`` hook: the marker is streamed under the turn's own message."""
        return {**metadata, "reply_to_message_id": anchor} if metadata else metadata

    async def _begin_marker_stream(self, key: str, metadata: Any) -> bool:
        turn, anchor = self._typing_turns.get(key), (metadata or {}).get("reply_to_message_id") or ""
        if (turn is None or not _MESSAGE_RE.match(anchor) or self.gateway_runner is None
                or not self.supports_draft_streaming(metadata=metadata, chat_id=anchor.split("/messages/")[0])
                or not draft_streaming_enabled(self.gateway_runner, turn.source)):
            return False
        opened = await self._streams.begin(key, anchor)
        if opened and self._typing_turns.get(key) is not turn:
            await self._streams.close(key)  # the turn ended while the stream was being opened
        return opened

    async def send_draft(self, chat_id: str, draft_id: int, content: str, metadata: Optional[dict[str, Any]] = None) -> SendResult:
        key, anchor = _meta_card_key(chat_id, metadata), (metadata or {}).get("reply_to_message_id") or ""
        if not _MESSAGE_RE.match(anchor):
            return _failed("no user message to reply to")
        if self._typing_messages.get(key) not in (None, _TYPING_CONSUMED_SENTINEL):
            return _failed("the marker is a message; the reply is edited into it")
        result = await self._streams.update(key, anchor, draft_id, self.format_message(content))
        if not result.success and result.retry_after is None and key not in self._typing_card_inflight:
            self._typing_messages.setdefault(key, _TYPING_CONSUMED_SENTINEL)  # the reply goes out as a message now: no new marker beside it
        return result

    async def _post_leftover(self, key: str, text: str) -> None:
        """Text a stream showed and could not keep goes out as an ordinary message in its thread."""
        chat_id, _, thread_id = key.partition("\x00")
        await self._create_message(chat_id, _thread_body(text, thread_id or None))

    async def abandon_open_draft(self, chat_id: str, content: str, metadata: Optional[dict[str, Any]] = None) -> None:
        """The turn was stopped or replaced: what it has written so far stays, as a finished message."""
        key = _meta_card_key(chat_id, metadata)
        stream = self._streams.get(key)
        if stream is None or stream.anchor != (metadata or {}).get("reply_to_message_id"):
            return
        text = self.format_message(content).strip()
        if not stream.text or not text or len(text) > self.MAX_MESSAGE_LENGTH:
            await self._streams.close(key)
            return
        _, unsent = await self._streams.finish(key, text, keep_shown=True)  # an update may still be in flight
        if unsent:
            await self._post_leftover(key, unsent)

    async def _on_stop_click(self, name: str, user: dict[str, Any]) -> None:
        """Stop on a streamed reply is a typed ``/stop`` from the person who clicked, in that conversation."""
        stream = self._streams.by_name(name)
        asker = self._streams.asker(stream) if stream is not None else None
        if stream is None or asker is None:
            # Being committed right now, or left open by an earlier run of the gateway. Deleting it could take a
            # finished reply off the screen; Chat ends an orphan by itself.
            return
        if user.get("name") in stream.stopped_by:
            return  # a second click by the same person; somebody else's click may have been refused
        stream.stopped_by.add(user.get("name") or "")
        # The event names the user by id only; the turn knows the same person by email, which allowlists use.
        if user.get("name") != asker.user_id_alt:
            asker = dataclasses.replace(asker, user_id=user.get("email") or user.get("name"), user_name=user.get("displayName"),
                                        user_id_alt=user.get("name"))
        await self.handle_message(MessageEvent(
            text="/stop", message_type=MessageType.COMMAND, source=dataclasses.replace(asker, message_id=None)))
