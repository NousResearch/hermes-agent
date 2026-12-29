"""Photon 2.0 (iMessage) platform adapter.

Inbound: the project's event stream, read through the SDK's subscription from the last handled
cursor, so a restart replays what the gateway missed. Outbound: Photon's REST API through the same
SDK. There is no sidecar and no public URL. A shared iMessage line only serves direct chats, and only
people who have texted it since their line assignment; groups need a dedicated line.
"""
from __future__ import annotations

import asyncio
import contextlib
import html
import json
import logging
import random
import re
import subprocess
import tempfile
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple, Optional

from gateway.config import Platform, PlatformConfig
from gateway.platforms._shared import get_scoped_secret as _get_scoped_secret
from gateway.platforms._shared import seed_extra_from_env as _seed_extra_from_env
from gateway.platforms._shared import send_error
from gateway.platforms.base import BasePlatformAdapter, SendResult
from gateway.platforms.event import MessageEvent, MessageType
from gateway.platforms.helpers import MessageDeduplicator, bounded_put, cancel_task, compile_mention_patterns
from gateway.platforms.helpers import bypasses_chat_order, chat_ordered_work, spoken_mention_clips, strip_markdown
from gateway.platforms.helpers import voice_mention_gate_enabled
from hermes_constants import get_hermes_home
from utils import atomic_json_write

from ..adapter import (
    _AUDIO_EXT_BY_MIME, _DEDUP_MAX_SIZE, _DEDUP_WINDOW_SECONDS, _DEFAULT_MENTION_PATTERNS, _IMAGE_EXT_BY_MIME,
    _MAX_MESSAGE_LENGTH, _MAX_ORDERED_EVENTS, _TYPING_COOLDOWN_SECONDS, _attachment_label, _attachment_message_type,
    _guess_mime, _lookup_sent_text, _markdown_enabled, _Normalized, _parse_timestamp, _record_sent_text_async,
    _url_only_candidate,
)
from ..adapter import PhotonAdapter as SpectrumAdapter
from . import auth as photon_auth

if TYPE_CHECKING:
    from photon_api.v2026_07_01 import AsyncPhoton

logger = logging.getLogger(__name__)

SPACE_ID_RE = re.compile(r"^pho_spc_[0-7][0-9a-hjkmnp-tv-z]{25}$")
_RECONNECT_DELAY_MAX_SECONDS = 60.0
_EVENT_QUEUE_LIMIT = 2048  # a resubscribe replays everything after the cursor at once
_MAX_INBOUND_ATTACHMENT_BYTES = 64 * 1024 * 1024
_MAX_OUTBOUND_ATTACHMENT_BYTES = 100_000_000  # Photon's own limit for an iMessage file or voice note
_VOICE_ENCODE_TIMEOUT_SECONDS = 120
_ROUTES_MAX = 500
_SENT_IDS_MAX = 1000
_KEY_REJECTED_STATUSES = (401, 403, 404)
_CURSOR_FILE = "photon_events.json"
# Content that says nothing to the agent: conversation state and poll votes.
_SIGNAL_CONTENT_TYPES = {
    "message.read", "message.delete", "typing", "space.typing.update", "space.background.update",
    "space.profile.share", "profile", "poll.vote"}
# iMessage's own tapbacks by Photon's names for them; any other reaction is its emoji.
_TAPBACKS = {"love": "❤️", "like": "👍", "dislike": "👎", "laugh": "😂", "emphasize": "‼️", "question": "❓"}
_TAPBACK_NAMES = {emoji: name for name, emoji in _TAPBACKS.items()}
_ATTACHMENT_CONTENT_TYPES = {"attachment", "voice", "sticker"}
_XML_TAG_RE = re.compile(r"</?[a-zA-Z][^<>]*>")


# -- Dependencies (the `photon` extra) ----------------------------------------------------

def load_sdk() -> bool:
    """ACTIVE installer (``ensure_deps_fn``). Blocking: installs the extra on first use and imports the
    client, over a second of generated models that must not load on the event loop."""
    if not photon_auth.ensure_sdk():
        return False
    import photon_api.v2026_07_01
    return True


# -- Configuration --------------------------------------------------------------------------

def env_enablement() -> Optional[dict]:
    """``env_enablement_fn``: seed ``PlatformConfig.extra`` so env-only setups appear in status."""
    project_id, api_key = photon_auth.load_runtime_credentials()
    if not (project_id and api_key):
        return None
    return {"project_id": project_id, "project_api_key": api_key,
            **_seed_extra_from_env((), home_env="PHOTON_HOME_CHANNEL")}


def _read_receipts_enabled() -> bool:
    return str(_get_scoped_secret("PHOTON_READ_RECEIPTS", "true")).strip().lower() not in {"false", "0", "no", "off"}


def _plain(text: str) -> str:
    return strip_markdown(text, keep_link_targets=True)


def _formatted(text: str) -> str:
    return text if _markdown_enabled() else _plain(text)


# -- Event cursor -----------------------------------------------------------------------------
# One profile runs one Photon project, so the file holds that project's last handled cursor; a
# different project id starts live again.

def _cursor_path() -> Path:
    return get_hermes_home() / _CURSOR_FILE


def _load_cursor(project_id: str) -> int:
    try:
        data = json.loads(_cursor_path().read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return 0
    seq = data.get("seq") if isinstance(data, dict) and data.get("project_id") == project_id else None
    return seq if isinstance(seq, int) and seq >= 0 else 0


def _save_cursor(project_id: str, seq: int) -> None:
    atomic_json_write(_cursor_path(), {"project_id": project_id, "seq": seq})


# -- REST client --------------------------------------------------------------------------------

@dataclass(frozen=True)
class _Route:
    """Where a send goes: the conversation and the agent user (the line) that speaks in it."""
    space_id: str
    sender_id: str
    direct: bool = True


def _route_of(message: dict[str, Any]) -> Optional[_Route]:
    """A stored Message's route: the agent is ``receivedBy`` on what we received, ``sentBy`` on what we sent."""
    space = message.get("space") or {}
    agent = message.get("receivedBy") if message.get("status") == "received" else message.get("sentBy")
    agent_id = (agent or {}).get("id")
    return _Route(space["id"], agent_id, space.get("kind") == "direct") if space.get("id") and agent_id else None


class _Unsendable(RuntimeError):
    """A send that cannot work however often it is tried."""


class _PhotonApi:
    """The REST calls the adapter and the standalone sender share. Each call opens its own SDK client: a send
    can run on another thread's event loop (``send_message``), and a pooled HTTP client is bound to the
    loop that created it. The SDK retries transient failures and adds the idempotency keys."""

    def __init__(self, project_id: str, api_key: str) -> None:
        self.project_id = project_id
        self._api_key = api_key
        self._routes: dict[str, _Route] = {}

    def client(self) -> AsyncPhoton:
        from photon_api.v2026_07_01 import AsyncPhoton
        return AsyncPhoton(base_url=photon_auth._api_host(), headers={"Authorization": f"Bearer {self._api_key}"})

    async def _call(self, method: str, payload: Optional[dict[str, Any]] = None, **path: str) -> Any:
        async with self.client() as photon:
            return await getattr(photon.projects, method)(
                {**(payload or {}), "path": {"projectId": self.project_id, **path}})

    async def check_access(self) -> None:
        await self._call("get")

    def remember(self, route: _Route, handle: Optional[str] = None) -> None:
        bounded_put(self._routes, route.space_id, route, _ROUTES_MAX)
        if handle:
            bounded_put(self._routes, photon_auth._normalize_phone(handle), route, _ROUTES_MAX)

    async def route(self, target: str) -> _Route:
        """The route for a space id, an E.164 number or the DM id Spectrum used for one (``any;-;+1555…``),
        in a conversation the line is already part of."""
        key = target.strip()
        by_space = key.startswith("pho_spc_")
        if not by_space:
            key = photon_auth._normalize_phone(SpectrumAdapter._normalize_chat_key(key))
            if not photon_auth.E164_RE.match(key):
                raise _Unsendable("not a Photon space id (pho_spc_…) or an E.164 phone number")
        if cached := self._routes.get(key):
            return cached
        space = photon_auth._data(await self._call("get_space", spaceId=key)) if by_space else await self._direct_space(key)
        if space:
            for user_id in space["participantIds"]:
                if photon_auth._data(await self._call("get_user", userId=user_id)).get("kind") == "agent":
                    route = _Route(space["id"], user_id, space.get("kind") == "direct")
                    self.remember(route, None if by_space else key)
                    return route
        raise _Unsendable("no iMessage conversation with this target on the Photon project yet; "
                          "ask them to text your agent's number first")

    async def _direct_space(self, phone: str) -> Optional[dict[str, Any]]:
        """The latest direct chat with ``phone``; never a group it is in."""
        query: dict[str, Any] = {"participantHandle": phone, "platform": "imessage", "pageSize": 100,
                                 "orderBy": "last_message_created_at", "order": "desc"}
        while True:
            page = photon_auth._data(await self._call("list_spaces", {"query": query}))
            for space in page.get("items") or []:
                if space.get("kind") == "direct":
                    return space
            if not page.get("nextPageToken"):
                return None
            query["pageToken"] = page["nextPageToken"]

    async def send(self, route: _Route, content: dict[str, Any], parent: Optional[str] = None) -> str:
        body = {"spaceId": route.space_id, "senderId": route.sender_id, "content": content}
        if parent:
            body["parentMessageId"] = parent
        return str(photon_auth._data(await self._call("send_message", {"body": body})).get("id") or "")

    async def send_text(self, route: _Route, text: str, parent: Optional[str] = None) -> str:
        """``text`` is ``_formatted``. It goes out as markdown when enabled, except a lone URL, which Photon
        wants plain for its preview; Photon's content validation refusing it falls back to plain text."""
        if _markdown_enabled():
            if not _url_only_candidate(text):
                try:
                    return await self.send(route, {"type": "text", "format": "markdown", "text": text}, parent)
                except photon_auth.ApiError as e:
                    if photon_auth.problem_code(e) != "INVALID_CONTENT":
                        raise
                    logger.info("[photon] Photon refused the markdown reply; resending it as plain text")
            text = _plain(text)
        return await self.send(route, {"type": "text", "format": "plain", "text": text}, parent)

    async def send_file(self, route: _Route, path: str, *, name: Optional[str] = None, voice: bool = False,
                        parent: Optional[str] = None) -> str:
        """Upload a local file and send it. Audio goes out as a playable voice note when ``voice`` is set
        and it can be encoded as one, else as a file."""
        size = (await asyncio.to_thread(Path(path).stat)).st_size
        if size > _MAX_OUTBOUND_ATTACHMENT_BYTES:
            raise _Unsendable(f"{name or Path(path).name} is larger than the 100 MB iMessage limit")
        note = await asyncio.to_thread(_encode_voice_note, path) if voice else None
        data = note if note is not None else await asyncio.to_thread(Path(path).read_bytes)
        mime = "audio/mp4" if note is not None else _guess_mime(path) or "application/octet-stream"
        filename = f"{Path(path).stem}.m4a" if note is not None else name or Path(path).name
        from photon_api import UploadFile
        uploaded = photon_auth._data(await self._call(
            "upload_attachment", {"body": UploadFile(data=data, content_type=mime, filename=filename)}))
        if note is not None:  # iMessage has no quoted voice notes
            return await self.send(route, {"type": "voice", "attachmentId": uploaded["id"]})
        return await self.send(route, {"type": "attachment", "attachmentId": uploaded["id"]}, parent)

    async def download(self, attachment_id: str) -> tuple[Optional[bytes], str, str]:
        """``(bytes, content_type, filename)``; bytes are None past the inbound size cap."""
        meta = photon_auth._data(await self._call("get_attachment", attachmentId=attachment_id))
        mime, name = str(meta.get("contentType") or ""), str(meta.get("filename") or attachment_id)
        if int(meta.get("sizeBytes") or 0) > _MAX_INBOUND_ATTACHMENT_BYTES:
            return None, mime, name
        return await self._call("download_attachment", attachmentId=attachment_id), mime, name

    async def set_typing(self, route: _Route, active: bool) -> None:
        await self.send(route, {"type": "typing", "active": active})

    async def mark_read(self, route: _Route) -> None:
        await self._call("mark_space_read", {"query": {"actorId": route.sender_id}}, spaceId=route.space_id)


def _encode_voice_note(path: str) -> Optional[bytes]:
    """The audio as AAC in M4A, the only format iMessage plays as a voice note. Blocking. None when ffmpeg
    is missing or cannot read the file."""
    if Path(path).suffix.lower() == ".m4a":
        return Path(path).read_bytes()
    from speech.transcription.audio import _find_ffmpeg_binary, _run_quiet
    ffmpeg = _find_ffmpeg_binary()
    if not ffmpeg:
        logger.warning("[photon] ffmpeg not found: sending audio as a file instead of a voice note")
        return None
    with tempfile.TemporaryDirectory(prefix="photon-voice-") as work_dir:
        output = Path(work_dir) / "voice.m4a"
        try:
            _run_quiet([ffmpeg, "-y", "-loglevel", "error", "-i", path, "-vn", "-ac", "1", "-c:a", "aac", "-b:a", "64k",
                        "-movflags", "+faststart", str(output)], timeout=_VOICE_ENCODE_TIMEOUT_SECONDS)
            return output.read_bytes()
        except (OSError, subprocess.SubprocessError) as e:
            logger.warning("[photon] could not encode a voice note, sending the audio as a file: %s", e)
            return None


def _send_failure(exc: BaseException) -> SendResult:
    """A failed send: Photon's 4xx refusals and unknown targets are final (a retry or the plain-text
    resend would fail the same way); timeouts, 429 and 5xx are retryable."""
    if isinstance(exc, photon_auth.ApiError):
        code = photon_auth.problem_code(exc) or f"HTTP {exc.status}"
        transient = exc.status in (408, 429) or exc.status >= 500
        return SendResult(success=False, error=f"Photon refused the send ({code}): {exc}", retryable=transient,
                          raw_response={"status": exc.status, "code": code, "final": not transient})
    if isinstance(exc, _Unsendable):
        return SendResult(success=False, error=str(exc), raw_response={"final": True})
    cause = f": {exc.__cause__}" if exc.__cause__ else ""
    return SendResult(success=False, error=f"Photon request failed{cause}", retryable=True)


# -- Inbound content ------------------------------------------------------------------------------

def _content_parts(content: dict[str, Any]) -> list[dict[str, Any]]:
    """The parts of a ``group`` payload (one message holding text and files), else the payload itself."""
    if content.get("type") != "group":
        return [content]
    return [p for p in content.get("parts") or [] if isinstance(p, dict)]


def _typed_text(content: dict[str, Any]) -> str:
    """What the person typed, WITHOUT fetching attachments. Photon marks mentions, underline and text
    effects up as XML; only their words matter here."""
    texts = [str(p.get("text") or "") if p.get("format") != "xml" else html.unescape(_XML_TAG_RE.sub("", p.get("text") or ""))
             for p in _content_parts(content) if p.get("type") == "text"]
    return "\n".join(filter(None, texts))


def _mentions_line(content: dict[str, Any], agent_id: str) -> bool:
    """A native iMessage @mention of our line."""
    return any(p.get("format") == "xml" and f'user="{agent_id}"' in (p.get("text") or "")
               for p in _content_parts(content))


def _carries_voice(content: dict[str, Any]) -> bool:
    """A voice note, alone or beside other parts: only speech can hold a spoken wake word."""
    return any(p.get("type") == "voice" for p in _content_parts(content))


def _app_card_text(content: dict[str, Any]) -> str:
    layout = content.get("layout") or {}
    lines = (layout.get("title"), layout.get("subtitle"), content.get("fallbackText"), content.get("url"))
    return "\n".join(dict.fromkeys(str(line) for line in lines if line)) or "[Photon app card with no text]"


def _reaction_text(content: dict[str, Any]) -> str:
    """A tapback as the synthetic text Hermes platforms use for one."""
    name = str(content.get("reaction") or "")
    return f"reaction:added:{_TAPBACKS.get(name, name) or '(image)'}"


def _merge_parts(parts: list[_Normalized]) -> _Normalized:
    """One event for a group payload: texts joined, media in order, the first media part's type."""
    texts = [text for text, _, urls, _ in parts if not urls]
    media_urls = [url for *_, urls, _ in parts for url in urls]
    media_types = [mime for *_, mimes in parts for mime in mimes]
    mtype = next((m for _, m, urls, _ in parts if urls), MessageType.TEXT)
    text = "\n".join(filter(None, texts)).strip()
    return text or ("(attachment)" if media_urls else "[Photon empty group received]"), mtype, media_urls, media_types


def _cache_attachment(raw: bytes, name: str, mime: str, *, is_voice: bool) -> Optional[str]:
    """Write inbound bytes into the shared media cache by MIME; None when caching fails. Blocking."""
    from gateway.platforms.base import cache_audio_from_bytes, cache_document_from_bytes, cache_image_from_bytes
    mime, suffix = mime.lower(), Path(name).suffix  # prefer the real extension
    try:
        if mime.startswith("image/"):
            try:
                return cache_image_from_bytes(raw, suffix or _IMAGE_EXT_BY_MIME.get(mime, ".jpg"))
            except ValueError:  # unsupported image bytes (e.g. HEIC magic): deliver as a document
                return cache_document_from_bytes(raw, name)
        if is_voice or mime.startswith("audio/"):
            return cache_audio_from_bytes(raw, suffix or _AUDIO_EXT_BY_MIME.get(mime, ".m4a" if is_voice else ".mp3"))
        return cache_document_from_bytes(raw, name)  # video, application/*, everything else
    except (OSError, ValueError) as exc:
        logger.warning("[photon] failed to cache inbound attachment %s: %s", name, exc)
        return None


# -- Adapter --------------------------------------------------------------------------------------

class _Problem(NamedTuple):
    """Why the gateway cannot read events, and whether trying again can help."""
    code: str
    message: str
    retryable: bool
    retry_after: float = 0.0


def _stream_problem(error: Exception) -> _Problem:
    from photon_api import ApiVersionError, EventStreamError
    if isinstance(error, ApiVersionError):
        return _Problem("STREAM_API_VERSION", f"this Hermes is too old for Photon ({error}). Run: hermes update", False)
    if isinstance(error, EventStreamError) and (failure := error.failure).kind == "rejected":
        reason = f" ({failure.reason})" if failure.reason else ""
        return _Problem(f"STREAM_{failure.code.upper()}", f"Photon closed the event stream: {failure.code}{reason}",
                        failure.retryable, (failure.retry_after_ms or 0) / 1000)
    return _Problem("STREAM_FAILED", f"Photon's event stream failed: {error}", True)


class PhotonV2Adapter(BasePlatformAdapter):
    """Bidirectional bridge to Photon 2.0: the project's event stream in, REST sends out."""

    MAX_MESSAGE_LENGTH = _MAX_MESSAGE_LENGTH
    SUPPORTS_MESSAGE_EDITING = False  # iMessage allows 5 edits: streaming must not leave a stale cursor (▉)
    splits_long_messages = True
    supports_code_blocks = False  # iMessage renders no code blocks
    serial_receive_loop = True  # the stream loop awaits each event's handling before the next

    def __init__(self, config: PlatformConfig):
        super().__init__(config, Platform("photon"))
        extra = config.extra or {}
        self._project_id, self._project_api_key = photon_auth.load_runtime_credentials(extra)
        self._app_id = self._project_id  # the gateway's duplicate check: two profiles on one project would both answer
        self._api: Optional[_PhotonApi] = None
        self._cursor = 0
        self._session_read = False  # whether the current subscription has delivered anything
        self._stream_task: Optional[asyncio.Task] = None
        self._ordered: set[asyncio.Task] = set()
        self._dedup = MessageDeduplicator(max_size=_DEDUP_MAX_SIZE, ttl_seconds=_DEDUP_WINDOW_SECONDS)
        self._sent_message_ids: dict[str, float] = {}
        self._reaction_ids: dict[str, str] = {}  # message id -> our tapback on it, which is a message of its own
        self._typing_last_sent: dict[str, float] = {}
        # Group-chat mention gating (parity with Spectrum and BlueBubbles); DMs are never gated.
        require_mention = extra.get("require_mention")
        if require_mention is None:
            require_mention = _get_scoped_secret("PHOTON_REQUIRE_MENTION")
        self.require_mention = str(require_mention).strip().lower() in {"true", "1", "yes", "on"}
        self._mention_patterns = compile_mention_patterns(
            extra["mention_patterns"] if "mention_patterns" in extra else _get_scoped_secret("PHOTON_MENTION_PATTERNS"),
            log_prefix="photon", defaults=_DEFAULT_MENTION_PATTERNS, logger_=logger)

    def _message_matches_mention_patterns(self, text: str) -> bool:
        return any(pattern.search(text) for pattern in self._mention_patterns)

    def _clean_mention_text(self, text: str) -> str:
        """``text`` without a leading wake word; later ones stay."""
        stripped = text.lstrip()
        for match in filter(None, (pattern.match(stripped) for pattern in self._mention_patterns)):
            return stripped[match.end():].lstrip(" ,:-") or text
        return text

    # -- Connection lifecycle -------------------------------------------------------------------

    async def connect(self, *, is_reconnect: bool = False) -> bool:
        problem = await self._open()
        if problem is not None:
            self._set_fatal_error(problem.code, problem.message, retryable=problem.retryable)
            return False
        self._mark_connected()
        logger.info("[photon] connected to Photon 2.0, reading project %s events after cursor %d",
                    self._project_id, self._cursor)
        self._wire_plugin_handlers(None)  # ctx.register_platform_handler natives
        return True

    async def _open(self) -> Optional[_Problem]:
        """Check the key and open the event stream. None once the subscription is live."""
        if not await asyncio.to_thread(load_sdk):
            return _Problem("MISSING_DEP", "Photon's Python client (the `photon` extra) is not installed", False)
        if not (self._project_id and self._project_api_key):
            return _Problem("MISSING_CREDENTIALS",
                            "PHOTON_PROJECT_ID and PHOTON_API_KEY are required. Run: hermes photon setup", False)
        self._api = _PhotonApi(self._project_id, self._project_api_key)
        if problem := await self._key_problem():
            return problem
        self._cursor = await asyncio.to_thread(_load_cursor, self._project_id)
        opened: asyncio.Future[Optional[_Problem]] = asyncio.get_running_loop().create_future()
        self._stream_task = asyncio.create_task(self._run_stream(self._api, opened))
        return await opened

    async def _key_problem(self) -> Optional[_Problem]:
        """None when Photon accepts the key. A rejected one is final (re-run setup), not a reconnect loop."""
        if self._api is None:
            return None
        try:
            await self._api.check_access()
        except photon_auth.ApiError as e:
            if e.status in _KEY_REJECTED_STATUSES:
                return _Problem("AUTH_REJECTED", f"Photon rejected PHOTON_API_KEY for project {self._project_id} "
                                f"(HTTP {e.status}). Run: hermes photon setup", False)
            return _Problem("CONNECT_FAILED", f"Photon API error: {e}", True)
        except photon_auth.PhotonError as e:
            return _Problem("CONNECT_FAILED", f"could not reach Photon: {e}", True)
        return None

    async def _run_stream(self, api: _PhotonApi, opened: asyncio.Future[Optional[_Problem]]) -> None:
        """Read events until disconnect(), reopening the stream with jittered backoff. Every session subscribes
        after the last handled cursor, so nothing in between is lost. ``opened`` gets the first session's
        outcome; connect() reports that failure and nothing is retried here."""
        delay = 1.0
        while True:
            try:
                await self._read_events(api, opened)
                problem = _Problem("STREAM_FAILED", "Photon's event stream ended", True)
            except Exception as e:  # health: allow BLE001 -- whatever ended the stream, it has to be reopened
                problem = _stream_problem(e)
                if not isinstance(e, photon_auth.PhotonError):
                    logger.exception("[photon] reading the event stream failed")
            if not opened.done():
                opened.set_result(problem)
                return
            if problem.code == "STREAM_FAILED" and (rejected := await self._key_problem()) and not rejected.retryable:
                problem = rejected
            if not problem.retryable:
                self._fail(problem)
                return
            if self._session_read:
                delay = 1.0
            wait = max(problem.retry_after, delay * random.uniform(0.5, 1.0))
            logger.warning("[photon] %s; reconnecting in %.1fs", problem.message, wait)
            await asyncio.sleep(wait)
            delay = min(delay * 2, _RECONNECT_DELAY_MAX_SECONDS)

    async def _read_events(self, api: _PhotonApi, opened: asyncio.Future[Optional[_Problem]]) -> None:
        """One subscription, handled one event at a time in cursor order with a checkpoint after each."""
        from photon_api import Started, Undecodable
        from photon_api.v2026_07_01 import SubscribeOptions
        self._session_read = False
        options = SubscribeOptions(project_id=self._project_id, start_seq=self._cursor, queue_limit=_EVENT_QUEUE_LIMIT)
        async with api.client() as photon, contextlib.aclosing(photon.events.subscribe(options)) as stream:
            async for item in stream:
                self._session_read = True
                if isinstance(item, Started):
                    if not self._cursor and item.start_seq:  # where "live" began: resume from here from now on
                        await self._checkpoint(item.start_seq)
                    if not opened.done():
                        opened.set_result(None)
                    continue
                if item.seq <= self._cursor:
                    continue
                if isinstance(item, Undecodable):
                    logger.warning("[photon] skipping an event this Hermes cannot read: %s", item.error)
                else:
                    try:
                        await self._dispatch_event(item.event)
                    except Exception:  # a handler bug must not stall the stream on one event: log it and move on
                        logger.exception("[photon] could not handle event %s", item.event.id)
                await self._checkpoint(item.seq)

    async def _checkpoint(self, seq: int) -> None:
        self._cursor = seq
        try:
            await asyncio.to_thread(_save_cursor, self._project_id or "", seq)
        except OSError as e:
            logger.warning("[photon] could not save the event cursor: %s", e)

    def _fail(self, problem: _Problem) -> None:
        """Report a failure that retrying cannot fix. From its own task: the gateway answers with
        disconnect(), which cancels the stream task this runs in."""
        logger.error("[photon] %s", problem.message)
        self._set_fatal_error(problem.code, problem.message, retryable=False)
        task = asyncio.create_task(self._notify_fatal_error())
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)

    async def disconnect(self) -> None:
        task, self._stream_task = self._stream_task, None
        await cancel_task(task)
        self._mark_disconnected()

    # -- Inbound ---------------------------------------------------------------------------------

    async def _dispatch_event(self, event: Any) -> None:
        if event.type == "message.failed":
            message = photon_auth._data(event)["data"]["object"]
            logger.warning("[photon] iMessage could not deliver message %s: %s", message.get("id"),
                           (message.get("failure") or {}).get("code"))
            return
        if event.type != "message.received":
            logger.debug("[photon] ignoring %s event", event.type)
            return
        message = photon_auth._data(event)["data"]["object"]
        message_id = message.get("id")
        if message.get("platform") != "imessage" or not message_id or self._dedup.is_duplicate(message_id):
            return
        route = _route_of(message)
        if route is None:
            logger.warning("[photon] received message %s has no space or agent; ignoring it", message_id)
            return
        content = message.get("content") or {}
        if content.get("type") in _SIGNAL_CONTENT_TYPES:
            logger.debug("[photon] ignoring %s content", content["type"])
            return
        handle = (message.get("sentBy") or {}).get("handle") or ""
        if self._api is not None:
            self._api.remember(route, handle if route.direct else None)  # a number names its DM, never a group
        # A group voice note may wait on gate-time STT: run it off the stream loop, FIFO per chat, so it
        # delays only its own chat, and a running-agent escape hatch (/stop) never waits behind it.
        # Its cursor is saved when it is queued: a gateway stopped before it runs drops it.
        transcribes = (not route.direct and self.require_mention and _carries_voice(content)
                       and voice_mention_gate_enabled(self.config.extra))
        work = chat_ordered_work(self)
        command = content.get("type") == "text" and bypasses_chat_order(self._clean_mention_text(_typed_text(content)))
        if transcribes or (work.busy(route.space_id) and not command):
            while len(self._ordered) >= _MAX_ORDERED_EVENTS:  # the SDK holds later events meanwhile
                await asyncio.wait(self._ordered, return_when=asyncio.FIRST_COMPLETED)
            task = work.submit(route.space_id, lambda: self._handle_received(message, route, handle), transcribes=transcribes)
            self._ordered.add(task)
            task.add_done_callback(self._ordered.discard)
            return
        await self._handle_received(message, route, handle)

    async def _handle_received(self, message: dict[str, Any], route: _Route, handle: str) -> None:
        await self._deliver_message(message, route, handle)
        if route.direct and self._api is not None and _read_receipts_enabled():  # iMessage groups have none
            try:
                await self._api.mark_read(route)
            except photon_auth.PhotonError as e:
                logger.debug("[photon] read receipt for %s failed: %s", message["id"], e)

    async def _deliver_message(self, message: dict[str, Any], route: _Route, handle: str) -> None:
        content = message.get("content") or {}
        user_id = handle or (message.get("sentBy") or {}).get("id")
        source = self.build_source(chat_id=route.space_id, chat_name=message["space"].get("name") or route.space_id,
                                   chat_type="dm" if route.direct else "group",
                                   user_id=user_id, user_name=user_id or None, message_id=message["id"])
        reply: dict[str, Any] = {}
        if parent_id := message.get("parentMessageId"):
            stored = await asyncio.to_thread(_lookup_sent_text, route.space_id, parent_id)
            reply = {"reply_to_message_id": parent_id, "reply_to_text": stored,
                     "reply_to_is_own_message": parent_id in self._sent_message_ids or stored is not None}
        # Only a tapback on a message we sent is meant for the agent, and it never carries a wake word.
        reaction = content.get("type") == "reaction"
        if reaction and not reply.get("reply_to_is_own_message"):
            logger.debug("[photon] ignoring a reaction to a message we didn't send")
            return
        # Mention gate BEFORE normalising: a dropped group message must not download attachments. A
        # voice note can only say the wake word out loud, so the opt-in spoken gate listens to it.
        gated = not route.direct and self.require_mention and not reaction
        typed = gated and (self._message_matches_mention_patterns(_typed_text(content))
                           or _mentions_line(content, route.sender_id))
        spoken = gated and not typed and _carries_voice(content) and voice_mention_gate_enabled(self.config.extra)
        if gated and not (typed or spoken):
            logger.debug("[photon] ignoring group message (require_mention=true, no mention pattern matched)")
            return
        text, mtype, media_urls, media_types = await self._normalize(content)
        if spoken:
            # Only the audio enters STT; a rejected payload's other downloads are deleted with it.
            audio = [url for url, mime in zip(media_urls, media_types) if mime.lower().startswith("audio/")]
            if not await spoken_mention_clips(audio, self._mention_patterns, adapter=self, source=source):
                for path in set(media_urls) - set(audio):
                    with contextlib.suppress(OSError):
                        await asyncio.to_thread(Path(path).unlink)
                logger.debug("[photon] ignoring group voice note (require_mention=true, no wake word spoken)")
                return
            mtype = MessageType.VOICE  # speech admitted it: a document-first payload must still reach STT
        if gated:
            text = self._clean_mention_text(text)
        await self.handle_message(MessageEvent(
            text=text, message_type=mtype, source=source, message_id=message["id"], raw_message=message,
            timestamp=_parse_timestamp(message.get("createdAt") or ""), media_urls=media_urls,
            media_types=media_types, **reply))

    async def _normalize(self, content: dict[str, Any]) -> _Normalized:
        ctype = content.get("type")
        if ctype == "text":
            return _typed_text(content), MessageType.TEXT, [], []
        if ctype in _ATTACHMENT_CONTENT_TYPES:
            return await self._fetch_attachment(content)
        if ctype == "group":
            return _merge_parts([await self._normalize(p) for p in _content_parts(content)
                                 if p.get("type") not in _SIGNAL_CONTENT_TYPES])
        if ctype == "reaction":
            return _reaction_text(content), MessageType.TEXT, [], []
        if ctype == "app":
            return _app_card_text(content), MessageType.TEXT, [], []
        return f"[Photon content type not handled: {ctype}]", MessageType.TEXT, [], []

    async def _fetch_attachment(self, content: dict[str, Any]) -> _Normalized:
        attachment_id = str(content.get("attachmentId") or "")
        data, mime, name = None, "", attachment_id
        if self._api is not None:
            try:
                data, mime, name = await self._api.download(attachment_id)
            except photon_auth.PhotonError as e:
                logger.warning("[photon] could not download attachment %s: %s", attachment_id, e)
        # iMessage voice notes are CAF, so the MIME and name are signals too.
        is_voice = content.get("type") == "voice" or mime == "audio/x-caf" or name.lower().endswith(".caf")
        mtype = MessageType.VOICE if is_voice else _attachment_message_type(mime)
        label = "voice" if is_voice else str(content.get("type"))
        cached = await asyncio.to_thread(_cache_attachment, data, name, mime, is_voice=is_voice) if data else None
        if cached:
            if is_voice and not mime.lower().startswith("audio/"):  # cached as audio, so typed as audio for STT
                mime = "audio/x-caf" if name.lower().endswith(".caf") else "audio/mp4"
            return f"({label})", mtype, [cached], [mime or "application/octet-stream"]
        return f"[Photon {label} received: {name} ({mime or 'unknown MIME'})]", mtype, [], []

    # -- Outbound --------------------------------------------------------------------------------

    def format_message(self, content: str) -> str:
        return _formatted(content)

    def _quoted(self, route: _Route, reply_to: Optional[str]) -> Optional[str]:
        """Quote the message being answered in a group, where several people talk; never in a DM."""
        if route.direct or self.config.reply_to_mode == "off" or not (reply_to or "").startswith("pho_msg_"):
            return None
        return reply_to

    async def _deliver(self, chat_id: str, send: Callable[[_PhotonApi, _Route], Awaitable[str]], *,
                       sent_text: str) -> SendResult:
        api = self._api
        if api is None:
            return SendResult(success=False, error="Photon adapter not connected", retryable=True)
        try:
            route = await api.route(chat_id)
            message_id = await send(api, route)
        except (photon_auth.PhotonError, _Unsendable, OSError) as e:
            return _send_failure(e)
        if message_id:
            bounded_put(self._sent_message_ids, message_id, time.time(), _SENT_IDS_MAX)
        await _record_sent_text_async(route.space_id, message_id, sent_text)
        return SendResult(success=True, message_id=message_id)

    async def send(self, chat_id: str, content: str, reply_to: Optional[str] = None,
                   metadata: Optional[dict[str, Any]] = None) -> SendResult:
        result = SendResult(success=False, error="empty message")
        for chunk in self.truncate_message(self.format_message(content), self.MAX_MESSAGE_LENGTH):
            result = await self._deliver(
                chat_id, lambda api, route, text=chunk, parent=reply_to: api.send_text(route, text, self._quoted(route, parent)),
                sent_text=chunk)
            if not result.success:
                return result
            reply_to = None  # only the first part quotes
        return result

    def _send_retry_is_final(self, result: SendResult) -> bool:
        raw = result.raw_response
        return isinstance(raw, dict) and raw.get("final") is True

    async def _send_file(self, chat_id: str, path: str, caption: Optional[str], reply_to: Optional[str], *,
                         name: Optional[str] = None, voice: bool = False) -> SendResult:
        """Send a local file, then its caption as a text of its own: iMessage files carry none."""
        # The gateway already validated the source of this delivery's private copy.
        safe_path = path if path in self.staged_media_paths.get() else self.validate_media_delivery_path(path)
        if not safe_path:
            return SendResult(success=False, error=f"unsafe or missing attachment path: {path}")
        result = await self._deliver(
            chat_id, lambda api, route: api.send_file(route, safe_path, name=name, voice=voice,
                                                      parent=self._quoted(route, reply_to)),
            sent_text=_attachment_label("voice" if voice else "attachment", name or Path(safe_path).name))
        if result.success and caption:
            text = await self.send(chat_id, caption)
            if not text.success:
                logger.warning("[photon] sent a file but not its caption: %s", text.error)
        return result

    async def send_image(self, chat_id: str, image_url: str, caption: Optional[str] = None,
                         reply_to: Optional[str] = None, metadata: Optional[dict[str, Any]] = None) -> SendResult:
        from gateway.platforms.base import cache_image_from_url
        try:
            local_path = await cache_image_from_url(image_url)
        except Exception:  # health: allow BLE001 -- an unfetchable URL is sent as text instead
            logger.warning("[photon] could not fetch an image; sending the link instead", exc_info=True)
            return await super().send_image(chat_id, image_url, caption, reply_to)
        return await self._send_file(chat_id, local_path, caption, reply_to)

    async def send_image_file(self, chat_id: str, image_path: str, caption: Optional[str] = None,
                              reply_to: Optional[str] = None, metadata: Optional[dict[str, Any]] = None,
                              **kwargs) -> SendResult:
        return await self._send_file(chat_id, str(image_path), caption, reply_to)

    async def send_voice(self, chat_id: str, audio_path: str, caption: Optional[str] = None,
                         reply_to: Optional[str] = None, metadata: Optional[dict[str, Any]] = None,
                         **kwargs) -> SendResult:
        return await self._send_file(chat_id, str(audio_path), caption, reply_to, voice=True)

    async def send_video(self, chat_id: str, video_path: str, caption: Optional[str] = None,
                         reply_to: Optional[str] = None, metadata: Optional[dict[str, Any]] = None,
                         **kwargs) -> SendResult:
        return await self._send_file(chat_id, str(video_path), caption, reply_to)

    async def send_document(self, chat_id: str, file_path: str, caption: Optional[str] = None,
                            file_name: Optional[str] = None, reply_to: Optional[str] = None,
                            metadata: Optional[dict[str, Any]] = None, **kwargs) -> SendResult:
        return await self._send_file(chat_id, str(file_path), caption, reply_to, name=file_name)

    async def send_typing(self, chat_id: str, metadata=None) -> None:
        now = time.monotonic()
        last = self._typing_last_sent.get(chat_id)
        if last is not None and now - last < _TYPING_COOLDOWN_SECONDS:
            return
        self._typing_last_sent[chat_id] = now
        await self._set_typing(chat_id, True)

    async def stop_typing(self, chat_id: str) -> None:
        self._typing_last_sent.pop(chat_id, None)
        await self._set_typing(chat_id, False)

    async def _set_typing(self, chat_id: str, active: bool) -> None:
        if self._api is None:
            return
        try:
            await self._api.set_typing(await self._api.route(chat_id), active)
        except (photon_auth.PhotonError, _Unsendable) as e:
            logger.debug("[photon] typing=%s failed: %s", active, e)

    # -- Reactions: 👀 while the agent works, then 👍/👎 (base.on_processing_complete), opt-in as on Spectrum ---

    _OK_EMOJI = "👍"
    _FAIL_EMOJI = "👎"

    def _reactions_enabled(self) -> bool:
        return str(_get_scoped_secret("PHOTON_REACTIONS", "false")).strip().lower() in {"true", "1", "yes", "on"}

    async def on_processing_start(self, event: MessageEvent) -> None:
        if self._reactions_enabled() and event.message_id:
            await self._add_reaction(event.source.chat_id, event.message_id, "👀")

    async def _add_reaction(self, chat_id: str, message_id: str, emoji: str) -> bool:
        """Tapback ``emoji`` onto a message. False when Photon refuses: a missing tapback is no reason to fail."""
        if self._api is None:
            return False
        name = _TAPBACK_NAMES.get(emoji)
        content = {"type": "reaction", "kind": "native" if name else "emoji", "reaction": name or emoji}
        try:
            reaction_id = await self._api.send(await self._api.route(chat_id), content, message_id)
        except (photon_auth.PhotonError, _Unsendable) as e:
            logger.debug("[photon] reaction to %s failed: %s", message_id, e)
            return False
        bounded_put(self._reaction_ids, message_id, reaction_id, _SENT_IDS_MAX)
        return True

    async def _remove_reaction(self, chat_id: str, message_id: str) -> bool:
        """Withdraw our tapback from a message; False when this gateway put none on it."""
        reaction_id = self._reaction_ids.pop(message_id, None)
        if self._api is None or not reaction_id:
            return False
        try:
            await self._api._call("delete_message", messageId=reaction_id)
        except photon_auth.PhotonError as e:
            logger.debug("[photon] removing the reaction to %s failed: %s", message_id, e)
            return False
        return True

    async def get_chat_info(self, chat_id: str) -> dict[str, Any]:
        """Photon's space id is opaque; its kind is known once the chat has been used."""
        route = self._api._routes.get(chat_id) if self._api is not None else None
        return {"name": chat_id, "type": "group" if route and not route.direct else "dm", "id": chat_id}


# -- Standalone (out-of-process) send for cron deliveries when the gateway is not co-resident -----

async def standalone_send(
    pconfig: PlatformConfig, chat_id: str, message: str, *,
    thread_id: Optional[str] = None,
    media_files: Optional[list] = None,
    force_document: bool = False,
) -> dict[str, Any]:
    if not await asyncio.to_thread(load_sdk):
        return send_error("Photon's Python client (the `photon` extra) is not installed")
    project_id, api_key = photon_auth.load_runtime_credentials(pconfig.extra)
    if not (project_id and api_key):
        return send_error("PHOTON_PROJECT_ID and PHOTON_API_KEY are required. Run: hermes photon setup")
    api = _PhotonApi(project_id, api_key)
    last_message_id: Optional[str] = None
    try:
        route = await api.route(chat_id)
        for chunk in BasePlatformAdapter.truncate_message(_formatted(message), _MAX_MESSAGE_LENGTH) if message else []:
            last_message_id = await api.send_text(route, chunk)  # text first, so it leads the conversation
            await _record_sent_text_async(route.space_id, last_message_id, chunk)
        # media_files is List[Tuple[path, is_voice]] (filter_media_delivery_paths).
        for media_path, is_voice in media_files or []:
            # As in _send_file: the sender already validated this delivery's private copy.
            path = str(media_path)
            safe_path = (path if path in BasePlatformAdapter.staged_media_paths.get()
                         else BasePlatformAdapter.validate_media_delivery_path(path))
            if not safe_path:
                logger.warning("[photon] standalone send skipping unsafe path")
                continue
            last_message_id = await api.send_file(route, safe_path, voice=is_voice and not force_document)
            await _record_sent_text_async(route.space_id, last_message_id, _attachment_label(
                "voice" if is_voice else "attachment", Path(safe_path).name))
    except (photon_auth.PhotonError, _Unsendable, OSError) as e:
        return send_error(_send_failure(e).error)
    return {"success": True, "message_id": last_message_id}
