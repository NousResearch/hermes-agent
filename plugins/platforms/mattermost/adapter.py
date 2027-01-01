"""Mattermost gateway adapter — REST API v4 + WebSocket via aiohttp (no Mattermost SDK).

Environment variables:
    MATTERMOST_URL              Server URL (e.g. https://mm.example.com)
    MATTERMOST_TOKEN            Bot token or personal-access token
    MATTERMOST_ALLOWED_USERS    Comma-separated user IDs
    MATTERMOST_HOME_CHANNEL     Channel ID for cron/notification delivery
"""

from __future__ import annotations

import asyncio
import functools
import json
import logging
import mimetypes
import os
import re
from dataclasses import dataclass
from pathlib import Path
from time import monotonic
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple
from urllib.parse import quote as _quote
from urllib.request import url2pathname

from gateway.config import Platform, PlatformConfig
from gateway.platforms.helpers import MessageDeduplicator
from gateway.platforms.helpers import cancel_task, authorization_ready
from gateway.platforms.base import gateway_trust_env, BasePlatformAdapter, SendResult, safe_url_for_log
from gateway.platforms.event import MessageEvent, MessageType
from gateway.platforms._shared import (
    NONE, PARTIAL, UNCERTAIN, DeliveryOutcome, apply_yaml_bridge as _apply_yaml_bridge,
    env_is_connected as _env_is_connected,
    extra_or_secret as _extra_or_secret, get_scoped_secret as _get_scoped_secret,
    send_error
)

logger = logging.getLogger(__name__)

_Metadata = Optional[dict[str, Any]]

# Server default is 16383, but 4000 is the practical limit for readable messages.
MAX_POST_LENGTH = 4000
_MIN_POST_LENGTH, _SERVER_POST_LENGTH = 500, 16383


def _resolve_max_post_length(extra: Optional[dict[str, Any]] = None) -> int:
    """The profile's ``mattermost.max_post_length`` (config.yaml only, never env): 500..16383 are
    used, larger values clamp to 16383, anything else (invalid, below 500) falls back to 4000."""
    raw = (extra or {}).get("max_post_length")
    if isinstance(raw, bool) or not isinstance(raw, (int, str)):
        return MAX_POST_LENGTH
    try:
        limit = int(raw)
    except ValueError:
        return MAX_POST_LENGTH
    return min(limit, _SERVER_POST_LENGTH) if limit >= _MIN_POST_LENGTH else MAX_POST_LENGTH


def _source_slices(text: str, limit: int) -> list[str]:
    """Undecorated slices of ``text`` of at most ``limit`` chars (cut after a newline, else a space,
    in the window's second half). They concatenate to ``text``, so any receipt prefix is a prefix
    of the caller's source."""
    slices = []
    while len(text) > limit:
        cut = text.rfind("\n", limit // 2, limit)
        cut = (cut if cut >= 0 else text.rfind(" ", limit // 2, limit)) + 1 or limit
        slices.append(text[:cut])
        text = text[cut:]
    return [*slices, text]


def _text_slices(text: str, limit: int) -> tuple[list[str], list[str]]:
    """Source slices for receipts and their wire text. Keep the native Markdown splitter for
    fences, inline code, tables and links; plain text needs no decorations."""
    if len(text) > limit and any(mark in text for mark in ("`", "|", "](")):
        ends: list[int] = []
        chunks = BasePlatformAdapter.truncate_message(text, limit, source_ends=ends)
        if all(len(chunk) <= limit for chunk in chunks):  # even a pathological opener must fit
            return [text[start:end] for start, end in zip([0, *ends[:-1]], ends, strict=True)], chunks
    slices = _source_slices(text, limit)
    return slices, slices


# Channel type codes returned by the Mattermost API ("P" private → treat as group).
_CHANNEL_TYPE_MAP = {"D": "dm", "G": "group", "P": "group", "O": "channel"}

_MATTERMOST_DISABLE_MENTIONS_PROPS = {"disable_mentions": True}

_RECONNECT_BASE_DELAY, _RECONNECT_MAX_DELAY, _RECONNECT_JITTER = 2.0, 60.0, 0.2  # exponential backoff

_USER_BOT_CACHE_TTL = 60.0  # Mattermost admins can convert accounts in place.
_USER_BOT_LOOKUP_TIMEOUT = 1.0  # The WebSocket processes inbound events serially.
_USER_BOT_FAILURE_TTL = 10.0
_USER_BOT_CACHE_SIZE = 4096

_EXPLICIT_THREAD_ERROR = "Mattermost explicit thread could not be verified in the selected channel"
_POST_WITH_FILE_ERROR = "Failed to post with file"
_POST_DELIVERY_UNCERTAIN = "Mattermost post delivery uncertain (no acknowledgement)"
_THREAD_FALLBACK_WARNING = "⚠️ Mattermost thread delivery failed; posting final reply in channel.\n\n"
_MEDIA_MSG_TYPES = (("image/", MessageType.PHOTO), ("audio/", MessageType.VOICE))  # first match wins
_INBOUND_CACHE_EXT = {"image/": ".png", "audio/": ".ogg"}  # mime prefix → default extension for cached media
_FILE_ID_RE = re.compile(r"[A-Za-z0-9_-]+")


def _with_mentions_disabled(payload: dict[str, Any]) -> dict[str, Any]:
    """Return a post payload that prevents Mattermost from firing mentions."""
    props, disable = payload.get("props"), _MATTERMOST_DISABLE_MENTIONS_PROPS
    payload["props"] = {**props, **disable} if isinstance(props, dict) else dict(disable)
    return payload


def _channel_id_set(raw: Any) -> set:
    """Parse a list or comma-separated string of channel IDs into a stripped set."""
    items = raw if isinstance(raw, list) else str(raw).split(",")
    return {str(c).strip() for c in items if str(c).strip()}


@dataclass(frozen=True)
class _PostAck:
    """One ``POST /posts`` outcome. ``ok``: a usable post id. ``uncertain``: a 5xx, a 2xx without a
    usable id, or a lost response — the post may exist, so it is never sent again. ``rejected``: a
    4xx (the request's own status/body decide a thread fallback). ``not_sent``: the connection
    never opened."""
    state: Literal["ok", "uncertain", "rejected", "not_sent"]
    post_id: str = ""
    status: Optional[int] = None
    body: str = ""

    def as_data(self) -> dict[str, Any]:
        """The adapter's post-data shape: ``id`` on success, else one failure marker."""
        if self.state == "rejected":
            return {"_rejected": True, "_post_rejection_status": self.status,
                    "_post_broken_thread_root": _is_broken_thread_root(self.status, self.body)}
        return {"ok": {"id": self.post_id}, "uncertain": {"_delivery_uncertain": True},
                "not_sent": {"_not_sent": True}}[self.state]


def _usable_post_id(data: Any) -> str:
    post_id = data.get("id") if isinstance(data, dict) else None
    return post_id if isinstance(post_id, str) and post_id.strip() else ""


async def _post_ack(request: Callable[[], Any]) -> _PostAck:
    """Classify one ``POST /posts``; ``request()`` returns the unentered aiohttp request context.
    The single classifier for gateway, direct and scheduled sends."""
    import aiohttp
    status, data = None, None
    try:
        async with request() as resp:
            status = resp.status
            if status >= 500:
                return _PostAck("uncertain", status=status)
            if status >= 400:
                return _PostAck("rejected", status=status, body=await resp.text() or "")
            data = await resp.json()
    except asyncio.CancelledError:
        raise
    except aiohttp.ClientConnectorError:
        return _PostAck("not_sent")
    except Exception as exc:  # health: allow BLE001 -- any transport/body error after the request left
        logger.warning("Mattermost post acknowledgement lost (status=%s): %s", status, type(exc).__name__)
        if not _usable_post_id(data):
            known_rejection = status is not None and 400 <= status < 500
            return _PostAck("rejected" if known_rejection else "uncertain", status=status)
    post_id = _usable_post_id(data)
    return _PostAck("ok", post_id=post_id, status=status) if post_id else _PostAck("uncertain", status=status)


def _is_broken_thread_root(status: Optional[int], body: str) -> bool:
    """True only for a clear invalid/missing thread root in THIS request's own 400/404 body."""
    body = (body or "").lower()
    if status not in {400, 404} or not body:
        return False
    return (any(marker in body for marker in ("root_id", "rootid", "root id", "thread", "post"))
            and any(marker in body for marker in ("invalid", "not found", "does not exist", "missing")))


def _data_ids(data: dict[str, Any]) -> list[str]:
    return list(data.get("message_ids") or ([str(data["id"])] if data.get("id") else []))


def _post_result(data: dict[str, Any], error: str) -> SendResult:
    """One logical post's SendResult with every acknowledged id (``message_id`` is the last). A failure
    carries the classifier's ``raw_response["delivery"]`` (``gateway.platforms._shared`` states), which
    send_message projects like the standalone sender's: refused or never opened = nothing sent."""
    data = data or {}
    if data.get("_explicit_thread_invalid"):
        error = _EXPLICIT_THREAD_ERROR
    ids, ok, uncertain = _data_ids(data), bool(data.get("id")), bool(data.get("_delivery_uncertain"))
    known = PARTIAL if ids else UNCERTAIN if uncertain else NONE if data.get("_rejected") or data.get("_not_sent") else ""
    return SendResult(
        success=ok, message_id=ids[-1] if ids else None, continuation_message_ids=tuple(ids[:-1]),
        error=None if ok else (_POST_DELIVERY_UNCERTAIN if uncertain else error),
        raw_response=None if ok else {"message_ids": ids, **({"delivery_uncertain": True} if uncertain else {}),
                                      **({"delivery_rejected": True} if data.get("_rejected") else {}),
                                      **({"delivery_not_sent": True} if data.get("_not_sent") else {}),
                                      **({"delivery": known} if known else {})},
        retryable=not ok and not ids and bool(data.get("_not_sent")))


def _post_was_rejected(data: dict[str, Any]) -> bool:
    """Only a response-bound rejection with no acknowledged or uncertain content permits recovery."""
    return (data.get("_post_rejection_status") in {400, 403, 404, 413, 422}
            and not data.get("id") and not data.get("message_ids") and not data.get("_delivery_uncertain"))


def _visible_file_post_name(name: Any, max_len: int = 160) -> str:
    """Compact filename label that cannot create an accidental mention."""
    label = re.sub(r"\s+", " ", str(name or "")).strip().replace("@", "@\u200b")
    return label if len(label) <= max_len else f"{label[:max_len - 3]}..."


def _file_post_message(caption: Optional[str], filenames: list[str]) -> str:
    """Preserve explicit captions; only fallback filenames are normalized."""
    if caption:
        return caption
    # Five generated labels must fit even the smallest supported post budget (500).
    # A fixed floor keeps file delivery independent of configurable-limit support.
    name_budget = min(160, 501 // max(1, len(filenames)) - 3)
    labels = [_visible_file_post_name(name, name_budget) for name in filenames]
    return "\n".join(f"📎 {label}" for label in labels if label) or "📎 Attachment"


def _media_delivery_receipt(chat_id, total, delivered, message_ids, error=None):
    """Direct-send success requires all requested work and an acknowledged post."""
    if delivered != total and not error:
        error = "Not all requested Mattermost media were delivered"
    if not message_ids and not error:
        error = "No deliverable Mattermost media"
    result = {"success": not error, "platform": "mattermost", "chat_id": chat_id,
              "message_id": message_ids[-1] if message_ids else None,
              "message_ids": list(message_ids), "total_media": total, "delivered_media": delivered,
              "failed_media": total - delivered,
              "media_delivered": bool(delivered), "partial_failure": bool(error and message_ids)}
    if error:
        outcome = DeliveryOutcome()
        for post_id in message_ids:
            outcome.landed(post_id)
        result.update(outcome.failure(send_error(error), never_sent=True))
        result.pop("retryable", None)
    elif len(message_ids) > 1:
        result["delivered_message_ids"] = list(message_ids)
    return result


def _media_path(descriptor):
    if isinstance(descriptor, dict):
        return descriptor.get("path")
    if isinstance(descriptor, (tuple, list)):
        return descriptor[0] if descriptor else None
    return descriptor


def _url_filename(url: str, fallback: str) -> str:
    return url.rsplit("/", 1)[-1].split("?")[0] or fallback


def _url_and_token(config) -> tuple[str, str]:
    """(server URL, token): ``config`` first, MATTERMOST_URL / MATTERMOST_TOKEN env fallback."""
    extra = getattr(config, "extra", {}) or {}
    return (extra.get("url") or _get_scoped_secret("MATTERMOST_URL", ""),
            getattr(config, "token", None) or _get_scoped_secret("MATTERMOST_TOKEN", ""))


def _explicit_thread(metadata: _Metadata) -> bool:
    return bool(isinstance(metadata, dict) and
                (metadata.get("explicit_thread") or metadata.get("mattermost_explicit_thread")))


async def _verified_thread_root(post_id: str, channel_id: str, fetch_post) -> str:
    """Trust a selected post's root only when the server confirms its identity and channel."""
    try:
        post = await fetch_post(post_id)
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        raise ValueError(_EXPLICIT_THREAD_ERROR) from exc
    if not isinstance(post, dict) or post.get("id") != post_id or post.get("channel_id") != channel_id:
        raise ValueError(_EXPLICIT_THREAD_ERROR)
    root = post.get("root_id") or post_id
    if not isinstance(root, str) or not root.strip() or post.get("delete_at"):
        raise ValueError(_EXPLICIT_THREAD_ERROR)
    return root


def check_mattermost_requirements() -> bool:
    """Return True if the Mattermost adapter runtime dependency is available."""
    try:
        import aiohttp
        return True
    except ImportError:
        logger.warning("Mattermost: aiohttp not installed")
        return False


def validate_mattermost_config(config: PlatformConfig) -> bool:
    """Return True when Mattermost has enough config to connect."""
    url, token = _url_and_token(config)
    if not token.strip():
        logger.debug("Mattermost: MATTERMOST_TOKEN not set")
        return False
    if not url.strip():
        logger.warning("Mattermost: MATTERMOST_URL not set")
        return False
    return True


class MattermostAdapter(BasePlatformAdapter):
    """Gateway adapter for Mattermost (self-hosted or cloud)."""

    MAX_MESSAGE_LENGTH = MAX_POST_LENGTH  # safe default for lightweight/test instances that bypass __init__
    splits_long_messages = True  # send()/edit_message() slice at the profile's max_post_length
    serial_receive_loop = True  # the WebSocket loop awaits each event before reading the next
    # A stream send whose acknowledgement was lost owns exactly its attempted text (see
    # StreamFallbackMixin._continuation_text): only later text follows, a rewrite is labelled.
    SUFFIX_ONLY_AFTER_UNCERTAIN_SEND = True
    # Posts may be as short as 500: a streamed frame keeps room for its cursor and closing fence.
    STREAM_FRAME_FITS_SMALL_LIMIT = True

    def __init__(self, config: PlatformConfig):
        super().__init__(config, Platform.MATTERMOST)
        self.MAX_MESSAGE_LENGTH = _resolve_max_post_length(config.extra)
        self._base_url, self._token = _url_and_token(config)
        self._base_url = self._base_url.rstrip("/")
        self._bot_user_id = self._bot_username = ""
        self._session: Any = None  # aiohttp.ClientSession for the configured server, wherever it redirects
        self._media_session: Any = None  # links from messages: checks every address it dials; opened with _session
        self._ws: Any = None  # aiohttp.ClientWebSocketResponse
        self._ws_task: Optional[asyncio.Task] = None
        self._reconnect_task: Optional[asyncio.Task] = None
        self._closing = False
        # Reply mode: "thread" to nest replies, "off" for flat messages.
        self._reply_mode: str = (
            config.extra.get("reply_mode", "") or _get_scoped_secret("MATTERMOST_REPLY_MODE", "off")).lower()
        self._user_is_bot_cache: dict[str, tuple[float, bool]] = {}
        self._dedup = MessageDeduplicator()

    def _is_configured_bot_user(self, user_id: str) -> bool:
        """Whether the operator marked this sender as a bot via MATTERMOST_BOT_USERS."""
        return str(user_id) in _channel_id_set(_get_scoped_secret("MATTERMOST_BOT_USERS", ""))

    async def _sender_is_bot(self, user_id: str) -> bool:
        """Use Mattermost account identity, not properties of individual posts."""
        if not isinstance(user_id, str) or not user_id or self._session is None:
            return False
        cached = self._user_is_bot_cache.get(user_id)
        if cached is not None and monotonic() < cached[0]:
            return cached[1]
        try:
            async with asyncio.timeout(_USER_BOT_LOOKUP_TIMEOUT):
                user = await self._api_get(f"users/{_quote(user_id, safe='')}")
        except (TimeoutError, ValueError):
            # The REST helper already handles HTTP and aiohttp client errors.
            user = None
        is_bot = user.get("is_bot", False) if isinstance(user, dict) and user.get("id") == user_id else None
        # Remember failures briefly so a bad account response does not delay every subsequent post.
        ttl = _USER_BOT_CACHE_TTL if isinstance(is_bot, bool) else _USER_BOT_FAILURE_TTL
        if user_id not in self._user_is_bot_cache and len(self._user_is_bot_cache) >= _USER_BOT_CACHE_SIZE:
            self._user_is_bot_cache.pop(next(iter(self._user_is_bot_cache)))
        self._user_is_bot_cache[user_id] = (monotonic() + ttl, is_bot is True)
        return is_bot is True

    # --- HTTP helpers ---

    def _headers(self) -> dict[str, str]:
        return {**self._auth_header(), "Content-Type": "application/json"}

    def _auth_header(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._token}"}

    async def _api(self, method: str, path: str, payload: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        """{method} /api/v4/{path}; ``POST posts`` returns its own request's ``_PostAck.as_data()``."""
        import aiohttp
        if ".." in path:
            logger.error("MM API path traversal blocked: %s", path)
            return {}
        url = f"{self._base_url}/api/v4/{path.lstrip('/')}"
        kwargs: dict[str, Any] = {"headers": self._headers()}
        if payload is not None:
            kwargs["json"] = payload
        if method != "PUT":  # PUT relies on the session default timeout
            kwargs["timeout"] = aiohttp.ClientTimeout(total=30)
        if method == "POST" and path == "posts":
            ack = await _post_ack(functools.partial(self._session.post, url, **kwargs))
            if ack.state != "ok":
                logger.error("MM API POST posts → %s (status %s): %s", ack.state, ack.status, ack.body[:200])  # health: allow HX017 -- server error body, not a message
            return ack.as_data()
        try:
            async with getattr(self._session, method.lower())(url, **kwargs) as resp:
                if resp.status >= 400:
                    body = await resp.text()
                    logger.error("MM API %s %s → %s: %s", method, path, resp.status, body[:200])  # health: allow HX017 -- server error body, not a message
                    return {}
                return await resp.json()
        except aiohttp.ClientError as exc:
            logger.error("MM API %s %s network error: %s", method, path, exc)
            return {}

    async def _api_get(self, path: str) -> dict[str, Any]:
        return await self._api("GET", path)

    async def _api_post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        return await self._api("POST", path, payload)

    def _send_retry_is_final(self, result: SendResult) -> bool:
        """A post whose acknowledgement was lost may already be in the channel: never retried."""
        raw = result.raw_response
        return isinstance(raw, dict) and bool(raw.get("delivery_uncertain"))

    async def _post_preserving_thread(
        self, chat_id: str, payload: dict[str, Any], metadata: _Metadata) -> dict[str, Any]:
        """Post one slice; a notify-worthy post refused for ITS OWN broken thread root falls back
        flat. Returns the post data with every acknowledged id (a separate warning's too)."""
        data = await self._api_post("posts", payload)
        broken_root = data.pop("_post_broken_thread_root", False)
        if (data.get("id") or not broken_root or "root_id" not in payload
                or not (isinstance(metadata, dict) and metadata.get("notify")) or _explicit_thread(metadata)):
            return data
        flat = {k: v for k, v in payload.items() if k != "root_id"}
        warning, message = self.warning_text(_THREAD_FALLBACK_WARNING) or "", str(flat.get("message") or "")
        logger.warning("Mattermost: falling back to flat channel delivery for notify-worthy post in %s", chat_id)
        if not warning.strip() or len(warning) + len(message) <= self.MAX_MESSAGE_LENGTH:
            data = await self._api_post("posts", {**flat, "message": (warning if warning.strip() else "") + message})
            return {**data, "_fallback_root_id": data.get("id")}
        # The slice already fills the post: the warning goes first, on its own, files stay with the slice.
        # The refused content is not in the channel, so it goes out once even when the warning is not
        # acknowledged; the content's own outcome decides the result, the warning keeps only its id.
        notice = await self._api_post("posts", _with_mentions_disabled({"channel_id": chat_id, "message": warning.rstrip()}))
        data = await self._api_post("posts", flat)
        # Continue under the actual channel post. A warning alone can anchor recovery,
        # but its ID is never evidence that any report text was delivered.
        return {**data, "message_ids": [*_data_ids(notice), *_data_ids(data)],
                "_fallback_root_id": data.get("id") or notice.get("id")}

    async def _thread_root(self, reply_to: Optional[str], metadata: _Metadata, chat_id: str) -> Optional[str]:
        """Explicit destinations override reply mode and fail closed on an unverified thread."""
        explicit = _explicit_thread(metadata)
        if self._reply_mode != "thread" and not explicit:
            return None
        candidate = reply_to or (isinstance(metadata, dict) and (metadata.get("thread_id") or metadata.get("root_id")))
        if explicit:
            if not candidate:
                raise ValueError(_EXPLICIT_THREAD_ERROR)
            root = await _verified_thread_root(str(candidate), chat_id, lambda p: self._api_get(f"posts/{p}"))
            if metadata is not None and root != candidate:
                metadata["_mattermost_root"] = root  # send_message mirrors the verified thread, not a reply ID.
            return root
        return await self._resolve_root_id(str(candidate)) if candidate else None

    async def _post_slices(self, chat_id: str, slices: list[str], root_id: Optional[str], metadata: _Metadata,
                           file_ids: Optional[list[str]] = None) -> tuple[list[str], int, dict[str, Any]]:
        """POST ``slices`` in order (files ride on the last), stopping at the first one not acknowledged:
        (acknowledged IDs, slice count, stopping post data and any replacement thread root)."""
        ids: list[str] = []
        route: dict[str, Any] = {}
        for index, message in enumerate(slices):
            payload = _with_mentions_disabled({"channel_id": chat_id, "message": message})
            if file_ids is not None and index == len(slices) - 1:
                payload["file_ids"] = file_ids
            if root_id:
                payload["root_id"] = root_id
            data = await self._post_preserving_thread(chat_id, payload, metadata)
            ids.extend(_data_ids(data))
            if new_root := data.get("_fallback_root_id"):
                root_id = route["fallback_root_id"] = new_root
            if not data.get("id"):
                return ids, index, {**data, **route}
        return ids, len(slices), route

    def _send_slices(self, content: str) -> tuple[list[str], list[str]]:
        """Keep the source whole when formatting alone makes it fit."""
        formatted = self.format_message(content)
        if len(formatted) <= self.MAX_MESSAGE_LENGTH:
            return [content], [formatted]
        slices, chunks = _text_slices(content, self.MAX_MESSAGE_LENGTH)
        return slices, [self.format_message(chunk) for chunk in chunks]

    @staticmethod
    def _slices_result(slices: list[str], ids: list[str], done: int, stop: dict[str, Any], error: str) -> SendResult:
        """SendResult of a sliced send. One stopped after any acknowledged post (a slice, or a thread
        fallback's separate warning) is a partial overflow whose ``delivered_prefix`` is exact source:
        it includes a slice whose acknowledgement was lost (marked ``delivery_uncertain``, so nothing
        re-sends it) and excludes a rejected one (its tail may follow), so a lone warning claims none."""
        route = {"fallback_root_id": stop["fallback_root_id"]} if stop.get("fallback_root_id") else {}
        if done == len(slices):
            return SendResult(success=True, message_id=ids[-1] if ids else None,
                              continuation_message_ids=tuple(ids[:-1]), raw_response=route or None)
        result = _post_result({**stop, "message_ids": ids}, error)
        result.raw_response.update(route)
        if stop.get("_delivery_uncertain"):
            result.raw_response["unattempted_text"] = "".join(slices[done + 1:])
        if ids:
            lost = bool(stop.get("_delivery_uncertain"))
            if not done and not lost and (stop.get("_rejected") or stop.get("_not_sent")):
                # Preserve the warning ID for native deduplication. No report text landed.
                result.raw_response["warning_only"] = True
            result.raw_response.update(
                partial_overflow=True, last_message_id=ids[-1], delivered_chunks=done, total_chunks=len(slices),
                delivered_prefix="".join(slices[:done + lost]))
        return result

    async def _post_message(self, chat_id: str, message: str, reply_to: Optional[str], metadata: _Metadata,
                            file_ids: Optional[list[str]] = None) -> dict[str, Any]:
        """Post ``message`` (a caption: never reformatted) in bounded slices with the files on the last;
        the whole send's data with every acknowledged id."""
        try:
            root_id = await self._thread_root(reply_to, metadata, chat_id)
        except ValueError:
            return {"_explicit_thread_invalid": True, "_not_sent": True}
        slices = _source_slices(message, self.MAX_MESSAGE_LENGTH)
        ids, done, stop = await self._post_slices(chat_id, slices, root_id, metadata, file_ids)
        return {"id": ids[-1], "message_ids": ids} if done == len(slices) else {**stop, "message_ids": ids}

    async def _post_with_file(self, chat_id: str, file_id: str, caption: Optional[str], reply_to: Optional[str],
                              metadata: _Metadata) -> SendResult:
        return _post_result(await self._post_message(chat_id, caption or "", reply_to, metadata, [file_id]),
                            _POST_WITH_FILE_ERROR)

    async def _upload_file(self, channel_id: str, file_data: bytes, filename: str,
                           content_type: str = "application/octet-stream") -> Optional[str]:
        """Upload a file and return its file ID, or None on failure."""
        import aiohttp
        form = aiohttp.FormData()
        form.add_field("channel_id", channel_id)
        form.add_field("files", file_data, filename=filename, content_type=content_type)
        async with self._session.post(f"{self._base_url}/api/v4/files", headers=self._auth_header(), data=form,
                                      timeout=aiohttp.ClientTimeout(total=60)) as resp:
            if resp.status >= 400:
                body = await resp.text()
                logger.error("MM file upload → %s: %s", resp.status, body[:200])  # health: allow HX017 -- server error body, not a message
                return None
            infos = (await resp.json()).get("file_infos", [])
            return infos[0]["id"] if infos else None

    # --- Required overrides ---

    async def connect(self, *, is_reconnect: bool = False) -> bool:
        """Connect to Mattermost and start the WebSocket listener."""
        import aiohttp
        if not self._base_url or not self._token:
            logger.error("Mattermost: URL or token not configured")
            return False
        from utils.url_safety import create_ssrf_safe_aiohttp_session
        options = {"timeout": aiohttp.ClientTimeout(total=30), "trust_env": gateway_trust_env()}
        self._session = aiohttp.ClientSession(**options)
        self._media_session = create_ssrf_safe_aiohttp_session(**options)
        self._closing = False
        me = await self._api_get("users/me")
        if not me or "id" not in me:
            logger.error("Mattermost: failed to authenticate — check MATTERMOST_TOKEN and MATTERMOST_URL")
            await self._session.close()
            await self._media_session.close()
            return False
        self._bot_user_id, self._bot_username = me["id"], me.get("username", "")
        logger.info(
            "Mattermost: authenticated as @%s (%s) on %s", self._bot_username, self._bot_user_id, self._base_url)
        self._ws_task = asyncio.create_task(self._ws_loop())
        self._mark_connected()
        self._wire_plugin_handlers(None)  # plugin-registered native handlers
        return True

    async def disconnect(self) -> None:
        self._closing = True
        await cancel_task(self._ws_task)
        if self._reconnect_task and not self._reconnect_task.done():
            self._reconnect_task.cancel()
        if self._ws:
            await self._ws.close()
            self._ws = None
        for session in (self._session, self._media_session):
            if session and not session.closed:
                await session.close()
        logger.info("Mattermost: disconnected")

    async def _resolve_root_id(self, post_id: str) -> str:
        """Resolve a post_id to its thread root_id (a reply's own ID causes "Invalid RootId parameter")."""
        if not post_id:
            return post_id
        try:
            data = await self._api_get(f"posts/{post_id}")
        except TimeoutError:
            logger.warning("Mattermost thread root lookup timed out; replying to the original post")
            return post_id
        return data["root_id"] if data and data.get("root_id") else post_id

    async def send(
        self, chat_id: str, content: str, reply_to: Optional[str] = None, metadata: _Metadata = None) -> SendResult:
        """Send a message in posts of at most ``max_post_length`` (every acknowledged id is kept);
        reply_to / metadata["thread_id"] is the root post."""
        if not content:
            return SendResult(success=True)
        try:
            root_id = await self._thread_root(reply_to, metadata, chat_id)
        except ValueError:
            return _post_result({"_explicit_thread_invalid": True, "_not_sent": True}, _EXPLICIT_THREAD_ERROR)
        slices, chunks = self._send_slices(content)
        ids, done, stop = await self._post_slices(chat_id, chunks, root_id, metadata)
        result = self._slices_result(slices, ids, done, stop, "Failed to create post")
        if result.success and _explicit_thread(metadata) and root_id:
            # The delivery router copies metadata, so return the verified root to cron as well.
            result.raw_response = {"_mattermost_root": root_id, **(result.raw_response or {})}
        return result

    async def get_chat_info(self, chat_id: str) -> dict[str, Any]:
        data = await self._api_get(f"channels/{chat_id}")
        if not data:
            return {"name": chat_id, "type": "channel"}
        return {"name": data.get("display_name") or data.get("name") or chat_id,
                "type": _CHANNEL_TYPE_MAP.get(data.get("type", "O"), "channel")}

    # --- Optional overrides ---

    async def send_typing(self, chat_id: str, metadata: _Metadata = None) -> None:
        await self._api_post(f"users/{self._bot_user_id}/typing", {"channel_id": chat_id})

    async def edit_message(self, chat_id: str, message_id: str, content: str, *, finalize: bool = False,
                           metadata: _Metadata = None) -> SendResult:
        """Edit a post; an oversized edit keeps its first slice in the post and sends the rest as
        continuation posts (every acknowledged id returned, ``message_id`` the last)."""
        slices, chunks = self._send_slices(content)
        payload = _with_mentions_disabled({"message": chunks[0]})
        data = await self._api("PUT", f"posts/{message_id}/patch", payload) or {}
        if not data.get("id") or len(slices) == 1:
            return _post_result({"id": data["id"]} if data.get("id") else {}, "Failed to edit post")
        root_id = await self._thread_root(message_id, metadata, chat_id)
        ids, done, stop = await self._post_slices(chat_id, chunks[1:], root_id, metadata)
        return self._slices_result(slices, [str(data["id"]), *ids], done + 1, stop, "Failed to post edit continuation")

    async def send_image(self, chat_id: str, image_url: str, caption: Optional[str] = None,
                         reply_to: Optional[str] = None, metadata: _Metadata = None) -> SendResult:
        return await self._send_url_as_file(chat_id, image_url, caption, reply_to, "image", metadata)

    async def send_image_file(self, chat_id: str, image_path: str, caption: Optional[str] = None,
                              reply_to: Optional[str] = None, metadata: _Metadata = None, **kwargs: Any) -> SendResult:
        return await self._send_local_file(chat_id, image_path, caption, reply_to, metadata=metadata)

    async def send_document(
        self, chat_id: str, file_path: str, caption: Optional[str] = None, file_name: Optional[str] = None,
        reply_to: Optional[str] = None, metadata: _Metadata = None, **kwargs: Any) -> SendResult:
        return await self._send_local_file(chat_id, file_path, caption, reply_to, file_name, metadata)

    async def send_voice(self, chat_id: str, audio_path: str, caption: Optional[str] = None,
                         reply_to: Optional[str] = None, metadata: _Metadata = None, **kwargs: Any) -> SendResult:
        return await self._send_local_file(chat_id, audio_path, caption, reply_to, metadata=metadata)

    async def send_video(self, chat_id: str, video_path: str, caption: Optional[str] = None,
                         reply_to: Optional[str] = None, metadata: _Metadata = None, **kwargs: Any) -> SendResult:
        return await self._send_local_file(chat_id, video_path, caption, reply_to, metadata=metadata)

    def format_message(self, content: str) -> str:
        """Mattermost renders standard Markdown; reduce ![alt](url) to the bare URL (inline preview)."""
        return re.sub(r"!\[([^\]]*)\]\(([^)]+)\)", r"\2", content)

    # --- File helpers ---

    async def _invalid_media_thread(self, chat_id: str, reply_to: Optional[str], metadata: _Metadata) -> bool:
        """Reject an invalid explicit target before uploading, then recheck it at post time."""
        if _explicit_thread(metadata):
            try:
                await self._thread_root(reply_to, metadata, chat_id)
            except ValueError:
                return True
        return False

    async def _send_url_as_file(self, chat_id: str, url: str, caption: Optional[str], reply_to: Optional[str],
                                kind: str = "file", metadata: _Metadata = None) -> SendResult:
        """Download a URL and upload it as a file attachment (text fallback with the URL on failure)."""
        from gateway.platforms.base import read_httpx_body_with_limit
        from gateway.platforms.helpers import ssrf_checked_aiohttp_get
        from utils.url_safety import is_safe_url

        if await self._invalid_media_thread(chat_id, reply_to, metadata):
            return _post_result({"_not_sent": True}, _EXPLICIT_THREAD_ERROR)

        async def fallback() -> SendResult:  # the URL as text is not the media (#160210)
            sent = await self.send(chat_id, f"{caption or ''}\n{url}".strip(), reply_to, metadata=metadata)
            sent.link_fallback = True
            return sent

        safe = await asyncio.to_thread(is_safe_url, url)
        if self._closing:  # a disconnect landed during the check: the session is closed
            return SendResult(success=False, error="Not connected")
        if not safe:
            logger.warning("Mattermost: blocked unsafe URL (SSRF protection)")
            return await fallback()
        import aiohttp
        for attempt in range(3):  # retry 5xx/429 and network errors twice with linear backoff
            try:
                async with ssrf_checked_aiohttp_get(self._media_session or self._session, url, timeout=aiohttp.ClientTimeout(total=30)) as resp:
                    if (resp.status >= 500 or resp.status == 429) and attempt < 2:
                        logger.debug("Mattermost download retry %d/2 for %s (status %d)",
                                     attempt + 1, safe_url_for_log(url), resp.status)
                    elif resp.status >= 400:
                        file_data = None  # fall back outside the download's timeout scope
                        break
                    else:
                        file_data = await read_httpx_body_with_limit(
                            resp, media_type="image", body=resp.content.iter_chunked(65536))
                        ct = resp.content_type or "application/octet-stream"
                        break
            except ValueError as exc:  # over the media cap or an SSRF-blocked redirect hop; a retry would repeat it
                # Class name only, here and below: these error texts can repeat the link, and a presigned link is a credential.
                logger.warning("Mattermost: refusing %s: file too large, or a link or redirect that is not allowed (%s)",
                               safe_url_for_log(url), type(exc).__name__)
                return await fallback()
            except (TimeoutError, aiohttp.ClientError) as exc:
                if attempt == 2:
                    logger.warning("Mattermost: failed to download %s after %d attempts: %s",
                                   safe_url_for_log(url), attempt + 1, type(exc).__name__)
                    return await fallback()
            await asyncio.sleep(1.5 * (attempt + 1))
        if file_data is None:
            return await fallback()
        filename = _url_filename(url, f"{kind}.png")
        file_id = await self._upload_file(chat_id, file_data, filename, ct)
        return await self._post_with_file(
            chat_id, file_id, _file_post_message(caption, [filename]), reply_to, metadata) if file_id else await fallback()

    async def _send_local_file(
        self, chat_id: str, file_path: str, caption: Optional[str], reply_to: Optional[str],
        file_name: Optional[str] = None, metadata: _Metadata = None) -> SendResult:
        """Upload a local file and attach it to a post."""
        if await self._invalid_media_thread(chat_id, reply_to, metadata):
            return _post_result({"_not_sent": True}, _EXPLICIT_THREAD_ERROR)
        p = Path(file_path)
        if not p.exists():
            logger.warning("Mattermost: local file not found, skipping: %s", file_path)
            return SendResult(success=False, error="Local file not found")
        fname = file_name or p.name
        file_id = await self._upload_file(chat_id, p.read_bytes(), fname,
                                          mimetypes.guess_type(fname)[0] or "application/octet-stream")
        if not file_id:
            return SendResult(success=False, error="File upload failed")
        return await self._post_with_file(chat_id, file_id, _file_post_message(caption, [fname]), reply_to, metadata)

    async def _load_batch_image(self, image_url: str, index: int) -> Optional[tuple[bytes, str, str]]:
        """Read a file:// or remote image for a batch post → (data, filename, content_type), or None to skip."""
        import aiohttp
        if not image_url or "://" not in image_url:
            return None
        if image_url.startswith("file://"):
            local_path = url2pathname(image_url[5:])
            p = Path(local_path)
            if not p.exists():
                logger.warning("Mattermost: skipping missing image %s", local_path)
                return None
            return p.read_bytes(), p.name, mimetypes.guess_type(p.name)[0] or "image/png"
        from gateway.platforms.base import read_httpx_body_with_limit
        from gateway.platforms.helpers import ssrf_checked_aiohttp_get
        from utils.url_safety import is_safe_url
        if not await asyncio.to_thread(is_safe_url, image_url):
            logger.warning("Mattermost: blocked unsafe image URL in batch")
            return None
        try:
            async with ssrf_checked_aiohttp_get(self._media_session or self._session, image_url, timeout=aiohttp.ClientTimeout(total=30)) as resp:
                if resp.status >= 400:
                    logger.warning("Mattermost: failed to download image (HTTP %d): %s", resp.status,
                                   safe_url_for_log(image_url))
                    return None
                file_data = await read_httpx_body_with_limit(
                    resp, media_type="image", body=resp.content.iter_chunked(65536))
                ct = resp.content_type or "image/png"
        except Exception as dl_err:
            logger.warning("Mattermost: download failed for %s: %s", safe_url_for_log(image_url),
                           type(dl_err).__name__)
            return None
        return file_data, _url_filename(image_url, f"image_{index}.png"), ct

    async def _retry_rejected_image_batch(self, chat_id: str, file_ids: list[str], names: list[str],
                                          caption: str, metadata: _Metadata, human_delay: float,
                                          message_ids: list[str]) -> tuple[int, Optional[str]]:
        """Retry only an authoritative rejection, reusing uploaded IDs and caption once."""
        delivered = 0
        for file_id, name in zip(file_ids, names):
            if human_delay > 0:
                await asyncio.sleep(human_delay)
            single = await self._post_message(
                chat_id, _file_post_message(caption, [name]), None, metadata, [file_id])
            message_ids.extend(single.get("message_ids") or
                               ([str(single["id"])] if single.get("id") else []))
            if not single.get("id"):
                delivery_uncertain = bool(single.get("_delivery_uncertain"))
                if caption and _post_was_rejected(single):
                    # Both attempts for this caption were rejected. Earlier batches own other IDs.
                    text = await self._post_message(chat_id, caption, None, metadata)
                    message_ids.extend(text.get("message_ids") or
                                       ([str(text["id"])] if text.get("id") else []))
                    delivery_uncertain = delivery_uncertain or bool(text.get("_delivery_uncertain"))
                return delivered, (_POST_DELIVERY_UNCERTAIN if delivery_uncertain
                                   else "Mattermost single image post was not acknowledged")
            delivered += 1
            caption = ""
        return delivered, None

    async def _upload_image_batch(self, chat_id: str, images: list[tuple[str, str]], offset: int,
                                  pending_captions: list[str], metadata: _Metadata,
                                  message_ids: list[str]) -> tuple[list[str], list[str], bool, bool, Optional[str]]:
        """Collect one batch; preserve every alt text if upload stops early."""
        file_ids, names = [], []
        linked = link_uncertain = False
        for image_index, (image_url, alt_text) in enumerate(images[offset:offset + 5], start=offset):
            if alt_text:
                pending_captions.append(alt_text)
            loaded = None
            try:
                loaded = await self._load_batch_image(image_url, len(file_ids))
                if loaded is None:
                    if "://" in image_url and not image_url.startswith("file://"):
                        # The link left the reply text. Send it once without counting it as an image.
                        if alt_text:
                            pending_captions.pop()
                        sent = await self.send(chat_id, f"{alt_text}\n{image_url}" if alt_text else image_url,
                                               metadata=metadata)
                        message_ids.extend(sent.continuation_message_ids or ())
                        if sent.message_id:
                            message_ids.append(sent.message_id)
                        linked = linked or sent.success
                        link_uncertain |= self._send_retry_is_final(sent)
                    continue
                fid = await self._upload_file(chat_id, *loaded)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # health: allow BLE001 -- retain receipts without logging transport secrets
                logger.warning("Mattermost image upload failed: %s", type(exc).__name__)
                fid = None
            if not fid or loaded is None:
                pending_captions.extend(text for _, text in images[image_index + 1:] if text)
                return file_ids, names, linked, link_uncertain, "Mattermost file upload failed"
            file_ids.append(fid)
            names.append(loaded[1])
        return file_ids, names, linked, link_uncertain, None

    async def send_multiple_images(self, chat_id: str, images: list[tuple[str, str]],
                                   metadata: _Metadata = None, human_delay: float = 0.0,
                                   *, caption: Optional[str] = None) -> SendResult:
        """Post up to five files per batch, retaining receipts without replaying uncertain POSTs."""
        if await self._invalid_media_thread(chat_id, None, metadata):
            receipt = _media_delivery_receipt(chat_id, len(images), 0, [], _EXPLICIT_THREAD_ERROR)
            return SendResult(success=False, error=receipt["error"], raw_response=receipt)
        message_ids: list[str] = []
        delivered = 0
        linked = link_uncertain = False
        delivery_uncertain = False
        error = None
        upload_error = None
        caption_pending = caption
        pending_captions: list[str] = []
        try:
            for offset in range(0, len(images), 5):
                if human_delay > 0 and offset:
                    await asyncio.sleep(human_delay)
                file_ids, names, link_sent, lost, upload_error = await self._upload_image_batch(
                    chat_id, images, offset, pending_captions, metadata, message_ids)
                linked = linked or link_sent
                link_uncertain |= lost
                if upload_error:
                    # No current-batch POST was attempted; preserve pending prose below.
                    break
                if not file_ids:
                    continue
                explicit_caption = "\n".join(([caption_pending] if caption_pending else []) + pending_captions)
                body = _file_post_message(explicit_caption, names)
                data = await self._post_message(chat_id, body, None, metadata, file_ids)
                if data:
                    message_ids.extend(data.get("message_ids") or ([str(data["id"])] if data.get("id") else []))
                if not data or not data.get("id"):
                    if data.get("_explicit_thread_invalid"):
                        error = _EXPLICIT_THREAD_ERROR
                    elif _post_was_rejected(data):
                        # Reuse the uploaded files through the native bounded post path.
                        # Do not download/upload again or replay an acknowledged caption.
                        count, error = await self._retry_rejected_image_batch(
                            chat_id, file_ids, names, explicit_caption, metadata,
                            human_delay, message_ids)
                        delivered += count
                        delivery_uncertain = error == _POST_DELIVERY_UNCERTAIN
                        if count:
                            caption_pending = None
                            pending_captions.clear()
                        if not error:
                            continue
                    else:
                        delivery_uncertain = bool(data and data.get("_delivery_uncertain"))
                        error = "Mattermost image post was not acknowledged"
                    break
                delivered += len(file_ids)
                caption_pending = None
                pending_captions.clear()
            caption_pending = "\n".join(([caption_pending] if caption_pending else []) + pending_captions)
            if caption_pending and not error:
                # Text still belongs to the delivery when every image was missing.
                data = await self._post_message(chat_id, caption_pending, None, metadata)
                if data:
                    message_ids.extend(data.get("message_ids") or ([str(data["id"])] if data.get("id") else []))
                if not data or not data.get("id"):
                    delivery_uncertain = bool(data.get("_delivery_uncertain"))
                    error = "Mattermost caption post was not acknowledged"
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # health: allow BLE001 -- retain receipts without logging transport secrets
            logger.warning("Mattermost image batch delivery failed: %s", type(exc).__name__)
            delivery_uncertain = bool(delivered)
            error = "Mattermost image batch delivery failed"
        if link_uncertain:
            delivery_uncertain = True
            error = error or _POST_DELIVERY_UNCERTAIN
        if upload_error:
            error = f"{upload_error}; {error}" if error else upload_error
        receipt = _media_delivery_receipt(chat_id, len(images), delivered, message_ids, error)
        if delivery_uncertain:
            receipt.update(_delivery_uncertain=True, delivery_uncertain=True,
                           delivery=PARTIAL if message_ids else UNCERTAIN)
        # Definite partials retain the gateway's any-image contract; a lost
        # acknowledgement cannot count the later batch as delivered.
        return SendResult(success=bool(delivered) and not delivery_uncertain, message_id=receipt["message_id"],
                          continuation_message_ids=tuple(message_ids[:-1]),
                          error=receipt.get("error") if error else (None if delivered else "all images failed to send"),
                          raw_response=receipt, link_fallback=linked and not delivered)

    # --- WebSocket ---

    async def _ws_loop(self) -> None:
        """Connect to the WebSocket and listen for events, reconnecting on failure."""
        import aiohttp
        import random
        delay = _RECONNECT_BASE_DELAY
        while not self._closing:
            try:
                await self._ws_connect_and_listen()
                delay = _RECONNECT_BASE_DELAY  # clean disconnect — reset backoff
            except asyncio.CancelledError:
                return
            except Exception as exc:
                if self._closing:
                    return
                # Permanent auth failure: escalate via the fatal-error hook (a bare return leaves is_connected()
                # healthy with a dead listener). Type-based: substring "401" matching misclassified transient errors.
                if isinstance(exc, aiohttp.WSServerHandshakeError) and exc.status in {401, 403}:
                    logger.error("Mattermost WS auth failed (HTTP %d) — stopping reconnect", exc.status)
                    # Escalate through the fatal-error hook instead of a bare return: the old silent exit
                    # left _running True, so is_connected() kept reporting healthy while the listener was
                    # dead and the gateway was never told (OOF-156 class). Type-based only — the substring
                    # fallback that used to sit below this branch misclassified transient errors whose
                    # message merely contained "401" (#80489).
                    self._set_fatal_error(
                        "mattermost_auth_error",
                        f"Mattermost WebSocket authentication rejected (HTTP {exc.status}). The bot token is "
                        "invalid, revoked, or lacks permission — check MATTERMOST_TOKEN and the bot account in "
                        "the System Console.", retryable=False)
                    await self._notify_fatal_error()
                    return
                logger.warning("Mattermost WS error: %s — reconnecting in %.0fs", exc, delay)
            if self._closing:
                return
            await asyncio.sleep(delay + delay * _RECONNECT_JITTER * random.random())
            delay = min(delay * 2, _RECONNECT_MAX_DELAY)

    async def _ws_connect_and_listen(self) -> None:
        """Single WebSocket session: connect, authenticate, process events."""
        ws_url = re.sub(r"^http", "ws", self._base_url) + "/api/v4/websocket"  # https→wss, http→ws
        logger.info("Mattermost: connecting to %s", ws_url)
        self._ws = await self._session.ws_connect(ws_url, heartbeat=30.0)
        await self._ws.send_json({"seq": 1, "action": "authentication_challenge", "data": {"token": self._token}})
        logger.info("Mattermost: WebSocket connected and authenticated")

        async for raw_msg in self._ws:
            if self._closing:
                return
            kind = raw_msg.type
            if kind in {kind.TEXT, kind.BINARY}:
                try:
                    event = json.loads(raw_msg.data)
                except (json.JSONDecodeError, TypeError):
                    continue
                await self._handle_ws_event(event)
            elif kind in {kind.ERROR, kind.CLOSE, kind.CLOSING, kind.CLOSED}:
                logger.info("Mattermost: WebSocket closed (%s)", kind)
                break

    def _apply_channel_gating(self, channel_id: str, message_text: str) -> Optional[str]:
        """Mention-gate a non-DM post; return the cleaned text, or None to ignore it. allowed_channels is a
        whitelist checked first (@mentions elsewhere are ignored); require_mention (default true) is
        bypassed in free_response_channels."""
        allowed_channels = _channel_id_set(_extra_or_secret(self.config.extra, "allowed_channels", "MATTERMOST_ALLOWED_CHANNELS", blank_is_unset=False))
        if allowed_channels and channel_id not in allowed_channels:
            logger.debug("Mattermost: ignoring message in non-allowed channel: %s", channel_id)
            return None
        require_mention = str(_extra_or_secret(self.config.extra, "require_mention", "MATTERMOST_REQUIRE_MENTION", "true", blank_is_unset=False)
                              ).lower() not in {"false", "0", "no"}
        free_channels = _channel_id_set(
            _extra_or_secret(self.config.extra, "free_response_channels", "MATTERMOST_FREE_RESPONSE_CHANNELS", blank_is_unset=False))
        mention_patterns = [f"@{self._bot_username}", f"@{self._bot_user_id}"]
        has_mention = any(pattern.lower() in message_text.lower() for pattern in mention_patterns)
        if require_mention and channel_id not in free_channels and not has_mention:
            logger.debug("Mattermost: skipping non-DM message without @mention (channel=%s)", channel_id)
            return None
        if has_mention:  # strip the @mention so the agent sees clean input
            for pattern in mention_patterns:
                message_text = re.sub(re.escape(pattern), "", message_text, flags=re.IGNORECASE).strip()
        return message_text

    async def _download_attachments(self, file_ids: list[str]) -> tuple[list[str], list[str]]:
        """Download attachments now (URLs need auth headers downstream tools lack) → (paths, mime types)."""
        import aiohttp
        from gateway.platforms.base import (
            cache_audio_from_bytes_async,
            cache_document_from_bytes_async,
            cache_image_from_bytes_async,
            read_httpx_body_with_limit,
        )
        media_urls, media_types = [], []
        cache_fns = {"image/": cache_image_from_bytes_async, "audio/": cache_audio_from_bytes_async}
        for fid in file_ids:
            # The id becomes one path segment of two requests that carry the bot token. The HTTP client
            # resolves dot segments, also %-encoded ones, so anything else could name another endpoint.
            if not isinstance(fid, str) or not _FILE_ID_RE.fullmatch(fid):
                logger.warning("Mattermost: skipping attachment with a malformed file id: %.80r", fid)
                continue
            try:
                file_info = await self._api_get(f"files/{fid}/info")
                fname = file_info.get("name", f"file_{fid}")
                mime = file_info.get("mime_type", "application/octet-stream")
                async with self._session.get(
                    f"{self._base_url}/api/v4/files/{fid}", headers=self._auth_header(),
                    timeout=aiohttp.ClientTimeout(total=30)) as resp:
                    if resp.status >= 400:
                        logger.warning("Mattermost: failed to download file %s: HTTP %s", fid, resp.status)
                        continue
                    file_data = await read_httpx_body_with_limit(
                        resp, media_type="attachment", body=resp.content.iter_chunked(65536))
                    prefix = next((p for p in cache_fns if mime.startswith(p)), None)
                    if prefix:
                        media_urls.append(
                            await cache_fns[prefix](file_data, Path(fname).suffix or _INBOUND_CACHE_EXT[prefix]))
                    else:
                        media_urls.append(await cache_document_from_bytes_async(file_data, fname))
                    media_types.append(mime)
            except Exception as exc:
                logger.warning("Mattermost: error downloading file %s: %s", fid, exc)
        return media_urls, media_types

    async def _handle_ws_event(self, event: dict[str, Any]) -> None:
        if event.get("event") != "posted":
            return
        data = event.get("data", {})
        try:
            post = json.loads(data.get("post") or "")
        except (json.JSONDecodeError, TypeError):
            return
        # Ignore own messages, typed posts (system and plugin notices) and redeliveries. One type is a person
        # talking: a link-preview plugin retypes their post to ``slack_attachment`` and keeps the text. Alert
        # cards carry the same type, but have no text or come from a webhook.
        sender_id, post_id = post.get("user_id", ""), post.get("id", "")
        props = post.get("props") if isinstance(post.get("props"), dict) else {}
        link_preview = (post.get("type") == "slack_attachment" and str(post.get("message") or "").strip()
                        and str(props.get("from_webhook", "")).lower() != "true")
        if (sender_id == self._bot_user_id or (post.get("type") and not link_preview)
                or self._dedup.is_duplicate(post_id)):
            return
        channel_id, is_dm = post.get("channel_id", ""), data.get("channel_type", "O") == "D"
        message_text = post.get("message", "")
        if not is_dm:  # DMs need no gating; channels are mention-gated.
            message_text = self._apply_channel_gating(channel_id, message_text)
            if message_text is None:
                return
        # Thread support: replies use root_id; in thread mode a top-level channel post is itself a valid root.
        thread_id = post.get("root_id") or None
        if not thread_id and self._reply_mode == "thread" and not is_dm and post_id:
            thread_id = post_id
        if message_text[:1].isspace() and message_text.lstrip().startswith("/"):
            message_text = message_text.lstrip()
        chat_type = _CHANNEL_TYPE_MAP.get(data.get("channel_type", "O"), "channel")
        source = self.build_source(
            chat_id=channel_id, chat_type=chat_type,
            user_id=sender_id, user_name=data.get("sender_name", "").lstrip("@") or sender_id,
            thread_id=thread_id, message_id=post_id,
            is_bot=self._is_configured_bot_user(sender_id))
        mode = _extra_or_secret(self.config.extra, "allow_bots", "MATTERMOST_ALLOW_BOTS", "none")
        # A post hint may request verification; it never establishes account identity.
        bot_hint = str(props.get("from_bot", "")).lower() == "true"
        bot_admission = str(mode).strip().lower() in {"all", "mentions"}
        if not source.is_bot and not source.profile_route_rejected and (bot_hint or bot_admission):
            admitted = await authorization_ready(self) and self._is_sender_authorized(sender_id, chat_type, channel_id, thread_id=thread_id) is True
            if (admitted and bot_hint) or (not admitted and bot_admission):
                source.is_bot = await self._sender_is_bot(sender_id)
        # The fetch spends the bot's token and disk on a sender-chosen file: only the gateway's explicit
        # True permits it. The post still dispatches so the runner applies denial/pairing.
        file_ids = post.get("file_ids") or []
        if file_ids and self._is_sender_authorized(sender_id, chat_type, channel_id, is_bot=source.is_bot,
                                                   thread_id=thread_id) is True:
            media_urls, media_types = await self._download_attachments(file_ids)
        else:
            media_urls, media_types = [], []
        if message_text.startswith("/"):
            msg_type = MessageType.COMMAND
        elif media_types:
            msg_type = next((mt for prefix, mt in _MEDIA_MSG_TYPES if any(m.startswith(prefix) for m in media_types)),
                            MessageType.DOCUMENT)
        else:
            msg_type = MessageType.TEXT
        from gateway.platforms.base import resolve_channel_prompt
        await self.handle_message(MessageEvent(
            text=message_text, message_type=msg_type, source=source, raw_message=post, message_id=post_id,
            media_urls=media_urls, media_types=media_types,
            channel_prompt=resolve_channel_prompt(self.config.extra, channel_id, None)))


# --- Plugin standalone-send (out-of-process cron delivery via Mattermost REST) ---

def _read_standalone_file(file_path):
    """Open an attachment off the event loop; retain the ordinary open() failure boundary."""
    with open(file_path, "rb") as fh:
        return fh.read()


async def _standalone_upload_batch(session, batch, chat_id, base_url, upload_headers, req_kw):
    """Upload each file once; on failure leave unpublished IDs with the caller."""
    import aiohttp
    file_ids, names = [], []
    for descriptor in batch:
        file_path = _media_path(descriptor)
        if not isinstance(file_path, (str, os.PathLike)) or not file_path:
            continue
        filename = os.path.basename(file_path)
        try:
            file_data = await asyncio.to_thread(_read_standalone_file, file_path)
        except OSError:
            # Includes disappearance between path validation and opening the file.
            continue
        form = aiohttp.FormData()
        form.add_field("channel_id", chat_id)
        form.add_field("files", file_data, filename=filename)
        try:
            async with session.post(f"{base_url}/api/v4/files", data=form, headers=upload_headers,
                                    **req_kw) as upload_resp:
                if upload_resp.status not in {200, 201}:
                    return file_ids, names, f"Mattermost file upload failed ({upload_resp.status})"
                infos = (await upload_resp.json()).get("file_infos", [])
                if not infos or not infos[0].get("id"):
                    return file_ids, names, "Mattermost file upload returned no file ID"
                file_ids.append(infos[0]["id"])
                names.append(filename)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # health: allow BLE001 -- retain receipts without logging transport secrets
            logger.warning("Mattermost file upload failed: %s", type(exc).__name__)
            return file_ids, names, f"Mattermost file upload failed: {exc}"
    return file_ids, names, None


def _standalone_failure(outcome: DeliveryOutcome, ack: _PostAck, chat_id: str) -> dict[str, Any]:
    """Failure envelope keeping every landed id; only a refused or never-opened request proves the
    unsent slice is not in the channel (``gateway.platforms._shared`` delivery contract)."""
    error = {"not_sent": "Mattermost connection failed before sending",
             "rejected": f"Mattermost API error ({ack.status}): {ack.body[:400]}",
             "uncertain": _POST_DELIVERY_UNCERTAIN}[ack.state]
    result = outcome.failure(send_error(error), never_sent=ack.state != "uncertain")
    return {**result, "platform": "mattermost", "chat_id": chat_id,
            "message_id": outcome.message_ids[-1] if outcome.message_ids else None}


async def _standalone_thread_root(session, base_url, headers, req_kw, post_id, chat_id):
    async def fetch(candidate):
        async with session.get(f"{base_url}/api/v4/posts/{candidate}", headers=headers, **req_kw) as response:
            return await response.json() if response.status == 200 else None
    return await _verified_thread_root(post_id, chat_id, fetch)


def _standalone_post_payload(chat_id, caption, names, file_ids, thread_id):
    payload = _with_mentions_disabled({
        "channel_id": chat_id, "message": _file_post_message(caption, names) if file_ids else caption,
    })
    if thread_id:
        payload["root_id"] = thread_id
    if file_ids:
        payload["file_ids"] = file_ids
    return payload


async def _standalone_send(pconfig, chat_id: str, message: str, *, thread_id: Optional[str] = None,
                           media_files: Optional[list] = None, force_document: bool = False) -> dict[str, Any]:
    """Standalone REST delivery, split before upload, keeping every acknowledgement on failure."""
    media_files = media_files or []
    message_ids: list[str] = []
    delivered = 0
    upload_error = None

    requested_thread = thread_id

    def receipt(error=None):
        if upload_error:
            error = f"{upload_error}; {error}" if error else upload_error
        if not media_files and not error:
            return {"success": True, "platform": "mattermost", "chat_id": chat_id,
                    "message_id": message_ids[-1] if message_ids else None,
                    **({"delivered_message_ids": list(message_ids)} if len(message_ids) > 1 else {})}
        return _media_delivery_receipt(chat_id, len(media_files), delivered, message_ids, error)

    try:
        import aiohttp
    except ImportError:
        return receipt("aiohttp not installed. Run: pip install aiohttp")
    base_url, token = _url_and_token(pconfig)
    base_url, token = base_url.rstrip("/"), token.strip()
    if not base_url or not token:
        return receipt("Mattermost standalone send: MATTERMOST_URL and MATTERMOST_TOKEN must both be set")
    upload_headers = {"Authorization": f"Bearer {token}"}
    headers = {**upload_headers, "Content-Type": "application/json"}
    from gateway.platforms.base import describe_proxy_error, resolve_proxy_url, proxy_kwargs_for_aiohttp
    proxy = resolve_proxy_url(platform_env_var="MATTERMOST_PROXY")
    try:
        _sess_kw, _req_kw = proxy_kwargs_for_aiohttp(proxy)
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=60), **_sess_kw) as session:
            if thread_id:
                try:
                    thread_id = await _standalone_thread_root(session, base_url, headers, _req_kw, thread_id, chat_id)
                except ValueError:
                    return receipt(_EXPLICIT_THREAD_ERROR)
            caption_pending = message
            batches = [media_files[i:i + 5] for i in range(0, len(media_files), 5)] or [[]]
            for index, batch in enumerate(batches):
                file_ids, names = [], []
                file_ids, names, upload_error = await _standalone_upload_batch(
                    session, batch, chat_id, base_url, upload_headers, _req_kw)
                if upload_error:
                    # Discard unpublished uploads; only still-pending explicit text may be posted.
                    file_ids, names = [], []
                    if not caption_pending:
                        return receipt()
                # Keep the caption for the first actual post, even if the first batch vanished.
                if not file_ids and not upload_error and (index < len(batches) - 1 or not caption_pending):
                    continue
                payload = _standalone_post_payload(chat_id, caption_pending, names, file_ids, thread_id)
                limit = _resolve_max_post_length(getattr(pconfig, "extra", None))
                body = payload["message"]
                # Even a failed upload can leave a pending caption. Keep it verbatim.
                chunks = _source_slices(body, limit) if media_files else _text_slices(body, limit)[1]
                for chunk_index, chunk in enumerate(chunks):
                    chunk_payload = {**payload, "message": chunk}
                    if chunk_index < len(chunks) - 1:
                        chunk_payload.pop("file_ids", None)
                    ack = await _post_ack(functools.partial(
                        session.post, f"{base_url}/api/v4/posts", headers=headers, json=chunk_payload, **_req_kw))
                    if ack.state != "ok":
                        outcome = DeliveryOutcome()
                        for post_id in message_ids:
                            outcome.landed(post_id)
                        failure = _standalone_failure(outcome, ack, chat_id)
                        return {**receipt(failure["error"]), **{k: v for k, v in failure.items() if k != "error"},
                                **({"_delivery_uncertain": True} if ack.state == "uncertain" else {})}
                    message_ids.append(ack.post_id)
                    delivered += len(chunk_payload.get("file_ids", []))
                caption_pending = ""
                if upload_error:
                    return receipt()
        result = receipt()
        if thread_id and thread_id != requested_thread:
            result["_mattermost_root"] = thread_id
        return result
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        return receipt(f"Mattermost send failed: {describe_proxy_error(exc, proxy) or exc}")


# --- Interactive setup wizard ---

def interactive_setup() -> None:
    """Guide the user through Mattermost bot setup (URL + token, allowlist, home channel)."""
    from hermes_cli.config import remove_env_value, save_env_value
    from hermes_cli.cli_output import prompt, print_header, print_info, print_success
    from hermes_cli.setup_platforms import declines_reconfigure

    def info(*lines: str) -> None:
        for line in lines:
            print_info(line)

    print_header("Mattermost")
    if declines_reconfigure("Mattermost", "Reconfigure Mattermost?", "MATTERMOST_TOKEN"):
        return
    info("Works with any self-hosted Mattermost instance.",
         "   1. In Mattermost: Integrations → Bot Accounts → Add Bot Account", "   2. Copy the bot token")
    print()
    mm_url = prompt("Mattermost server URL (e.g. https://mm.example.com)")
    if mm_url:
        save_env_value("MATTERMOST_URL", mm_url.rstrip("/"))
    token = prompt("Bot token", password=True)
    if not token:
        return
    save_env_value("MATTERMOST_TOKEN", token)
    print_success("Mattermost token saved")
    print()
    info("🔒 Security: Restrict who can use your bot",
         "   Find your user ID (the profile dialog does not show it):",
         "   Admins: System Console → User Management → Users → open your user.",
         "   Anyone: while logged in, open <server>/api/v4/users/me in a browser tab.",
         "   With the bot token: GET <server>/api/v4/users/username/<your-username>.",
         "   Copy the \"id\" field. /users/me with the bot token returns the bot's ID.")
    print()
    allowed_users = prompt("Allowed user IDs (comma-separated, leave empty for open access)")
    if allowed_users:
        save_env_value("MATTERMOST_ALLOWED_USERS", allowed_users.replace(" ", ""))
        print_success("Mattermost allowlist configured")
    else:
        print_info("⚠️  No allowlist set - anyone who can message the bot can use it!")
    print()
    info("📬 Home Channel: where Hermes delivers cron job results and notifications.",
         "   To get a channel ID: click channel name → View Info → copy the ID",
         "   You can also set this later by typing /sethome in a Mattermost channel.")
    home_channel = prompt("Home channel ID (leave empty to set later with /sethome)").strip()
    if home_channel:
        save_env_value("MATTERMOST_HOME_CHANNEL", home_channel)
    elif remove_env_value("MATTERMOST_HOME_CHANNEL"):
        print_info("Home channel cleared.")
    print_info("   Open config in your editor:  hermes config edit")


# --- YAML → env config bridge (apply_yaml_config_fn) ---

_YAML_BRIDGE = (  # (yaml key, env var, kind) for apply_yaml_bridge; allowed_channels is a whitelist
    ("require_mention", "MATTERMOST_REQUIRE_MENTION", "lower"),
    ("free_response_channels", "MATTERMOST_FREE_RESPONSE_CHANNELS", "csv"),
    ("allowed_channels", "MATTERMOST_ALLOWED_CHANNELS", "csv"))


def _apply_yaml_config(yaml_cfg: dict, mattermost_cfg: dict) -> dict | None:
    """``apply_yaml_config_fn`` (#24836 / #25443): ``config.yaml`` ``mattermost:`` keys → env vars (env wins;
    skipped under a multiplexed secondary profile) + ``PlatformConfig.extra`` (extra-first readers).
    ``max_post_length`` is YAML-only: validated into ``extra``, never bridged to env."""
    seeded = _apply_yaml_bridge(mattermost_cfg, _YAML_BRIDGE) or {}
    if "max_post_length" in mattermost_cfg:
        seeded["max_post_length"] = _resolve_max_post_length(mattermost_cfg)
    return seeded or None



_is_connected = _env_is_connected("MATTERMOST_TOKEN", "MATTERMOST_URL")


# System-prompt platform hint (PlatformEntry.platform_hint); cached-prompt bytes, keep stable.
_PLATFORM_HINT = (
    "You are in a Mattermost workspace communicating with your user. Mattermost renders standard "
    "Markdown — headings, bold, italic, code blocks, and tables all work. You can send media files "
    "natively: include MEDIA:/absolute/path/to/file in your response. Images (.jpg, .png, .webp) are "
    "uploaded as photo attachments, audio and video as file attachments. Image URLs in markdown format "
    "![alt](url) are rendered as inline previews automatically."
)


def register(ctx) -> None:
    """Plugin entry point — called by the Hermes plugin system."""
    from .send_targets import SEND_ENTRY_KWARGS
    from . import gateway_env  # env -> GatewayConfig bridge (gateway.config_env)
    ctx.register_platform(
        name="mattermost", label="Mattermost", adapter_factory=MattermostAdapter,
        dashboard_description="Connect Hermes to Mattermost channels and direct messages.",
        docs_url="https://mattermost.com/deploy/",
        dashboard_env_vars=("MATTERMOST_URL", "MATTERMOST_TOKEN", "MATTERMOST_ALLOWED_USERS"),
        check_fn=check_mattermost_requirements, validate_config=validate_mattermost_config,
        is_connected=_is_connected, required_env=["MATTERMOST_URL", "MATTERMOST_TOKEN"],
        install_hint="pip install aiohttp", setup_fn=interactive_setup,
        apply_yaml_config_fn=_apply_yaml_config,  # YAML→env bridge (see _YAML_BRIDGE)
        cron_deliver_env_var="MATTERMOST_HOME_CHANNEL",
        standalone_sender_fn=_standalone_send,
        **SEND_ENTRY_KWARGS,
        # No max_message_length: send_message hands over the whole text and the adapter and
        # standalone sender slice it at the profile's own mattermost.max_post_length.
        emoji="💬", allow_update_command=True,
        platform_hint=_PLATFORM_HINT,
        display_tier="medium",
        env_overrides=gateway_env.ENV_OVERRIDES,
        env_enable_credentials=gateway_env.ENV_ENABLE_CREDENTIALS, **gateway_env.AUTHZ,
    )
