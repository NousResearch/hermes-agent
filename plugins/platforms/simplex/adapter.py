"""SimpleX Chat adapter: persistent WebSocket to a simplex-chat daemon (``simplex-chat -p 5225``,
or ``docker run -p 5225:5225 simplexchat/simplex-chat-cli -p 5225``); JSON commands out, events in.

Env: SIMPLEX_WS_URL (required; default ws://127.0.0.1:5225) · SIMPLEX_ALLOWED_USERS (numeric
contactIds — stable across renames, see ``/contacts``) · SIMPLEX_ALLOW_ALL_USERS ·
SIMPLEX_AUTO_ACCEPT ('false' disables contact-request auto-accept; default true) ·
SIMPLEX_GROUP_ALLOWED (group IDs or '*'; omit to ignore groups) · SIMPLEX_HOME_CHANNEL[_NAME] ·
HERMES_SIMPLEX_TEXT_BATCH_DELAY (quiet seconds, default 0.8, merging rapid-fire inbound text).
Config (``platforms.simplex.extra``): files_folder — absolute path of the daemon's ``--files-folder``;
the daemon reports received-attachment paths relative to it, so they are joined against this base.
``websockets`` is imported lazily so the plugin stays discoverable when the package is missing.
"""

import asyncio
import base64
import contextlib
import json
import logging
import ntpath
import os
import posixpath
import random
import re
import time
from collections import OrderedDict
from datetime import datetime, timezone, UTC
from pathlib import Path
from typing import Any, Dict, List, Optional
from weakref import WeakValueDictionary

from urllib.parse import unquote

from gateway.platforms._shared import (
    decode_json_list_literal as _decode_json_list_literal, get_scoped_secret as _get_scoped_secret,
    platform_gate_env as _platform_gate_env, seed_extra_from_env as _seed_extra_from_env, send_error
)
from gateway.config import Platform, PlatformConfig
from hermes_constants import hermes_home_key
from gateway.platforms.base import BasePlatformAdapter, SendResult, cache_image_from_url, describe_proxy_error, env_proxy_for_redaction
from gateway.platforms.helpers import cancel_task
from gateway.platforms.event import MessageEvent, MessageType, shared_sender_suffix
from plugins.platforms.simplex.outbound_media import deliverable_media

logger = logging.getLogger(__name__)

MAX_MESSAGE_LENGTH = 8000  # SimpleX has no hard limit; chunk for sanity
WS_RETRY_DELAY_INITIAL = 2.0
WS_RETRY_DELAY_MAX = 60.0
HEALTH_CHECK_INTERVAL = 30.0
HEALTH_CHECK_STALE_THRESHOLD = 300.0
_CORR_PREFIX = "hermes-"  # marks requests we sent so our own echoes can be ignored
_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".gif", ".webp"}
_AUDIO_EXTS = {".mp3", ".wav", ".ogg", ".m4a", ".aac", ".opus"}
_VOICE_TAG_EXTS = {".ogg", ".mp3", ".wav", ".m4a", ".opus"}  # MEDIA: tags sent as voice notes
_TEXT_BEARING_TYPES = ("text", "file", "image", "voice", "link", "video")
_THUMB_URI_PREFIX = "data:image/jpg;base64,"
_MEDIA_KIND_PRECEDENCE = (("audio/", MessageType.VOICE), ("image/", MessageType.PHOTO))  # first match wins
_FILE_WAIT_SECONDS = 45.0  # stalled XFTP transfer: deliver the caption without the file after this
# Later texts to the chat wait for this check: stay under the callers' own send limits (15s for a prompt, 60s for cron).
_FILE_CHECK_SECONDS = 10.0
_INCOMPLETE_FILE_STATUSES = frozenset({"rcvInvitation", "rcvAccepted", "rcvProgress"})
_TERMINAL_FAILED_FILE_STATUSES = frozenset({"rcvCancelled", "rcvAborted"})


def _daemon_item_id(resp: Optional[dict]) -> Optional[str]:
    """Extract ``chatItems[].chatItem.meta.itemId`` as ``str`` from a ``/_send`` reply."""
    if not isinstance(resp, dict):
        return None
    body = resp.get("resp") if isinstance(resp.get("resp"), dict) else resp
    items = body.get("chatItems")
    if isinstance(items, dict):
        items = [items]
    if not isinstance(items, list):
        return None
    for item in items:
        if not isinstance(item, dict):
            continue
        chat_item = item.get("chatItem")
        meta = chat_item.get("meta") if isinstance(chat_item, dict) else None
        if isinstance(meta, dict) and meta.get("itemId") is not None:
            return str(meta["itemId"])
    return None


def _chat_cmd_error(resp: Optional[dict]) -> Optional[str]:
    """Return a concise daemon error string for ``chatCmdError`` replies, else ``None``."""
    if not isinstance(resp, dict):
        return None
    body = resp.get("resp") if isinstance(resp.get("resp"), dict) else resp
    if body.get("type") != "chatCmdError":
        return None
    chat_err = body.get("chatError")
    if not isinstance(chat_err, dict):
        return "chatCmdError"
    for field, prefix in (
        ("storeError", "errorStore."),
        ("agentError", "errorAgent."),
        ("errorType", ""),
    ):
        detail = chat_err.get(field)
        if isinstance(detail, dict) and detail.get("type"):
            return f"{prefix}{detail['type']}"
    return str(chat_err["type"]) if chat_err.get("type") else "chatCmdError"


def _parse_comma_list(value: str) -> list[str]:
    return [v.strip() for v in value.split(",") if v.strip()]


# (hermes home key, names) already warned about. Module-level: every reconnect builds a FRESH adapter
# (gateway/run_adapters.py), so an instance flag would re-warn on every retry while the daemon is down.
_NAME_ALLOWLIST_WARNED: set = set()


def _warn_name_allowlist_entries() -> None:
    """Warn once per process per profile/allowlist value about SIMPLEX_ALLOWED_USERS entries authz ignores.

    Reads and decodes the value exactly as authz does (``platform_gate_env`` + JSON list literal), so the
    warning names only entries that really fail the contactId check."""
    raw = _decode_json_list_literal(_platform_gate_env("SIMPLEX_ALLOWED_USERS"))
    entries = [str(e).strip() for e in raw] if isinstance(raw, list) else _parse_comma_list(raw)
    names = [u for u in entries if u and u != "*" and not u.isdigit()]
    if not names:
        return
    key = (hermes_home_key(), frozenset(names))
    if key in _NAME_ALLOWLIST_WARNED:
        return
    _NAME_ALLOWLIST_WARNED.add(key)
    logger.warning("SimpleX: SIMPLEX_ALLOWED_USERS entries %s are not numeric contactIds and are ignored "
                   "(display names are not trusted; see /contacts for IDs)", names)


def _redact_id(contact_id: str) -> str:
    if not contact_id:
        return "<none>"
    s = str(contact_id)
    return s if len(s) <= 4 else s[:2] + "**" + s[-2:]


def _is_image_ext(ext: str) -> bool:
    return ext.lower() in _IMAGE_EXTS


def _is_audio_ext(ext: str) -> bool:
    return ext.lower() in _AUDIO_EXTS


def _mime_for_ext(ext: str) -> str:
    if _is_image_ext(ext):
        return f"image/{ext.lstrip('.')}"
    if _is_audio_ext(ext):
        return f"audio/{ext.lstrip('.')}"
    return "application/octet-stream"


def _display_name(obj: dict, profile_key: str, default: str = "") -> str:
    """``localDisplayName`` falling back to the nested profile's ``displayName``."""
    return obj.get("localDisplayName", "") or (obj.get(profile_key, {}) or {}).get("displayName", default)


def _send_cmd(chat_id: str, items: list) -> str:
    """Structured ``/_send <target> json …`` addressing *chat_id* by ID. The bare ``@name`` / ``#[id]``
    syntax is a display-name lookup that silently drops unresolved names; json.dumps escapes text."""
    target = f"#{chat_id[6:]}" if chat_id.startswith("group:") else f"@{chat_id}"
    return f"/_send {target} json {json.dumps(items)}"


def _file_key(chat_item: dict, file_id: int) -> str:
    """Conversation-scoped transfer key (``fileId`` uniqueness across chats is undocumented)."""
    chat_info = chat_item.get("chatInfo", {}) or {}
    chat_type = chat_info.get("type", "")
    if chat_type == "group":
        chat_ref = f"group:{(chat_info.get('groupInfo', {}) or {}).get('groupId', '')}"
    elif chat_type == "direct":
        chat_ref = f"direct:{(chat_info.get('contact', {}) or {}).get('contactId', '')}"
    else:
        chat_ref = ""
    return f"{chat_ref}:{file_id}"


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _file_transfer_details(resp: dict) -> tuple[Optional[int], Optional[str], str]:
    """``(fileId, filePath, fileName)`` from ``rcvFileComplete`` across daemon payload shapes."""
    transfer = _as_dict(resp.get("rcvFileTransfer"))
    inner = _as_dict(_as_dict(resp.get("chatItem")).get("chatItem"))
    item_file = _as_dict(inner.get("file"))
    file_id = item_file.get("fileId") if item_file.get("fileId") is not None else transfer.get("fileId")
    file_path = None
    for block in (item_file, transfer):
        src = _as_dict(block.get("fileSource"))
        if src.get("filePath"):
            file_path = src["filePath"]
            break
    return file_id, file_path, str(item_file.get("fileName") or transfer.get("fileName") or "")


def _file_needs_deferral(file_info: dict, file_path: Optional[str], *, from_completion: bool) -> bool:
    """True when an inbound XFTP file is still downloading (missing path, incomplete status,
    or an absolute pre-populated path whose bytes have not landed on disk yet)."""
    if from_completion:
        return False
    status_obj = file_info.get("fileStatus")
    status = status_obj.get("type", "") if isinstance(status_obj, dict) else ""
    if status in _TERMINAL_FAILED_FILE_STATUSES:
        return False
    if not file_path or status in _INCOMPLETE_FILE_STATUSES:
        return True
    if not status or status == "rcvComplete" or not os.path.isabs(file_path):
        return False  # no status (not a daemon shape we know): pass the path through as main does
    try:
        p = Path(file_path)
        return not p.is_file() or p.stat().st_size == 0
    except OSError:
        return True


class SimplexAdapter(BasePlatformAdapter):
    """SimpleX Chat adapter using the simplex-chat daemon WebSocket API."""

    MAX_MESSAGE_LENGTH = MAX_MESSAGE_LENGTH
    serial_receive_loop = True  # the WebSocket loop awaits each event before reading the next

    def __init__(self, config: PlatformConfig, **kwargs):
        super().__init__(config=config, platform=Platform("simplex"))
        extra = getattr(config, "extra", {}) or {}
        self.ws_url = extra.get("ws_url", "ws://127.0.0.1:5225").rstrip("/")
        # Mirrors the daemon's ``--files-folder`` flag. The daemon reports received-file
        # paths relative to it and offers no WS API to query it (``/_files_folder`` is a
        # setter only), so the base has to be configured on this side. ``~`` is expanded
        # because config.yaml users write ``~/...`` the same way they pass it to the daemon.
        self.files_folder = os.path.expanduser(extra.get("files_folder") or "")
        self._warned_relative_files = False  # one warning per adapter, not per message
        # Auto-accept is on by default; env wins over the ``_env_enablement`` seed.
        env_auto = _get_scoped_secret("SIMPLEX_AUTO_ACCEPT")
        if env_auto is not None:
            self.auto_accept = env_auto.strip().lower() not in {"0", "false", "no", ""}
        else:
            self.auto_accept = bool(extra.get("auto_accept", True))
        # Without SIMPLEX_GROUP_ALLOWED group messages are ignored (safer default); ``*`` = any group.
        group_allowed_str = _get_scoped_secret("SIMPLEX_GROUP_ALLOWED", "") or extra.get("group_allowed", "")
        # Parse allowlists — group policy is derived from presence of group allowlist Scoped reads (#93522):
        # allowlists are per-profile authorization config; raw os.getenv misses secondary profiles' .env
        # values and leaks the default profile's list into them.
        self.group_allow_from = set(_parse_comma_list(group_allowed_str))
        self._ws = None  # websockets connection
        self._ws_task: Optional[asyncio.Task] = None
        self._health_task: Optional[asyncio.Task] = None
        self._running = False
        self._last_ws_activity = 0.0
        self._pending_corr_ids: set = set()  # cosmetic echo filter: corrIds we minted, bounded
        self._max_pending_corr = 200
        self._pending_file_transfers: OrderedDict[str, dict] = OrderedDict()  # awaiting rcvFileComplete
        self._max_pending_files = 200
        self._pending_file_timeouts: dict[str, asyncio.Task] = {}
        self._requested_files: OrderedDict[str, None] = OrderedDict()
        self._max_requested_files = 200
        # Transfer keys already handed to the agent: newChatItems and rcvFileComplete can both carry
        # a finished file, in either order, and each file must reach the agent exactly once.
        self._delivered_file_ids: OrderedDict[str, None] = OrderedDict()
        self._max_delivered_files = 500
        # Transfer keys whose caption the wait timeout already delivered text-only: a late
        # completion then delivers just the attachment instead of replaying the caption.
        self._timed_out_file_ids: OrderedDict[str, None] = OrderedDict()
        self._max_timed_out_files = 500
        self._file_wait_seconds = _FILE_WAIT_SECONDS
        self._pending_responses: dict[str, asyncio.Future] = {}  # awaited command replies
        self._corr_counter = 0
        self._text_order: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()  # chat_id -> send() order
        # SimpleX has no client-side split, so the split delay equals the plain one.
        self._text_batch_delay_seconds = float(os.getenv("HERMES_SIMPLEX_TEXT_BATCH_DELAY", "0.8"))
        self._text_batch_split_delay_seconds = self._text_batch_delay_seconds
        logger.info(
            "SimpleX adapter initialized: url=%s auto_accept=%s groups=%s",
            self.ws_url, self.auto_accept, "enabled" if self.group_allow_from else "disabled")

    async def connect(self, *, is_reconnect: bool = False) -> bool:
        try:
            import websockets as _wsclient
        except ImportError:
            logger.error("SimpleX: 'websockets' package not installed. Run: pip install websockets")
            return False
        if not self.ws_url:
            logger.error("SimpleX: SIMPLEX_WS_URL is required")
            return False
        _warn_name_allowlist_entries()  # before the probe so a daemon-down cold boot still warns
        try:  # quick connectivity check — open and immediately close
            async with _wsclient.connect(self.ws_url, open_timeout=10):
                pass
        except Exception as e:
            logger.error("SimpleX: cannot reach daemon at %s: %s", self.ws_url, e)
            return False
        self._running = True
        self._last_ws_activity = time.time()
        self._ws_task = asyncio.create_task(self._ws_listener())
        self._health_task = asyncio.create_task(self._health_monitor())
        self._mark_connected()
        logger.info("SimpleX: connected to %s", self.ws_url)
        self._wire_plugin_handlers(None)
        return True

    async def disconnect(self) -> None:
        self._running = False
        await cancel_task(self._ws_task)
        await cancel_task(self._health_task)
        if self._ws:
            with contextlib.suppress(Exception):
                await self._ws.close()
            self._ws = None
        for pending in (
            self._pending_text_batch_tasks.values(),
            self._pending_responses.values(),
            self._pending_file_timeouts.values(),
        ):
            for item in list(pending):
                if not item.done():
                    item.cancel()
        self._pending_text_batch_tasks.clear()
        self._pending_text_batches.clear()
        self._pending_responses.clear()
        self._pending_file_timeouts.clear()
        self._pending_file_transfers.clear()
        self._requested_files.clear()
        self._timed_out_file_ids.clear()
        self._mark_disconnected()
        logger.info("SimpleX: disconnected")

    async def _ws_listener(self) -> None:
        import websockets as _wsclient
        from websockets.exceptions import ConnectionClosed
        backoff = WS_RETRY_DELAY_INITIAL
        while self._running:
            try:
                logger.debug("SimpleX WS: connecting to %s", self.ws_url)
                async with _wsclient.connect(self.ws_url, ping_interval=20, ping_timeout=20, close_timeout=10) as ws:
                    self._ws = ws
                    backoff = WS_RETRY_DELAY_INITIAL
                    self._last_ws_activity = time.time()
                    logger.info("SimpleX WS: connected")
                    async for raw in ws:
                        if not self._running:
                            break
                        self._last_ws_activity = time.time()
                        try:
                            await self._handle_event(json.loads(raw))
                        except json.JSONDecodeError:
                            logger.debug("SimpleX WS: invalid JSON: %.100s", raw)
                        except Exception:
                            logger.exception("SimpleX WS: error handling event")
            except asyncio.CancelledError:
                break
            except ConnectionClosed as e:
                if self._running:
                    logger.warning("SimpleX WS: connection closed: %s (reconnecting in %.0fs)", e, backoff)
            except Exception as e:
                if self._running:
                    logger.warning("SimpleX WS: unexpected error: %s (reconnecting in %.0fs)", e, backoff)
            finally:
                self._ws = None
            if self._running:
                await asyncio.sleep(backoff + backoff * 0.2 * random.random())
                backoff = min(backoff * 2, WS_RETRY_DELAY_MAX)

    async def _health_monitor(self) -> None:
        """Log (never reconnect on) WebSocket idleness: simplex-chat legitimately stays
        application-silent for long periods and the client already sends protocol pings."""
        while self._running:
            await asyncio.sleep(HEALTH_CHECK_INTERVAL)
            if not self._running:
                break
            elapsed = time.time() - self._last_ws_activity
            if elapsed > HEALTH_CHECK_STALE_THRESHOLD:
                logger.debug("SimpleX: WS application-idle for %.0fs", elapsed)

    async def _handle_event(self, event: dict) -> None:
        # Usually {"corrId": ..., "resp": {"type": ...}}, but some daemons put the
        # response fields at top level — normalize both.
        resp = event.get("resp") if isinstance(event.get("resp"), dict) else event
        corr_id = event.get("corrId")
        if corr_id and corr_id in self._pending_responses:
            fut = self._pending_responses.pop(corr_id)
            if not fut.done():
                fut.set_result(resp)
            return
        if corr_id and isinstance(corr_id, str) and corr_id.startswith(_CORR_PREFIX):
            self._pending_corr_ids.discard(corr_id)  # our own un-awaited echo
            return
        resp_type = resp.get("type") or event.get("type", "")
        handler = self._EVENT_HANDLERS.get(resp_type)
        if handler is not None:
            await handler(self, resp)
        elif resp_type:
            logger.debug("SimpleX: unhandled event type: %s", resp_type)

    async def _on_contact_request(self, resp: dict) -> None:
        if not self.auto_accept:
            logger.debug("SimpleX: unhandled event type: %s", "contactRequest")
            return
        contact_req_id = (resp.get("contactRequest", {}) or {}).get("contactRequestId")
        if contact_req_id is not None:
            logger.info("SimpleX: auto-accepting contact request %s", _redact_id(str(contact_req_id)))
            await self._send_command(f"/accept {contact_req_id}")

    def _may_receive_file(self, chat_item: dict) -> bool:
        """/freceive makes the daemon fetch a sender-chosen XFTP file: only the gateway's explicit
        True for the item's sender permits it. A missing or unrecognised chat item fails closed."""
        chat_info = chat_item.get("chatInfo", {}) or {}
        if chat_info.get("type") == "direct":
            sender_id = chat_id = str((chat_info.get("contact", {}) or {}).get("contactId", ""))
            return self._is_sender_authorized(sender_id, "dm", chat_id) is True
        if chat_info.get("type") == "group":
            group_id = str((chat_info.get("groupInfo", {}) or {}).get("groupId", ""))
            if "*" not in self.group_allow_from and group_id not in self.group_allow_from:
                return False
            chat_dir = (chat_item.get("chatItem", {}) or {}).get("chatDir", {}) or {}
            sender_id = str((chat_dir.get("groupMember", {}) or {}).get("memberId", ""))
            return self._is_sender_authorized(sender_id, "group", f"group:{group_id}") is True
        return False

    async def _request_file(self, chat_item: dict, file_id: int) -> None:
        """Ask the daemon for an XFTP file once per conversation-scoped transfer."""
        key = _file_key(chat_item, file_id)
        if key in self._requested_files:
            return
        if not await self._send_fire_and_forget(f"/freceive {file_id}"):
            return  # write failed: leave the key unrecorded so a later event retries
        self._requested_files[key] = None
        while len(self._requested_files) > self._max_requested_files:
            self._requested_files.popitem(last=False)

    async def _on_rcv_file_descr_ready(self, resp: dict) -> None:
        """XFTP files fire this before newChatItems; start the download now, the chat item arrives later."""
        rcv_file = resp.get("rcvFileTransfer", {}) or {}
        if (file_id := rcv_file.get("fileId") if isinstance(rcv_file, dict) else None) is not None:
            chat_item = resp.get("chatItem", {}) or {}
            if not self._may_receive_file(chat_item):
                logger.debug("SimpleX: not receiving fileId=%s from an unauthorized sender", file_id)
                return
            logger.debug("SimpleX: rcvFileDescrReady for fileId=%s — sending /freceive", file_id)
            await self._request_file(chat_item, file_id)

    async def _on_new_chat_items(self, resp: dict) -> None:
        chat_items = resp.get("chatItems", []) or []
        for item in chat_items if isinstance(chat_items, list) else [chat_items]:
            await self._safe_handle_chat_item(item, "SimpleX: error processing chat item")

    async def _on_new_chat_item(self, resp: dict) -> None:  # singular variant from some daemon versions
        await self._safe_handle_chat_item(resp, "SimpleX: error processing chat item")

    def _mark_file_delivered(self, file_key) -> bool:
        """Record ``file_key`` as delivered; False when it already was."""
        if file_key in self._delivered_file_ids:
            return False
        self._delivered_file_ids[file_key] = None
        while len(self._delivered_file_ids) > self._max_delivered_files:
            self._delivered_file_ids.popitem(last=False)
        return True

    async def _defer_file_item(self, key: str, chat_item: dict, file_id: int) -> None:
        """Park an incomplete XFTP transfer until ``rcvFileComplete`` or the wait timeout."""
        logger.info("SimpleX: file %s not yet received, accepting transfer", file_id)
        if key not in self._pending_file_transfers:
            while len(self._pending_file_transfers) >= self._max_pending_files:
                evicted_key, _ = self._pending_file_transfers.popitem(last=False)
                if (evicted_task := self._pending_file_timeouts.pop(evicted_key, None)) is not None:
                    evicted_task.cancel()
        self._pending_file_transfers[key] = chat_item
        await self._request_file(chat_item, file_id)
        if (prev := self._pending_file_timeouts.pop(key, None)) is not None:
            prev.cancel()
        self._pending_file_timeouts[key] = asyncio.create_task(self._expire_pending_file(key, file_id))

    async def _expire_pending_file(self, key: str, file_id: int) -> None:
        """Bounded wait: a stalled transfer must not swallow a caption or leak pending state."""
        try:
            await asyncio.sleep(self._file_wait_seconds)
        except asyncio.CancelledError:
            return
        self._pending_file_timeouts.pop(key, None)
        pending = self._pending_file_transfers.pop(key, None)
        if pending is None:
            return
        msg_content = ((pending.get("chatItem", {}) or {}).get("content", {}) or {}).get("msgContent", {}) or {}
        if not (msg_content.get("text") or "").strip():
            logger.warning("SimpleX: fileId=%s never completed and carried no text; dropping", file_id)
            return
        logger.warning("SimpleX: fileId=%s never completed; delivering text without attachment", file_id)
        self._timed_out_file_ids[key] = None
        while len(self._timed_out_file_ids) > self._max_timed_out_files:
            self._timed_out_file_ids.popitem(last=False)
        pending["_hermes_deliver_without_file"] = True
        await self._safe_handle_chat_item(pending, "SimpleX: error delivering deferred file message")

    def _pop_pending_transfer(self, event_item: dict, file_id: int) -> tuple[Optional[str], Optional[dict]]:
        """Pop parked transfer by conversation key, falling back to ``fileId`` suffix only when the
        completion names no conversation (the daemon omitted ``chatItem``/``chatInfo``)."""
        key = None
        candidate = None
        if isinstance(event_item, dict) and isinstance(event_item.get("chatInfo"), dict):
            candidate = _file_key(event_item, file_id)
            if candidate.startswith(":"):
                candidate = None  # unrecognized chat type: no usable conversation
        if candidate is not None:
            # A named conversation uses its exact key; never claim another conversation's item.
            if candidate in self._pending_file_transfers:
                key = candidate
        else:
            suffix = f":{file_id}"
            key = next((k for k in self._pending_file_transfers if k.endswith(suffix)), None)
        if key is None:
            return None, None
        if (task := self._pending_file_timeouts.pop(key, None)) is not None:
            task.cancel()
        return key, self._pending_file_transfers.pop(key, None)

    async def _on_rcv_file_complete(self, resp: dict) -> None:
        """Deliver a file-bearing chat item once its transfer has completed.

        This is the delivery point for every incomplete transfer, whatever the file type. The
        completion event carries the whole chat item with its downloaded path, so it is delivered
        even when the file was never parked: XFTP downloads start on rcvFileDescrReady, and the
        completion can overtake the newChatItems it belongs to.
        """
        file_id, file_path, _file_name = _file_transfer_details(resp)
        if file_id is None or not file_path:
            return
        event_item = _as_dict(resp.get("chatItem"))
        key, pending = self._pop_pending_transfer(event_item, file_id)
        if pending is None:
            if not isinstance(event_item.get("chatItem"), dict):
                logger.debug("SimpleX: rcvFileComplete for fileId=%s with no deferred item", file_id)
                return
            item = event_item
            key = _file_key(item, file_id)
        else:
            item = pending
        if key in self._delivered_file_ids:
            return
        item_data = item.get("chatItem", {}) or {}
        item_data.setdefault("file", {})["fileSource"] = {"filePath": file_path}
        item["chatItem"] = item_data
        item["_hermes_file_complete"] = True
        if key in self._timed_out_file_ids:
            del self._timed_out_file_ids[key]
            item["_hermes_attachment_only"] = True  # caption already delivered by the wait timeout
        logger.info("SimpleX: file %s received, delivering", file_id)
        await self._safe_handle_chat_item(item, "SimpleX: error processing deferred file message")

    _EVENT_HANDLERS = {
        "contactRequest": _on_contact_request, "rcvFileDescrReady": _on_rcv_file_descr_ready,
        "newChatItems": _on_new_chat_items, "newChatItem": _on_new_chat_item, "rcvFileComplete": _on_rcv_file_complete,
    }

    async def _safe_handle_chat_item(self, item: dict, err_msg: str) -> None:
        try:
            await self._handle_chat_item(item)
        except Exception:
            logger.exception(err_msg)

    def _root_daemon_path(self, file_path: str) -> str:
        """The daemon reports filePath relative to its --files-folder; downstream consumers need an
        absolute path they can actually open. The path belongs to the daemon's world, so judge it by
        daemon semantics instead of the host's os.path (ntpath on Windows, and since Python 3.13
        ntpath.isabs judges a drive-less POSIX root relative): a POSIX daemon's "/srv/x.jpg" and a
        Windows daemon's "C:/x.jpg" must both pass through untouched."""
        if not file_path or posixpath.isabs(file_path) or ntpath.isabs(file_path):
            return file_path
        if self.files_folder:
            return posixpath.join(self.files_folder, file_path)
        if not self._warned_relative_files:
            self._warned_relative_files = True
            logger.warning(
                "SimpleX: received a relative file path %r but platforms.simplex.extra.files_folder"
                " is unset; point it at the daemon's --files-folder or the file cannot be opened",
                file_path,
            )
        return file_path

    async def _resolve_chat_attachment(
        self, chat_item: dict, file_info: Any,
    ) -> Optional[tuple[list[str], list[str], list[str]]]:
        """Resolve an inbound ``chatItem.file`` block -> ``(urls, types, filenames)``, or ``None``
        when the item was suppressed as a duplicate or parked awaiting ``rcvFileComplete``."""
        if not isinstance(file_info, dict):
            return [], [], []
        file_source = _as_dict(file_info.get("fileSource"))
        file_path = file_source.get("filePath")
        file_id = file_info.get("fileId")
        file_name = str(file_info.get("fileName") or "")
        ext = Path(file_path).suffix.lower() if file_path else ""
        if not ext and file_name:
            ext = Path(file_name).suffix.lower()
        file_key = _file_key(chat_item, file_id) if file_id is not None else None
        if file_key is not None and file_key in self._delivered_file_ids:
            return None  # rcvFileComplete already delivered this file
        if not chat_item.get("_hermes_deliver_without_file"):
            if _file_needs_deferral(file_info, file_path, from_completion=bool(chat_item.get("_hermes_file_complete"))):
                if file_id is not None and file_key is not None and self._may_receive_file(chat_item):
                    await self._defer_file_item(file_key, chat_item, file_id)
                    return None
                return [], [], []
            if file_path:
                if file_key is not None:
                    self._mark_file_delivered(file_key)
                return [self._root_daemon_path(file_path)], [_mime_for_ext(ext)], ([file_name] if file_name else [])
        return [], [], []

    async def _handle_chat_item(self, chat_item: dict) -> None:
        chat_info = chat_item.get("chatInfo", {}) or {}
        chat_item_data = chat_item.get("chatItem", {}) or {}
        chat_type = chat_info.get("type", "")
        meta = chat_item_data.get("meta", {}) or {}
        content = chat_item_data.get("content", {}) or {}
        msg_content = content.get("msgContent", {}) or {}
        item_direction = chat_item_data.get("chatDir", {}) or {}
        direction_type = item_direction.get("type", "") if isinstance(item_direction, dict) else ""
        if direction_type in ("directSnd", "groupSnd"):  # our own messages
            return
        content_type = content.get("type", "") if isinstance(content, dict) else ""
        if content_type != "rcvMsgContent":
            return
        msg_type_str = msg_content.get("type", "") if isinstance(msg_content, dict) else ""
        text = msg_content.get("text", "") if msg_type_str in _TEXT_BEARING_TYPES else ""
        attachment_only = bool(chat_item.get("_hermes_attachment_only"))
        if attachment_only:
            text = ""  # caption already delivered by the wait timeout; still deliver the file
        if not text and not attachment_only and msg_type_str not in ("image", "file", "voice"):
            return
        is_group = chat_type == "group"
        if chat_type == "direct":
            contact = chat_info.get("contact", {}) or {}
            sender_id = chat_id = str(contact.get("contactId", ""))
            sender_name = chat_name = _display_name(contact, "profile")
        elif is_group:
            group_info = chat_info.get("groupInfo", {}) or {}
            group_id = str(group_info.get("groupId", ""))
            chat_id = f"group:{group_id}"
            member = item_direction.get("groupMember", {}) or {}
            sender_id = str(member.get("memberId", ""))
            sender_name = _display_name(member, "memberProfile")
            chat_name = _display_name(group_info, "groupProfile", chat_id)
            if not self.group_allow_from:
                logger.debug("SimpleX: ignoring group message (no SIMPLEX_GROUP_ALLOWED)")
                return
            if "*" not in self.group_allow_from and group_id not in self.group_allow_from:
                logger.debug("SimpleX: group %s not in allowlist", _redact_id(group_id))
                return
        else:
            logger.debug("SimpleX: unhandled chat type: %s", chat_type)
            return
        if not sender_id:
            logger.debug("SimpleX: ignoring message with no sender")
            return
        # Attachment: chatItem.chatItem.file (sibling of meta/content/chatDir).
        attachment = await self._resolve_chat_attachment(chat_item, chat_item_data.get("file"))
        if attachment is None:
            return
        media_urls, media_types, media_filenames = attachment
        source = self.build_source(
            chat_id=chat_id, chat_name=chat_name, chat_type="group" if is_group else "dm",
            user_id=sender_id, user_name=sender_name or sender_id)
        # Non-image/non-audio files are DOCUMENT so run.py's document-context injection surfaces them.
        msg_type = MessageType.TEXT
        if media_types:
            msg_type = next((t for prefix, t in _MEDIA_KIND_PRECEDENCE if any(mt.startswith(prefix) for mt in media_types)),
                            MessageType.DOCUMENT)
        ts_str = meta.get("itemTs") or meta.get("createdAt", "")
        try:
            timestamp = datetime.fromisoformat(ts_str) if ts_str else datetime.now(tz=UTC)
        except (ValueError, AttributeError):
            timestamp = datetime.now(tz=UTC)
        msg_event = MessageEvent(
            source=source, text=text or "", message_type=msg_type, media_urls=media_urls,
            media_types=media_types, media_filenames=media_filenames, timestamp=timestamp, raw_message=chat_item)
        logger.debug("SimpleX: message from %s in %s: %s", _redact_id(sender_id), chat_id[:20], (text or "")[:50])
        if msg_type == MessageType.TEXT and text:  # batch rapid-fire text into one combined message
            self._enqueue_text_event(msg_event)
        else:
            await self.handle_message(msg_event)

    # Text batching: enqueue lives on BasePlatformAdapter.

    def _text_batch_key(self, event: MessageEvent) -> str:
        """Per-chat, per-sender key: in a group ``chat_id`` is the group and ``source.user_id`` the
        member, so two members' texts never merge; in a direct chat the sender is constant."""
        return f"{event.source.platform.value}:{event.source.chat_id}" + shared_sender_suffix(event)

    def _make_corr_id(self) -> str:
        """Mint a correlation ID and remember it for echo-filtering; the set is bounded by
        ``_max_pending_corr`` (overflow evicted in one sweep)."""
        self._corr_counter += 1
        corr_id = f"{_CORR_PREFIX}{self._corr_counter}-{int(time.time() * 1000)}"
        self._pending_corr_ids.add(corr_id)
        for _ in range(len(self._pending_corr_ids) - self._max_pending_corr):
            self._pending_corr_ids.pop()
        return corr_id

    async def _send_ws(self, payload: dict) -> bool:
        """Fire-and-forget JSON write; drops cleanly when the WS is missing/closed.
        Returns whether the write succeeded."""
        if not self._ws:
            logger.debug("SimpleX: WS send dropped (not connected)")
            return False
        try:
            await self._ws.send(json.dumps(payload))
        except Exception as e:
            logger.warning("SimpleX: WS send error: %s", e)
            return False
        return True

    _send_reply_timeout: float = 10.0

    async def _send_command_checked(
        self, command: str, timeout: float = 30.0
    ) -> tuple[Optional[dict], Optional[str]]:
        """Send a command and await its ``corrId`` reply, distinguishing transport errors
        from reply timeouts (where the write succeeded but no reply arrived within ``timeout``)."""
        ws = self._ws
        if not ws:
            logger.warning("SimpleX: command sent but WebSocket not connected")
            return None, "SimpleX: WebSocket not connected"

        corr_id = self._make_corr_id()
        fut: asyncio.Future = asyncio.get_event_loop().create_future()
        self._pending_responses[corr_id] = fut
        try:
            try:
                await ws.send(json.dumps({"corrId": corr_id, "cmd": command}))
            except Exception as e:
                logger.warning("SimpleX: WS send error: %s", e, exc_info=True)
                return None, f"SimpleX: WS send error: {e}"
            try:
                return await asyncio.wait_for(fut, timeout=timeout), None
            except TimeoutError:
                logger.warning("SimpleX: command timed out: %s", command[:50])
                return None, None
            except Exception as e:
                logger.warning(
                    "SimpleX: command failed: %s: %s", command[:50], e, exc_info=True
                )
                return None, f"SimpleX: command failed: {e}"
        finally:
            self._pending_responses.pop(corr_id, None)

    async def _send_command(self, command: str, timeout: float = 30.0) -> Optional[dict]:
        resp, _ = await self._send_command_checked(command, timeout=timeout)
        return resp

    async def _send_fire_and_forget(self, command: str) -> bool:
        """Send a command the daemon never replies to with a corrId (e.g. ``/freceive``);
        returns whether the WebSocket write succeeded."""
        return await self._send_ws({"corrId": self._make_corr_id(), "cmd": command})

    async def _send_items(self, chat_id: str, items: list, error: str) -> SendResult:
        """Send a structured ``/_send`` payload and await the reply."""
        result, transport_err = await self._send_command_checked(_send_cmd(chat_id, items))
        if transport_err is not None:
            return SendResult(success=False, error=transport_err, retryable=True)
        if result is None:
            return SendResult(success=False, error=error)
        if err_text := _chat_cmd_error(result):
            return SendResult(success=False, error=f"SimpleX: {err_text}")
        return SendResult(success=True, message_id=_daemon_item_id(result))

    async def send(
        self, chat_id: str, content: str, reply_to: Optional[str] = None, metadata: Optional[dict[str, Any]] = None,
    ) -> SendResult:
        """Send text and await a bounded daemon reply for delivery evidence (``chatItem.meta.itemId``)
        and ``chatCmdError`` rejection detection; ``MEDIA:<path>`` tags (TTS / audio tools) are stripped
        and sent as native voice notes or documents."""
        media_paths: list[str] = []
        last_message_id: Optional[str] = None
        # Texts leave in call order: one without a tag must not overtake one whose files are being checked.
        async with self._text_order.setdefault(chat_id, asyncio.Lock()):
            if "MEDIA:" in content:
                try:
                    # Off the loop: a file missing on the host is looked up in the remote sandbox.
                    async with asyncio.timeout(_FILE_CHECK_SECONDS):
                        media_paths, content = await asyncio.to_thread(deliverable_media, self, chat_id, content)
                except TimeoutError:
                    logger.warning("SimpleX: checking the files of a text timed out, sending it without them")
                except (Exception, SystemExit) as exc:  # health: allow BLE001 -- the text still goes out (a config backend outage is a SystemExit)
                    logger.warning("SimpleX: cannot apply a profile's delivery policy, sending the text without its files: %s", exc)
            if content:
                cmd_str = _send_cmd(chat_id, [{"msgContent": {"type": "text", "text": content}}])
                result, transport_err = await self._send_command_checked(
                    cmd_str, timeout=self._send_reply_timeout
                )
                if transport_err is not None:
                    return SendResult(success=False, error=transport_err, retryable=True)
                if result is not None:
                    if err_text := _chat_cmd_error(result):
                        return SendResult(success=False, error=f"SimpleX: {err_text}")
                    last_message_id = _daemon_item_id(result)
        for path in media_paths:
            if os.path.splitext(path)[1].lower() in _VOICE_TAG_EXTS:
                media_result = await self.send_voice(chat_id, path)
            else:
                media_result = await self.send_document(chat_id, path)
            if not media_result.success:
                return media_result
            if media_result.message_id:
                last_message_id = media_result.message_id
        return SendResult(success=True, message_id=last_message_id)

    async def list_channels(self) -> Optional[list[dict[str, Any]]]:
        """Enumerate contacts and allowed groups for the channel directory.

        Returns ``None`` (not ``[]``) when the WebSocket is down or the daemon is unresponsive so
        the directory falls back to session-history discovery instead of wiping known targets.
        Entry ``id`` values match the send targets: display name for DMs, ``group:<id>`` for groups.
        """
        if not self._ws:
            return None
        resp = await self._send_command("/contacts", timeout=10.0)
        if resp is None:
            return None
        channels: list[dict[str, Any]] = []
        for contact in resp.get("contacts") or []:
            if not isinstance(contact, dict):
                continue
            contact_id = contact.get("contactId")
            name = _display_name(contact, "profile")
            if contact_id is None and not name:
                continue
            # Display name is what the DM send path addresses; fall back to contactId.
            channels.append({"id": str(name or contact_id), "name": str(name or contact_id), "type": "dm"})
        resp = await self._send_command("/groups", timeout=10.0)
        for group in (resp.get("groups") or []) if resp is not None else []:
            if isinstance(group, list) and group:  # groupInfo dict or [groupInfo, groupSummary] pair
                group = group[0]
            if not isinstance(group, dict) or group.get("groupId") is None:
                continue
            group_id = group["groupId"]
            name = _display_name(group, "groupProfile") or str(group_id)
            channels.append({"id": f"group:{group_id}", "name": str(name), "type": "group"})
        return channels

    @staticmethod
    def _prepare_image(file_path: str) -> tuple[str, str]:
        """Ensure *file_path* is PNG/JPEG and return ``(png_path, thumb_data_uri)``. SimpleX clients
        can't show WebP etc. inline, so convert to PNG when needed and build a 128px JPEG thumbnail for
        the ``image`` field. Uses Pillow when available, else ImageMagick ``convert``."""
        import subprocess
        import tempfile
        p = Path(file_path)
        needs_png = p.suffix.lower() not in (".png", ".jpg", ".jpeg")
        png_path = str(p.with_suffix(".png")) if needs_png else file_path
        thumb_uri = ""
        try:
            from PIL import Image
            import io
            img = Image.open(file_path)
            if needs_png:
                img.save(png_path, "PNG")
            thumb = img.copy()
            thumb.thumbnail((128, 128))
            if thumb.mode not in ("RGB", "L"):
                if thumb.mode in ("RGBA", "LA", "P"):
                    layer = thumb.convert("RGBA")
                    background = Image.new("RGB", layer.size, (255, 255, 255))
                    background.paste(layer, mask=layer.getchannel("A"))
                    thumb = background
                else:
                    thumb = thumb.convert("RGB")
            buf = io.BytesIO()
            thumb.save(buf, "JPEG", quality=70)
            thumb_uri = _THUMB_URI_PREFIX + base64.b64encode(buf.getvalue()).decode()
        except ImportError:
            converted, png_path = png_path, file_path  # the original goes out unless the conversion works
            try:
                from terminal_backends.local import hermes_subprocess_env
                env = hermes_subprocess_env()  # a third-party tool: never Hermes' credentials
                env["HOME"] = os.environ.get("HOME") or env["HERMES_REAL_HOME"]  # its own config lives there
                if needs_png:
                    subprocess.run(["convert", file_path, converted], env=env,
                                   check=True, capture_output=True, timeout=30, stdin=subprocess.DEVNULL)
                    png_path = converted
                with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
                    tmp_path = tmp.name
                subprocess.run(["convert", file_path, "-resize", "128x128", "-quality", "70", tmp_path], env=env,
                               check=True, capture_output=True, timeout=30, stdin=subprocess.DEVNULL)
                with open(tmp_path, "rb") as f:
                    thumb_uri = _THUMB_URI_PREFIX + base64.b64encode(f.read()).decode()
                os.remove(tmp_path)
            except (Exception, SystemExit) as exc:  # health: allow BLE001 -- the image still goes out (a config backend outage is a SystemExit)
                logger.warning("SimpleX: image conversion unavailable: %s", exc)
        return png_path, thumb_uri

    async def send_image(self, chat_id: str, image_url: str, caption: Optional[str] = None, **kwargs) -> SendResult:
        """Send an image. Supports ``file://`` URLs and ``http(s)://`` URLs."""
        if image_url.startswith("file://"):
            file_path = unquote(image_url[7:])
        else:
            try:
                file_path = await cache_image_from_url(image_url)
            except Exception as e:
                logger.warning("SimpleX: failed to download image: %s", e)
                return SendResult(success=False, error=str(e))
        if not file_path or not Path(file_path).exists():
            return SendResult(success=False, error="Image file not found")
        try:
            png_path, thumb_uri = self._prepare_image(file_path)
        except Exception as exc:
            logger.warning("SimpleX: failed to prepare image: %s", exc)
            return SendResult(success=False, error=f"Failed to prepare image: {exc}")
        # /_send addresses by numeric ID; /f only accepts display names.
        item = {"filePath": png_path, "msgContent": {"type": "image", "image": thumb_uri, "text": caption or ""}}
        return await self._send_items(chat_id, [item], "Failed to send image")

    async def send_image_file(self, chat_id: str, image_path: str, caption: Optional[str] = None,
                              reply_to: Optional[str] = None, **kwargs) -> SendResult:
        return await self.send_image(chat_id, f"file://{image_path}", caption=caption, **kwargs)

    async def send_video(self, chat_id: str, video_path: str, caption: Optional[str] = None,
                         reply_to: Optional[str] = None, **kwargs) -> SendResult:
        """Videos go as file attachments."""
        return await self.send_document(chat_id, video_path, caption=caption)

    async def send_document(self, chat_id: str, file_path: str, caption: Optional[str] = None,
                            filename: Optional[str] = None, **kwargs) -> SendResult:
        if not Path(file_path).exists():
            return SendResult(success=False, error="File not found")
        item = {"filePath": file_path, "msgContent": {"type": "file", "text": caption or ""}}
        return await self._send_items(chat_id, [item], "Failed to send document")

    async def send_voice(self, chat_id: str, audio_path: str, caption: Optional[str] = None,
                         reply_to: Optional[str] = None, duration: int = 0, **kwargs) -> SendResult:
        """Send an audio file as an inline SimpleX voice note (``msgContent.type == "voice"``)."""
        if not Path(audio_path).exists():
            return SendResult(success=False, error="Voice file not found")
        item = {"msgContent": {"type": "voice", "text": caption or "", "duration": duration},
                "fileSource": {"filePath": audio_path}}
        return await self._send_items(chat_id, [item], "Failed to send voice message")

    async def send_typing(self, chat_id: str, metadata=None) -> None:
        """SimpleX has no typing-indicator API — no-op."""

    async def get_chat_info(self, chat_id: str) -> dict[str, Any]:
        is_group = chat_id.startswith("group:")
        return {"chat_id": chat_id, "type": "group" if is_group else "dm", "name": chat_id[6:] if is_group else chat_id}


def check_requirements() -> bool:
    """Plugin gate: require SIMPLEX_WS_URL AND the websockets package."""
    if not _get_scoped_secret("SIMPLEX_WS_URL"):
        return False
    try:
        import websockets
        return True
    except ImportError:
        return False


def validate_config(config) -> bool:
    extra = getattr(config, "extra", {}) or {}
    return bool(_get_scoped_secret("SIMPLEX_WS_URL") or extra.get("ws_url", ""))


def is_connected(config) -> bool:
    """Configured (env or config.yaml) ⇒ shown as connected in status."""
    return validate_config(config)


def _env_enablement() -> Optional[dict]:
    """``env_enablement_fn``: seed ``PlatformConfig.extra`` from the profile's env BEFORE adapter
    construction; ``None`` when ``SIMPLEX_WS_URL`` is unset."""
    ws_url = _get_scoped_secret("SIMPLEX_WS_URL", "").strip()
    if not ws_url:
        return None
    seed = _seed_extra_from_env((
        ("SIMPLEX_AUTO_ACCEPT", "auto_accept", lambda v: v.lower() not in {"0", "false", "no"}),
        ("SIMPLEX_GROUP_ALLOWED", "group_allowed", None),
    ), home_env="SIMPLEX_HOME_CHANNEL")
    return {"ws_url": ws_url, **seed}



async def _standalone_send(
    pconfig, chat_id: str, message: str, *,
    thread_id: Optional[str] = None, media_files: Optional[list[str]] = None, force_document: bool = False,
) -> dict[str, Any]:
    """Ephemeral WebSocket send for ``gateway/outbound/send`` when the gateway runner is not in
    this process (``hermes cron``). ``thread_id``/``force_document`` are signature parity only;
    ``media_files`` is accepted but only the text body is delivered — SimpleX file transfers need
    the daemon's filesystem-backed flow, which an ephemeral connection cannot drive safely."""
    try:
        import websockets as _wsclient
    except ImportError:
        return send_error("websockets not installed. Run: pip install websockets")
    extra = getattr(pconfig, "extra", {}) or {}
    ws_url = _get_scoped_secret("SIMPLEX_WS_URL") or extra.get("ws_url", "ws://127.0.0.1:5225")
    if not ws_url:
        return send_error("SimpleX standalone send: SIMPLEX_WS_URL is required")
    try:
        payload = {
            "corrId": f"{_CORR_PREFIX}snd-{int(time.time() * 1000)}",
            "cmd": _send_cmd(chat_id, [{"msgContent": {"type": "text", "text": message}}])}
        async with _wsclient.connect(ws_url, open_timeout=10, close_timeout=5) as ws:
            await ws.send(json.dumps(payload))
            await asyncio.sleep(0.5)  # let the daemon process the command before closing
        return {"success": True, "platform": "simplex", "chat_id": chat_id}
    except Exception as e:
        return send_error(f"SimpleX send failed: {describe_proxy_error(e, env_proxy_for_redaction(ws_url)) or e}")  # websockets reads *_PROXY


_SETUP_PROMPTS = (
    ("SIMPLEX_WS_URL", "Daemon WebSocket URL (default ws://127.0.0.1:5225)"),
    ("SIMPLEX_ALLOWED_USERS", "Allowed contactIds (comma-separated; blank=skip)"),
    ("SIMPLEX_GROUP_ALLOWED", "Allowed group IDs (comma-separated, or '*' for any; blank=disable groups)"),
    ("SIMPLEX_AUTO_ACCEPT", "Auto-accept incoming contact requests? (true/false, default true)"),
    ("SIMPLEX_HOME_CHANNEL", "Home channel contact/group ID (or empty)"))


def interactive_setup() -> None:
    """``hermes setup gateway`` → SimpleX wizard (writes ``~/.hermes/.env``); CLI helpers are lazy-imported."""
    from hermes_cli.config import get_env_value, save_env_value
    from hermes_cli.cli_output import print_header, print_info, prompt
    from hermes_cli.setup_platforms import declines_reconfigure
    print_header("SimpleX Chat")
    if declines_reconfigure("SimpleX", "Reconfigure SimpleX?", "SIMPLEX_WS_URL"):
        return
    for line in ("Requirements:", "  1. simplex-chat daemon running (e.g. `simplex-chat -p 5225`).",
                 "  2. Python package `websockets` installed (`pip install websockets`)."):
        print_info(line)
    for var, question in _SETUP_PROMPTS:
        suffix = " [keep current]" if get_env_value(var) else ""
        value = prompt(f"{question}{suffix}")
        if value:
            save_env_value(var, value)
    print_info("Done. Make sure the simplex-chat daemon is running before starting the gateway.")


def register(ctx) -> None:
    ctx.register_platform(
        name="simplex", label="SimpleX Chat", adapter_factory=lambda cfg: SimplexAdapter(cfg),
        dashboard_description="Talk to Hermes over SimpleX Chat via a local simplex-chat daemon.",
        docs_url="https://hermes-agent.nousresearch.com/docs/user-guide/messaging/simplex",
        check_fn=check_requirements, validate_config=validate_config, is_connected=is_connected,
        required_env=["SIMPLEX_WS_URL"],
        install_hint=("pip install websockets   # SimpleX adapter requires the websockets package"),
        setup_fn=interactive_setup, env_enablement_fn=_env_enablement, cron_deliver_env_var="SIMPLEX_HOME_CHANNEL",
        standalone_sender_fn=_standalone_send, allowed_users_env="SIMPLEX_ALLOWED_USERS",
        allow_all_env="SIMPLEX_ALLOW_ALL_USERS", max_message_length=MAX_MESSAGE_LENGTH, emoji="🔒",
        pii_safe=True,  # SimpleX uses opaque contact IDs only — nothing to redact
        allow_update_command=True,
        platform_hint=(
            "You are chatting via SimpleX Chat, a private decentralised "
            "messenger. Contacts are identified by opaque internal IDs, "
            "not phone numbers or usernames. SimpleX supports standard "
            "markdown formatting. There is no typing indicator and no "
            "hard message length limit, but keep responses conversational. "
            "You can attach native images, voice notes, and arbitrary "
            "files; the adapter handles MEDIA:<path> tags by sending them "
            "as inline voice notes (audio extensions) or documents."))
