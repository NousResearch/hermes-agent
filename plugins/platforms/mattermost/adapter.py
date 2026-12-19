"""Mattermost gateway adapter — REST API v4 + WebSocket via aiohttp (no Mattermost SDK).

Environment variables:
    MATTERMOST_URL              Server URL (e.g. https://mm.example.com)
    MATTERMOST_TOKEN            Bot token or personal-access token
    MATTERMOST_ALLOWED_USERS    Comma-separated user IDs
    MATTERMOST_HOME_CHANNEL     Channel ID for cron/notification delivery
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import mimetypes
import os
import re
import secrets
import time
from pathlib import Path
from time import monotonic
from urllib.parse import quote as _quote
from urllib.parse import unquote as _unquote
from typing import Any, Dict, List, Optional, Tuple, cast

from gateway.config import Platform, PlatformConfig
from gateway.platforms.helpers import MessageDeduplicator
from gateway.platforms.helpers import bounded_put, cancel_task
from gateway.platforms.base import ExecApprovalPrompt, gateway_trust_env, BasePlatformAdapter, SendResult
from gateway.platforms.event import MessageEvent, MessageType
from gateway.platforms._shared import (
    apply_yaml_bridge as _apply_yaml_bridge, env_is_connected as _env_is_connected,
    extra_or_secret as _extra_or_secret, get_scoped_secret as _get_scoped_secret,
    send_error
)

logger = logging.getLogger(__name__)

_Metadata = Optional[dict[str, Any]]

# Server default is 16383, but 4000 is the practical limit for readable messages.
MAX_POST_LENGTH = 4000

# Channel type codes returned by the Mattermost API ("P" private → treat as group).
_CHANNEL_TYPE_MAP = {"D": "dm", "G": "group", "P": "group", "O": "channel"}

_MATTERMOST_DISABLE_MENTIONS_PROPS = {"disable_mentions": True}

_RECONNECT_BASE_DELAY, _RECONNECT_MAX_DELAY, _RECONNECT_JITTER = 2.0, 60.0, 0.2  # exponential backoff

_USER_BOT_CACHE_TTL = 60.0  # Mattermost admins can convert accounts in place.
_USER_BOT_LOOKUP_TIMEOUT = 1.0  # The WebSocket processes inbound events serially.
_USER_BOT_FAILURE_TTL = 10.0
_USER_BOT_CACHE_SIZE = 4096
_POST_WITH_FILE_ERROR = "Failed to post with file"
_MEDIA_MSG_TYPES = (("image/", MessageType.PHOTO), ("audio/", MessageType.VOICE))  # first match wins
_INBOUND_CACHE_EXT = {"image/": ".png", "audio/": ".ogg"}  # mime prefix → default extension for cached media

# --- Interactive button layer (exec-approval cards) ---
_CALLBACK_PATH = "/mm-callback/"   # route prefix; the trailing path component is the per-startup secret
_CALLBACK_MAX_BODY = 16 * 1024     # callback JSON is tiny; larger bodies are not ours
_CALLBACK_PENDING_CAP = 200        # bounded card registry; bounded_put evicts the oldest
_CALLBACK_TTL_SECONDS = 3600       # registry entry lifetime; the approval gate's own timeout settles first
_CALLBACK_RATE_LIMIT = 60          # callback requests per source IP per window (unauthenticated surface)
_CALLBACK_RATE_WINDOW = 60.0       # seconds
_CALLBACK_RATE_PEERS = 256         # bounded per-IP bookkeeping; oldest window evicted
_EXPIRED_NOTICE = "⌛ Approval expired — no command was waiting."  # mirrors gateway/relay/prompt_resolvers.py
_ALREADY_RESOLVED_NOTICE = "This approval was already answered."  # a concurrent tap claimed the card first
_TAPPER_REFUSAL_NOTICE = ("Could not verify you are a member of this channel, so the tap was "
                          "ignored. If you are a member, ask an admin to check the bot's channel access.")
_CARD_MISMATCH_NOTICE = "This tap does not match the card's own routing state — nothing was changed."
_SENDER_NOT_AUTHORIZED_NOTICE = "You are not authorized to answer this."  # platform allowlist gate on taps
_SETTLED_ELSEWHERE_NOTICE = "✅ Answered elsewhere — this card is settled."  # typed answer or another surface
_PICKER_PROVIDER_PAGE = 8  # provider buttons per picker card page
_PICKER_MODEL_PAGE = 8     # model buttons per picker card page
_PICKER_CAP = 50           # bounded model-picker registry (post_id → state)
_PICKER_EXPIRED_NOTICE = "⌛ This picker expired — run /model again."
_CLARIFY_EXPIRED_NOTICE = "⌛ This question expired — no answer was waiting."
_CONFIRM_EXPIRED_NOTICE = "⌛ This confirmation expired — the command is no longer waiting."
_SLASH_BRIDGE_PLUGIN_ID = "com.hermes-agent.slash-bridge"  # native autocomplete bridge plugin
_SLASH_BRIDGE_MAX_COMMANDS = 80       # registration cap (registry is ~60; keeps the payload sane)
_RESOLUTION_WORDS = {"once": "once", "session": "for this session", "always": "permanently"}


def _with_mentions_disabled(payload: dict[str, Any]) -> dict[str, Any]:
    """Return a post payload that prevents Mattermost from firing mentions."""
    props, disable = payload.get("props"), _MATTERMOST_DISABLE_MENTIONS_PROPS
    payload["props"] = {**props, **disable} if isinstance(props, dict) else dict(disable)
    return payload


def _channel_id_set(raw: Any) -> set:
    """Parse a list or comma-separated string of channel IDs into a stripped set."""
    items = raw if isinstance(raw, list) else str(raw).split(",")
    return {str(c).strip() for c in items if str(c).strip()}


_SLASH_COMMAND_NAMES: Optional[frozenset] = None


def _is_registered_slash_command(text: str) -> bool:
    """True when *text* starts with '/' and names a Hermes command (canonical or alias).

    Slash-bridge posts arrive exactly as typed ("/model …") and carry no @mention, so the channel
    mention gate must not discard them. Mattermost clients intercept "/" before the server, so a
    "/" prefix reaching a channel at all is an explicit invocation routed through the bridge —
    never ambient chatter. Unknown names stay gated."""
    global _SLASH_COMMAND_NAMES
    stripped = (text or "").lstrip()
    if len(stripped) < 2 or stripped[0] != "/":
        return False
    head = stripped[1:].split(None, 1)[0].lower()
    if not head:
        return False
    if _SLASH_COMMAND_NAMES is None:
        try:
            from hermes_cli.commands import COMMAND_REGISTRY
            names = set()
            for cmd in COMMAND_REGISTRY:
                names.add(cmd.name.lower())
                names.update(str(alias).lower() for alias in cmd.aliases)
            _SLASH_COMMAND_NAMES = frozenset(names)
        except Exception:  # health: allow BLE001 -- registry introspection is defensive; empty name set is the safe fallback
            _SLASH_COMMAND_NAMES = frozenset()
    return head in _SLASH_COMMAND_NAMES


def _consume_cb_task_result(task: Any) -> None:
    """A retire edit's own failure is debug noise, never a crash: the approval already settled and
    nothing in the callback layer may raise into the event loop's unhandled-task handler."""
    if not task.cancelled() and task.exception() is not None:
        logger.debug("Mattermost: card retire task failed", exc_info=task.exception())


def _post_result(data: dict[str, Any], error: str) -> SendResult:
    if not data or "id" not in data:
        return SendResult(success=False, error=error)
    return SendResult(success=True, message_id=data["id"])


def _url_filename(url: str, fallback: str) -> str:
    return url.rsplit("/", 1)[-1].split("?")[0] or fallback


def _url_and_token(config) -> tuple[str, str]:
    """(server URL, token): ``config`` first, MATTERMOST_URL / MATTERMOST_TOKEN env fallback."""
    extra = getattr(config, "extra", {}) or {}
    return (extra.get("url") or _get_scoped_secret("MATTERMOST_URL", ""),
            getattr(config, "token", None) or _get_scoped_secret("MATTERMOST_TOKEN", ""))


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

    splits_long_messages = True  # send() chunks via truncate_message(MAX_POST_LENGTH)
    serial_receive_loop = True  # the WebSocket loop awaits each event before reading the next
    # NOTE: no _EA_ACTION_STYLES override — the base mapping {"once": "primary", "deny": "danger"}
    # is already valid Mattermost vocabulary (default/primary/danger); "good" is Slack-only.

    def __init__(self, config: PlatformConfig):
        super().__init__(config, Platform.MATTERMOST)
        self._base_url, self._token = _url_and_token(config)
        self._base_url = self._base_url.rstrip("/")
        self._bot_user_id = self._bot_username = ""
        self._session: Any = None  # aiohttp.ClientSession
        self._ws: Any = None  # aiohttp.ClientWebSocketResponse
        self._ws_task: Optional[asyncio.Task] = None
        self._reconnect_task: Optional[asyncio.Task] = None
        self._closing = False
        # Reply mode: "thread" to nest replies, "off" for flat messages.
        self._reply_mode: str = (
            config.extra.get("reply_mode", "") or _get_scoped_secret("MATTERMOST_REPLY_MODE", "off")).lower()
        self._last_post_status: Optional[int] = None  # POST-only, read by the broken-thread-root fallback
        self._last_post_error: str = ""
        self._user_is_bot_cache: dict[str, tuple[float, bool]] = {}
        self._dedup = MessageDeduplicator()
        # Interactive-button callback layer: listener config (env-over-YAML via the shared readers,
        # never os.getenv), the per-startup secret path component, and the bounded pending-card
        # registry (request_id → card state) that callback taps are matched against.
        # Bind defaults to LOOPBACK: Mattermost signs nothing on an integration-action callback
        # (docs.mattermost.com interactive-messages, "Authenticating the server"), so the URL
        # secret is a bearer capability that ships inside the card's props. Reachability is the
        # real boundary — same-host/container Mattermost needs only loopback; operators whose
        # Mattermost lives elsewhere set MATTERMOST_CALLBACK_BIND and firewall it to the MM server.
        self._cb_bind = str(_extra_or_secret(config.extra, "callback_bind", "MATTERMOST_CALLBACK_BIND", "127.0.0.1") or "127.0.0.1")
        try:
            self._cb_port = int(_extra_or_secret(config.extra, "callback_port", "MATTERMOST_CALLBACK_PORT", "18766"))
        except (TypeError, ValueError):
            self._cb_port = 18766
        self._cb_host = str(_extra_or_secret(config.extra, "callback_host", "MATTERMOST_CALLBACK_HOST", "127.0.0.1") or "127.0.0.1")
        self._cb_secret = str(_get_scoped_secret("MATTERMOST_CALLBACK_SECRET", "") or secrets.token_urlsafe(16))
        self._cb_runner: Any = None  # aiohttp.web.AppRunner serving the callback route
        self._cb_pending: dict[str, Any] = {}  # request_id → {post_id, channel_id, session_key, created}
        self._cb_settle_tasks: set = set()  # in-flight retire edits (approval-wait observers)
        self._cb_rate: dict[str, tuple[float, int]] = {}  # peer ip → (window start, hits)
        self._cb_peer_nets: Optional[list] = None  # None = no pinning; else only these peers may deliver taps
        self._cb_peer_pending = False  # beyond-loopback bind with unresolved peers: taps refused fail-closed
        self._cb_peer_retry: Any = None  # background task re-deriving peers while pending
        self._mm_pickers: dict[str, Any] = {}  # post_id → model-picker state (bounded by _PICKER_CAP)
        self._mm_clarifies: dict[str, Any] = {}  # post_id → clarify card state
        self._mm_confirms: dict[str, Any] = {}  # post_id → slash-confirm card state
        self._slash_register_task: Any = None  # in-flight native-autocomplete registration pass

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
        """{method} /api/v4/{path}; POST also records _last_post_status/_last_post_error."""
        import aiohttp
        if ".." in path:
            logger.error("MM API path traversal blocked: %s", path)
            return {}
        url = f"{self._base_url}/api/v4/{path.lstrip('/')}"
        is_post = method == "POST"
        if is_post:
            self._last_post_status, self._last_post_error = None, ""
        kwargs: dict[str, Any] = {"headers": self._headers()}
        if payload is not None:
            kwargs["json"] = payload
        if method != "PUT":  # PUT relies on the session default timeout
            kwargs["timeout"] = aiohttp.ClientTimeout(total=30)
        try:
            async with getattr(self._session, method.lower())(url, **kwargs) as resp:
                if is_post:
                    self._last_post_status = resp.status
                if resp.status >= 400:
                    body = await resp.text()
                    if is_post:
                        self._last_post_error = body or ""
                    logger.error("MM API %s %s → %s: %s", method, path, resp.status, body[:200])  # health: allow HX017 -- server error body, not a message
                    return {}
                return await resp.json()
        except aiohttp.ClientError as exc:
            if is_post:
                self._last_post_error = str(exc)
            logger.error("MM API %s %s network error: %s", method, path, exc)
            return {}

    async def _api_get(self, path: str) -> dict[str, Any]:
        return await self._api("GET", path)

    async def _api_post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        return await self._api("POST", path, payload)

    # --- Native slash-command registration (Hermes Slash Bridge plugin) ---

    async def _api_plugin(self, method: str, path: str,
                          payload: Optional[dict[str, Any]] = None) -> Optional[dict[str, Any]]:
        """{method} {base_url}/plugins/{path}. Returns None — not {} — when the plugin is absent,
        so callers can distinguish 'not installed' from 'installed, empty response'."""
        import aiohttp
        url = f"{self._base_url}/plugins/{path.lstrip('/')}"
        try:
            async with getattr(self._session, method.lower())(
                    url, headers=self._headers(), json=payload,
                    timeout=aiohttp.ClientTimeout(total=15)) as resp:
                if resp.status >= 400:
                    return None
                return await resp.json()
        except (TimeoutError, aiohttp.ClientError, TypeError, AttributeError):
            return None

    async def _register_slash_commands(self) -> None:
        """Register Hermes's slash commands with the Slash Bridge plugin so Mattermost's native
        "/" autocomplete lists them. Team-scoped: Mattermost has no global command scope outside
        team channels, so there is one registration per team the bot belongs to. Idempotent
        (re-registering updates in place) and strictly non-fatal: without the plugin the typed
        " /cmd" fallback stays in place and this logs one info line per connect."""
        try:
            from hermes_cli.commands import COMMAND_REGISTRY
            raw_teams = await self._api_get("users/me/teams")
            teams = raw_teams if isinstance(raw_teams, list) else []  # endpoint returns a list
            labels = {str(t.get("id")): str(t.get("name") or t.get("id"))
                      for t in teams if isinstance(t, dict) and t.get("id")}
            team_ids = list(labels)
            # A bot may belong to no team at all (DMs don't require one) — registration is
            # user-side scoped, so an explicit team id keeps autocomplete working regardless.
            extra_ids = (_extra_or_secret(self.config.extra, "slash_team_id",
                                          "MATTERMOST_SLASH_TEAM_ID", "") or "")
            for tid in (part.strip() for part in extra_ids.split(",")):
                if tid and tid not in team_ids:
                    team_ids.append(tid)
                    labels[tid] = tid
            if not team_ids:
                return
            defs = [c for c in COMMAND_REGISTRY if not c.cli_only][:_SLASH_BRIDGE_MAX_COMMANDS]
            if not defs:
                return
            for team_id in team_ids:
                data = await self._api_plugin("POST", f"{_SLASH_BRIDGE_PLUGIN_ID}/register", {
                    "commands": [{
                        "trigger": c.name,
                        "display_name": "/" + c.name,
                        "description": (c.description or "")[:120],
                        "auto_complete": True,
                        "hint": c.args_hint or "",
                        "team_id": team_id,
                    } for c in defs]})
                if data is None:
                    logger.info(
                        "Mattermost: Slash Bridge plugin not installed — native autocomplete inactive")
                    return
                logger.info(
                    "Mattermost: slash commands registered (team=%s, registered=%d, skipped=%d)",
                    labels.get(team_id, team_id),
                    len(data.get("registered") or []), len(data.get("skipped") or []))
        except Exception:
            logger.debug("Mattermost: slash-command registration failed", exc_info=True)

    def _last_post_failure_is_broken_thread_root(self) -> bool:
        """Return True only for clear invalid/missing Mattermost thread roots."""
        body = (self._last_post_error or "").lower()
        if self._last_post_status not in {400, 404} or not body:
            return False
        return (any(marker in body for marker in ("root_id", "rootid", "root id", "thread", "post"))
                and any(marker in body for marker in ("invalid", "not found", "does not exist", "missing")))

    async def _post_preserving_thread(
        self, chat_id: str, payload: dict[str, Any], metadata: _Metadata) -> dict[str, Any]:
        """Post once, optionally falling back flat for final notify content."""
        data = await self._api_post("posts", payload)
        if (data or "root_id" not in payload or not (isinstance(metadata, dict) and metadata.get("notify"))
                or not self._last_post_failure_is_broken_thread_root()):
            return data
        flat_payload = {k: v for k, v in payload.items() if k != "root_id"}
        body = str(flat_payload.get("message") or "")
        flat_payload["message"] = self.warning_text(
            ("⚠️ Mattermost thread delivery failed; posting final reply in channel.\n\n" + body).strip(), body)
        logger.warning("Mattermost: falling back to flat channel delivery for notify-worthy post in %s", chat_id)
        return await self._api_post("posts", flat_payload)

    async def _post_message(self, chat_id: str, message: str, reply_to: Optional[str], metadata: _Metadata,
                            file_ids: Optional[list[str]] = None) -> dict[str, Any]:
        """Build a mentions-disabled post payload (+ optional root_id) and post it."""
        base: dict[str, Any] = {"channel_id": chat_id, "message": message}
        if file_ids is not None:
            base["file_ids"] = file_ids
        payload = _with_mentions_disabled(base)
        if self._reply_mode == "thread":
            # root_id from reply_to, else metadata["thread_id"]/["root_id"], resolved to the true thread root.
            candidate = reply_to or (
                isinstance(metadata, dict) and (metadata.get("thread_id") or metadata.get("root_id")))
            if candidate:
                payload["root_id"] = await self._resolve_root_id(str(candidate))
        return await self._post_preserving_thread(chat_id, payload, metadata)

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
        self._session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30), trust_env=gateway_trust_env())
        self._closing = False
        me = await self._api_get("users/me")
        if not me or "id" not in me:
            logger.error("Mattermost: failed to authenticate — check MATTERMOST_TOKEN and MATTERMOST_URL")
            await self._session.close()
            return False
        self._bot_user_id, self._bot_username = me["id"], me.get("username", "")
        logger.info(
            "Mattermost: authenticated as @%s (%s) on %s", self._bot_username, self._bot_user_id, self._base_url)
        await self._start_callback_listener()
        self._ws_task = asyncio.create_task(self._ws_loop())
        self._mark_connected()
        self._wire_plugin_handlers(None)  # plugin-registered native handlers
        # Native "/" autocomplete: hand the command list to the Slash Bridge plugin (non-fatal,
        # no-op without the plugin). Runs in the background so connect() is never delayed.
        self._slash_register_task = asyncio.create_task(self._register_slash_commands())
        return True

    async def disconnect(self) -> None:
        self._closing = True
        await self._stop_callback_listener()
        await cancel_task(self._ws_task)
        for task in list(self._cb_settle_tasks):
            task.cancel()
        if self._slash_register_task is not None:
            self._slash_register_task.cancel()
        if self._reconnect_task and not self._reconnect_task.done():
            self._reconnect_task.cancel()
        if self._ws:
            await self._ws.close()
            self._ws = None
        if self._session and not self._session.closed:
            await self._session.close()
        logger.info("Mattermost: disconnected")

    async def _resolve_root_id(self, post_id: str) -> str:
        """Resolve a post_id to its thread root_id (a reply's own ID causes "Invalid RootId parameter")."""
        if not post_id:
            return post_id
        data = await self._api_get(f"posts/{post_id}")
        return data["root_id"] if data and data.get("root_id") else post_id

    async def send(
        self, chat_id: str, content: str, reply_to: Optional[str] = None, metadata: _Metadata = None) -> SendResult:
        """Send a message (or multiple chunks) to a channel; reply_to / metadata["thread_id"] is the root post."""
        if not content:
            return SendResult(success=True)
        result = SendResult(success=True)
        for chunk in self.truncate_message(self.format_message(content), MAX_POST_LENGTH):
            result = _post_result(await self._post_message(chat_id, chunk, reply_to, metadata), "Failed to create post")
            if not result.success:
                break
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

    async def edit_message(self, chat_id: str, message_id: str, content: str, *, finalize: bool = False) -> SendResult:
        payload = _with_mentions_disabled({"message": self.format_message(content)})
        return _post_result(await self._api("PUT", f"posts/{message_id}/patch", payload), "Failed to edit post")

    async def send_image(self, chat_id: str, image_url: str, caption: Optional[str] = None,
                         reply_to: Optional[str] = None, metadata: _Metadata = None) -> SendResult:
        return await self._send_url_as_file(chat_id, image_url, caption, reply_to, "image", metadata)

    async def send_image_file(self, chat_id: str, image_path: str, caption: Optional[str] = None,
                              reply_to: Optional[str] = None, metadata: _Metadata = None) -> SendResult:
        return await self._send_local_file(chat_id, image_path, caption, reply_to, metadata=metadata)

    async def send_document(
        self, chat_id: str, file_path: str, caption: Optional[str] = None, file_name: Optional[str] = None,
        reply_to: Optional[str] = None, metadata: _Metadata = None) -> SendResult:
        return await self._send_local_file(chat_id, file_path, caption, reply_to, file_name, metadata)

    async def send_voice(self, chat_id: str, audio_path: str, caption: Optional[str] = None,
                         reply_to: Optional[str] = None, metadata: _Metadata = None, **kwargs: Any) -> SendResult:
        return await self._send_local_file(chat_id, audio_path, caption, reply_to, metadata=metadata)

    async def send_video(self, chat_id: str, video_path: str, caption: Optional[str] = None,
                         reply_to: Optional[str] = None, metadata: _Metadata = None) -> SendResult:
        return await self._send_local_file(chat_id, video_path, caption, reply_to, metadata=metadata)

    def format_message(self, content: str) -> str:
        """Mattermost renders standard Markdown; reduce ![alt](url) to the bare URL (inline preview)."""
        return re.sub(r"!\[([^\]]*)\]\(([^)]+)\)", r"\2", content)

    # --- File helpers ---

    async def _send_url_as_file(self, chat_id: str, url: str, caption: Optional[str], reply_to: Optional[str],
                                kind: str = "file", metadata: _Metadata = None) -> SendResult:
        """Download a URL and upload it as a file attachment (text fallback with the URL on failure)."""
        from gateway.platforms.base import read_httpx_body_with_limit
        from gateway.platforms.helpers import ssrf_checked_aiohttp_get
        from utils.url_safety import is_safe_url

        async def fallback() -> SendResult:  # the URL as text is not the media (#160210)
            sent = await self.send(chat_id, f"{caption or ''}\n{url}".strip(), reply_to, metadata=metadata)
            sent.link_fallback = True
            return sent

        if not is_safe_url(url):
            logger.warning("Mattermost: blocked unsafe URL (SSRF protection)")
            return await fallback()
        import aiohttp
        for attempt in range(3):  # retry 5xx/429 and network errors twice with linear backoff
            try:
                async with ssrf_checked_aiohttp_get(self._session, url, timeout=aiohttp.ClientTimeout(total=30)) as resp:
                    if (resp.status >= 500 or resp.status == 429) and attempt < 2:
                        logger.debug("Mattermost download retry %d/2 for %s (status %d)",
                                     attempt + 1, url[:80], resp.status)
                    elif resp.status >= 400:
                        file_data = None  # fall back outside the download's timeout scope
                        break
                    else:
                        file_data = await read_httpx_body_with_limit(
                            resp, media_type="image", body=resp.content.iter_chunked(65536))
                        ct = resp.content_type or "application/octet-stream"
                        break
            except ValueError as exc:  # over the media cap or an SSRF-blocked redirect hop; a retry would repeat it
                logger.warning("Mattermost: refusing %s: %s", url[:80], exc)
                return await fallback()
            except (TimeoutError, aiohttp.ClientError) as exc:
                if attempt == 2:
                    logger.warning("Mattermost: failed to download %s after %d attempts: %s", url, attempt + 1, exc)
                    return await fallback()
            await asyncio.sleep(1.5 * (attempt + 1))
        if file_data is None:
            return await fallback()
        file_id = await self._upload_file(chat_id, file_data, _url_filename(url, f"{kind}.png"), ct)
        return await self._post_with_file(chat_id, file_id, caption, reply_to, metadata) if file_id else await fallback()

    async def _send_local_file(
        self, chat_id: str, file_path: str, caption: Optional[str], reply_to: Optional[str],
        file_name: Optional[str] = None, metadata: _Metadata = None) -> SendResult:
        """Upload a local file and attach it to a post."""
        p = Path(file_path)
        if not p.exists():
            logger.warning("Mattermost: local file not found, skipping: %s", file_path)
            return SendResult(success=True, message_id=None)
        fname = file_name or p.name
        file_id = await self._upload_file(chat_id, p.read_bytes(), fname,
                                          mimetypes.guess_type(fname)[0] or "application/octet-stream")
        if not file_id:
            return SendResult(success=False, error="File upload failed")
        return await self._post_with_file(chat_id, file_id, caption, reply_to, metadata)

    async def _load_batch_image(self, image_url: str, index: int) -> Optional[tuple[bytes, str, str]]:
        """Read a file:// or remote image for a batch post → (data, filename, content_type), or None to skip."""
        import aiohttp
        if image_url.startswith("file://"):
            local_path = _unquote(image_url[7:])
            p = Path(local_path)
            if not p.exists():
                logger.warning("Mattermost: skipping missing image %s", local_path)
                return None
            return p.read_bytes(), p.name, mimetypes.guess_type(p.name)[0] or "image/png"
        from gateway.platforms.base import read_httpx_body_with_limit
        from gateway.platforms.helpers import ssrf_checked_aiohttp_get
        from utils.url_safety import is_safe_url
        if not is_safe_url(image_url):
            logger.warning("Mattermost: blocked unsafe image URL in batch")
            return None
        try:
            async with ssrf_checked_aiohttp_get(self._session, image_url, timeout=aiohttp.ClientTimeout(total=30)) as resp:
                if resp.status >= 400:
                    logger.warning("Mattermost: failed to download image (HTTP %d): %s", resp.status, image_url[:80])
                    return None
                file_data = await read_httpx_body_with_limit(
                    resp, media_type="image", body=resp.content.iter_chunked(65536))
                ct = resp.content_type or "image/png"
        except Exception as dl_err:
            logger.warning("Mattermost: download failed for %s: %s", image_url[:80], dl_err)
            return None
        return file_data, _url_filename(image_url, f"image_{index}.png"), ct

    async def send_multiple_images(self, chat_id: str, images: list[tuple[str, str]],
                                   metadata: _Metadata = None, human_delay: float = 0.0) -> SendResult:
        """Send a batch of images as one post; chunked at Mattermost's 5-``file_ids`` cap, each chunk
        falling back to the base per-image loop on failure."""
        if not images:
            return SendResult(success=False, error="no images to send")
        chunks = [images[i:i + 5] for i in range(0, len(images), 5)]  # Mattermost post file_ids cap
        delivered = linked = False  # linked: a refused image's URL went out as text (no second notice)
        for chunk_idx, chunk in enumerate(chunks):
            if human_delay > 0 and chunk_idx > 0:
                await asyncio.sleep(human_delay)
            file_ids, caption_parts, retry = [], [], list(chunk)  # retry: refused links already went out
            try:
                for image_url, alt_text in chunk:
                    loaded = await self._load_batch_image(image_url, len(file_ids))
                    if loaded is None and not image_url.startswith("file://"):
                        # Refused/failed remote image already left the reply text: keep the link.
                        sent = await self.send(chat_id, f"{alt_text}\n{image_url}" if alt_text else image_url,
                                               metadata=metadata)
                        retry.remove((image_url, alt_text))
                        linked = linked or sent.success
                        continue
                    if alt_text:
                        caption_parts.append(alt_text)
                    if loaded is not None and (fid := await self._upload_file(chat_id, *loaded)):
                        file_ids.append(fid)
                if not file_ids:
                    continue
                logger.info("Mattermost: sending %d image(s) as single post (chunk %d/%d)",
                            len(file_ids), chunk_idx + 1, len(chunks))
                data = await self._post_message(chat_id, "\n".join(caption_parts), None, metadata, file_ids)
                if data and "id" in data:
                    delivered = True
                else:
                    logger.warning("Mattermost: multi-image post failed, falling back")
                    fallback = await super().send_multiple_images(chat_id, retry, metadata, human_delay=human_delay)
                    delivered, linked = delivered or fallback.success, linked or fallback.link_fallback
            except Exception as e:
                logger.warning("Mattermost: multi-image send failed (chunk %d/%d), falling back: %s",
                               chunk_idx + 1, len(chunks), e, exc_info=True)
                fallback = await super().send_multiple_images(chat_id, retry, metadata, human_delay=human_delay)
                delivered, linked = delivered or fallback.success, linked or fallback.link_fallback
        return SendResult(success=delivered, error=None if delivered else "all images failed to send",
                          link_fallback=linked and not delivered)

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
            if _is_registered_slash_command(message_text):
                # Slash-bridge posts arrive exactly as typed ("/model …") with no @mention. A "/"
                # prefix reaching a channel at all means the client routed a registered command
                # through the bridge — that is an explicit invocation, not ambient chatter.
                logger.debug("Mattermost: slash command accepted without @mention (channel=%s)", channel_id)
                return message_text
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
        # Ignore own messages, system posts and redeliveries.
        sender_id, post_id = post.get("user_id", ""), post.get("id", "")
        if sender_id == self._bot_user_id or post.get("type") or self._dedup.is_duplicate(post_id):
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
        props = post.get("props")
        bot_hint = isinstance(props, dict) and str(props.get("from_bot", "")).lower() == "true"
        bot_admission = str(mode).strip().lower() in {"all", "mentions"}
        if not source.is_bot and not source.profile_route_rejected and (bot_hint or bot_admission):
            admitted = self._is_sender_authorized(sender_id, chat_type, channel_id, thread_id=thread_id) is True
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

    # --- Interactive buttons (exec-approval cards) ---
    #
    # Mattermost renders legacy ``props.attachments[].actions[]`` buttons (proven on client v11.7;
    # ``mm_blocks`` does not render there, and a JSON-*string* attachment is server-stripped to
    # null). The integration callback does NOT echo the action ``id`` back (verified 2026-12-06 tap
    # log), so everything a tap needs to route rides in ``integration.context``. Taps resolve through
    # the SAME gateway gate typed ``/approve`` uses (``approval.gate.resolve_gateway_approval_card``)
    # with the tapping user's own identity as the actor — no new trust path.

    _CALLBACK_CHOICES = frozenset({"once", "session", "always", "deny"})

    async def _cb_configure_peers(self, quiet: bool = False) -> None:
        """Peer pinning for the callback listener: WHICH network peers may deliver taps.

        An explicit ``callback_allowed_peers`` (comma-separated IPs/CIDRs) decides wherever
        it is set — the escape hatch for a proxy in front of Mattermost, whose IP is then the
        real peer and the URL host would be the wrong one. When unset and the bind reaches
        beyond loopback, the configured server URL's host is resolved as best-effort pinning:
        Mattermost POSTs integration actions from its own process, so for a direct URL the
        peer IS that host. Derivation failing FAILS CLOSED: peers stay pending, taps are
        refused, and a background task retries until the address resolves — recovery needs no
        restart, and a DNS outage never silently reopens the port to strangers. Loopback binds
        need no pinning — reachability is already the boundary there, and the per-startup URL
        secret plus the identity gates stand.
        """
        import ipaddress
        from urllib.parse import urlparse
        raw = str(_extra_or_secret(self.config.extra, "callback_allowed_peers", "MATTERMOST_CALLBACK_ALLOWED_PEERS", "") or "")
        nets: list = []
        for item in raw.replace(";", ",").split(","):
            item = item.strip()
            if not item:
                continue
            try:
                nets.append(ipaddress.ip_network(item, strict=False))
            except ValueError:  # health: allow BLE001 -- a bad CIDR entry is a config typo, not a crash
                logger.warning("Mattermost: ignoring unparsable callback_allowed_peers entry %r", item)
        source = "callback_allowed_peers"
        if not nets and self._cb_bind not in ("127.0.0.1", "localhost", "::1"):
            source = "MATTERMOST_URL host"
            host = urlparse(self._base_url).hostname or ""
            try:
                infos = await asyncio.get_running_loop().getaddrinfo(host, None) if host else []
                nets = [ipaddress.ip_network(a) for a in dict.fromkeys(i[4][0] for i in infos)]  # /32s: `in` needs networks
            except (OSError, ValueError):
                source = ""
                nets = []
        loopback = self._cb_bind in ("127.0.0.1", "localhost", "::1")
        was_pending = self._cb_peer_pending
        self._cb_peer_nets = nets or None
        self._cb_peer_pending = not nets and not loopback
        if self._cb_peer_nets:
            logger.info("Mattermost: callback peer pinning ON (%d network(s) from %s)%s",
                        len(nets), source, " — recovered, taps live again" if was_pending else "")
        elif self._cb_peer_pending:
            (logger.debug if quiet else logger.warning)(
                "Mattermost: bind %s reaches beyond loopback and callback peers are UNRESOLVED (%s) "
                "— taps are refused (fail closed) until the Mattermost server's address resolves; "
                "set callback_allowed_peers to pin it manually", self._cb_bind, source or "host derivation failed")
            self._cb_schedule_peer_retry()

    def _cb_schedule_peer_retry(self) -> None:
        """One background re-derivation task at a time; runs until pinned or the listener stops."""
        if self._cb_peer_retry is None or self._cb_peer_retry.done():
            self._cb_peer_retry = asyncio.get_running_loop().create_task(self._cb_peer_retry_loop())

    async def _cb_peer_retry_loop(self) -> None:
        import asyncio
        while self._cb_peer_pending and self._cb_runner is not None:
            await asyncio.sleep(30)
            if not self._cb_peer_pending or self._cb_runner is None:
                return
            try:
                await self._cb_configure_peers(quiet=True)
            except Exception:  # health: allow BLE001 -- configure is defensive; stay pending, retry next round
                logger.debug("Mattermost: callback peer re-derivation failed", exc_info=True)

    async def _start_callback_listener(self) -> None:
        """Serve the button-callback route (idempotent: a reconnect keeps the running listener).

        A bind failure leaves the listener down and ``_send_exec_approval_prompt`` fails, so the
        runner's button→text fallback keeps typed ``/approve`` working — dead buttons never go out.
        """
        import aiohttp.web
        if self._cb_runner is not None:
            return
        app = aiohttp.web.Application(client_max_size=_CALLBACK_MAX_BODY)
        app.router.add_post(_CALLBACK_PATH + "{secret}", self._handle_mm_callback)
        runner = aiohttp.web.AppRunner(app, access_log=None)
        try:
            await runner.setup()
            await aiohttp.web.TCPSite(runner, self._cb_bind, self._cb_port).start()
        except Exception as exc:  # health: allow BLE001 -- listener bind failure degrades to typed /approve; already logged with context
            logger.warning("Mattermost: callback listener failed on %s:%s — %s "
                           "(approval cards fall back to typed /approve)", self._cb_bind, self._cb_port, exc)
            await runner.cleanup()
            return
        self._cb_runner = runner
        logger.info("Mattermost: button-callback listener on %s:%s", self._cb_bind, self._cb_port)
        await self._cb_configure_peers()

    async def _stop_callback_listener(self) -> None:
        runner, self._cb_runner = self._cb_runner, None
        retry, self._cb_peer_retry = self._cb_peer_retry, None
        if retry is not None:
            retry.cancel()
        if runner is not None:
            try:
                await runner.cleanup()
            except Exception:
                logger.debug("Mattermost: callback listener cleanup failed", exc_info=True)

    @staticmethod
    def _mm_update_response(message: str) -> dict[str, Any]:
        """Native settlement: Mattermost's server replaces the tapped card in place via the
        ``update`` field (verified live 2026-12-06, TAP-U probe: message swapped, props and
        attachments cleared — no separate PUT needed). ``props: {}`` strips the buttons so a
        settled card never keeps dead widgets."""
        return {"update": {"message": message, "props": {}}}

    @staticmethod
    def _mm_error_response(message: str) -> dict[str, Any]:
        """MM v10.5+ renders ``error.message`` below the interactive content — the right vehicle
        for refusals and late taps, where the card must stay untouched (no update → no settlement,
        so an approved card is never overwritten by a second tap)."""
        return {"error": {"message": message}}

    @staticmethod
    def _hash_user_id(user_id: Any) -> str:
        """Log-safe user identity (full ids and callback bodies stay out of INFO)."""
        return hashlib.sha256(str(user_id or "").encode()).hexdigest()[:8]

    def _cb_rate_limited(self, peer: str) -> bool:
        """Per-IP fixed-window limiter for the callback route. The listener is an unauthenticated
        surface (a valid tap is indistinguishable from Mattermost's own relay), so junk gets a
        cheap reject before any JSON parse or API round trip; the peer table is bounded so a
        spoofed-source flood cannot grow it."""
        now = time.monotonic()
        hit = self._cb_rate.get(peer)
        if hit is None or now - hit[0] >= _CALLBACK_RATE_WINDOW:
            if len(self._cb_rate) >= _CALLBACK_RATE_PEERS:
                oldest = min(self._cb_rate, key=lambda ip: self._cb_rate[ip][0])
                self._cb_rate.pop(oldest, None)
            self._cb_rate[peer] = (now, 1)
            return False
        if hit[1] >= _CALLBACK_RATE_LIMIT:
            return True
        self._cb_rate[peer] = (hit[0], hit[1] + 1)
        return False

    async def _tapper_verified(self, user_id: str, channel_id: str) -> bool:
        """Whether MATTERMOST ITSELF confirms the tap's claimed identity.

        The callback body is the tapper's self-report (the platform signs nothing, and the
        context token ships visibly in the post's props), so a body's ``user_id`` only counts
        when re-read from the server: the channel-membership endpoint is authoritative ground
        truth, and every card lives in a channel the bot is a member of. Fail-closed — an
        unverifiable tap never reaches the authority gates and never settles a card.
        """
        if not user_id or not channel_id:
            return False
        member = await self._api_get(f"channels/{channel_id}/members/{user_id}")
        return bool(member.get("user_id")) and bool(member.get("channel_id"))

    async def _tap_sender_admitted(self, user_id: str, chat_id: str) -> bool:
        """Platform-allowlist admission check for a card TAP (shared by every tap class).

        The tap path bypasses the message path, so the gate that default-denies TYPED answers
        must run here explicitly — otherwise a channel member the gateway would never admit
        could settle a card by tapping it while typing the same answer would be refused. Chat
        type is resolved faithfully (best effort; identity is what the gates see), as the
        approval-callback path has always done. ``None`` from ``_is_sender_authorized`` means
        "no check registered", NOT a refusal — the authority gates below stay the authority.
        """
        chat_type = "dm"
        ch = await self._api_get(f"channels/{chat_id}") if chat_id else {}
        if ch.get("type"):
            chat_type = _CHANNEL_TYPE_MAP.get(ch["type"], "channel")
        return self._is_sender_authorized(user_id, chat_type, chat_id) is not False

    def _mm_callback_url(self) -> str:
        """The URL handed to Mattermost for action callbacks. Plain HTTP by design: the
        listener serves no TLS and TLS-terminating it is the operator's reverse proxy's
        job, not a second web server inside the gateway. Remote deployments are supported
        via peer pinning + a firewalled bind (see _cb_configure_peers); an operator who
        needs transport security points their own https:// proxy at the listener and sets
        the callback host accordingly — forcing https here is deliberately NOT offered.
        """
        return f"http://{self._cb_host}:{self._cb_port}{_CALLBACK_PATH}{self._cb_secret}"

    async def _retire_callback_card(self, post_id: str, reason: str) -> None:
        """Settle a card the tap handler never touched — the approval wait ended by a typed answer,
        another surface, timeout, session close, or interrupt. ``edit_message`` PATCHes the message
        only, which leaves the buttons alive, so this PATCHes ``props: {}`` instead (verified live
        2026-12-06: attachments cleared, message untouched). Only a typed answer needs a new header;
        a timeout already had its body rewritten by the runner's own notice, preserved as-is."""
        if not post_id:
            return
        payload: dict[str, Any] = {"props": {}}
        if reason == "resolved":
            current = await self._api_get(f"posts/{post_id}")
            body = str(current.get("message") or "")
            payload["message"] = f"{_SETTLED_ELSEWHERE_NOTICE}\n\n{body}".strip()
        data = await self._api("PUT", f"posts/{post_id}/patch", payload)
        if data:
            logger.info("Mattermost: card retired without a tap (post=%s reason=%s)", post_id, reason)
        else:
            logger.debug("Mattermost: card retire failed (post=%s reason=%s)", post_id, reason)

    async def _send_exec_approval_prompt(self, prompt: ExecApprovalPrompt) -> SendResult:
        """Render ``prompt`` as a legacy-attachment button card. The base template method built the
        shared text and the ``(label, choice, style)`` rows; this only maps them to widgets.

        Action ids are sanitized to ``appr<request_id><choice>``: Mattermost's do-action route
        only matches ``[A-Za-z0-9]+`` — colons, dashes, and underscores 404 at the router before
        the action is ever found (verified live 2026-12-06). The id never round-trips anyway: the
        routing payload (``rid``/``ch``) rides in the integration context; the session key stays
        server-side in the pending registry.
        ``success=False`` on any failure so the runner falls back to the typed ``/approve`` prompt.
        The approval wait is observed before the card is posted (``observe_gateway_settle``): a wait
        that ends without a tap — typed ``/approve`` / ``/deny``, timeout, session close, interrupt —
        retires the card's buttons so no dead widgets survive the outcome.
        """
        if self._cb_runner is None or not prompt.request_id:
            return SendResult(success=False, error="Mattermost callback listener unavailable")
        request_id = str(prompt.request_id)  # narrowed for the settle closures (Pyright: no Optional)
        # Observe the wait before the card exists (Discord's ordering). The tap handler settles via
        # its response and marks its registry entry ``settled``; this observer stands down then, and
        # owns the card only when the wait ended by another path. ``armed`` gates on the registry
        # entry existing, so a settle that lands while the post is in flight is not lost.
        loop = asyncio.get_running_loop()
        settle_state: dict[str, Any] = {"reason": None, "armed": False, "done": False}

        def _retire_after_settle() -> None:
            if settle_state["done"] or not settle_state["armed"] or settle_state["reason"] is None:
                return
            settle_state["done"] = True
            entry = self._cb_pending.get(request_id)
            if entry is None or entry.get("settled"):
                return  # the tap handler owns this card (its response settles it in place)
            self._cb_pending.pop(request_id, None)  # claim: exactly one settle
            task = loop.create_task(
                self._retire_callback_card(str(entry.get("post_id") or ""), settle_state["reason"]))
            self._cb_settle_tasks.add(task)
            task.add_done_callback(self._cb_settle_tasks.discard)
            task.add_done_callback(_consume_cb_task_result)

        def _on_settle(reason: str) -> None:
            settle_state["reason"] = reason
            loop.call_soon_threadsafe(_retire_after_settle)

        from approval.gate import observe_gateway_settle
        if not observe_gateway_settle(prompt.session_key, request_id, _on_settle):
            # Already gone before the card existed: taps answer the ⌛ notice themselves.
            logger.debug("Mattermost: approval card request already settled (request=%s)",
                         request_id[:24])
        safe_rid = "".join(ch for ch in str(prompt.request_id) if ch.isalnum())
        actions = [{
            "id": f"appr{safe_rid}{choice}",
            "name": str(label)[:100] or choice,
            "type": "button",
            "style": style or "default",
            "integration": {"url": self._mm_callback_url(),
                            "context": {"rid": prompt.request_id, "ch": choice}},
        } for label, choice, style in prompt.actions]
        # truncate_message returns Markdown-safe CHUNKS; the card is one post — first chunk only
        # (a split preview means the base already sent the full command ahead of the card).
        chunks = self.truncate_message(self.format_message(prompt.text), MAX_POST_LENGTH)
        text = chunks[0] if chunks else ""
        payload = _with_mentions_disabled({
            "channel_id": prompt.chat_id, "message": text,
            "props": {"attachments": [{"text": "", "actions": actions}]},
        })
        data = await self._api_post("posts", payload)
        if not data or "id" not in data:
            return SendResult(success=False, error=self._last_post_error or "Failed to post approval card")
        bounded_put(self._cb_pending, prompt.request_id,
                    {"post_id": data["id"], "channel_id": prompt.chat_id,
                     "session_key": prompt.session_key, "request_id": prompt.request_id,
                     "created": time.monotonic()}, _CALLBACK_PENDING_CAP)
        logger.info("Mattermost: approval card posted (request_id=%s, post_id=%s)", prompt.request_id, data["id"])
        settle_state["armed"] = True
        _retire_after_settle()  # a settle that landed while the card was in flight
        return SendResult(success=True, message_id=data["id"])

    def _cb_peer_allowed(self, peer: str) -> bool:
        """Whether ``peer`` is one of the pinned callback sources (see _cb_configure_peers).
        No pinning is permissive only where none is NEEDED (loopback bind); an unresolved
        derivation pending in the background refuses in the meantime — fail closed. Against a
        pinned list, an unparseable remote never passes."""
        if self._cb_peer_nets is None:
            return not self._cb_peer_pending
        import ipaddress
        try:
            peer_ip = ipaddress.ip_address(peer)
        except ValueError:
            return False
        return any(peer_ip in net for net in self._cb_peer_nets)

    def _cb_pre_gate(self, request: Any, peer: str) -> Optional[tuple]:
        """Delivery-SOURCE gates for a tap, before any body parse or secret compare:
        rate limit → peer pinning → browser-delivery refusal.

        The browser gate matters most on loopback, where peer pinning is off by design:
        the port is reachable from ANY web page open in a browser on this machine, and
        the URL secret cannot help because the secret ships inside the card's props.
        A page can fetch() the listener cross-site with no preflight (text/plain is a
        "simple" content type aiohttp will still JSON-parse), so the discriminator is
        the headers only browsers add: server-to-server relays (Mattermost itself) send
        NO Origin, NO Sec-Fetch-Site, and always declare application/json. Same pattern
        as plugins/platforms/a2a/security.py's browser_post_refusal, written for exactly
        this threat. Returns (status, error_id) to refuse, None to admit.
        """
        if self._cb_rate_limited(peer):
            return (429, "mm-callback-rate-limited")
        if not self._cb_peer_allowed(peer):
            return (403, "mm-callback-peer-pinned")
        hdrs = getattr(request, "headers", None) or {}
        if hdrs.get("Origin") or str(hdrs.get("Sec-Fetch-Site") or "").lower() not in ("", "none"):
            return (403, "mm-callback-browser-delivery")
        if "application/json" not in str(hdrs.get("Content-Type") or "").lower():
            return (403, "mm-callback-browser-delivery")
        return None

    async def _handle_mm_callback(self, request: Any) -> Any:
        """One button tap. Defense in depth (the platform signs nothing on action callbacks, so
        the body is treated as a self-report): delivery-source gate (rate limit → pinned
        peer on non-loopback binds, see ``_cb_configure_peers``, → browser-delivery refusal,
        see ``_cb_pre_gate``) → secret path → pending-card match →
        tap↔card binding (body post/channel must equal the registry's own card state) →
        server-side identity check (``_tapper_verified`` re-reads the claimed user from the
        channel-membership API, fail-closed) → sender authorization gate → the card's own
        authority recheck inside ``resolve_gateway_approval_card`` (one critical section, same
        as typed ``/approve``).
        Settled outcomes answer with the native ``update`` field (the card is replaced in place,
        buttons stripped, then tombstoned so late taps get an error instead of an overwrite);
        refusals and unknown cards answer with ``error`` and leave the card untouched. Payload
        bodies are never logged; user ids are hashed at INFO."""
        import aiohttp.web
        peer = str(request.remote or "?")
        blocked = self._cb_pre_gate(request, peer)
        if blocked is not None:
            logger.warning("Mattermost: callback refused by the delivery-source gate (%s, peer %s)",
                           blocked[1], peer)
            return aiohttp.web.json_response({"id": blocked[1]}, status=blocked[0])
        secret = request.match_info.get("secret", "")
        if not secret or not hmac.compare_digest(secret, self._cb_secret):
            logger.warning("Mattermost: callback rejected — unknown secret path (peer %s)", request.remote)
            return aiohttp.web.json_response({"id": "mm-callback-rejected"}, status=403)
        try:
            payload = await request.json()
        except Exception:  # health: allow BLE001 -- malformed callback body is a 400 boundary, not adapter failure
            return aiohttp.web.json_response({"id": "mm-callback-bad-request"}, status=400)
        if not isinstance(payload, dict):
            return aiohttp.web.json_response({"id": "mm-callback-bad-request"}, status=400)
        user_id = str(payload.get("user_id") or "")
        user_name = str(payload.get("user_name") or "").lstrip("@")
        raw_context = payload.get("context")
        context = raw_context if isinstance(raw_context, dict) else {}
        rid, choice = str(context.get("rid") or ""), str(context.get("ch") or "")
        # channel_id is only a fallback; the pending registry's own post_id/channel are authoritative.
        channel_id = str(payload.get("channel_id") or "")
        logger.info("Mattermost: button callback user=%s choice=%s request=%s",
                    self._hash_user_id(user_id), choice[:24], rid[:24])
        entry = self._cb_pending.get(rid)
        pick_kind = str(context.get("pk") or "")
        if pick_kind:  # interactive-layer taps: model picker, clarify, slash confirm
            tapped = str(payload.get("post_id") or "")
            token = str(context.get("v") or "")
            if pick_kind == "cl":
                return await self._handle_mm_clarify_tap(tapped, token, user_id, user_name)
            if pick_kind == "sc":
                return await self._handle_mm_confirm_tap(tapped, token, user_id, user_name)
            return await self._handle_mm_picker_tap(tapped, pick_kind, token, user_id, user_name)
        tapped_post = str(payload.get("post_id") or "")
        if entry is not None:
            if (tapped_post and tapped_post != str(entry.get("post_id") or "")) or (
                    channel_id and str(entry.get("channel_id") or "") and
                    channel_id != str(entry.get("channel_id") or "")):
                # Tap↔card binding: a forged body that pairs a live rid with some other card's
                # post/channel is refused before anything is read from it or settled by it.
                logger.warning("Mattermost: callback post/channel mismatch (request=%s peer %s)",
                               rid[:24], peer)
                return aiohttp.web.json_response(self._mm_error_response(_CARD_MISMATCH_NOTICE))
            if entry.get("settled"):
                # Settled (or claimed by a concurrent tap): inform, never overwrite the outcome.
                return aiohttp.web.json_response(self._mm_error_response(_ALREADY_RESOLVED_NOTICE))
            if time.monotonic() - float(entry.get("created") or 0.0) > _CALLBACK_TTL_SECONDS:
                self._cb_pending.pop(rid, None)
                logger.debug("Mattermost: callback for TTL-expired card (request=%s)", rid[:24])
                return aiohttp.web.json_response(self._mm_update_response(_EXPIRED_NOTICE))
        else:
            # Unknown rid (gateway restarted, or tombstone long gone): touch nothing — an update
            # here could overwrite a card that was already settled.
            logger.debug("Mattermost: callback for unknown card (request=%s)", rid[:24])
            return aiohttp.web.json_response(self._mm_error_response(_EXPIRED_NOTICE))
        if choice not in self._CALLBACK_CHOICES:
            return aiohttp.web.json_response(self._mm_error_response(_EXPIRED_NOTICE))
        chat_id = str(entry.get("channel_id") or channel_id)
        session_key = str(entry.get("session_key") or "")
        text = ""
        try:
            from approval.gate import resolve_gateway_approval_card
            from gateway.approval_actor import approval_refusal, refusal_text
            # Chat type for a faithful authorization check (best effort; identity is what gates see).
            if not await self._tapper_verified(user_id, chat_id):
                logger.warning("Mattermost: callback identity unverifiable (user=%s peer %s)",
                               self._hash_user_id(user_id), peer)
                return aiohttp.web.json_response(self._mm_error_response(_TAPPER_REFUSAL_NOTICE))
            # Platform gate (shared helper with the picker/clarify/confirm taps): a sender the
            # adapter would never admit cannot answer approvals. None ("no check registered") is
            # NOT a refusal — the approval gate's own authority check below is the authority,
            # exactly as for typed /approve.
            if not await self._tap_sender_admitted(user_id, chat_id):
                # Refuse WITHOUT claiming: the card stays answerable by an authorized user.
                text = "You are not authorized to answer this approval."
                return aiohttp.web.json_response(self._mm_error_response(text))
            # Approval authority gate (the relay's own check): "only X can answer this approval".
            # extra carries the platform admin list; request_id + choice scope the check to THIS
            # card's request and its slash floor — the canonical Telegram button pattern.
            if requester := approval_refusal(session_key, user_id, extra=self.config.extra,
                                             request_id=rid, choice=choice):
                text = refusal_text(requester)
                return aiohttp.web.json_response(self._mm_error_response(text))
            # Claim before resolve (Telegram's concurrent-tap guard): a second tap finds nothing
            # and gets the already-resolved notice instead of re-settling a settled card.
            claimed = self._cb_pending.pop(rid, None)
            if claimed is None:
                text = _ALREADY_RESOLVED_NOTICE
                return aiohttp.web.json_response(self._mm_error_response(text))
            # Resolve FIRST, render after: a tap after the wait timed out (count == 0) is not
            # "Approved" (the #63501 lesson). The gate rechecks this card's own request, the
            # Deny-only mark, and the clicker's authority in one critical section.
            count = resolve_gateway_approval_card(session_key, choice, rid,
                                                  actor_id=user_id, extra=self.config.extra)
            if count:
                who = f" — @{user_name}" if user_name else ""
                text = (f"❌ Denied{who}" if choice == "deny"
                        else f"✅ Approved {_RESOLUTION_WORDS.get(choice, choice)}{who}")
            else:
                text = _EXPIRED_NOTICE
            # Native settlement: the update field in the response replaces this card in place and
            # strips its buttons (TAP-U probe, verified 2026-12-06). Tombstone it afterwards so a
            # late tap gets "already answered" instead of an update that overwrites the outcome.
            claimed["settled"] = True
            claimed["created"] = time.monotonic()
            bounded_put(self._cb_pending, rid, claimed, _CALLBACK_PENDING_CAP)
            return aiohttp.web.json_response(self._mm_update_response(text))
        except Exception:
            logger.exception("Mattermost: callback handling failed (request=%s)", rid[:24])
            # A raised gate must not leave dead buttons: settle with the best known text. No
            # tombstone — an unknown-rid re-tap answers with an error and touches nothing.
            return aiohttp.web.json_response(self._mm_update_response(text or _EXPIRED_NOTICE))

    # --- Model picker (native card; taps drill provider → model) ---

    def _picker_action(self, label: str, kind: str, value: Any = "") -> dict[str, Any]:
        """One picker button. The action id is alnum-only (MM's do-action route charset); the real
        routing value rides in the integration context, exactly like approval-card taps."""
        safe = "".join(ch for ch in str(value) if ch.isalnum())[:40]
        return {"id": f"pick{kind}{safe}", "name": str(label)[:100] or kind, "type": "button",
                "integration": {"url": self._mm_callback_url(), "context": {"pk": kind, "v": str(value)}}}

    @staticmethod
    def _page_slice(items: list, page: int, size: int) -> tuple[list, int, int]:
        """``(page_items, page, total_pages)`` with the page clamped into range."""
        total_pages = max(1, (len(items) + size - 1) // size)
        page = min(max(page, 0), total_pages - 1)
        start = page * size
        return items[start:start + size], page, total_pages

    def _provider_buttons(self, state: dict[str, Any], page: int) -> tuple[list, int, int]:
        """Paginated provider buttons (``mp:<slug>``), a page counter, and Cancel."""
        page_items, page, total_pages = self._page_slice(
            state.get("providers") or [], page, _PICKER_PROVIDER_PAGE)
        actions = []
        for p in page_items:
            slug = str(p.get("slug") or "")
            count = p.get("total_models") or len(p.get("models") or [])
            label = f"{p.get('name') or slug} ({count})"
            if p.get("is_current"):
                label = f"✓ {label}"
            actions.append(self._picker_action(label, "mp", slug))
        if total_pages > 1:
            if page > 0:
                actions.append(self._picker_action("◀ Prev", "mpv", page - 1))
            actions.append(self._picker_action(f"{page + 1}/{total_pages}", "noop"))
            if page + 1 < total_pages:
                actions.append(self._picker_action("Next ▶", "mpv", page + 1))
        actions.append(self._picker_action("Cancel", "mx"))
        state["provider_page"] = page
        return actions, page, total_pages

    def _model_buttons(self, state: dict[str, Any], page: int) -> tuple[list, int, int]:
        """Paginated model buttons (``mm:<global index>``), paging, Back, and Cancel."""
        models = state.get("model_list") or []
        page_items, page, total_pages = self._page_slice(models, page, _PICKER_MODEL_PAGE)
        base = page * _PICKER_MODEL_PAGE
        actions = []
        for offset, model_id in enumerate(page_items):
            label = str(model_id)
            if str(model_id) == str(state.get("current_model") or ""):
                label = f"✓ {label}"
            actions.append(self._picker_action(label, "mm", base + offset))
        if total_pages > 1:
            if page > 0:
                actions.append(self._picker_action("◀ Prev", "mg", page - 1))
            actions.append(self._picker_action(f"{page + 1}/{total_pages}", "noop"))
            if page + 1 < total_pages:
                actions.append(self._picker_action("Next ▶", "mg", page + 1))
        actions.append(self._picker_action("◀ Back", "mb"))
        actions.append(self._picker_action("Cancel", "mx"))
        state["model_page"] = page
        return actions, page, total_pages

    def _picker_text(self, state: dict[str, Any], page: int, total_pages: int) -> str:
        page_note = f" — page {page + 1}/{total_pages}" if total_pages > 1 else ""
        if state.get("stage") == "models":
            pname = state.get("selected_provider_name") or state.get("selected_provider") or ""
            total = int(state.get("selected_total") or len(state.get("model_list") or []))
            shown = len(state.get("model_list") or [])
            more = f"\n\n_{total - shown} more available (provider list capped)._ " if total > shown else ""
            return f"⚙ **Model**{page_note}\n\nProvider: **{pname}**\nSelect a model:{more}"
        return (f"⚙ **Model**{page_note}\n\nCurrent: `{state.get('current_model') or '?'}` "
                f"({state.get('current_provider') or '?'})\n\nSelect a provider:")

    async def _patch_card(self, post_id: str, message: str, actions: Optional[list] = None) -> bool:
        """PATCH a card in place: the message plus, when given, a fresh actions row; no *actions*
        clears the buttons (``props: {}``). Verified live 2026-12-06 — props clear, message
        replaced — and this is the one update primitive that works outside a tap response."""
        if not post_id:
            return False
        payload: dict[str, Any] = {"message": message, "props": {}}
        if actions:
            payload["props"] = {"attachments": [{"text": "", "actions": actions}]}
        return bool(await self._api("PUT", f"posts/{post_id}/patch", payload))

    async def _picker_render(self, state: dict[str, Any], stage: str, page: int = 0) -> bool:
        """Re-render the picker card for *stage* (``providers`` / ``models``) at *page*."""
        state["stage"] = stage
        actions, page, total_pages = (
            self._model_buttons(state, page) if stage == "models"
            else self._provider_buttons(state, page))
        return await self._patch_card(str(state.get("post_id") or ""),
                                      self._picker_text(state, page, total_pages), actions)

    async def send_model_picker(self, chat_id: str, providers: list, current_model: str,
                                current_provider: str, session_key: str, on_model_selected: Any,
                                metadata: Optional[dict[str, Any]] = None) -> SendResult:
        """Native ``/model`` picker: a paginated provider card whose taps drill down to that
        provider's models; a selection runs *on_model_selected* (the gateway's switch callback) and
        the card settles with the text it returns. One picker per chat — a new card drops the old
        one's state. ``SendResult(success=False)`` leaves the text listing to the caller."""
        if self._cb_runner is None or not providers:
            return SendResult(success=False, error="Mattermost model picker unavailable")
        for stale in [pid for pid, st in self._mm_pickers.items() if st.get("chat_id") == chat_id]:
            self._mm_pickers.pop(stale, None)
        state: dict[str, Any] = {
            "post_id": "", "chat_id": chat_id, "providers": list(providers),
            "session_key": session_key, "on_model_selected": on_model_selected,
            "current_model": str(current_model or ""), "current_provider": str(current_provider or ""),
            "stage": "providers", "provider_page": 0, "model_page": 0,
            "selected_provider": "", "selected_provider_name": "", "model_list": [],
            "selected_total": 0, "created": time.monotonic()}
        actions, page, total_pages = self._provider_buttons(state, 0)
        payload = _with_mentions_disabled({
            "channel_id": chat_id, "message": self._picker_text(state, page, total_pages),
            "props": {"attachments": [{"text": "", "actions": actions}]}})
        data = await self._api_post("posts", payload)
        if not data or "id" not in data:
            return SendResult(success=False, error=self._last_post_error or "Failed to post model picker")
        state["post_id"] = str(data["id"])
        bounded_put(self._mm_pickers, state["post_id"], state, _PICKER_CAP)
        logger.info("Mattermost: model picker posted (post_id=%s, providers=%d)",
                    state["post_id"], len(providers))
        return SendResult(success=True, message_id=state["post_id"])

    @staticmethod
    def _to_int(raw: Any, default: int = 0) -> int:
        try:
            return int(raw)
        except (TypeError, ValueError):
            return default

    @staticmethod
    async def _selection_warning(model_id: str, provider_slug: str) -> Any:
        """The gateway's expensive-selection warning (pricing/capability guard), or None."""
        try:
            from hermes_cli.model_selection_guards import combined_selection_warning
            return await asyncio.to_thread(combined_selection_warning, model_id, provider=provider_slug)
        except Exception:  # health: allow BLE001 -- selection-warning helper is optional; None means no warning
            return None

    async def _picker_switch(self, state: dict[str, Any], model_id: str) -> None:
        """Run the gateway's switch callback and settle the card with its result text."""
        post_id = str(state.get("post_id") or "")
        callback = state.get("on_model_selected")
        if not callable(callback):
            self._mm_pickers.pop(post_id, None)
            await self._patch_card(post_id, "⌛ This picker expired — run /model again.")
            return
        try:
            switch = cast(Any, callback)
            result_text = await switch(str(state.get("chat_id") or ""), model_id,
                                       str(state.get("selected_provider") or ""))
        except Exception:
            logger.exception("Mattermost: model picker switch failed")
            result_text = "❌ Model switch failed — see the gateway log."
        self._mm_pickers.pop(post_id, None)
        await self._patch_card(post_id, str(result_text or "Model switched."))

    async def _handle_mm_picker_tap(self, post_id: str, kind: str, value: str,
                                    user_id: str, user_name: str) -> Any:
        """One picker tap. Authority is the card's opener (or an admin) via ``picker_refusal`` on
        the switch callback the gateway attached its opener authority to — same rule as Telegram."""
        import aiohttp.web
        from gateway.approval_actor import picker_refusal, refusal_text
        state = self._mm_pickers.get(post_id)
        if state is None:
            return aiohttp.web.json_response(self._mm_error_response(_PICKER_EXPIRED_NOTICE))
        if not await self._tapper_verified(user_id, str(state.get("chat_id") or "")):
            logger.warning("Mattermost: picker tap identity unverifiable (user=%s)", self._hash_user_id(user_id))
            return aiohttp.web.json_response(self._mm_error_response(_TAPPER_REFUSAL_NOTICE))
        if not await self._tap_sender_admitted(user_id, str(state.get("chat_id") or "")):
            logger.info("Mattermost: picker tap refused by the sender gate (user=%s)", self._hash_user_id(user_id))
            return aiohttp.web.json_response(self._mm_error_response(_SENDER_NOT_AUTHORIZED_NOTICE))
        if requester := picker_refusal(state.get("on_model_selected"), user_id, extra=self.config.extra):
            logger.info("Mattermost: picker tap refused user=%s", self._hash_user_id(user_id))
            return aiohttp.web.json_response(self._mm_error_response(refusal_text(requester)))
        if kind == "noop":  # page-counter button
            return aiohttp.web.json_response({})
        if kind == "mx":
            self._mm_pickers.pop(post_id, None)
            await self._patch_card(post_id, "⚙ Model picker closed.")
            return aiohttp.web.json_response({})
        if kind == "mpv":
            await self._picker_render(state, "providers", self._to_int(value))
            return aiohttp.web.json_response({})
        if kind == "mp":
            provider = next((p for p in state.get("providers") or []
                             if str(p.get("slug") or "") == value), None)
            if provider is None:
                return aiohttp.web.json_response(self._mm_error_response(_PICKER_EXPIRED_NOTICE))
            state["selected_provider"] = str(provider.get("slug") or value)
            state["selected_provider_name"] = str(provider.get("name") or value)
            state["model_list"] = list(provider.get("models") or [])
            state["selected_total"] = int(provider.get("total_models") or len(state["model_list"]))
            await self._picker_render(state, "models", 0)
            return aiohttp.web.json_response({})
        if kind == "mg":
            await self._picker_render(state, "models", self._to_int(value))
            return aiohttp.web.json_response({})
        if kind == "mb":
            await self._picker_render(state, "providers", self._to_int(state.get("provider_page") or 0))
            return aiohttp.web.json_response({})
        if kind in ("mm", "mc"):
            idx = self._to_int(value, -1)
            models = state.get("model_list") or []
            if idx < 0 or idx >= len(models):
                return aiohttp.web.json_response(self._mm_error_response(_PICKER_EXPIRED_NOTICE))
            model_id = str(models[idx])
            if kind == "mm":  # first tap: warn on expensive/capability-guarded selections
                warning = await self._selection_warning(model_id, str(state.get("selected_provider") or ""))
                if warning is not None:
                    actions = [self._picker_action("Switch anyway", "mc", idx),
                               self._picker_action("Cancel", "mx")]
                    await self._patch_card(post_id, f"⚠️ **{warning.title}**\n\n{warning.message}", actions)
                    return aiohttp.web.json_response({})
            await self._picker_switch(state, model_id)
            return aiohttp.web.json_response({})
        return aiohttp.web.json_response({})

    # --- Clarify + slash-confirm cards ---

    async def send_clarify(self, chat_id: str, question: str, choices: Optional[list],
                           clarify_id: str, session_key: str,
                           metadata: Optional[dict[str, Any]] = None) -> SendResult:
        """Native clarify card: numbered buttons (one per choice) plus "✏️ Other (type answer)",
        which flips the entry to text capture. Open-ended questions, multi-select clarifications,
        and oversized option lists fall back to the base text prompt (numbered list + the
        gateway's text intercept) — no half-working cards."""
        async def _text_fallback() -> SendResult:
            return await super(MattermostAdapter, self).send_clarify(
                chat_id, question, choices, clarify_id, session_key, metadata)

        if not choices or self._cb_runner is None:
            return await _text_fallback()
        options = [str(c) for c in choices]
        try:
            from approval.clarify_gateway import get_pending
            pending = get_pending(clarify_id)
            if pending is None or getattr(pending, "multi_select", False):
                return await _text_fallback()
            if pending.choices:
                options = [str(c) for c in pending.choices]
        except Exception:  # health: allow BLE001 -- choices are best-effort; text fallback covers registry gaps
            logger.debug("[mattermost] clarify choices unavailable", exc_info=True)
        if not options or len(options) > 8:
            return await _text_fallback()
        body = "❓ " + str(question) + "\n\n" + "\n".join(
            f"{i + 1}. {c}" for i, c in enumerate(options))
        actions = [self._picker_action(str(i + 1), "cl", i) for i in range(len(options))]
        actions.append(self._picker_action("✏️ Other (type answer)", "cl", "other"))
        payload = _with_mentions_disabled({
            "channel_id": chat_id, "message": body[:MAX_POST_LENGTH],
            "props": {"attachments": [{"text": "", "actions": actions}]}})
        data = await self._api_post("posts", payload)
        if not data or "id" not in data:
            return await _text_fallback()
        bounded_put(self._mm_clarifies, str(data["id"]),
                    {"post_id": str(data["id"]), "chat_id": chat_id, "clarify_id": clarify_id,
                     "session_key": session_key, "choices": options, "created": time.monotonic()},
                    _PICKER_CAP)
        logger.info("Mattermost: clarify card posted (clarify_id=%s, post_id=%s)", clarify_id, data["id"])
        return SendResult(success=True, message_id=str(data["id"]))

    async def retire_clarify_card(self, clarify_id: str, notice: str) -> None:
        """The gateway calls this when a clarify ends without a tap (timeout, session reset,
        superseding prose): strip the card's buttons and show *notice* — no dead widgets."""
        for pid, entry in list(self._mm_clarifies.items()):
            if str(entry.get("clarify_id") or "") == str(clarify_id):
                self._mm_clarifies.pop(pid, None)
                await self._patch_card(pid, str(notice or _CLARIFY_EXPIRED_NOTICE))
                return

    async def send_slash_confirm(self, chat_id: str, title: str, message: str, session_key: str,
                                 confirm_id: str, metadata: Optional[dict[str, Any]] = None) -> SendResult:
        """Three-button slash-command confirmation: Approve Once / Always Approve / Cancel, resolved
        through ``approval.slash_confirm.resolve`` (the runner's stored handler runs there)."""
        if self._cb_runner is None:
            return SendResult(success=False, error="Mattermost callback listener unavailable")
        heading = f"⚠️ **{title}**\n\n" if title else ""
        body = f"{heading}{message}"[:MAX_POST_LENGTH]
        actions = [self._picker_action("Approve Once", "sc", "once"),
                   self._picker_action("Always Approve", "sc", "always"),
                   self._picker_action("Cancel", "sc", "cancel")]
        payload = _with_mentions_disabled({
            "channel_id": chat_id, "message": body,
            "props": {"attachments": [{"text": "", "actions": actions}]}})
        data = await self._api_post("posts", payload)
        if not data or "id" not in data:
            return SendResult(success=False, error=self._last_post_error or "Failed to post confirmation")
        bounded_put(self._mm_confirms, str(data["id"]),
                    {"post_id": str(data["id"]), "chat_id": chat_id, "confirm_id": confirm_id,
                     "session_key": session_key, "created": time.monotonic()}, _PICKER_CAP)
        logger.info("Mattermost: slash-confirm card posted (confirm_id=%s, post_id=%s)",
                    confirm_id, data["id"])
        return SendResult(success=True, message_id=str(data["id"]))

    async def _handle_mm_clarify_tap(self, post_id: str, token: str,
                                     user_id: str, user_name: str) -> Any:
        """One clarify tap: an option resolves the open question with that choice's text; "Other"
        flips the entry to text capture and strips the buttons (the next message answers)."""
        import aiohttp.web
        from gateway.approval_actor import clarify_refusal, refusal_text
        entry = self._mm_clarifies.get(post_id)
        if entry is None:
            return aiohttp.web.json_response(self._mm_error_response(_CLARIFY_EXPIRED_NOTICE))
        if not await self._tapper_verified(user_id, str(entry.get("chat_id") or "")):
            logger.warning("Mattermost: clarify tap identity unverifiable (user=%s)", self._hash_user_id(user_id))
            return aiohttp.web.json_response(self._mm_error_response(_TAPPER_REFUSAL_NOTICE))
        if not await self._tap_sender_admitted(user_id, str(entry.get("chat_id") or "")):
            logger.info("Mattermost: clarify tap refused by the sender gate (user=%s)", self._hash_user_id(user_id))
            return aiohttp.web.json_response(self._mm_error_response(_SENDER_NOT_AUTHORIZED_NOTICE))
        clarify_id = str(entry.get("clarify_id") or "")
        if requester := clarify_refusal(clarify_id, user_id, extra=self.config.extra):
            return aiohttp.web.json_response(self._mm_error_response(refusal_text(requester)))
        if token == "other":
            flipped = False
            try:
                from approval.clarify_gateway import mark_awaiting_text
                flipped = mark_awaiting_text(clarify_id)
            except Exception:
                logger.debug("Mattermost: mark_awaiting_text failed", exc_info=True)
            if not flipped:
                self._mm_clarifies.pop(post_id, None)
                return aiohttp.web.json_response(self._mm_update_response(_CLARIFY_EXPIRED_NOTICE))
            await self._patch_card(post_id, "❓ Go ahead — type your answer in the next message.")
            return aiohttp.web.json_response({})
        idx = self._to_int(token, -1)
        options = list(entry.get("choices") or [])
        try:
            from approval.clarify_gateway import get_pending
            pending = get_pending(clarify_id)
            if pending is not None and pending.choices:
                options = [str(c) for c in pending.choices]
        except Exception:  # health: allow BLE001 -- choices are best-effort; text fallback covers registry gaps
            logger.debug("[mattermost] clarify choices unavailable", exc_info=True)
        if idx < 0 or idx >= len(options):
            return aiohttp.web.json_response(self._mm_error_response(_CLARIFY_EXPIRED_NOTICE))
        answer = str(options[idx])
        try:
            from approval.clarify_gateway import resolve_gateway_clarify
            resolved = resolve_gateway_clarify(clarify_id, answer)
        except Exception:
            logger.exception("Mattermost: clarify resolve failed")
            resolved = False
        self._mm_clarifies.pop(post_id, None)
        who = f" — @{user_name}" if user_name else ""
        text = f"✅ Answered: {answer}{who}" if resolved else _CLARIFY_EXPIRED_NOTICE
        return aiohttp.web.json_response(self._mm_update_response(text))

    async def _handle_mm_confirm_tap(self, post_id: str, choice: str,
                                     user_id: str, user_name: str) -> Any:
        """One slash-confirm tap: once/always/cancel → ``approval.slash_confirm.resolve`` (which
        pops before running, so a double tap cannot run the handler twice); the card settles with
        the handler's output text when it returns one."""
        import aiohttp.web
        from gateway.approval_actor import slash_confirm_refusal, refusal_text
        entry = self._mm_confirms.get(post_id)
        if entry is None:
            return aiohttp.web.json_response(self._mm_error_response(_CONFIRM_EXPIRED_NOTICE))
        if not await self._tapper_verified(user_id, str(entry.get("chat_id") or "")):
            logger.warning("Mattermost: confirm tap identity unverifiable (user=%s)", self._hash_user_id(user_id))
            return aiohttp.web.json_response(self._mm_error_response(_TAPPER_REFUSAL_NOTICE))
        if not await self._tap_sender_admitted(user_id, str(entry.get("chat_id") or "")):
            logger.info("Mattermost: confirm tap refused by the sender gate (user=%s)", self._hash_user_id(user_id))
            return aiohttp.web.json_response(self._mm_error_response(_SENDER_NOT_AUTHORIZED_NOTICE))
        session_key = str(entry.get("session_key") or "")
        confirm_id = str(entry.get("confirm_id") or "")
        if requester := slash_confirm_refusal(session_key, confirm_id, user_id, extra=self.config.extra):
            return aiohttp.web.json_response(self._mm_error_response(refusal_text(requester)))
        if choice not in ("once", "always", "cancel"):
            return aiohttp.web.json_response(self._mm_error_response(_CONFIRM_EXPIRED_NOTICE))
        self._mm_confirms.pop(post_id, None)  # claim first: exactly one resolve
        result_text = None
        try:
            from approval import slash_confirm as slash_confirm_mod
            result_text = await slash_confirm_mod.resolve(session_key, confirm_id, choice)
        except Exception:
            logger.exception("Mattermost: slash-confirm resolve failed")
        labels = {"once": "✅ Approved once", "always": "✅ Approved permanently", "cancel": "✖️ Cancelled"}
        who = f" — @{user_name}" if user_name else ""
        text = f"{labels[choice]}{who}"
        if result_text:
            text = f"{text}\n\n{result_text}"
        await self._patch_card(post_id, text[:MAX_POST_LENGTH])
        return aiohttp.web.json_response({})


# --- Plugin standalone-send (out-of-process cron delivery via Mattermost REST) ---

async def _standalone_send(pconfig, chat_id: str, message: str, *, thread_id: Optional[str] = None,
                           media_files: Optional[list] = None, force_document: bool = False) -> dict[str, Any]:
    """Send via the Mattermost v4 REST API without a live gateway adapter (out-of-process cron).

    Token/URL: ``pconfig`` with env fallback. ``media_files`` upload via ``POST /files`` and attach by
    file_id; ``thread_id`` becomes ``root_id``. ``force_document`` is signature parity only (unused).
    """
    try:
        import aiohttp
    except ImportError:
        return send_error("aiohttp not installed. Run: pip install aiohttp")

    base_url, token = _url_and_token(pconfig)
    base_url, token = base_url.rstrip("/"), token.strip()
    if not base_url or not token:
        return send_error("Mattermost standalone send: MATTERMOST_URL and MATTERMOST_TOKEN must both be set")
    upload_headers = {"Authorization": f"Bearer {token}"}
    headers = {**upload_headers, "Content-Type": "application/json"}
    from gateway.platforms.base import describe_proxy_error, resolve_proxy_url, proxy_kwargs_for_aiohttp
    proxy = resolve_proxy_url(platform_env_var="MATTERMOST_PROXY")
    try:  # one ClientSession (with proxy) covers the optional uploads + final post
        _sess_kw, _req_kw = proxy_kwargs_for_aiohttp(proxy)
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=60), **_sess_kw) as session:
            file_ids: list[str] = []
            for media in media_files or []:
                file_path = media.get("path") if isinstance(media, dict) else media
                if not file_path or not os.path.exists(file_path):
                    continue
                form = aiohttp.FormData()
                form.add_field("channel_id", chat_id)  # required so the server can attribute the upload
                form.add_field("files", await asyncio.to_thread(Path(file_path).read_bytes),
                               filename=os.path.basename(file_path))
                async with session.post(f"{base_url}/api/v4/files", data=form, headers=upload_headers,
                                        **_req_kw) as upload_resp:
                    if upload_resp.status not in {200, 201}:
                        body = await upload_resp.text()
                        return send_error(f"Mattermost file upload failed ({upload_resp.status}): {body[:400]}")
                    upload_data = await upload_resp.json()
                    file_ids.extend(info["id"] for info in upload_data.get("file_infos", []) if info.get("id"))
            payload: dict[str, Any] = {"channel_id": chat_id, "message": message}
            if thread_id:
                payload["root_id"] = thread_id
            if file_ids:
                payload["file_ids"] = file_ids
            async with session.post(f"{base_url}/api/v4/posts", headers=headers, json=payload, **_req_kw) as resp:
                if resp.status not in {200, 201}:
                    body = await resp.text()
                    return send_error(f"Mattermost API error ({resp.status}): {body[:400]}")
                data = await resp.json()
            return {"success": True, "platform": "mattermost", "chat_id": chat_id, "message_id": data.get("id")}
    except aiohttp.ClientError as exc:  # the text may echo the proxy URL: it reaches the model
        return send_error(f"Mattermost send failed (network): {describe_proxy_error(exc, proxy) or exc}")
    except Exception as exc:
        return send_error(f"Mattermost send failed: {describe_proxy_error(exc, proxy) or exc}")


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
    skipped under a multiplexed secondary profile) + ``PlatformConfig.extra`` (extra-first readers)."""
    return _apply_yaml_bridge(mattermost_cfg, _YAML_BRIDGE)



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
        standalone_sender_fn=_standalone_send,  # out-of-process cron; without it `deliver=mattermost` fails
        max_message_length=MAX_POST_LENGTH, emoji="💬", allow_update_command=True,
        platform_hint=_PLATFORM_HINT,
        display_tier="medium",
        env_overrides=gateway_env.ENV_OVERRIDES,
        env_enable_credentials=gateway_env.ENV_ENABLE_CREDENTIALS, **gateway_env.AUTHZ,
    )
