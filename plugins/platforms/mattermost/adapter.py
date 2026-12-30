"""Mattermost gateway adapter — REST API v4 + WebSocket via aiohttp (no Mattermost SDK).

Environment variables:
    MATTERMOST_URL              Server URL (e.g. https://mm.example.com)
    MATTERMOST_TOKEN            Bot token or personal-access token
    MATTERMOST_ALLOWED_USERS    Comma-separated user IDs
    MATTERMOST_HOME_CHANNEL     Channel ID for cron/notification delivery
"""

from __future__ import annotations

import asyncio
import json
import logging
import mimetypes
import os
import re
from pathlib import Path
from time import monotonic
from urllib.parse import quote as _quote
from urllib.parse import unquote as _unquote
from typing import Any, Dict, List, Optional, Tuple

from gateway.config import Platform, PlatformConfig
from gateway.platforms.helpers import MessageDeduplicator
from gateway.platforms.helpers import bounded_put, cancel_task, authorization_ready
from gateway.platforms.base import gateway_trust_env, BasePlatformAdapter, SendResult
from gateway.platforms.event import MessageEvent, MessageType
from gateway.platforms._shared import (
    apply_yaml_bridge as _apply_yaml_bridge, env_is_connected as _env_is_connected,
    extra_or_secret as _extra_or_secret, get_scoped_secret as _get_scoped_secret,
    send_error
)

# Exec-approval cards: Mattermost Blocks buttons + action callbacks + ntfy escalation.
from plugins.platforms.mattermost import approval_server as _approval_server
from plugins.platforms.mattermost.exec_approval import (
    action_response as _action_response, approval_actions_config as _approval_actions_config,
    build_approval_props as _build_approval_props, build_ntfy_escalation as _build_ntfy_escalation,
    callback_path as _approval_callback_path, deny_only_notice as _deny_only_notice,
    header as _approval_header, parse_action_payload as _parse_action_payload,
    retired_notice as _retired_notice, settled_post as _settled_post,
)

logger = logging.getLogger(__name__)

_Metadata = Optional[dict[str, Any]]

# Server default is 16383, but 4000 is the practical limit for readable messages.
MAX_POST_LENGTH = 4000

# Hard cap on tracked approval cards. A settled card is dropped at once; the cap is the backstop
# for cards that never settle through this adapter (e.g. ``approvals.timeout: 0`` → no expiry).
_APPROVAL_CARDS_MAX = 256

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

    def __init__(self, config: PlatformConfig):
        super().__init__(config, Platform.MATTERMOST)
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
        self._last_post_status: Optional[int] = None  # POST-only, read by the broken-thread-root fallback
        self._last_post_error: str = ""
        self._user_is_bot_cache: dict[str, tuple[float, bool]] = {}
        self._dedup = MessageDeduplicator()
        # Exec-approval cards: config, tracked cards, HTTP endpoint lifecycle.
        self._approval_cfg = _approval_actions_config(getattr(config, "extra", {}) or {})
        self._approval_cards: dict[str, dict[str, Any]] = {}  # post_id → card state
        self._approval_registered = False  # joined the process-wide callback listener
        self._approval_channels: dict[str, dict[str, str]] = {}  # channel_id → {type, team} (bounded)

    # --- Exec-approval cards (Mattermost Blocks buttons) ---

    async def _send_exec_approval_prompt(self, prompt) -> SendResult:
        """Native approval card: mm_blocks buttons + an action registry pointing at this
        adapter's HTTP callback endpoint. Without the endpoint configured, report unsupported
        so the runner falls back to the plain-text /approve prompt."""
        cfg = self._approval_cfg
        if not cfg:
            return SendResult(success=False, error="approval buttons not configured")
        if not await self._ensure_approval_actions_server():
            return SendResult(success=False, error="approval actions endpoint failed to start")

        from gateway.platforms.base_exec_approval import approval_timeout_seconds
        timeout_s = approval_timeout_seconds()
        escalate_after = cfg.get("escalate_after")
        escalate_after = timeout_s / 2 if escalate_after is None else float(escalate_after)

        props = _build_approval_props(
            prompt, cfg["url"] + _approval_callback_path(cfg["secret"]), self._bot_user_id or "")
        # Short post message + full wording inside the attachment: clients render both, so
        # the message must not duplicate the attachment text.
        payload: dict[str, Any] = {
            "channel_id": prompt.chat_id,
            "message": _approval_header(),
            "props": {**props, **_MATTERMOST_DISABLE_MENTIONS_PROPS},
        }
        if self._reply_mode == "thread":
            candidate = (isinstance(prompt.metadata, dict) and
                         (prompt.metadata.get("thread_id") or prompt.metadata.get("root_id")))
            if candidate:
                payload["root_id"] = await self._resolve_root_id(str(candidate))
        data = await self._api_post("posts", payload)
        post_id = data.get("id") if data else None
        if not post_id:
            return SendResult(success=False, error="failed to post approval card")

        card: dict[str, Any] = {
            "post_id": post_id, "chat_id": prompt.chat_id, "session_key": prompt.session_key,
            "root_id": payload.get("root_id"),
            "message": prompt.text,  # full wording: ntfy body, and kept on the post once settled
            "request_id": getattr(prompt, "request_id", None),  # the ONE request this card answers
            "resolved": False,
            "escalate_task": None, "expire_task": None,
        }
        bounded_put(self._approval_cards, post_id, card, _APPROVAL_CARDS_MAX)
        if escalate_after > 0:
            card["escalate_task"] = asyncio.create_task(self._escalate_approval(card, escalate_after))
        if timeout_s > 0:
            card["expire_task"] = asyncio.create_task(self._expire_approval_card(card, timeout_s))
        self._observe_card_settle(card)
        return SendResult(success=True, message_id=post_id)

    def _observe_card_settle(self, card: dict[str, Any]) -> None:
        """Retire ``card`` when ITS request settles by any path (typed /approve, another surface,
        the gateway's own timeout) — never because a different request in the session moved."""
        request_id = card.get("request_id")
        if not request_id:
            return  # legacy prompt without a request id: the timers' session-wide fallback applies
        from approval.gate import observe_gateway_settle
        loop = asyncio.get_running_loop()

        def settled(reason):
            loop.call_soon_threadsafe(self._retire_settled_card, card, reason)

        if not observe_gateway_settle(card["session_key"], request_id, settled):
            self._retire_settled_card(card, "resolved")  # already settled before the card landed

    def _retire_settled_card(self, card: dict[str, Any], reason: str) -> None:
        if card.get("resolved"):
            return  # a button press on this card already answered it and updated the post
        self._mark_approval_card_resolved(card["post_id"])
        card["resolved"] = True  # also when the card had already been evicted from the bounded map
        if reason == "timeout":
            from gateway.platforms.base_exec_approval import (approval_timeout_seconds,
                                                              format_approval_timed_out_notice)
            notice = format_approval_timed_out_notice(int(approval_timeout_seconds()))
        else:
            notice = _retired_notice(reason)
        payload = _with_mentions_disabled(_settled_post(card.get("message") or "", notice))
        task = asyncio.ensure_future(self._api("PUT", f"posts/{card['post_id']}/patch", payload))
        task.add_done_callback(lambda t: t.cancelled() or t.exception())  # never an unretrieved error

    @staticmethod
    def _card_request_pending(card: dict[str, Any]) -> bool:
        """Whether THIS card's request is still pending (not merely any request in its session)."""
        from approval.gate import has_blocking_approval, list_gateway_approvals
        request_id = card.get("request_id")
        if not request_id:
            return has_blocking_approval(card["session_key"])
        return any(a.get("request_id") == request_id for a in list_gateway_approvals(card["session_key"]))

    async def _ensure_approval_actions_server(self) -> bool:
        """Join the process-wide action-callback listener for the configured port (idempotent).
        Every bot in the process that names the same port shares it (``approval_server``)."""
        if self._approval_registered:
            return True
        cfg = self._approval_cfg
        if not cfg:
            return False
        self._approval_registered = await _approval_server.register(self, cfg["port"], cfg["secret"])
        return self._approval_registered

    async def _channel_info(self, chat_id: str) -> dict[str, str]:
        """``{"type": chat_type, "team": team name}`` for a channel, cached; '' parts when unknown.
        Only successful lookups are cached, so a transient API failure is retried next time."""
        cached = self._approval_channels.get(chat_id)
        if cached is not None:
            return cached
        info = {"type": "", "team": ""}
        channel = await self._api_get(f"channels/{chat_id}") if chat_id else None
        if channel:
            info["type"] = _CHANNEL_TYPE_MAP.get(str(channel.get("type") or ""), "")
            if channel.get("team_id"):
                team = await self._api_get(f"teams/{channel['team_id']}")
                info["team"] = (team or {}).get("name", "")
            bounded_put(self._approval_channels, chat_id, info, _APPROVAL_CARDS_MAX)
        return info

    async def _presser_admitted(self, user_id: str, chat_id: str, root_id: Optional[str]) -> bool:
        """Whether the platform allowlist admits the presser in the card's chat: the gate a typed
        ``/approve`` passes before it reaches the approval rule (``MATTERMOST_ALLOWED_USERS``,
        ``GATEWAY_ALLOWED_USERS``, pairing, allow-all flags, via the runner's auth callback).
        Fails closed: no answer from the check (none registered, or it raised) is not admitted."""
        if not chat_id:
            return False
        chat_type = (await self._channel_info(chat_id))["type"] or None
        return self._is_sender_authorized(user_id, chat_type, chat_id, thread_id=root_id or None) is True

    async def _handle_approval_action(self, request):
        """aiohttp entry for a post-action callback (the shared listener calls
        :meth:`_handle_approval_payload` with the already-parsed body)."""
        import aiohttp.web
        try:
            payload = await request.json()
        except ValueError:  # malformed JSON / undecodable body (JSONDecodeError, UnicodeDecodeError)
            return aiohttp.web.json_response({}, status=400)
        return await self._handle_approval_payload(payload)

    async def _handle_approval_payload(self, payload: Any):
        """Post-action callback from the Mattermost server: check the presser against the platform
        allowlist and their authority over the request the card was rendered for, resolve that
        request only, and answer with a card update that swaps the buttons for the outcome (or,
        when refused, a note to the presser alone)."""
        import aiohttp.web
        verdict, fields = _parse_action_payload(payload)
        refusal = ""
        card = self._approval_cards.get((fields or {}).get("post_id") or "") or {}
        card_text = card.get("message") or ""
        if verdict == "ok" and fields:
            from gateway.approval_actor import approval_refusal, refusal_text
            from approval.gate import list_gateway_approvals, resolve_gateway_approval_card
            session_key, choice, request_id = fields["session_key"], fields["choice"], fields["request_id"]
            chat_id = card.get("chat_id") or fields.get("channel_id") or ""
            extra = self.config.extra
            # Same rule as Telegram's callback gate: a press by someone the allowlist does not admit
            # is not an admitted answer, so under ``approvers: ["*"]`` only the requester (or an
            # admin / listed approver) may still answer it. Typed /approve never gets this far.
            admitted = await self._presser_admitted(fields["user_id"], chat_id, card.get("root_id"))
            requester = approval_refusal(session_key, fields["user_id"], extra=extra,
                                         request_id=request_id, choice=choice, admitted=admitted)
            if requester:
                verdict, refusal = "refused", refusal_text(requester)
            else:
                try:
                    count = resolve_gateway_approval_card(session_key, choice, request_id,
                                                          actor_id=fields["user_id"], extra=extra,
                                                          admitted=admitted)
                except Exception as exc:  # boundary: a failed resolve must still answer the press
                    logger.error("Mattermost: resolve_gateway_approval_card failed for session %s: %s",
                                 session_key, exc, exc_info=True)
                    count = 0
                if count > 0:
                    self._mark_approval_card_resolved(fields.get("post_id") or "")
                    if chat_id:
                        # Typing was paused when the card went out; typed /approve resumes it too.
                        self.resume_typing_for_chat(chat_id)
                elif any(a.get("request_id") == request_id for a in list_gateway_approvals(session_key)):
                    # Still pending yet unresolved: a choice this card never offered (Deny-only).
                    # Answer the presser alone; the card's Deny button stays live.
                    verdict, refusal = "refused", _deny_only_notice()
                else:
                    verdict = "already"
        body = _action_response(verdict, fields, fields.get("choice", "") if fields else "", refusal, card_text)
        return aiohttp.web.json_response(body)

    def _mark_approval_card_resolved(self, post_id: str) -> None:
        # Settled: stop tracking it (its timers hold their own reference to ``card``).
        card = self._approval_cards.pop(post_id, None)
        if not card:
            return
        card["resolved"] = True
        for key in ("escalate_task", "expire_task"):
            task = card.get(key)
            if task and not task.done():
                task.cancel()

    async def _team_name_for_channel(self, chat_id: str) -> str:
        """Team name for a permalink (``/<team>/pl/<post_id>``); '' when lookup fails."""
        return (await self._channel_info(chat_id))["team"]

    async def _escalate_approval(self, card: dict[str, Any], delay_s: float) -> None:
        """After ``delay_s`` with no answer, publish an ntfy doorbell deep-linking to the card."""
        try:
            await asyncio.sleep(delay_s)
        except asyncio.CancelledError:
            return
        if card.get("resolved"):
            return
        try:
            if not self._card_request_pending(card):
                return  # this card's request settled elsewhere (text /approve, another surface)
        except Exception:  # boundary: fail loud, still send the nudge rather than silently skip
            logger.warning("Mattermost: approval card pending-check failed; escalating anyway",
                           exc_info=True)
        import aiohttp
        server = (_get_scoped_secret("NTFY_SERVER_URL", "") or "https://ntfy.sh").rstrip("/")
        topic = _get_scoped_secret("NTFY_PUBLISH_TOPIC", "") or _get_scoped_secret("NTFY_TOPIC", "")
        if not topic:
            logger.warning("Mattermost: approval escalation skipped — no ntfy topic configured")
            return
        team = await self._team_name_for_channel(card["chat_id"])
        permalink = f"{self._base_url}/{team}/pl/{card['post_id']}" if team else self._base_url
        token = _get_scoped_secret("NTFY_TOKEN", "")
        headers = {"Content-Type": "text/plain"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        message, extra_headers = _build_ntfy_escalation(card.get("message", ""), permalink)
        headers.update(extra_headers)
        # Header-style publish (POST {server}/{topic}): this ntfy server rejects JSON-body
        # publishing with 40024 (live-verified 2026-09-26) but accepts the Actions header.
        try:
            async with self._session.post(f"{server}/{topic}", data=message.encode("utf-8"),
                                          headers=headers,
                                          timeout=aiohttp.ClientTimeout(total=15)) as resp:
                if resp.status >= 400:
                    logger.error("Mattermost: approval escalation ntfy publish → %s", resp.status)
                else:
                    logger.info("Mattermost: approval escalation sent to ntfy topic %s", topic)
        except Exception as exc:  # boundary: a failed nudge must never break the approval flow
            logger.error("Mattermost: approval escalation ntfy publish failed: %s", exc, exc_info=True)

    async def _expire_approval_card(self, card: dict[str, Any], timeout_s: float) -> None:
        """When the window lapses unanswered, patch the card so no zombie buttons remain."""
        try:
            await asyncio.sleep(timeout_s)
        except asyncio.CancelledError:
            return
        if card.get("resolved"):
            return
        try:
            if not self._card_request_pending(card):
                # Settled outside this card: the settle observer retires it with the true outcome.
                # Never stamp "timed out / NOT run" on a request that was in fact answered.
                self._retire_settled_card(card, "resolved")
                return
        except Exception:  # boundary: cannot tell, so fall through to the timeout patch (removes zombie buttons)
            logger.warning("Mattermost: approval card pending-check failed at expiry; expiring the card",
                           exc_info=True)
        card["resolved"] = True
        from gateway.platforms.base_exec_approval import format_approval_timed_out_notice
        notice = format_approval_timed_out_notice(int(timeout_s))
        payload = _with_mentions_disabled(_settled_post(card.get("message") or "", notice))
        await self._api("PUT", f"posts/{card['post_id']}/patch", payload)
        self._approval_cards.pop(card["post_id"], None)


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
        for card in list(self._approval_cards.values()):  # snapshot: resolving pops the entry
            self._mark_approval_card_resolved(card.get("post_id") or "")
        if self._approval_registered:
            await _approval_server.unregister(self)
            self._approval_registered = False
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
        if not await asyncio.to_thread(is_safe_url, image_url):
            logger.warning("Mattermost: blocked unsafe image URL in batch")
            return None
        try:
            async with ssrf_checked_aiohttp_get(self._media_session or self._session, image_url, timeout=aiohttp.ClientTimeout(total=30)) as resp:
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
