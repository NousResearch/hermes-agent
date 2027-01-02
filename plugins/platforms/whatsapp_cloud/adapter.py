"""WhatsApp Cloud API adapter — official Meta WhatsApp Business Platform (Graph API +
aiohttp webhook). Complements the Baileys bridge plugin; both share gating / mention /
formatting behavior via ``WhatsAppBehaviorMixin``.

Required env: WHATSAPP_CLOUD_PHONE_NUMBER_ID, WHATSAPP_CLOUD_ACCESS_TOKEN. Optional:
WHATSAPP_CLOUD_APP_ID, _APP_SECRET (HMAC key for X-Hub-Signature-256),
_WABA_ID (when set, inbound webhooks must match it),
_VERIFY_TOKEN (hub.verify_token), _WEBHOOK_HOST (unset → dual-stack all interfaces),
_WEBHOOK_PORT (8090), _WEBHOOK_PATH (/whatsapp/webhook), _API_VERSION (v20.0)."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import hmac
import importlib
import json
import logging
import mimetypes
import os
import re
import shutil
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, Optional

try:
    from aiohttp import web
    AIOHTTP_AVAILABLE = True
except ImportError:
    AIOHTTP_AVAILABLE = False
    web = None  # type: ignore[assignment]
try:
    import httpx
    HTTPX_AVAILABLE = True
except ImportError:
    HTTPX_AVAILABLE = False
    httpx = None  # type: ignore[assignment]

from gateway.config import Platform, PlatformConfig
from gateway.platforms._shared import config_connected_extra
from gateway.platforms._shared import secrets_match
from agent.context_references import inert_references
from agent.i18n import t
from gateway.platforms.base import (
    BasePlatformAdapter, ExecApprovalPrompt, SendResult, approval_expired_text, approval_kind_scope, transcode_to_ogg_opus)
from gateway.platforms.base_exec_approval import ea_header_text
from gateway.platforms.helpers import bounded_put, caption_is_command, redact_phone
from gateway.platforms.event import MessageEvent, MessageType
from gateway.platforms.whatsapp_common import WhatsAppBehaviorMixin, _get_wsecret
from gateway.platforms.access_policy_mixin import OPTIN_TRUTHY as _OPTIN_TRUTHY
from gateway.platforms.media_cache import ext_for_mime
from gateway import rich_sent_store
from hermes_constants import get_hermes_dir, mkdir_under_hermes_home

logger = logging.getLogger(__name__)

_LOG_VALUE_LIMIT = 300
_MAX_ERRORS_SHOWN = 5
_CAUSE_LIMIT = 1000


def _one_line(value: Any, limit: int = _LOG_VALUE_LIMIT) -> str:
    """Flatten a Meta-provided string to one bounded log line."""
    text = str(value).replace("\r", " ").replace("\n", " ")
    return text if len(text) <= limit else text[:limit] + "..."


DEFAULT_API_VERSION = "v20.0"
# ``None`` → aiohttp binds one socket per address family; "0.0.0.0" was unreachable on IPv6-only hosts.
DEFAULT_WEBHOOK_HOST = None
DEFAULT_WEBHOOK_PORT = 8090
DEFAULT_WEBHOOK_PATH = "/whatsapp/webhook"
GRAPH_API_BASE = "https://graph.facebook.com"
WEBHOOK_MAX_BODY_BYTES = 3 * 1024 * 1024
# Meta retries failed webhooks for up to 7 days, but the practical duplicate risk is
# within minutes — 5000 FIFO entries bounds memory and covers that.
WAMID_DEDUP_CACHE_SIZE = 5000
INTERACTIVE_STATE_CACHE_SIZE = 1000  # interactive-button state dicts + per-chat last-wamid cache

# Meta's hard per-type caps for /media (developers.facebook.com/docs/whatsapp/cloud-api/reference/media);
# refuse locally instead of round-tripping to Graph just to be rejected.
_MEDIA_SIZE_LIMITS = {
    "image": 5 * 1024 * 1024, "video": 16 * 1024 * 1024, "audio": 16 * 1024 * 1024,
    "document": 100 * 1024 * 1024, "sticker": 100 * 1024,
}
# Default mime types when we can't guess from the path's extension.
_DEFAULT_MIME = {
    "image": "image/jpeg", "video": "video/mp4", "audio": "audio/mpeg",
    "document": "application/octet-stream", "sticker": "image/webp",
}

# None → MP3 voice falls back to an "audio file attachment" rendering in WhatsApp.
_FFMPEG_PATH = shutil.which("ffmpeg")

# mimetypes returns RFC-correct but uncommon extensions (audio/ogg → .oga, image/jpeg → .jpe);
# downstream STT/vision whitelists the in-the-wild forms, so pin the few Meta sends.
_WHATSAPP_MIME_EXTENSION_OVERRIDES: dict[str, str] = {
    "audio/ogg": ".ogg", "audio/x-opus+ogg": ".ogg", "audio/opus": ".ogg",
    "audio/mp4": ".m4a", "audio/x-m4a": ".m4a", "image/jpeg": ".jpg",
}

_INBOUND_MEDIA_KINDS = {"image", "video", "audio", "voice", "document", "sticker"}
# ``system`` = user_changed_number / user_changed_user_id (BSUID rotation, Aug 2026);
# ``reaction`` = emoji tap (extension point if emoji-approval flows ever land);
# ``unsupported``/``unknown`` = payloads the Cloud API cannot render.
_CONTENTLESS_KINDS = {"system", "reaction", "unsupported", "unknown"}
_TEXT_INJECT_EXTS = {".txt", ".md", ".csv", ".json", ".xml", ".yaml", ".yml", ".log", ".py", ".js", ".ts", ".html", ".css"}
_MAX_TEXT_INJECT_BYTES = 100 * 1024  # matches Telegram/Discord/Slack
_MESSAGE_TYPE_BY_KIND = {
    "text": MessageType.TEXT, "image": MessageType.PHOTO, "video": MessageType.VIDEO,
    "audio": MessageType.VOICE, "voice": MessageType.VOICE, "document": MessageType.DOCUMENT,
    "sticker": MessageType.PHOTO, "button": MessageType.TEXT, "interactive": MessageType.TEXT,
    "location": MessageType.TEXT, "contacts": MessageType.TEXT,
}
_HTTP_PREFIXES = ("http://", "https://")
_PHONE_ALLOW_ID_RE = re.compile(r"^\+?[\d\s().-]+$")
_PHONE_ALLOW_ID_DIGITS_RE = re.compile(r"^[1-9][0-9]{5,14}$")
_BSUID_RE = re.compile(r"^[A-Z]{2}\.[A-Za-z0-9]{1,128}$")


def _interactive_inner(raw_message: dict[str, Any]) -> dict[str, Any]:
    """``button_reply`` (type=button) or ``list_reply`` (type=list); both carry id+title."""
    inter = raw_message.get("interactive") or {}
    return inter.get("button_reply") or inter.get("list_reply") or {}


# Inbound message type → body text extractor; media kinds use the caption.
_BODY_BY_KIND = {
    "text": lambda m: (m.get("text") or {}).get("body"),
    "button": lambda m: (m.get("button") or {}).get("text"),
    "interactive": lambda m: _interactive_inner(m).get("title"),
    **{kind: (lambda m, k=kind: (m.get(k) or {}).get("caption")) for kind in _INBOUND_MEDIA_KINDS},
}


async def _read_limited_request_body(request: Any, max_bytes: int) -> bytes:
    """Read at most ``max_bytes`` from an aiohttp request body."""
    try:
        body = await request.content.readexactly(max_bytes + 1)
    except asyncio.IncompleteReadError as exc:
        body = exc.partial
    if len(body) > max_bytes:
        raise ValueError("payload too large")
    return body


def _ext_for_mime(mime: str) -> Optional[str]:
    """Mime → on-disk extension: WhatsApp overrides → mimetypes → None (never the shared default table)."""
    return ext_for_mime(mime, overrides=_WHATSAPP_MIME_EXTENSION_OVERRIDES, use_defaults=False, use_mimetypes=True, fallback=None) if mime else None


def _cloud_allow_all_opted_in() -> bool:
    return str(_get_wsecret("WHATSAPP_CLOUD_ALLOW_ALL_USERS", default="") or "").strip().lower() in _OPTIN_TRUTHY


def _reply_to_from(metadata: Optional[dict[str, Any]]) -> Optional[str]:
    return (metadata or {}).get("reply_to_message_id")


def _optional_module(name: str, unavailable_log: str) -> Any:
    """Lazy-import a resolver module (tools.* may be absent in slim installs); None + warning if missing."""
    try:
        return importlib.import_module(name)
    except ImportError:
        logger.warning(unavailable_log)
        return None


# Under the hermes dir so it survives restarts/reloads — same as the Baileys bridge.
_INBOUND_MEDIA_CACHE = Path(get_hermes_dir("platforms/whatsapp_cloud/media", "whatsapp_cloud/media"))


def check_whatsapp_cloud_requirements() -> bool:
    """aiohttp (webhook server) + httpx (Graph API) — both default deps."""
    return AIOHTTP_AVAILABLE and HTTPX_AVAILABLE


class WhatsAppCloudAdapter(WhatsAppBehaviorMixin, BasePlatformAdapter):
    """Outbound: Graph ``/<api_version>/<phone_id>/messages``; inbound: aiohttp webhook
    server. The mixin comes first so its ``format_message`` overrides the base one."""
    # Answers /p/<profile>/... on the default listener for a served secondary (shared_ingress).
    serves_profile_prefix: bool = True

    splits_long_messages = True  # send() chunks via truncate_message()

    def __init__(self, config: PlatformConfig):
        super().__init__(config, Platform.WHATSAPP_CLOUD)
        extra = config.extra or {}
        # `or ""`: an empty YAML value (null) is unset, not the guessable HMAC key "None".
        self._phone_number_id, self._access_token, self._app_id, self._app_secret, self._waba_id, self._verify_token = (
            str(extra.get(key) or "").strip()
            for key in ("phone_number_id", "access_token", "app_id", "app_secret", "waba_id", "verify_token")
        )
        # Falsy host (None/"") collapses to the dual-stack default.
        self._webhook_host: Optional[str] = str(extra.get("webhook_host") or DEFAULT_WEBHOOK_HOST or "") or None
        self._webhook_port: int = int(extra.get("webhook_port", DEFAULT_WEBHOOK_PORT))
        self._webhook_path: str = self._normalize_path(extra.get("webhook_path", DEFAULT_WEBHOOK_PATH))
        self._health_path: str = self._normalize_path(extra.get("health_path", "/health"))
        self._api_version: str = str(extra.get("api_version", DEFAULT_API_VERSION))
        # Behavior-mixin contract attributes. WHATSAPP_CLOUD_* env vars take precedence so
        # both adapters can run in parallel with independent policies; shared WHATSAPP_*
        # names remain the fallback. Allowlist: config, then legacy ALLOW_FROM, then ALLOWED_USERS.
        self._reply_prefix: Optional[str] = extra.get("reply_prefix")
        allow_raw = self._select_dm_allowlist(extra, ("WHATSAPP_CLOUD_ALLOW_FROM", "WHATSAPP_CLOUD_ALLOWED_USERS"), _get_wsecret)
        self._allow_from: set[str] = self._normalize_allow_ids(self._coerce_allow_list(allow_raw))
        # DM policy default: "open" if the operator opted into allow-all, else
        # "allowlist" when one is configured (so it is enforced), else "open".
        default_dm_policy = "allowlist" if self._allow_from and not _cloud_allow_all_opted_in() else "open"
        self._dm_policy: str = str(
            extra.get("dm_policy") or _get_wsecret("WHATSAPP_CLOUD_DM_POLICY")
            or _get_wsecret("WHATSAPP_DM_POLICY") or default_dm_policy
        ).strip().lower()
        self._group_policy: str = str(
            extra.get("group_policy") or _get_wsecret("WHATSAPP_CLOUD_GROUP_POLICY")
            or _get_wsecret("WHATSAPP_GROUP_POLICY", default="open") or "open"
        ).strip().lower()
        _, raw_groups = self._select_allowlist(
            extra, ("group_allow_from", "groupAllowFrom"), ("WHATSAPP_CLOUD_GROUP_ALLOW_FROM",), _get_wsecret)
        self._group_allow_from: set[str] = self._normalize_allow_ids(self._coerce_allow_list(raw_groups))
        self._mention_patterns = self._compile_mention_patterns()
        # Webhook dedup state (in-memory, FIFO-evicted).
        self._seen_wamids: OrderedDict[str, bool] = OrderedDict()
        self._warned_no_ffmpeg: bool = False
        # Latest inbound wamid per chat: Meta's typing/read-receipt API needs a
        # message_id to attach to, and the base send_typing contract has none.
        self._last_inbound_wamid_by_chat: OrderedDict[str, str] = OrderedDict()
        # Interactive-button state: short id (in the button payload) → session_key for
        # the gateway resolver. Popped on tap; FIFO-capped via bounded_put so ignored
        # prompts don't accumulate (an evicted tap degrades to text fallback).
        self._clarify_state: OrderedDict[str, str] = OrderedDict()
        self._exec_approval_state: OrderedDict[str, str] = OrderedDict()
        self._slash_confirm_state: OrderedDict[str, str] = OrderedDict()
        self._runner = self._http_client = None

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _normalize_path(path: Any) -> str:
        raw = str(path or "").strip() or "/"
        return raw if raw.startswith("/") else f"/{raw}"

    def _graph_url(self, path: str) -> str:
        """Build a Graph API URL for this adapter's phone-number scope."""
        return f"{GRAPH_API_BASE}/{self._api_version}/{self._phone_number_id}/{path.removeprefix('/')}"

    def _auth_headers(self, *, json_body: bool = True) -> dict[str, str]:
        headers = {"Authorization": f"Bearer {self._access_token}"}
        return {**headers, "Content-Type": "application/json"} if json_body else headers

    def _effective_reply_prefix(self) -> str:
        """Cloud API has no self-chat concept (a Baileys-only setting) — no default prefix."""
        return self._reply_prefix.replace("\\n", "\n") if self._reply_prefix is not None else ""

    @staticmethod
    def _normalize_allow_id(entry: str) -> str:
        """Normalize a phone allowlist entry without collapsing non-phone principals.

        Cloud senders can be business-scoped user IDs (BSUIDs), whose letters are
        part of the principal and must not be discarded like phone punctuation.
        """
        bare = entry.split("@", 1)[0].strip()
        if _PHONE_ALLOW_ID_RE.fullmatch(bare):
            digits = re.sub(r"\D", "", bare)
            if _PHONE_ALLOW_ID_DIGITS_RE.fullmatch(digits):
                return digits
        return bare if _BSUID_RE.fullmatch(bare) else entry.strip()

    @classmethod
    def _normalize_allow_ids(cls, ids: set[str]) -> set[str]:
        return {cls._normalize_allow_id(entry) for entry in ids}

    def _entry_matches(self, entries, target: str) -> bool:
        """Match phone aliases while treating Cloud BSUIDs as exact principals."""
        entries = set(entries or ())
        target = str(target).strip()
        normalized = self._normalize_allow_ids(entries)
        if _BSUID_RE.fullmatch(target):
            return target in normalized or "*" in normalized
        return self._normalize_allow_id(target) in normalized or super()._entry_matches(entries, target)

    def _webhook_identity_matches(self, entry_id: Any, metadata: Any) -> bool:
        """Bind a signed callback to this adapter's configured Meta identities."""
        metadata = metadata if isinstance(metadata, dict) else {}
        incoming_phone_number_id = str(metadata.get("phone_number_id") or "").strip()
        incoming_waba_id = str(entry_id or "").strip()
        return (
            incoming_phone_number_id == self._phone_number_id
            and (not self._waba_id or incoming_waba_id == self._waba_id)
        )

    def _allow_all_env_names(self) -> tuple[str, ...]:
        """Also honor the documented WHATSAPP_CLOUD_ALLOW_ALL_USERS opt-in."""
        return (*super()._allow_all_env_names(), "WHATSAPP_CLOUD_ALLOW_ALL_USERS")

    # ------------------------------------------------------------------ lifecycle
    async def connect(self, *, is_reconnect: bool = False) -> bool:
        for ok, code, message in (
            (check_whatsapp_cloud_requirements(), "whatsapp_cloud_deps_missing",
             "aiohttp and httpx are required for whatsapp_cloud — reinstall hermes-agent."),
            (self._phone_number_id and self._access_token, "whatsapp_cloud_unconfigured",
             "WHATSAPP_CLOUD_PHONE_NUMBER_ID and WHATSAPP_CLOUD_ACCESS_TOKEN are required."),
        ):
            if not ok:
                self._set_fatal_error(code, message, retryable=False)
                return False
        # Tighter keepalive so idle CLOSE_WAIT drains promptly.
        # Outbound HTTP client. See #18451.
        from gateway.platforms._http_client_limits import platform_httpx_limits
        self._http_client = httpx.AsyncClient(timeout=30.0, limits=platform_httpx_limits())
        # client_max_size backstops the bounded reader in _handle_webhook.
        # Inbound webhook server. client_max_size backstops the bounded reader in _handle_webhook — aiohttp
        # enforces the cap on request.read()/post() paths too (#58536/#58902/#59180 pattern).
        app = web.Application(client_max_size=WEBHOOK_MAX_BODY_BYTES)
        app.router.add_get(self._health_path, self._handle_health)
        app.router.add_get(self._webhook_path, self._handle_verify)
        app.router.add_post(self._webhook_path, self._handle_webhook)
        # Shared-listener mode (multiplex secondary): no bind; served at /p/<profile>/<webhook_path>.
        from gateway.platforms.shared_ingress import bind_listener
        self._runner = await bind_listener(self, app, self._webhook_host, self._webhook_port, self._webhook_path)
        self._mark_connected()
        if self._runner is not None:
            logger.info(
                "[whatsapp_cloud] Listening on %s:%d%s (Graph %s, phone_id=%s)",
                self._webhook_host, self._webhook_port, self._webhook_path, self._api_version, self._phone_number_id,
            )
        if not self._verify_token:
            logger.warning("[whatsapp_cloud] WHATSAPP_CLOUD_VERIFY_TOKEN is not set — the GET subscription handshake will fail until it is.")
        if not self._app_secret:
            logger.warning(
                "[whatsapp_cloud] WHATSAPP_CLOUD_APP_SECRET is not set — incoming webhook POSTs will be refused "
                "with 503. Set the app secret to enable inbound message delivery."
            )
        self._wire_plugin_handlers(None)
        return True

    async def disconnect(self) -> None:
        for attr, close, what in (("_runner", "cleanup", "webhook server cleanup"), ("_http_client", "aclose", "http client close")):
            obj = getattr(self, attr)
            if obj is None:
                continue
            try:
                await getattr(obj, close)()
            except Exception:
                logger.exception("[whatsapp_cloud] %s failed", what)
            setattr(self, attr, None)
        self._mark_disconnected()

    # ------------------------------------------------------------------ outbound
    @staticmethod
    def _response_error(resp: Any) -> str:
        """Map a non-200 Graph response to an actionable error string."""
        try:
            body = resp.json()
        except Exception:
            body = {"raw": resp.text[:500]}
        # Graph shape: {"error": {"message", "type", "code", "fbtrace_id"}}
        err = (body or {}).get("error") or {}
        message = err.get("message") or body.get("raw") or "unknown error"
        code = err.get("code")
        return f"graph error {code} (HTTP {resp.status_code}): {message}" if code is not None else f"HTTP {resp.status_code}: {message}"

    async def _post_messages(self, payload: dict[str, Any], *, fail_log: str, reject_log: str, reject_args: tuple = ()) -> tuple[list, Optional[str]]:
        """POST one /messages payload. Returns ``(response messages[], None)`` or ``([], error)``."""
        try:
            resp = await self._http_client.post(self._graph_url("messages"), headers=self._auth_headers(), json=payload)
        except Exception as exc:
            logger.exception(fail_log)
            return [], str(exc) or type(exc).__name__
        if resp.status_code != 200:
            error_msg = self._response_error(resp)
            logger.warning(reject_log, resp.status_code, *reject_args, error_msg)
            return [], error_msg
        try:
            return resp.json().get("messages") or [], None
        except Exception:
            return [], None

    async def _post_message_result(self, payload: dict[str, Any], **log_kwargs) -> SendResult:
        """``_post_messages`` → SendResult with the first returned message id; guards disconnected state."""
        if self._http_client is None:
            return SendResult(success=False, error="Not connected")
        ids, err = await self._post_messages(payload, **log_kwargs)
        return SendResult(success=False, error=err) if err is not None else SendResult(success=True, message_id=ids[0].get("id") if ids else None)

    @staticmethod
    def _outbound_payload(chat_id: str, kind: str, block: Any, reply_to: Optional[str]) -> dict[str, Any]:
        """Common ``/messages`` envelope; ``context`` quotes ``reply_to`` when given."""
        payload: dict[str, Any] = {"messaging_product": "whatsapp", "recipient_type": "individual", "to": chat_id, "type": kind, kind: block}
        if reply_to:
            payload["context"] = {"message_id": reply_to}
        return payload

    async def send(self, chat_id: str, content: str, reply_to: Optional[str] = None, metadata: Optional[dict[str, Any]] = None) -> SendResult:
        """Send a text message via Graph API. ``chat_id`` is the recipient's ``wa_id``."""
        if self._http_client is None:
            return SendResult(success=False, error="Not connected")
        if not content or not content.strip():
            return SendResult(success=True, message_id=None)
        formatted = self.format_message(content)
        last_message_id: Optional[str] = None
        for idx, chunk in enumerate(self.truncate_message(formatted, self._outgoing_chunk_limit())):
            # Quote the user's message on the first chunk only.
            payload = self._outbound_payload(
                chat_id, "text", {"body": chunk, "preview_url": True}, reply_to if idx == 0 else None
            )
            ids, err = await self._post_messages(
                payload,
                fail_log="[whatsapp_cloud] send failed",
                reject_log="[whatsapp_cloud] send rejected (status=%d): %s",
            )
            if err is not None:
                return SendResult(success=False, error=err)
            last_message_id = ids[0].get("id") if ids else last_message_id
        # Index (chat_id, wamid) → text: Meta's inbound ``context`` carries only the
        # quoted message's id, so this is how replies to our messages resolve text.
        if last_message_id:
            await rich_sent_store.record_async(chat_id, last_message_id, formatted)
        return SendResult(success=True, message_id=last_message_id)

    # ------------------------------------------------------------------ typing indicator + read receipts
    async def send_typing(self, chat_id: str, metadata=None) -> None:
        """Mark the latest inbound message read AND show a typing indicator. Meta couples
        both into one POST; the indicator auto-dismisses on reply or after 25s. Best-effort:
        every error is swallowed so the main reply path is never blocked."""
        wamid = self._last_inbound_wamid_by_chat.get(chat_id)
        if self._http_client is None or not wamid:
            return  # not connected, or no inbound yet for this chat (cache cleared on restart)
        payload = {"messaging_product": "whatsapp", "status": "read", "message_id": wamid, "typing_indicator": {"type": "text"}}
        try:
            resp = await self._http_client.post(self._graph_url("messages"), headers=self._auth_headers(), json=payload)
        except Exception:
            return
        if resp.status_code == 200:
            return
        try:
            code = ((resp.json() or {}).get("error") or {}).get("code")
        except Exception:
            code = None
        # 131009 = "Parameter value is not valid" (typically wamid > 30 days old) — common
        # after a long-quiet conversation, so log at info.
        if code == 131009:
            logger.info("[whatsapp_cloud] typing/read indicator rejected: wamid %s likely older than 30 days", wamid)
        else:
            logger.debug("[whatsapp_cloud] typing/read indicator returned %d (%s)", resp.status_code, code)

    # ------------------------------------------------------------------ interactive messages
    async def _send_interactive(
        self, chat_id: str, interactive: dict[str, Any], metadata: Optional[dict[str, Any]],
        state: OrderedDict[str, str], state_id: str, session_key: str,
    ) -> SendResult:
        """POST an ``interactive`` message (caller supplies ``type``/``body``/``action``) and, on
        success, remember ``state_id → session_key`` for the tap. Free-form interactives need no
        Meta approval but are only valid inside the 24h window — fine, all senders here reply to a user."""
        result = await self._post_message_result(
            self._outbound_payload(chat_id, "interactive", interactive, _reply_to_from(metadata)),
            fail_log="[whatsapp_cloud] interactive send failed",
            reject_log="[whatsapp_cloud] interactive rejected (status=%d): %s",
        )
        if result.success:
            bounded_put(state, state_id, session_key, INTERACTIVE_STATE_CACHE_SIZE)
        return result

    @staticmethod
    def _truncate_button_label(text: str, limit: int = 20) -> str:
        """Button titles cap at 20 chars, list-row titles at 24; the ellipsis counts."""
        text = str(text or "").strip()
        return text if len(text) <= limit else text[: max(1, limit - 1)] + "…"

    @staticmethod
    def _truncate_body(text: str, limit: int = 1024) -> str:
        """``interactive.body.text`` caps at 1024 chars."""
        text = str(text or "")
        return text if len(text) <= limit else text[: limit - 3] + "..."

    @staticmethod
    def _reply_buttons(*buttons: tuple[str, str]) -> list[dict[str, Any]]:
        return [{"type": "reply", "reply": {"id": bid, "title": title}} for bid, title in buttons]

    @classmethod
    def _button_interactive(cls, body_text: str, *buttons: tuple[str, str]) -> dict[str, Any]:
        """``interactive.type=button`` body: ≤3 quick-reply buttons (id ≤256 chars, title ≤20)."""
        return {"type": "button", "body": {"text": body_text}, "action": {"buttons": cls._reply_buttons(*buttons)}}

    async def send_clarify(
        self, chat_id: str, question: str, choices: Optional[list], clarify_id: str,
        session_key: str, metadata: Optional[dict[str, Any]] = None,
    ) -> SendResult:
        """Clarify as native buttons: 1–3 choices → buttons, 4+ → list (+ "Other" row that flips
        the entry into text-capture mode), 0 → plain text question. Button ``id`` carries
        ``cl:<clarify_id>:<idx|other>``; inbound dispatches on it."""
        question = (question or "").strip()
        if not choices:
            return await self.send(chat_id, f"❓ {question}", reply_to=_reply_to_from(metadata))
        # Full choice text goes in the body so long options aren't lost to the
        # 20-char label cap; labels are just the option number.
        choices_list = [str(c).strip() for c in choices[:10] if str(c).strip()]
        body_text = f"❓ {question}\n\n" + "\n".join(f"{i + 1}. {c}" for i, c in enumerate(choices_list))
        if len(body_text) > 1024:
            # Too long for a card body: the whole prompt goes first as a message, so no option is cut off.
            sent = await self.send(chat_id, body_text, reply_to=_reply_to_from(metadata))
            if not sent.success:
                return sent
            body_text = self._truncate_body(body_text)
        if len(choices_list) <= 3:
            interactive = self._button_interactive(
                body_text, *((f"cl:{clarify_id}:{idx}", self._truncate_button_label(str(idx + 1))) for idx in range(len(choices_list)))
            )
        else:
            # List rows: id + title (≤24) + description (≤72) with the choice text.
            rows = [
                {"id": f"cl:{clarify_id}:{idx}", "title": self._truncate_button_label(f"{idx + 1}", limit=24),
                 "description": self._truncate_button_label(choice_text, limit=72)}
                for idx, choice_text in enumerate(choices_list)
            ]
            rows.append({
                "id": f"cl:{clarify_id}:other",
                "title": self._truncate_button_label(t("platform.whatsapp.clarify_other_title"), limit=24),
                "description": self._truncate_button_label(t("platform.whatsapp.clarify_other_description"), limit=72),
            })
            interactive = {
                "type": "list", "body": {"text": body_text},
                "action": {"button": self._truncate_button_label(t("platform.whatsapp.clarify_list_button")),
                           "sections": [{"title": t("platform.whatsapp.clarify_list_section"), "rows": rows}]},
            }
        return await self._send_interactive(chat_id, interactive, metadata, self._clarify_state, clarify_id, session_key)

    @property
    def _EA_HEADER(self) -> str:
        return f"⚠️ *{ea_header_text()}*\n\n"

    _EA_CODE_CLOSE = "\n```\n\n"
    _EA_CARD_CAP = 1024  # interactive.body.text cap; past it _truncate_body would cut the deadline line

    def _approval_kinds(self) -> OrderedDict[str, str]:
        """approval_id → the card's kind when it is not a command (a job card's expiry is no command's)."""
        return self.__dict__.setdefault("_exec_approval_kinds", OrderedDict())

    def _approval_request_ids(self) -> OrderedDict[str, str]:
        """approval_id → ``approval.gate`` request id; created on first use, like Telegram's
        ``_approval_counter``, so adapters assembled without ``__init__`` still resolve."""
        return self.__dict__.setdefault("_exec_approval_request_ids", OrderedDict())

    async def _send_exec_approval_prompt(self, prompt: ExecApprovalPrompt) -> SendResult:
        """Approve / Deny buttons only (a 3-button cap leaves no room for the session/always
        tiers); a tap resolves via ``approval.gate.resolve_gateway_approval``."""
        approval_id = uuid.uuid4().hex[:12]
        buttons = [(f"appr:{approval_id}:{c}", self._truncate_button_label(t(f"platform.whatsapp.{c}_button")))
                   for c in ("approve", "deny") if c == "deny" or "once" in prompt.choices]  # Deny-only: cut command
        interactive = self._button_interactive(self._truncate_body(prompt.text), *buttons)
        result = await self._send_interactive(
            prompt.chat_id, interactive, prompt.metadata, self._exec_approval_state, approval_id, prompt.session_key)
        if result.success and prompt.request_id:
            bounded_put(self._approval_request_ids(), approval_id, prompt.request_id, INTERACTIVE_STATE_CACHE_SIZE)
        if result.success and prompt.kind != "command":  # the tap runs outside the send's kind binding
            bounded_put(self._approval_kinds(), approval_id, prompt.kind, INTERACTIVE_STATE_CACHE_SIZE)
        return result

    async def send_slash_confirm(
        self, chat_id: str, title: str, message: str, session_key: str, confirm_id: str, metadata: Optional[dict[str, Any]] = None,
    ) -> SendResult:
        """Approve Once / Always / Cancel buttons; ``confirm_id`` is caller-supplied."""
        interactive = self._button_interactive(
            self._truncate_body(f"*{title}*\n\n{message}"),
            (f"sc:once:{confirm_id}", self._truncate_button_label(t("platform.whatsapp.slash_confirm_once"))),
            (f"sc:always:{confirm_id}", self._truncate_button_label(t("platform.whatsapp.slash_confirm_always"))),
            (f"sc:cancel:{confirm_id}", self._truncate_button_label(t("platform.whatsapp.slash_confirm_cancel"))),
        )
        return await self._send_interactive(chat_id, interactive, metadata, self._slash_confirm_state, confirm_id, session_key)

    async def get_chat_info(self, chat_id: str) -> dict[str, Any]:
        # No chat-info endpoint; profile name arrives via webhook contacts[].
        return {"name": chat_id, "type": "dm"}

    # ------------------------------------------------------------------ outbound media
    async def _upload_media(self, file_path: str, media_kind: str, mime_type: Optional[str] = None) -> tuple[Optional[str], Optional[str]]:
        """Upload a local file to Graph /media. Returns ``(media_id, None)`` or ``(None, error)``."""
        if self._http_client is None:
            return None, "Not connected"
        if not os.path.exists(file_path):
            return None, f"File not found: {file_path}"
        size, cap = os.path.getsize(file_path), _MEDIA_SIZE_LIMITS.get(media_kind, _MEDIA_SIZE_LIMITS["document"])
        if size > cap:
            return None, f"File {os.path.basename(file_path)} is {size} bytes; Cloud API {media_kind} cap is {cap} bytes"
        mime_type = mime_type or mimetypes.guess_type(file_path)[0] or _DEFAULT_MIME.get(media_kind, "application/octet-stream")
        try:
            with open(file_path, "rb") as fh:  # noqa: ASYNC230 -- file handle is streamed to the upload; a local open() is non-blocking in practice
                files = {"file": (os.path.basename(file_path), fh, mime_type), "messaging_product": (None, "whatsapp"), "type": (None, mime_type)}
                resp = await self._http_client.post(self._graph_url("media"), headers=self._auth_headers(json_body=False), files=files)
        except Exception as exc:
            logger.exception("[whatsapp_cloud] media upload failed")
            return None, str(exc)
        if resp.status_code != 200:
            return None, self._response_error(resp)
        try:
            media_id = resp.json().get("id")
        except Exception:
            media_id = None
        return (media_id, None) if media_id else (None, "Upload response missing 'id'")

    async def _send_media(
        self, chat_id: str, media_kind: str, *, media_id: Optional[str] = None,
        media_link: Optional[str] = None, caption: Optional[str] = None,
        filename: Optional[str] = None, reply_to: Optional[str] = None,
    ) -> SendResult:
        """POST a media message referencing exactly one of an uploaded ``media_id`` or a public
        ``link``. Caption is accepted on image/video/document; filename on document only."""
        if self._http_client is None:
            return SendResult(success=False, error="Not connected")
        if bool(media_id) == bool(media_link):
            return SendResult(success=False, error="Exactly one of media_id or media_link must be set")
        media_block: dict[str, Any] = {"id": media_id} if media_id else {"link": media_link}
        if caption and media_kind in {"image", "video", "document"}:
            media_block["caption"] = caption
        if filename and media_kind == "document":
            media_block["filename"] = filename
        return await self._post_message_result(
            self._outbound_payload(chat_id, media_kind, media_block, reply_to),
            fail_log="[whatsapp_cloud] media send failed",
            reject_log="[whatsapp_cloud] media send rejected (status=%d, kind=%s): %s",
            reject_args=(media_kind,),
        )

    async def _send_media_from_path_or_link(
        self, chat_id: str, source: str, media_kind: str, *, caption: Optional[str] = None,
        filename: Optional[str] = None, reply_to: Optional[str] = None,
        mime_type: Optional[str] = None,
    ) -> SendResult:
        """HTTPS URL → ``link`` send (one fewer round trip); local path → upload + ``id`` send.
        Local sends are indexed in ``rich_sent_store`` so a later quote of the attachment can be
        resolved (Meta's inbound ``context`` carries only the quoted id)."""
        ref: dict[str, Optional[str]] = {"media_link": source}
        if not source.startswith(_HTTP_PREFIXES):
            media_id, err = await self._upload_media(source, media_kind, mime_type)
            if err:
                return SendResult(success=False, error=err)
            ref = {"media_id": media_id}
        result = await self._send_media(chat_id, media_kind, caption=caption, filename=filename, reply_to=reply_to, **ref)
        if result.success and result.message_id and "media_id" in ref:
            mime = mime_type or mimetypes.guess_type(source)[0] or _DEFAULT_MIME.get(media_kind, "application/octet-stream")
            await rich_sent_store.record_media_async(chat_id, result.message_id, [(source, mime)])
            if caption:
                await rich_sent_store.record_async(chat_id, result.message_id, caption)
        return result

    # ``**kwargs`` absorbs base-class args (e.g. ``metadata``) the Cloud API has no use for.
    async def send_image(self, chat_id: str, image_url: str, caption: Optional[str] = None, reply_to: Optional[str] = None, **kwargs) -> SendResult:
        return await self._send_media_from_path_or_link(chat_id, image_url, "image", caption=caption, reply_to=reply_to)

    async def send_image_file(self, chat_id: str, image_path: str, caption: Optional[str] = None, reply_to: Optional[str] = None, **kwargs) -> SendResult:
        return await self._send_media_from_path_or_link(chat_id, image_path, "image", caption=caption, reply_to=reply_to)

    async def send_video(self, chat_id: str, video_path: str, caption: Optional[str] = None, reply_to: Optional[str] = None, **kwargs) -> SendResult:
        return await self._send_media_from_path_or_link(chat_id, video_path, "video", caption=caption, reply_to=reply_to)

    async def send_document(
        self, chat_id: str, file_path: str, caption: Optional[str] = None, file_name: Optional[str] = None, reply_to: Optional[str] = None, **kwargs,
    ) -> SendResult:
        return await self._send_media_from_path_or_link(
            chat_id, file_path, "document", caption=caption, filename=file_name or os.path.basename(file_path), reply_to=reply_to,
        )

    async def send_voice(self, chat_id: str, audio_path: str, caption: Optional[str] = None, reply_to: Optional[str] = None,
                         is_voice: Optional[bool] = None, **kwargs) -> SendResult:
        """Voice message: ``audio/ogg; codecs=opus`` renders as a voice bubble, so a
        local MP3 (Hermes TTS output) is converted via ffmpeg first; other audio is sent as-is.
        A plain audio MEDIA file (``is_voice=False``) is never converted into a voice bubble."""
        mime_type: Optional[str] = None
        if is_voice is False and audio_path.lower().endswith(".mp3"):
            mime_type = "audio/mpeg"
        elif (not audio_path.startswith(_HTTP_PREFIXES) and audio_path.lower().endswith(".mp3")
              and await asyncio.to_thread(os.path.exists, audio_path)):
            opus_path = await self._convert_to_opus(audio_path)
            if opus_path:
                try:
                    return await self._send_media_from_path_or_link(
                        chat_id, opus_path, "audio", caption=caption, reply_to=reply_to, mime_type="audio/ogg; codecs=opus",
                    )
                finally:
                    with contextlib.suppress(OSError):  # the .ogg is a transient artifact next to the source MP3
                        os.unlink(opus_path)
            # No ffmpeg (warn-once logged in _convert_to_opus) → MP3 attachment.
            mime_type = "audio/mpeg"
        return await self._send_media_from_path_or_link(chat_id, audio_path, "audio", caption=caption, reply_to=reply_to, mime_type=mime_type)

    async def _convert_to_opus(self, mp3_path: str) -> Optional[str]:
        """MP3 → ``audio/ogg; codecs=opus`` sibling file; None if ffmpeg is missing or fails. The
        missing-ffmpeg warning fires once per adapter: it is an install hint, not a per-message error."""
        if not _FFMPEG_PATH:
            if not self._warned_no_ffmpeg:
                self._warned_no_ffmpeg = True
                logger.warning(
                    "[whatsapp_cloud] ffmpeg not found on PATH — voice messages will be delivered as MP3 audio "
                    "attachments instead of native voice notes (green waveform bubble). Install ffmpeg to enable: "
                    "Windows `winget install Gyan.FFmpeg`, macOS `brew install ffmpeg`, Linux package manager."
                )
            return None
        return await asyncio.to_thread(transcode_to_ogg_opus, mp3_path, output_path=mp3_path.rsplit(".", 1)[0] + ".ogg")

    # ------------------------------------------------------------------ inbound media
    async def _graph_get(self, url: str, headers: dict[str, str], what: str, media_id: str) -> Any:
        """GET with the download path's uniform failure logging; None on exception or non-200."""
        try:
            resp = await self._http_client.get(url, headers=headers)
        except Exception:
            logger.exception("[whatsapp_cloud] media %s fetch raised (id=%s)", what, media_id)
            return None
        if resp.status_code != 200:
            logger.warning("[whatsapp_cloud] media %s fetch failed (id=%s, status=%d)", what, media_id, resp.status_code)
            return None
        return resp

    async def _download_media_to_cache(self, media_id: str, *, ext_hint: Optional[str] = None) -> tuple[Optional[str], Optional[str]]:
        """Two-step Graph download: ``GET /<id>`` → signed temp URL (~5 min) → bytes.
        Returns ``(local_path, mime_type)`` or ``(None, None)`` on any failure (logged)."""
        if self._http_client is None:
            return None, None
        # media_id is interpolated into a Graph URL and a cache filename — refuse
        # anything that isn't a plain Meta-style id so a hostile payload can't traverse.
        media_id = str(media_id).strip()
        if not re.fullmatch(r"[A-Za-z0-9._-]+", media_id):
            logger.warning("[whatsapp_cloud] refusing malformed media id %r", media_id[:64])
            return None, None
        headers = self._auth_headers(json_body=False)
        meta_resp = await self._graph_get(f"{GRAPH_API_BASE}/{self._api_version}/{media_id}", headers, "metadata", media_id)
        if meta_resp is None:
            return None, None
        try:
            meta = meta_resp.json()
        except Exception:
            meta = {}
        temp_url, mime = meta.get("url"), meta.get("mime_type") or ""
        if not temp_url:
            return None, None
        # Auth is required even though the URL is signed (Meta documents this).
        blob_resp = await self._graph_get(temp_url, headers, "bytes", media_id)
        if blob_resp is None:
            return None, None
        out_path = _INBOUND_MEDIA_CACHE / f"{media_id}{ext_hint or _ext_for_mime(mime) or '.bin'}"
        try:
            mkdir_under_hermes_home(_INBOUND_MEDIA_CACHE)  # a dead profile home drops the media
            out_path.write_bytes(blob_resp.content)
        except OSError:
            logger.exception("[whatsapp_cloud] failed to write cached media (id=%s)", media_id)
            return None, None
        return str(out_path), mime or None

    # ------------------------------------------------------------------ inbound
    async def _handle_health(self, request: web.Request) -> web.Response:
        """Unauthenticated and reachable through the webhook tunnel: only whether settings are present,
        never their values or traffic counts (whatsapp-cloud.md § Security notes)."""
        return web.json_response({
            "status": "ok", "platform": self.platform.value, "verify_token_configured": bool(self._verify_token),
            "app_secret_configured": bool(self._app_secret), "ffmpeg_present": _FFMPEG_PATH is not None,
        })

    async def _handle_verify(self, request: web.Request) -> web.Response:
        """Meta subscription handshake: echo ``hub.challenge`` iff mode is
        ``subscribe`` and ``hub.verify_token`` matches (constant-time)."""
        if not self._verify_token:
            # Refuse rather than accept any token, which would let an attacker subscribe.
            return web.Response(status=503, text="verify_token not configured")
        q = request.query
        if q.get("hub.mode", "") != "subscribe":
            return web.Response(status=400, text="bad mode")
        if not secrets_match(q.get("hub.verify_token", ""), self._verify_token):
            return web.Response(status=403, text="verify_token mismatch")
        if not q.get("hub.challenge", ""):
            return web.Response(status=400, text="missing challenge")
        return web.Response(text=q["hub.challenge"], content_type="text/plain")

    async def _handle_webhook(self, request: web.Request) -> web.Response:
        """Inbound webhook POST: raw bytes → HMAC verify → JSON → dispatch. Signature is over
        the raw body, so JSON parsing must come after verification. Always 200 once a valid
        request is ack'd — Meta retries non-200 for up to 7 days and would multiply agent work."""
        # Read one byte past Meta's 3MB max so oversized chunked bodies are rejected before buffering.
        try:
            raw = await _read_limited_request_body(request, WEBHOOK_MAX_BODY_BYTES)
        except ValueError:
            return web.Response(status=413)
        except Exception:
            return web.Response(status=400)
        # Without app_secret the sender can't be authenticated → refuse (same
        # posture as the GET handshake refusing without verify_token).
        if not self._app_secret:
            logger.error("[whatsapp_cloud] webhook POST refused: app_secret unset. Set WHATSAPP_CLOUD_APP_SECRET to enable inbound delivery.")
            return web.Response(status=503, text="app_secret not configured")
        signature_header = request.headers.get("X-Hub-Signature-256", "")
        if not self._verify_signature(raw, signature_header):
            logger.warning("[whatsapp_cloud] rejected webhook: invalid X-Hub-Signature-256 (header=%r, body_len=%d)", signature_header, len(raw))
            return web.Response(status=401)
        try:
            payload = json.loads(raw)
        except Exception:
            logger.warning("[whatsapp_cloud] webhook body is not valid JSON")
            payload = None
        if not isinstance(payload, dict):
            return web.Response(status=400)
        await self._dispatch_payload(payload)
        return web.Response(status=200)

    def _verify_signature(self, raw_body: bytes, header: str) -> bool:
        """Verify ``sha256=<hex>`` HMAC of the raw body keyed by ``app_secret`` (constant-time)."""
        if not (self._app_secret and header and header.startswith("sha256=") and (expected_hex := header[7:].strip())):
            return False
        computed = hmac.new(self._app_secret.encode("utf-8"), raw_body, hashlib.sha256).hexdigest()
        return secrets_match(expected_hex.lower(), computed.lower())

    # ------------------------------------------------------------------ dispatch
    def _dedup_wamid(self, wamid: str) -> bool:
        """True if this wamid is new; False if already seen."""
        if wamid in self._seen_wamids:
            return False
        if wamid:  # can't dedup without an id — let it through
            bounded_put(self._seen_wamids, wamid, True, WAMID_DEDUP_CACHE_SIZE)
        return True

    async def _dispatch_payload(self, payload: dict[str, Any]) -> None:
        """Walk ``entry[].changes[].value.{messages, contacts, statuses}`` and dispatch each message.
        Delivery receipts are not dispatched to the agent; failed receipts are surfaced to
        operators at WARNING, while sent/delivered/read stay at debug."""
        if payload.get("object") != "whatsapp_business_account":
            logger.debug("[whatsapp_cloud] ignoring non-WABA payload (object=%r)", payload.get("object"))
            return
        for entry in payload.get("entry") or []:
            for change in (entry.get("changes") or []) if isinstance(entry, dict) else []:
                if not isinstance(change, dict) or change.get("field") != "messages":
                    continue  # account_alerts, template_status_update, … — not message ingress
                value = change.get("value") or {}
                if not isinstance(value, dict):
                    continue
                metadata = value.get("metadata") or {}
                if not self._webhook_identity_matches(entry.get("id"), metadata):
                    # A shared Meta app delivers sibling numbers' status receipts here too;
                    # only a foreign *message* is worth an operator-visible warning.
                    logger.log(
                        logging.WARNING if value.get("messages") else logging.DEBUG,
                        "[whatsapp_cloud] ignoring signed webhook for waba=%r phone_number_id=%r "
                        "(configured waba=%s phone_number_id=%r)",
                        entry.get("id"),
                        metadata.get("phone_number_id") if isinstance(metadata, dict) else None,
                        self._waba_id or "<any>",
                        self._phone_number_id,
                    )
                    continue
                contacts_by_waid = {
                    wa_id: str((contact.get("profile") or {}).get("name") or "").strip()
                    for contact in value.get("contacts") or []
                    if isinstance(contact, dict) and (wa_id := str(contact.get("wa_id") or "").strip())
                }
                for raw_message in value.get("messages") or []:
                    if isinstance(raw_message, dict):
                        await self._ingest_message(raw_message, contacts_by_waid, metadata)
                statuses = value.get("statuses") or []
                if not isinstance(statuses, list):
                    logger.debug("[whatsapp_cloud] ignoring non-list statuses container: %r", _one_line(statuses))
                    continue
                for status in statuses:
                    if isinstance(status, dict):
                        self._log_delivery_status(status)

    @staticmethod
    def _log_delivery_status(status: dict[str, Any]) -> None:
        """Log one delivery receipt; failed ones warn with the payload's own cause. Never raises."""
        try:
            state = str(status.get("status") or "").strip().lower()
            if state != "failed":
                logger.debug(
                    "[whatsapp_cloud] status %s for %s",
                    _one_line(status.get("status")), _one_line(status.get("id")))
                return
            wamid = _one_line(status.get("id") or "<unknown>")
            recipient = _one_line(redact_phone(str(status.get("recipient_id") or "")))
            errors = status.get("errors")
            if not isinstance(errors, list) or not errors:
                logger.warning(
                    "[whatsapp_cloud] delivery failed for wamid %s to %s: no error details in status payload",
                    wamid, recipient)
                return
            parts: list[str] = []
            valid_count = 0
            for error in errors:
                if not isinstance(error, dict):
                    continue
                valid_count += 1
                if valid_count > _MAX_ERRORS_SHOWN:
                    continue  # only counted, for the overflow marker
                data = error.get("error_data")
                details = (data.get("details") if isinstance(data, dict) else None) or error.get("message")
                parts.append(
                    f"code={_one_line(error.get('code'))} title={_one_line(error.get('title'))!r}"
                    f" details={_one_line(details)!r}")
            if not parts:
                logger.warning(
                    "[whatsapp_cloud] delivery failed for wamid %s to %s: no error details in status payload",
                    wamid, recipient)
                return
            # Summary of the first few errors, bounded by _CAUSE_LIMIT;
            # the overflow marker is always preserved.
            marker = (
                f" (+{valid_count - _MAX_ERRORS_SHOWN} more)"
                if valid_count > _MAX_ERRORS_SHOWN else ""
            )
            budget = _CAUSE_LIMIT - len(marker)
            cause = "; ".join(parts)
            if len(cause) > budget:
                cause = cause[:max(0, budget - 3)] + "..."
            cause += marker
            logger.warning(
                "[whatsapp_cloud] delivery failed for wamid %s to %s: %s",
                wamid, recipient, cause)
        except Exception:
            logger.warning("[whatsapp_cloud] delivery failed for an unparseable status payload")
            logger.debug("[whatsapp_cloud] unparseable status payload", exc_info=True)

    async def _ingest_message(self, raw_message: dict[str, Any], contacts_by_waid: dict[str, str], metadata: dict[str, Any]) -> None:
        """Dedup → build event → handle_message. Neither build nor dispatch errors may
        bubble out: the wamid is already dedup-marked, so a 500 would make Meta retry
        the batch and every message in it would then be dropped as a duplicate."""
        wamid = str(raw_message.get("id") or "").strip()
        if not self._dedup_wamid(wamid):
            logger.debug("[whatsapp_cloud] duplicate wamid %s, skipping", wamid)
            return
        try:
            event = await self._build_message_event_from_cloud(raw_message, contacts_by_waid, metadata)
        except Exception:
            logger.exception("[whatsapp_cloud] failed to build event for wamid %s", wamid)
            return
        if event is None:
            return
        try:
            await self.handle_message(event)
        except Exception:
            logger.exception("[whatsapp_cloud] handle_message raised for wamid %s", wamid)

    async def _dispatch_interactive_reply(self, raw_message: dict[str, Any], contacts_by_waid: dict[str, str]) -> bool:
        """Route an inbound button tap to its resolver (see ``_INTERACTIVE_HANDLERS``). True = claimed.
        False (unknown prefix, no live state, or no waiter) makes the caller fall back to text
        dispatch with the button title — covers stale taps."""
        inner = _interactive_inner(raw_message)
        button_id = str(inner.get("id") or "").strip()
        sender_id = str(raw_message.get("from") or "").strip()
        if not button_id:
            return False
        # Taps bypass ``_should_process_message``; re-check the strict DM gate so a stale
        # prompt can't be answered after the sender leaves the allowlist.
        if not (sender_id and self._is_dm_allowed(sender_id)):
            logger.warning("[whatsapp_cloud] Rejected unauthorized interactive tap from %s (button_id=%r)", sender_id or "<unknown>", button_id)
            return True  # claim so the tap isn't re-dispatched as plain text
        parts = button_id.split(":", 2)
        handler = next((h for prefix, h in self._INTERACTIVE_HANDLERS.items() if button_id.startswith(prefix)), None)
        # Unknown prefix (maybe a plugin-defined adapter's) — text dispatch is the safe default.
        if handler is None or len(parts) != 3:
            return False
        return await handler(self, str(raw_message.get("from") or ""), inner, parts)

    async def _reply_best_effort(self, to: str, text: str, fail_log: str) -> None:
        try:
            await self.send(to, text)
        except Exception:
            logger.exception(fail_log)

    @staticmethod
    def _pop_tap_state(
        state: OrderedDict[str, str], key: str, stale_log: str, choice: str = "", valid: tuple = (),
    ) -> Optional[str]:
        """Pop the session_key for a tapped prompt. None (info-logged) when nothing is live — likely
        a stale tap; an unrecognised ``choice`` keeps the prompt live and also yields None."""
        session_key = state.pop(key, None)
        if not session_key:
            logger.info(stale_log, key)
        elif valid and choice not in valid:
            state[key] = session_key
            return None
        return session_key

    async def _refused_tap(self, to: str, requester: Optional[str]) -> bool:
        """Answer a tap ``gateway.approval_actor`` refused (left pending for its requester)."""
        if requester:
            from gateway.approval_actor import refusal_text
            await self._reply_best_effort(to, refusal_text(requester), "[whatsapp_cloud] prompt refusal reply failed")
        return bool(requester)

    async def _handle_clarify_tap(self, to: str, inner: dict[str, Any], parts: list) -> bool:
        _, clarify_id, choice = parts
        from gateway.approval_actor import clarify_refusal
        if await self._refused_tap(to, clarify_refusal(clarify_id, to, extra=self.config.extra)):
            return True
        session_key = self._pop_tap_state(
            self._clarify_state, clarify_id,
            "[whatsapp_cloud] clarify tap with no matching state (clarify_id=%s) — likely stale; falling back to text",
        )
        if not session_key:
            return False
        clarify_gateway = _optional_module(
            "approval.clarify_gateway", "[whatsapp_cloud] clarify resolver unavailable; falling back to text dispatch"
        )
        if clarify_gateway is None:
            return False
        if choice == "other":
            # Flip the entry into text-capture mode so the gateway's text intercept resolves the
            # clarify with the next message; otherwise that text would hit the agent path while
            # it's still blocked in clarify ("Interrupting current task" loop).
            try:
                flipped = clarify_gateway.mark_awaiting_text(clarify_id, literal=True)
            except Exception:
                logger.exception("[whatsapp_cloud] mark_awaiting_text failed for %s", clarify_id)
                flipped = False
            if not flipped:
                # Entry vanished (timeout, /new, restart) — fall through to text.
                logger.info("[whatsapp_cloud] clarify 'Other' tap but entry missing (clarify_id=%s); falling back to text", clarify_id)
                return False
            # Keep the mapping live for further taps on the same prompt.
            self._clarify_state[clarify_id] = session_key
            await self._reply_best_effort(to, t("platform.whatsapp.clarify_type_answer"), "[whatsapp_cloud] clarify other-prompt failed")
            return True
        try:
            idx = int(choice)
        except ValueError:
            logger.warning("[whatsapp_cloud] clarify tap had non-int choice: %r", choice)
            self._clarify_state[clarify_id] = session_key  # a follow-up text can still resolve
            return False
        # Title is the numeric label; the agent has the prompt in context to interpret it.
        if not clarify_gateway.resolve_gateway_clarify(clarify_id, str(inner.get("title") or str(idx + 1))):
            logger.info("[whatsapp_cloud] clarify resolver reported no waiter (clarify_id=%s) — falling back to text", clarify_id)
            return False
        return True

    async def _handle_approval_tap(self, to: str, inner: dict[str, Any], parts: list) -> bool:
        _, approval_id, choice = parts
        from gateway.approval_actor import approval_refusal
        if await self._refused_tap(to, approval_refusal(self._exec_approval_state.get(approval_id) or "", to, extra=self.config.extra,
                                                        request_id=self._approval_request_ids().get(approval_id), choice=choice)):
            return True
        session_key = self._pop_tap_state(
            self._exec_approval_state, approval_id,
            "[whatsapp_cloud] approval tap with no matching state (approval_id=%s) — likely stale; falling back to text",
            choice, ("approve", "deny"),
        )
        if not session_key:
            return False
        request_id = self._approval_request_ids().pop(approval_id, None)
        kind = self._approval_kinds().pop(approval_id, "command")
        approval = _optional_module("approval.gate", "[whatsapp_cloud] approval resolver unavailable")
        if approval is None:
            return False
        count = approval.resolve_gateway_approval_card(session_key, choice, request_id, actor_id=to,
                                                       extra=self.config.extra)
        # A tap after the wait timed out (count == 0) must not claim approval:
        # the command was already denied fail-closed.
        if count:
            confirm_text = t("platform.whatsapp.approved" if choice == "approve" else "platform.whatsapp.denied")
        else:
            logger.info("[whatsapp_cloud] approval resolver reported no waiter (session_key=%s) — likely already resolved", session_key)
            with approval_kind_scope(kind):
                confirm_text = approval_expired_text("platform.whatsapp.approval_expired")
        await self._reply_best_effort(to, confirm_text, "[whatsapp_cloud] approval confirm failed")
        return True

    async def _handle_slash_confirm_tap(self, to: str, inner: dict[str, Any], parts: list) -> bool:
        _, choice, confirm_id = parts
        from gateway.approval_actor import slash_confirm_refusal
        if await self._refused_tap(to, slash_confirm_refusal(self._slash_confirm_state.get(confirm_id) or "", confirm_id, to,
                                                             extra=self.config.extra)):
            return True
        session_key = self._pop_tap_state(
            self._slash_confirm_state, confirm_id,
            "[whatsapp_cloud] slash_confirm tap with no matching state (confirm_id=%s) — likely stale",
            choice, ("once", "always", "cancel"),
        )
        if not session_key:
            return False
        slash_confirm = _optional_module("approval.slash_confirm", "[whatsapp_cloud] slash_confirm resolver unavailable")
        if slash_confirm is None:
            return False
        try:
            result_text = await slash_confirm.resolve(session_key, confirm_id, choice)
        except Exception:
            logger.exception("[whatsapp_cloud] slash_confirm.resolve failed")
            return True  # still claim the tap; surfacing it as text wouldn't help
        if result_text:
            await self._reply_best_effort(to, result_text, "[whatsapp_cloud] slash_confirm reply failed")
        return True

    _INTERACTIVE_HANDLERS = {"cl:": _handle_clarify_tap, "appr:": _handle_approval_tap, "sc:": _handle_slash_confirm_tap}

    async def _collect_inbound_media(self, msg_type_str: str, raw_message: dict[str, Any], body: str) -> tuple[list[str], list[str], str]:
        """Download inbound media by ``media_id``; returns ``(media_urls, media_types, body)``."""
        inner = raw_message.get(msg_type_str) or {}
        media_id, inbound_mime = str(inner.get("id") or "").strip(), str(inner.get("mime_type") or "").strip()
        if not media_id:
            return [], [], body
        local_path, dl_mime = await self._download_media_to_cache(media_id, ext_hint=_ext_for_mime(inbound_mime))
        if local_path:
            logger.info("[whatsapp_cloud] cached inbound %s media: %s", msg_type_str, local_path)
        else:
            logger.warning(
                "[whatsapp_cloud] failed to download inbound %s (id=%s) — agent will see message metadata but not the binary",
                msg_type_str, media_id,
            )
        fname = str(inner.get("filename") or "").strip() if msg_type_str == "document" else ""
        body = body or (f"[Document: {fname}]" if fname else body)
        if not local_path:
            return [], [], body
        return [local_path], [dl_mime or inbound_mime or "application/octet-stream"], body

    @staticmethod
    def _inject_document_text(media_urls: list[str], body: str) -> tuple[str, list[bool]]:
        """Prepend text-readable document contents (≤100KB) to the body; returns
        ``(body, media_text_inlined)`` with one flag per ``media_urls`` entry (True = injected)."""
        inlined = [False] * len(media_urls)
        for i, doc in enumerate(map(Path, media_urls)):
            if doc.suffix.lower() not in _TEXT_INJECT_EXTS:
                continue
            try:
                file_size = doc.stat().st_size
                if file_size > _MAX_TEXT_INJECT_BYTES:
                    logger.info("[whatsapp_cloud] skipping text injection for %s (%d bytes > %d)", doc, file_size, _MAX_TEXT_INJECT_BYTES)
                    continue
                injection = f"[Content of {doc.name}]:\n{doc.read_text(encoding='utf-8-sig', errors='replace')}"
                body = f"{injection}\n\n{body}" if body else injection
                inlined[i] = True
            except OSError:
                logger.exception("[whatsapp_cloud] failed to read document text: %s", doc)
        return body, inlined

    async def _build_message_event_from_cloud(
        self, raw_message: dict[str, Any], contacts_by_waid: dict[str, str], metadata: dict[str, Any],
    ) -> Optional[MessageEvent]:
        """Convert a Cloud-API message object into a MessageEvent, or None if gated out."""
        msg_type_str = str(raw_message.get("type") or "text").lower()
        # Contentless envelopes arrive on the same ``messages`` webhook field and carry no
        # user utterance; falling through would start a blank agent turn (#90157).
        if msg_type_str in _CONTENTLESS_KINDS:
            logger.debug("[whatsapp_cloud] skipping contentless %s envelope (wamid=%s)", msg_type_str, raw_message.get("id"))
            return None
        # Button taps route to the gateway resolver BEFORE text dispatch — the
        # resolver unblocks the waiting agent, so don't also start a fresh turn.
        if msg_type_str == "interactive" and await self._dispatch_interactive_reply(raw_message, contacts_by_waid):
            return None
        extract = _BODY_BY_KIND.get(msg_type_str)
        body = str(extract(raw_message) or "") if extract else ""
        chat_id = sender_id = str(raw_message.get("from") or "").strip()
        sender_name = contacts_by_waid.get(sender_id, "")
        # DMs only: chat_id == sender wa_id. A ``chat`` field marks a group-shaped
        # payload (capability-gated by Meta) — refuse rather than treat as a DM.
        if raw_message.get("chat"):
            logger.warning(
                "[whatsapp_cloud] received group-shaped message (chat=%s, wamid=%s) — group support is not yet "
                "implemented; dropping. Use the Baileys whatsapp adapter for group chats.",
                raw_message.get("chat"), raw_message.get("id"),
            )
            return None
        if not self._should_process_message({"chatId": chat_id, "senderId": sender_id, "isGroup": False, "body": body}):
            return None
        media_urls, media_types, media_text_inlined = [], [], []
        typed_text = body
        if msg_type_str in _INBOUND_MEDIA_KINDS:
            media_urls, media_types, body = await self._collect_inbound_media(msg_type_str, raw_message, body)
            if msg_type_str == "document" and media_urls and not caption_is_command(body):
                body, media_text_inlined = self._inject_document_text(media_urls, body)
        context = raw_message.get("context") or {}
        media_origin: dict[str, str] = {}
        if context.get("forwarded") or context.get("frequently_forwarded"):
            media_origin = dict.fromkeys(media_urls, "forwarded")
            body = inert_references(body)  # somebody else's words (and file): ``@`` references stay literal
        # Meta's ``context`` gives only the quoted message's id (+ author), never its text or
        # bytes; resolve both from rich_sent_store so run.py can build "[Replying to: ...]" and
        # the quoted attachment reaches the vision/audio pipeline like a direct one.
        reply_to_id = str(context.get("id") or "").strip() or None
        reply_to_text = rich_sent_store.lookup(chat_id, reply_to_id) if reply_to_id else None
        # context.from == our business number → user replied to the bot.
        quoted_from = str(context.get("from") or "").strip()
        our_number = str(metadata.get("display_phone_number") or "").strip()
        reply_to_is_own = bool(reply_to_id and quoted_from and our_number) and quoted_from == our_number
        wamid = str(raw_message.get("id") or "") or None
        if wamid and chat_id:
            # Done AFTER gating so filtered messages don't leak typing/read receipts.
            bounded_put(self._last_inbound_wamid_by_chat, chat_id, wamid, INTERACTIVE_STATE_CACHE_SIZE)
            if body:
                await rich_sent_store.record_async(chat_id, wamid, body)
            if msg_type_str in _INBOUND_MEDIA_KINDS and media_urls:
                await rich_sent_store.record_media_async(chat_id, wamid, list(zip(media_urls, media_types)))
        if reply_to_id:
            for path, mime in rich_sent_store.lookup_media(chat_id, reply_to_id):
                if path not in media_urls:
                    media_urls.append(path)
                    media_types.append(mime)
                    media_origin[path] = "quoted"
        message_type = _MESSAGE_TYPE_BY_KIND.get(msg_type_str, MessageType.TEXT)
        if msg_type_str == "audio" and (raw_message.get("audio") or {}).get("voice") is False:
            message_type = MessageType.AUDIO  # an attached audio file, not a recorded voice message
        return MessageEvent(
            text=body, message_type=message_type,
            source=self.build_source(
                chat_id=chat_id, chat_name=sender_name or chat_id, chat_type="dm",
                user_id=sender_id, user_name=sender_name or None,
            ),
            raw_message=raw_message, message_id=wamid, reply_to_message_id=reply_to_id,
            reply_to_text=reply_to_text, reply_to_is_own_message=reply_to_is_own,
            media_urls=media_urls, media_types=media_types, media_text_inlined=media_text_inlined,
            typed_text=typed_text, media_origin=media_origin,
        )


# ---------------------------------------------------------------------------
# Plugin registration
# ---------------------------------------------------------------------------

def _is_connected(config) -> bool:
    """Phone-number id + access token, from ``PlatformConfig.extra`` (YAML / env seeding) or the
    scope-aware env reader (``hermes_cli.gateway.get_env_value`` so setup-status patches see it)."""
    extra = (getattr(config, "extra", None) or {}) if config is not None else {}
    if extra.get("phone_number_id") and extra.get("access_token"):
        return True
    import hermes_cli.gateway as gateway_mod
    return all((gateway_mod.get_env_value(name) or "").strip()
               for name in ("WHATSAPP_CLOUD_PHONE_NUMBER_ID", "WHATSAPP_CLOUD_ACCESS_TOKEN"))


def _interactive_setup() -> None:
    """``hermes gateway setup`` entry: the same wizard ``hermes whatsapp-cloud`` runs."""
    from .setup_wizard import run_whatsapp_cloud_setup
    run_whatsapp_cloud_setup()


# System-prompt platform hint (PlatformEntry.platform_hint); cached-prompt bytes, keep stable.
_PLATFORM_HINT = (
    "You are on WhatsApp (Meta Business Cloud API). Standard markdown auto-converts to WhatsApp syntax "
    "\u2014 write markdown freely. No tables \u2014 use bullets or labeled lines. "
    "You can send files natively: write MEDIA:/absolute/path/to/file in your response. "
    "Images (.jpg, .png) send as photos, videos (.mp4) inline, audio as voice/audio, other files as "
    "documents; ![alt](url) works. NOTE: Meta refuses free-form replies when the user hasn't messaged in "
    "24h (error 131047) \u2014 relevant only for delayed/scheduled sends."
)


def register(ctx) -> None:
    """Plugin entry point — called by the Hermes plugin system.

    No ``validate_config``: an unconfigured adapter still reaches ``connect()``, which records the
    ``whatsapp_cloud_unconfigured`` fatal error (same outcome as the former core wiring). No
    ``standalone_sender_fn`` / ``max_message_length``: out-of-process ``send_message`` had no
    WhatsApp Cloud sender in core either, and ``send()`` chunks itself."""
    from . import gateway_env  # env -> GatewayConfig bridge (gateway.config_env)
    ctx.register_platform(
        name="whatsapp_cloud", label="WhatsApp Business (Cloud)", adapter_factory=WhatsAppCloudAdapter,
        dashboard_label="WhatsApp Cloud API",
        dashboard_description="Use Hermes via Meta's hosted WhatsApp Cloud API (no local bridge).",
        docs_url="https://hermes-agent.nousresearch.com/docs/user-guide/messaging/whatsapp-cloud",
        check_fn=check_whatsapp_cloud_requirements, is_connected=_is_connected,
        config_connected_fn=config_connected_extra("phone_number_id", "access_token"),
        required_env=["WHATSAPP_CLOUD_PHONE_NUMBER_ID", "WHATSAPP_CLOUD_ACCESS_TOKEN"],
        install_hint="aiohttp/httpx missing — reinstall hermes-agent", setup_fn=_interactive_setup,
        cron_deliver_env_var="WHATSAPP_CLOUD_HOME_CHANNEL", emoji="📱", allow_update_command=False,
        platform_hint=_PLATFORM_HINT,
        # Adapter lacks edit_message; promote once it lands.
        display_tier="low",
        env_overrides=gateway_env.ENV_OVERRIDES,
        env_enable_credentials=gateway_env.ENV_ENABLE_CREDENTIALS, **gateway_env.AUTHZ,
    )
