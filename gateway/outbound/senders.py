"""Standalone per-platform senders and error helpers for send_message."""

from pm import install_hint
import contextlib
import copy
import inspect
import logging
import os
import re

from agent.redact import redact_sensitive_text

logger = logging.getLogger("gateway.outbound.send")

_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".gif"}
_VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".3gp"}
_AUDIO_EXTS = {".ogg", ".opus", ".mp3", ".m2a", ".wav", ".m4a", ".flac"}
_VOICE_EXTS = {".ogg", ".opus"}
# Captionable on the media bubble; voice/audio notes excluded (a caption there reads as a separate label).
_CAPTIONABLE_EXTS = _IMAGE_EXTS | _VIDEO_EXTS | {".pdf", ".doc", ".docx", ".txt", ".md", ".csv", ".xlsx", ".zip"}
# Native caption limit (chars): one conservative shared ceiling (Telegram's 1024 lives in its plugin).
_DEFAULT_CAPTION_LIMIT = 4096


def _media_caption_split(text, media_files, *, max_caption_len):
    """Single chokepoint deciding whether text rides on the media bubble as its caption:
    ``(caption, "")`` only for exactly one captionable file (not a voice/audio note) whose
    text fits ``max_caption_len``, else ``(None, text)`` — multi-file caption→file association
    is ambiguous. Length is codepoints. The Telegram plugin's standalone sender keeps its own copy
    (it re-checks the *formatted* caption in UTF-16 units, since escaping inflates it)."""
    stripped = (text or "").strip()
    media = media_files or []
    if (not stripped or len(media) != 1 or len(stripped) > max_caption_len or media[0][1]
            or os.path.splitext(media[0][0])[1].lower() not in _CAPTIONABLE_EXTS):
        return None, text
    return stripped, ""


_URL_SECRET_QUERY_RE = re.compile(
    r"([?&](?:access_token|api[_-]?key|auth[_-]?token|token|signature|sig)=)([^&#\s]+)", re.IGNORECASE)
_GENERIC_SECRET_ASSIGN_RE = re.compile(
    r"\b(access_token|api[_-]?key|auth[_-]?token|signature|sig)\s*=\s*([^\s,;]+)", re.IGNORECASE)


def _sanitize_error_text(text) -> str:
    """Redact secrets from error text before surfacing it to users/models."""
    redacted = _URL_SECRET_QUERY_RE.sub(lambda m: f"{m.group(1)}***", redact_sensitive_text(text))
    return _GENERIC_SECRET_ASSIGN_RE.sub(lambda m: f"{m.group(1)}=***", redacted)


def _error(message: str) -> dict:
    """Build a standardized error payload with redacted content."""
    return {"error": _sanitize_error_text(message)}


def _success(platform: str, chat_id, warnings=None, **fields) -> dict:
    """Standard success payload; ``warnings`` is only included when non-empty."""
    return {"success": True, "platform": platform, "chat_id": chat_id, **fields,
            **({"warnings": warnings} if warnings else {})}


_NO_DELIVERABLE = "No deliverable text or media remained after processing MEDIA tags"


def _adapter_media_method(ext, voice, force_document=False):
    """``(adapter method, kind)``: document when forced, else image / video / voice by
    extension (``voice`` already folds in the caller's audio rule)."""
    if force_document:
        return "send_document", "document"
    if ext in _IMAGE_EXTS:
        return "send_image_file", "image"
    if ext in _VIDEO_EXTS:
        return "send_video", "video"
    return ("send_voice", "audio") if voice else ("send_document", "document")


class SharedBotTargetRefused(PermissionError):
    """``_live_adapter`` refused a shared-bot satellite a target no route maps to it. Raised, not
    ``None``: ``None`` means "no live adapter" and sends the caller to a standalone fallback.
    A ``PermissionError`` so bundled platform plugins catch it by the builtin type without
    importing a core name outside the published plugin API."""


def _live_adapter(platform, chat_id=None, thread_id=None, *, lookup_failed_warning=None):
    """``(runner, adapter)`` for the in-process gateway; ``(None, None)`` standalone (cron);
    ``(runner, None)`` when the lookup fails — logged when a warning is given, never silently
    swallowed (a silent fall-through could recreate a reconnect storm).

    Multiplex: the adapter is the ACTIVE PROFILE's (``_profile_adapters[profile]``), never a bare
    ``runner.adapters`` hit — that map holds the default profile's bots, so a secondary profile's turn
    would post/react with the default bot's identity. A profile with no adapter for the platform
    yields ``None`` (fail closed → the caller's scoped standalone sender or an error), never the
    default bot. Same resolver shape as ``hermes_cli/platform_actions.py::_resolve_adapter``.

    A shared-bot satellite's map borrows the primary's bots unscoped, so the borrowed bot is only
    handed out for a (*chat_id*, *thread_id*) a default-bot route maps to that profile
    (``_shared_bot_target_allowed``, #147602); every caller here picks its own target."""
    try:
        from gateway.run import _gateway_runner_ref
        runner = _gateway_runner_ref()
    except Exception:
        runner = None
    if runner is None:
        return None, None
    try:
        resolve = getattr(runner, "_authorization_adapter", None)
        if not callable(resolve):  # bare runner stubs without the authz mixin
            return runner, runner.adapters.get(platform)
        from hermes_cli.profiles import get_active_profile_name
        profile = get_active_profile_name()
        adapter = resolve(platform, profile)
        allowed = adapter is None or runner._shared_bot_target_allowed(platform, profile, chat_id, thread_id)
    except Exception:
        if lookup_failed_warning:
            logger.warning(lookup_failed_warning, exc_info=True)
        return runner, None
    if not allowed:
        where = f"{getattr(platform, 'value', platform)}:{chat_id}" + (f" thread {thread_id}" if thread_id else "")
        raise SharedBotTargetRefused(
            f"Profile '{profile}' shares the default profile's bot and no gateway.profile_routes entry routes "
            f"{where} to it; refusing to send through the shared bot.")
    return runner, adapter


def _plugin_standalone_sender(platform_name, *, label=None, discover=True):
    """``(standalone_sender_fn, None)`` for a registered plugin or ``(None, error_dict)``;
    ``discover`` runs the idempotent plugin scan first."""
    from gateway.platform_registry import platform_registry
    if discover:
        from hermes_cli.plugins import discover_plugins
        discover_plugins()
    entry = platform_registry.get(platform_name)
    if entry is None or entry.standalone_sender_fn is None:
        return None, {"error": f"{label or platform_name} plugin not registered or missing standalone_sender_fn"}
    return entry.standalone_sender_fn, None


def _accepts_kwarg(fn, name):
    """True when ``fn`` takes keyword ``name`` (named or through ``**kwargs``); an uninspectable
    callable is assumed to (the documented contract). Uncached: a plugin's sender may be an
    unhashable callable object, and one signature read per send is cheap."""
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return True
    return any(p.kind is p.VAR_KEYWORD or (p.name == name and p.kind is not p.POSITIONAL_ONLY) for p in params)


def _optional_sender_kwargs(sender, **kwargs):
    """``kwargs`` minus the optional ones ``sender`` does not take: a ``standalone_sender_fn``
    written to the earlier contract (no ``notify``) keeps working. ``None`` values are dropped too."""
    return {k: v for k, v in kwargs.items() if v is not None and _accepts_kwarg(sender, k)}


async def _registry_standalone_send(platform_name, pconfig, chat_id, message, thread_id=None):
    """One-shot text send through a plugin's ``standalone_sender_fn``."""
    sender, err = _plugin_standalone_sender(platform_name)
    return err or await sender(pconfig, chat_id, message, thread_id=thread_id)


async def _resolve_slack_user_target(token, chat_id):
    """Resolve ``user:U...`` / ``user_name:<handle>`` to a D... DM conversation (chat.postMessage
    needs a conversation ID); ``user_name:`` goes through users.list first (stable handle match
    only); other ids pass through. ``(chat_id, None)`` or ``(None, error_dict)``."""
    if not (chat_id.startswith("user:") or chat_id.startswith("user_name:")):
        return chat_id, None
    try:
        import aiohttp
    except ImportError:
        return None, {"error": "aiohttp not installed. Run: "
                      f"{install_hint('messaging')}"}
    from gateway.platforms.base import describe_proxy_error, resolve_proxy_url, proxy_kwargs_for_aiohttp
    proxy = resolve_proxy_url()
    try:
        _sess_kw, _req_kw = proxy_kwargs_for_aiohttp(proxy)
        headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30), **_sess_kw) as session:
            async def post_api(method, payload):
                async with session.post(f"https://slack.com/api/{method}", headers=headers, json=payload,
                                        **_req_kw) as resp:
                    return await resp.json()

            if chat_id.startswith("user_name:"):
                name = chat_id[len("user_name:"):]
                query = name.strip().lstrip("@").lower()
                matches, cursor = [], None
                for _page in range(20):
                    data = await post_api("users.list", {"limit": 200, **({"cursor": cursor} if cursor else {})})
                    if not data.get("ok"):
                        return None, _error(f"Slack users.list error: {data.get('error', 'unknown')}")
                    # Stable handle only: display/real names are mutable and non-unique.
                    matches += [m for m in data.get("members", []) if not (m.get("deleted") or m.get("is_bot"))
                                and str(m.get("name", "")).strip().lower() == query]
                    cursor = (data.get("response_metadata") or {}).get("next_cursor")
                    if not cursor:
                        break
                if not matches:
                    return None, _error(f"Could not resolve Slack user '@{name}'.")
                if len(matches) > 1:
                    return None, _error(f"Slack user '@{name}' matched multiple Slack users. Use a Slack user ID instead.")
                chat_id = f"user:{matches[0].get('id')}"
            opened = await post_api("conversations.open", {"users": chat_id[len("user:"):]})
            if not opened.get("ok"):
                return None, _error(f"Slack conversations.open error: {opened.get('error', 'unknown')}. "
                                    "Check bot permissions (im:write).")
            dm_id = (opened.get("channel") or {}).get("id")
            return (dm_id, None) if dm_id else (None, _error("Slack conversations.open did not return a DM channel ID"))
    except Exception as e:
        # aiohttp echoes a malformed proxy URL (password included) as the InvalidURL text.
        return None, _error(f"Slack DM resolution failed: {describe_proxy_error(e, proxy) or e}")


# "ephemeral connect (may re-init E2EE per send, see #46310)",
# A Matrix access token belongs to ONE device, and logging in again with the same device id
# invalidates the earlier session (Synapse and Continuwuity both drop the device's old token).
# Every out-of-process send — `hermes cron run`, a CLI send_message, a delivery retry — used to
# log in with the gateway's pinned device id, so it silently killed the LIVE gateway token: the
# adapter stopped sync ("permanent auth error, stopping sync: Invalid token") and every later
# cron delivery failed until a restart. One-shot sends therefore authenticate as their OWN
# device (MATRIX_ONESHOT_DEVICE_ID) with their own olm store, and can never touch the gateway's
# session or crypto state again.
_MATRIX_ONESHOT_DEVICE_SUFFIX = "-oneshot"
# Fallback when the gateway has no pinned device id at all: there is nothing to invalidate, but
# the sender must still never share an identity (or an olm store) with another process.
_MATRIX_ONESHOT_DEVICE_FALLBACK = "hermes-oneshot"
# Failures worth retrying on the one-shot device: the live session is gone, nothing was sent.
# Content failures are NOT retried — part of a message may already be on screen.
_MATRIX_AUTH_ERROR_MARKERS = (
    "invalid token", "unknown token", "m_unknown_token", "matrix connect failed",
    "whoami failed", "not connected", "disconnected",
)
_MATRIX_ONESHOT_ADAPTERS: dict = {}  # imported MatrixAdapter class -> one-shot subclass


def _matrix_auth_failure(error) -> bool:
    """True when ``error`` says the Matrix session itself is dead (auth/transport, not content)."""
    text = str(error or "").lower()
    return bool(text) and any(marker in text for marker in _MATRIX_AUTH_ERROR_MARKERS)


def _matrix_oneshot_device_id(pconfig) -> str:
    """The device id an out-of-process Matrix send authenticates as.

    ``MATRIX_ONESHOT_DEVICE_ID`` wins when set. Otherwise the gateway's pinned device id plus
    ``-oneshot`` keeps two gateways (or two bots) on one host from sharing an identity, while
    still being deterministic across runs so its olm store is reused instead of re-created.
    """
    # health: allow PS-P06 -- a device id, not a credential; the secret scope does not hold it.
    explicit = os.environ.get("MATRIX_ONESHOT_DEVICE_ID", "").strip()
    if explicit:
        return explicit
    gateway_device = str((getattr(pconfig, "extra", None) or {}).get("device_id") or "").strip()
    if gateway_device:
        return f"{gateway_device}{_MATRIX_ONESHOT_DEVICE_SUFFIX}"
    return _MATRIX_ONESHOT_DEVICE_FALLBACK


def _matrix_oneshot_config(pconfig):
    """``(pconfig, device_id)`` with the device id replaced by the one-shot sender's own."""
    device_id = _matrix_oneshot_device_id(pconfig)
    extra = dict(getattr(pconfig, "extra", None) or {})
    if extra.get("device_id") == device_id:
        return pconfig, device_id
    extra["device_id"] = device_id
    oneshot = copy.copy(pconfig)
    oneshot.extra = extra
    return oneshot, device_id


def _matrix_oneshot_adapter(pconfig):
    """Matrix adapter whose olm store is keyed to the one-shot device, never the gateway's."""
    from plugins.platforms.matrix.adapter import MatrixAdapter

    cls = _MATRIX_ONESHOT_ADAPTERS.get(MatrixAdapter)
    if cls is None:
        class _OneShotMatrixAdapter(MatrixAdapter):
            """One-shot sender: own device, own crypto store, no gateway state."""

            def _resolve_store_dir(self):
                base = super()._resolve_store_dir()
                self._store_dir = base.parent / f"{base.name}-{self._device_id or 'oneshot'}"
                return self._store_dir

        cls = _MATRIX_ONESHOT_ADAPTERS[MatrixAdapter] = _OneShotMatrixAdapter
    return cls(pconfig)


async def _matrix_ephemeral_send(pconfig, chat_id, message, media_files, metadata):
    """Ephemeral Matrix send on the one-shot identity (own device, own store)."""
    try:
        from plugins.platforms.matrix.adapter import MatrixAdapter
    except ImportError:
        return {"error": "Matrix dependencies not installed. Run: "
                f"{install_hint('matrix')}"}
    oneshot_config, _ = _matrix_oneshot_config(pconfig)
    adapter = _matrix_oneshot_adapter(oneshot_config)
    try:
        if not await adapter.connect():
            return _error("Matrix connect failed")
        return await _matrix_send_core(adapter, chat_id, message, media_files, metadata)
    except Exception as e:
        return _error(f"Matrix send failed: {e}")
    finally:
        with contextlib.suppress(Exception):
            await adapter.disconnect()


async def _send_matrix_via_adapter(pconfig, chat_id, message, media_files=None, thread_id=None):
    """Matrix adapter send (native media preserved). Prefer the live gateway adapter's persistent
    olm/megolm session: ephemeral per-send connects re-init E2EE and claim one-time keys, which
    under bursts exhausts recipient OTKs and silently drops messages — ephemeral is cron-only.

    When a live gateway adapter is available (i.e. the tool runs inside a running gateway), the persistent
    connection is reused — one olm/megolm session for all sends. This avoids per-message E2EE re-init storms
    that exhaust recipient OTKs and silently drop messages (issue #46310).

    When the live adapter's session is DEAD (invalid token, stopped sync) the send retries through
    the one-shot identity instead of failing on the same broken session — see
    ``_matrix_oneshot_device_id``.
    """
    media_files = media_files or []
    metadata = {"thread_id": thread_id} if thread_id else None
    from gateway.config import Platform
    try:
        _, live_adapter = _live_adapter(Platform.MATRIX, chat_id, thread_id, lookup_failed_warning=(
            "Matrix: live gateway adapter lookup failed; falling back to an "
            "ephemeral connect (may re-init E2EE per send)"))
    except SharedBotTargetRefused as e:
        return _error(str(e))
    if live_adapter is not None:
        # Owned by the gateway — must NOT be disconnected (return before the ephemeral ``finally``).
        result = await _matrix_send_core(live_adapter, chat_id, message, media_files, metadata)
        if "error" not in result or not _matrix_auth_failure(result.get("error")):
            return result
        # Live session is dead: retry once on the one-shot identity. Owned by us after this.
        logger.warning("Matrix: live session dead (%s); retrying on the one-shot device",
                       result.get("error"))
        return await _matrix_ephemeral_send(pconfig, chat_id, message, media_files, metadata)
    return await _matrix_ephemeral_send(pconfig, chat_id, message, media_files, metadata)


async def _matrix_send_core(adapter, chat_id, message, media_files, metadata):
    """Core send logic shared by live and ephemeral Matrix adapters."""
    last_result = None
    if message.strip():
        last_result = await adapter.send(chat_id, message, metadata=metadata)
        if not last_result.success:
            return _error(f"Matrix send failed: {last_result.error}")
    for media_path, is_voice in media_files:
        if not os.path.exists(media_path):
            return _error(f"Media file not found: {media_path}")
        ext = os.path.splitext(media_path)[1].lower()
        method, _ = _adapter_media_method(ext, (ext in _VOICE_EXTS and is_voice) or ext in _AUDIO_EXTS)
        last_result = await getattr(adapter, method)(chat_id, media_path, metadata=metadata)
        if not last_result.success:
            return _error(f"Matrix media send failed: {last_result.error}")
    return {"error": _NO_DELIVERABLE} if last_result is None else _success("matrix", chat_id, message_id=last_result.message_id)
