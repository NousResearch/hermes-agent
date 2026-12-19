"""Discord server introspection and management tool (REST API + bot token).

The model-visible schema is filtered by two gates: privileged intents from GET /applications/@me
(search_members / member_info need GUILD_MEMBERS; fetch_messages / list_pins are annotated when
MESSAGE_CONTENT is missing) and the ``discord.server_actions`` config allowlist. Per-guild
permissions are NOT pre-checked — a call-time 403 is mapped to guidance by :func:`_enrich_403`.
"""

import functools
import hashlib
import json
import logging
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

from agent.secret_scope import get_secret
from tools.registry import registry, tool_error

logger = logging.getLogger(__name__)

DISCORD_API_BASE = "https://discord.com/api/v10"
_DISCORD_RESPONSE_BODY_MAX_BYTES = 4 * 1024 * 1024
_DISCORD_ERROR_BODY_MAX_BYTES = 64 * 1024

# Application flag bits (GET /applications/@me → "flags"); the *_LIMITED bit is the
# <100-guild variant of the same intent.
_FLAGS_GUILD_MEMBERS = (1 << 14) | (1 << 15)
_FLAGS_MESSAGE_CONTENT = (1 << 18) | (1 << 19)

# Discord snowflake IDs are 64-bit integers represented as decimal strings.
# Valid range: 1–20 ASCII digits.  Anything else (empty, contains '/', '?',
# letters, or Unicode decimal digits like '１２３') is rejected before it
# reaches a URL path segment.  Use an explicit [0-9] class rather than \d,
# which in Python also matches Unicode decimal digits.
_SNOWFLAKE_RE = re.compile(r"[0-9]{1,20}")


def _validate_snowflake(value: str, param_name: str) -> None:
    """Raise ``ValueError`` if *value* is not a valid Discord snowflake ID."""
    if not _SNOWFLAKE_RE.fullmatch(str(value)):  # fullmatch: ``$`` would accept a trailing newline
        raise ValueError(
            f"Invalid Discord {param_name}: {value!r} "
            f"(expected 1-20 digit numeric string)")


class DiscordAPIError(Exception):
    def __init__(self, status: int, body: str):
        self.status = status
        self.body = body
        super().__init__(f"Discord API error {status}: {body}")


def _read_limited_response_body(source: Any, limit: int, *, label: str) -> bytes:
    body = source.read(limit + 1)
    if len(body) > limit:
        raise DiscordAPIError(502, f"Discord API {label} exceeded {limit} bytes.")
    return body


def _get_bot_token() -> Optional[str]:
    """Resolve the Discord bot token under the active profile secret scope."""
    return (get_secret("DISCORD_BOT_TOKEN", "") or "").strip() or None


def _discord_request(
    method: str, path: str, token: str, params: Optional[dict[str, str]] = None,
    body: Optional[dict[str, Any]] = None, timeout: int = 15) -> Any:
    """Make a request to the Discord REST API."""
    url = f"{DISCORD_API_BASE}{path}"
    if params:
        url += "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(
        url, data=None if body is None else json.dumps(body).encode("utf-8"), method=method,
        headers={
            "Authorization": f"Bot {token}", "Content-Type": "application/json",
            "User-Agent": "Hermes-Agent (https://github.com/NousResearch/hermes-agent)"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status == 204:
                return None
            raw_body = _read_limited_response_body(resp, _DISCORD_RESPONSE_BODY_MAX_BYTES, label="response body")
            return json.loads(raw_body.decode("utf-8"))
    except urllib.error.HTTPError as e:
        try:
            error_body = _read_limited_response_body(
                e, _DISCORD_ERROR_BODY_MAX_BYTES, label="error body").decode("utf-8", errors="replace")
        except DiscordAPIError as too_large:
            error_body = too_large.body
        except Exception:
            error_body = ""
        raise DiscordAPIError(e.code, error_body) from e


_CHANNEL_TYPE_NAMES = {
    0: "text", 2: "voice", 4: "category", 5: "announcement", 10: "announcement_thread",
    11: "public_thread", 12: "private_thread", 13: "stage", 15: "forum", 16: "media"}


def _channel_type_name(type_id: int) -> str:
    return _CHANNEL_TYPE_NAMES.get(type_id, f"unknown({type_id})")


# ── capability detection (application intents) ──────────────────────────────
# Per-token in-process cache: the app/me endpoint is hit at most once per process.
_capability_cache: dict[str, dict[str, Any]] = {}

# Privileged intents change only when the user flips them in the Developer Portal, so
# 24h disk staleness is harmless: a hidden action re-appears on the next refresh; an
# exposed action the bot lost fails at call time with an enriched 403.
_CAPABILITY_DISK_TTL_SECONDS = 24 * 3600

# One background detection per (process, token) at most.
_capability_bg_started: set = set()
_capability_bg_lock = threading.Lock()

# Permissive default (``detected`` False = detection failed/pending): all actions
# exposed, call-time 403s mapped to guidance by ``_enrich_403``.
_PERMISSIVE_CAPS = {"has_members_intent": True, "has_message_content": True, "detected": False}


def _capability_disk_cache_path() -> Path:
    from hermes_constants import get_hermes_home
    return get_hermes_home() / "cache" / "discord_capabilities.json"


def _token_cache_key(token: str) -> str:
    """Stable non-reversible cache key for a bot token."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()[:16]


def _read_caps_file(path: Path) -> dict[str, Any]:
    """Disk cache contents ({token_key: {"caps", "ts"}}); {} when missing/corrupt."""
    try:
        with path.open("r", encoding="utf-8-sig") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _load_caps_from_disk(token: str) -> Optional[dict[str, Any]]:
    """Return fresh disk-cached capabilities for *token*, or None."""
    try:
        entry = _read_caps_file(_capability_disk_cache_path()).get(_token_cache_key(token))
        if not isinstance(entry, dict) or time.time() - float(entry.get("ts", 0)) > _CAPABILITY_DISK_TTL_SECONDS:
            return None
        caps = entry.get("caps")
        return caps if isinstance(caps, dict) and "has_members_intent" in caps else None
    except Exception:
        return None


def _save_caps_to_disk(token: str, caps: dict[str, Any]) -> None:
    try:
        path = _capability_disk_cache_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        data = _read_caps_file(path)
        data[_token_cache_key(token)] = {"caps": caps, "ts": time.time()}
        tmp = path.with_suffix(".json.tmp")
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(data, f)
        tmp.replace(path)
    except Exception:
        logger.debug("discord capability disk-cache write failed", exc_info=True)


def _detect_capabilities_nonblocking(token: str) -> dict[str, Any]:
    """Schema-build lookup: in-process cache → fresh disk cache → permissive default plus a
    fire-and-forget background detection that fills the disk cache for the NEXT process
    (the ~2-5s blocking HTTPS call must stay off the cold-start critical path)."""
    cached = _capability_cache.get(token)
    if cached is not None:
        return cached
    disk = _load_caps_from_disk(token)
    if disk is not None:
        _capability_cache[token] = disk
        return disk

    # Cold start — pin the permissive default for THIS process: schemas must not change
    # between agent inits within a live process or the per-conversation prompt cache breaks.
    caps_default = dict(_PERMISSIVE_CAPS)
    _capability_cache[token] = caps_default
    with _capability_bg_lock:
        if token not in _capability_bg_started:
            _capability_bg_started.add(token)

            def _bg_detect() -> None:
                try:
                    caps = _fetch_capabilities(token)
                    if caps.get("detected"):
                        _save_caps_to_disk(token, caps)
                except Exception:
                    logger.debug("background discord capability detection failed", exc_info=True)

            threading.Thread(target=_bg_detect, name="discord-caps-detect", daemon=True).start()
    return caps_default


def _fetch_capabilities(token: str) -> dict[str, Any]:
    """Fetch capabilities from GET /applications/@me. Pure network fetch — never touches
    the in-process cache (background detection must not mutate schemas mid-process).
    Detection failure is permissive."""
    caps: dict[str, Any] = dict(_PERMISSIVE_CAPS)
    try:
        app = _discord_request("GET", "/applications/@me", token, timeout=5)
        flags = int(app.get("flags", 0) or 0)
        caps["has_members_intent"] = bool(flags & _FLAGS_GUILD_MEMBERS)
        caps["has_message_content"] = bool(flags & _FLAGS_MESSAGE_CONTENT)
        caps["detected"] = True
    except Exception as exc:  # nosec — detection is best-effort
        logger.info("Discord capability detection failed (%s); exposing all actions.", exc)
    return caps


def _reset_capability_cache() -> None:
    """Test hook: clear the detection cache."""
    global _capability_cache, _capability_bg_started
    _capability_cache = {}
    with _capability_bg_lock:
        _capability_bg_started = set()


# ── action implementations ───────────────────────────────────────────────────
def _listing(key: str, items: list[dict[str, Any]]) -> str:
    return json.dumps({key: items, "count": len(items)})


def _member_summary(m: dict[str, Any], *, full: bool) -> dict[str, Any]:
    """Member row; ``full`` adds the avatar/join fields member_info exposes
    (key order is part of the result text, so the two shapes stay explicit)."""
    user = m.get("user", {})
    row = {
        "user_id": user.get("id"), "username": user.get("username"), "display_name": user.get("global_name"),
        "nickname": m.get("nick"), "avatar": user.get("avatar"), "bot": user.get("bot", False),
        "roles": m.get("roles", []), "joined_at": m.get("joined_at"), "premium_since": m.get("premium_since")}
    return row if full else {k: v for k, v in row.items() if k not in ("avatar", "joined_at", "premium_since")}


def _message_summary(msg: dict[str, Any]) -> dict[str, Any]:
    author = msg.get("author", {})
    return {
        "id": msg["id"], "content": msg.get("content", ""),
        "author": {
            "id": author.get("id"), "username": author.get("username"),
            "display_name": author.get("global_name"), "bot": author.get("bot", False)},
        "timestamp": msg.get("timestamp"), "edited_timestamp": msg.get("edited_timestamp"),
        "attachments": [
            {"filename": a.get("filename"), "url": a.get("url"), "size": a.get("size")}
            for a in msg.get("attachments", [])],
        "reactions": [
            {"emoji": r.get("emoji", {}).get("name"), "count": r.get("count", 0)}
            for r in msg.get("reactions", [])] if msg.get("reactions") else [],
        "pinned": msg.get("pinned", False)}


def _limit_param(limit: Any, default: int) -> str:
    """Discord caps list endpoints at 100 per page."""
    try:
        return str(min(int(limit), 100))
    except (TypeError, ValueError):
        return str(min(default, 100))


def _list_guilds(token: str, **_kwargs: Any) -> str:
    guilds = _discord_request("GET", "/users/@me/guilds", token)
    return _listing("guilds", [
        {
            "id": g["id"], "name": g["name"], "icon": g.get("icon"),
            "owner": g.get("owner", False), "permissions": g.get("permissions")}
        for g in guilds])


def _server_info(token: str, guild_id: str, **_kwargs: Any) -> str:
    _validate_snowflake(guild_id, "guild_id")
    g = _discord_request("GET", f"/guilds/{guild_id}", token, params={"with_counts": "true"})
    return json.dumps({
        "id": g["id"], "name": g["name"], "description": g.get("description"), "icon": g.get("icon"),
        "owner_id": g.get("owner_id"), "member_count": g.get("approximate_member_count"),
        "online_count": g.get("approximate_presence_count"), "features": g.get("features", []),
        "premium_tier": g.get("premium_tier"), "premium_subscription_count": g.get("premium_subscription_count"),
        "verification_level": g.get("verification_level")})


def _list_channels(token: str, guild_id: str, **_kwargs: Any) -> str:
    """All channels grouped by category (uncategorized first), each sorted by position."""
    _validate_snowflake(guild_id, "guild_id")
    channels = _discord_request("GET", f"/guilds/{guild_id}/channels", token)
    cats = sorted((ch for ch in channels if ch["type"] == 4), key=lambda c: c.get("position", 0))
    groups: dict[Optional[str], list[dict[str, Any]]] = {None: [], **{c["id"]: [] for c in cats}}
    for ch in channels:
        if ch["type"] == 4:  # category
            continue
        parent = ch.get("parent_id")
        groups[parent if parent in groups else None].append({
            "id": ch["id"], "name": ch.get("name", ""), "type": _channel_type_name(ch["type"]),
            "position": ch.get("position", 0), "topic": ch.get("topic"), "nsfw": ch.get("nsfw", False)})
    for group in groups.values():
        group.sort(key=lambda c: c["position"])
    result: list[dict[str, Any]] = [{"category": None, "channels": groups[None]}] if groups[None] else []
    result += [{"category": {"id": c["id"], "name": c["name"]}, "channels": groups[c["id"]]} for c in cats]
    return json.dumps({"channel_groups": result, "total_channels": sum(len(g["channels"]) for g in result)})


def _channel_info(token: str, channel_id: str, **_kwargs: Any) -> str:
    _validate_snowflake(channel_id, "channel_id")
    ch = _discord_request("GET", f"/channels/{channel_id}", token)
    return json.dumps({
        "id": ch["id"], "name": ch.get("name"), "type": _channel_type_name(ch["type"]),
        "guild_id": ch.get("guild_id"), "topic": ch.get("topic"), "nsfw": ch.get("nsfw", False),
        "position": ch.get("position"), "parent_id": ch.get("parent_id"),
        "rate_limit_per_user": ch.get("rate_limit_per_user", 0), "last_message_id": ch.get("last_message_id")})


def _list_roles(token: str, guild_id: str, **_kwargs: Any) -> str:
    _validate_snowflake(guild_id, "guild_id")
    roles = _discord_request("GET", f"/guilds/{guild_id}/roles", token)
    return _listing("roles", [
        {
            "id": r["id"], "name": r["name"],
            "color": f"#{r.get('color', 0):06x}" if r.get("color") else None,
            "position": r.get("position", 0), "mentionable": r.get("mentionable", False),
            "managed": r.get("managed", False), "member_count": r.get("member_count"),
            "hoist": r.get("hoist", False)}
        for r in sorted(roles, key=lambda r: r.get("position", 0), reverse=True)])


def _member_info(token: str, guild_id: str, user_id: str, **_kwargs: Any) -> str:
    _validate_snowflake(guild_id, "guild_id")
    _validate_snowflake(user_id, "user_id")
    m = _discord_request("GET", f"/guilds/{guild_id}/members/{user_id}", token)
    return json.dumps(_member_summary(m, full=True))


def _search_members(token: str, guild_id: str, query: str, limit: int = 20, **_kwargs: Any) -> str:
    """Name-prefix member search (requires the GUILD_MEMBERS intent)."""
    _validate_snowflake(guild_id, "guild_id")
    params = {"query": query, "limit": _limit_param(limit, 20)}
    members = _discord_request("GET", f"/guilds/{guild_id}/members/search", token, params=params)
    return _listing("members", [_member_summary(m, full=False) for m in members])


def _fetch_messages(
    token: str, channel_id: str, limit: int = 50,
    before: Optional[str] = None, after: Optional[str] = None, **_kwargs: Any) -> str:
    """``before``/``after`` are message snowflakes for reverse/forward pagination."""
    _validate_snowflake(channel_id, "channel_id")
    if before:
        _validate_snowflake(before, "before")
    if after:
        _validate_snowflake(after, "after")
    params: dict[str, str] = {"limit": _limit_param(limit, 50)}
    if before:
        params["before"] = before
    if after:
        params["after"] = after
    messages = _discord_request("GET", f"/channels/{channel_id}/messages", token, params=params)
    return _listing("messages", [_message_summary(msg) for msg in messages])


def _list_pins(token: str, channel_id: str, **_kwargs: Any) -> str:
    """Pinned messages (content truncated for overview)."""
    _validate_snowflake(channel_id, "channel_id")
    messages = _discord_request("GET", f"/channels/{channel_id}/pins", token)
    return _listing("pinned_messages", [
        {
            "id": msg["id"], "content": msg.get("content", "")[:200],
            "author": msg.get("author", {}).get("username"), "timestamp": msg.get("timestamp")}
        for msg in messages])


def _create_thread(
    token: str, channel_id: str, name: str, message_id: Optional[str] = None,
    auto_archive_duration: int = 1440, **_kwargs: Any) -> str:
    """Create a thread — anchored to ``message_id`` when given, else standalone public."""
    _validate_snowflake(channel_id, "channel_id")
    if message_id:
        _validate_snowflake(message_id, "message_id")
    body: dict[str, Any] = {"name": name, "auto_archive_duration": auto_archive_duration}
    path = f"/channels/{channel_id}/threads"
    if message_id:
        path = f"/channels/{channel_id}/messages/{message_id}/threads"
    else:
        body["type"] = 11  # PUBLIC_THREAD
    thread = _discord_request("POST", path, token, body=body)
    return json.dumps({"success": True, "thread_id": thread["id"], "name": thread.get("name")})


def _mutation(method: str, path: str, message: str):
    """Body-less write action: ``path``/``message`` are format templates over the action kwargs."""
    path_id_fields = re.findall(r"\{(\w+)\}", path)

    def _action(token: str, **kw: Any) -> str:
        for field in path_id_fields:
            _validate_snowflake(kw[field], field)
        _discord_request(method, path.format(**kw), token)
        return json.dumps({"success": True, "message": message.format(**kw)})
    return _action


_pin_message = _mutation("PUT", "/channels/{channel_id}/pins/{message_id}", "Message {message_id} pinned.")
_unpin_message = _mutation("DELETE", "/channels/{channel_id}/pins/{message_id}", "Message {message_id} unpinned.")
_delete_message = _mutation(
    "DELETE", "/channels/{channel_id}/messages/{message_id}", "Message {message_id} deleted.")
_add_role = _mutation(
    "PUT", "/guilds/{guild_id}/members/{user_id}/roles/{role_id}", "Role {role_id} added to user {user_id}.")
_remove_role = _mutation(
    "DELETE", "/guilds/{guild_id}/members/{user_id}/roles/{role_id}",
    "Role {role_id} removed from user {user_id}.")


# ── channel/role/server management actions ──────────────────────────────────
# _CHANNEL_TYPES maps human-readable channel type names (used in action parameters)
# to their integer IDs in the Discord API (channel object channel-types field).
# Derived from _CHANNEL_TYPE_NAMES so the two tables cannot drift; only the
# channel types create_channel accepts are listed.
_CREATABLE_CHANNEL_TYPES = ("text", "voice", "category", "announcement", "forum")
_CHANNEL_TYPES = {
    name: type_id
    for type_id, name in _CHANNEL_TYPE_NAMES.items()
    if name in _CREATABLE_CHANNEL_TYPES
}
# Discord only accepts a `topic` on these channel types; any other type answers
# 400 Invalid Form Body when the field is present.
_TOPIC_CHANNEL_TYPES = frozenset(
    type_id for type_id, name in _CHANNEL_TYPE_NAMES.items()
    if name in ("text", "announcement", "forum"))

# _PERMISSION_FLAGS maps Discord permission name strings (uppercase, e.g. "SEND_MESSAGES")
# to their bitfield integer values. Used by _parse_permission_flags to convert
# comma-separated permission strings into the integer the API expects, reporting
# every name that is not in this table instead of dropping it.
# Bit positions follow the Discord permissions topic (same values as discord.py's
# Permissions flags); tests/tools/test_discord_tool.py freezes every entry.
_PERMISSION_FLAGS = {
    "CREATE_INSTANT_INVITE": 0x1, "KICK_MEMBERS": 0x2, "BAN_MEMBERS": 0x4,
    "ADMINISTRATOR": 0x8, "MANAGE_CHANNELS": 0x10, "MANAGE_GUILD": 0x20,
    "ADD_REACTIONS": 0x40, "VIEW_AUDIT_LOG": 0x80, "PRIORITY_SPEAKER": 0x100,
    "STREAM": 0x200, "VIEW_CHANNEL": 0x400, "SEND_MESSAGES": 0x800,
    "SEND_TTS_MESSAGES": 0x1000, "MANAGE_MESSAGES": 0x2000, "EMBED_LINKS": 0x4000,
    "ATTACH_FILES": 0x8000, "READ_MESSAGE_HISTORY": 0x10000,
    "MENTION_EVERYONE": 0x20000, "USE_EXTERNAL_EMOJIS": 0x40000,
    "VIEW_GUILD_INSIGHTS": 0x80000, "CONNECT": 0x100000, "SPEAK": 0x200000,
    "MUTE_MEMBERS": 0x400000, "DEAFEN_MEMBERS": 0x800000,
    "MOVE_MEMBERS": 0x1000000, "USE_VAD": 0x2000000,
    "CHANGE_NICKNAME": 0x4000000, "MANAGE_NICKNAMES": 0x8000000,
    "MANAGE_ROLES": 0x10000000, "MANAGE_WEBHOOKS": 0x20000000,
    "MANAGE_EMOJIS_AND_STICKERS": 0x40000000, "USE_APPLICATION_COMMANDS": 0x80000000,
    "REQUEST_TO_SPEAK": 0x100000000, "MANAGE_EVENTS": 0x200000000,
    "MANAGE_THREADS": 0x400000000, "CREATE_PUBLIC_THREADS": 0x800000000,
    "CREATE_PRIVATE_THREADS": 0x1000000000, "USE_EXTERNAL_STICKERS": 0x2000000000,
    "SEND_MESSAGES_IN_THREADS": 0x4000000000, "USE_EMBEDDED_ACTIVITIES": 0x8000000000,
    "MODERATE_MEMBERS": 0x10000000000,
    # Bits above 40, added by Discord between 2023 and 2025. Without them a caller
    # asking for PIN_MESSAGES or CREATE_EVENTS got "Unknown permission name" and no
    # bit written at all — a missing capability, not a wrong one. Bit 47 is unused.
    "VIEW_CREATOR_MONETIZATION_ANALYTICS": 0x20000000000,
    "USE_SOUNDBOARD": 0x40000000000, "CREATE_EXPRESSIONS": 0x80000000000,
    "CREATE_EVENTS": 0x100000000000, "USE_EXTERNAL_SOUNDS": 0x200000000000,
    "SEND_VOICE_MESSAGES": 0x400000000000,
    "SET_VOICE_CHANNEL_STATUS": 0x1000000000000,
    "SEND_POLLS": 0x2000000000000, "USE_EXTERNAL_APPS": 0x4000000000000,
    "PIN_MESSAGES": 0x8000000000000, "BYPASS_SLOWMODE": 0x10000000000000,
}

# Highest bit Discord assigns today. The table is frozen against discord.py's
# Permissions; this constant exists so the test fails when Discord adds a bit and
# the tool would answer "Unknown permission name" for a permission that exists.
_MAX_PERMISSION_BIT = 52


def _parse_color(color: str) -> "tuple[Optional[int], Optional[str]]":
    """Decimal role colour for ``#RRGGBB`` / ``RRGGBB`` (or ``#RGB``), or an error.

    ``int(color.lstrip('#'), 16)`` used to accept ``0x1f``, then raised ValueError
    for ``"#GGG"`` — surfaced by the generic handler as a base-16 traceback that told
    the caller nothing about the expected format, while the schema advertises
    ``#RRGGBB``. Discord stores 0-0xFFFFFF.
    """
    digits = color.strip().lstrip("#")
    if len(digits) not in (3, 6):
        return None, (f"Invalid color {color!r}: expected #RRGGBB or #RGB.")
    try:
        value = int(digits, 16)
    except ValueError:
        return None, (f"Invalid color {color!r}: expected #RRGGBB or #RGB, "
                      "hexadecimal digits only.")
    if len(digits) == 3:
        value = int("".join(digit * 2 for digit in digits), 16)
    if value > 0xFFFFFF:
        return None, (f"Invalid color {color!r}: Discord colors go up to #FFFFFF.")
    return value, None


def _parse_permission_flags(raw: str) -> "tuple[int, list[str]]":
    """Bitfield for a comma-separated permission list, plus every unknown name.

    Unknown names are returned rather than dropped: a typo silently discarded
    would answer ``success: true`` while revoking nothing.
    """
    if raw == "0":
        return 0, []
    value = 0
    unknown: list[str] = []
    for name in raw.split(","):
        name = name.strip().upper()
        if not name:
            continue
        flag = _PERMISSION_FLAGS.get(name)
        if flag is None:
            unknown.append(name)
        else:
            value |= flag
    return value, unknown


def _existing_overwrite(token: str, channel_id: str, overwrite_id: str) -> Optional[dict[str, Any]]:
    """Current permission overwrite for ``overwrite_id`` on ``channel_id``, or None."""
    channel = _discord_request("GET", f"/channels/{channel_id}", token)
    for overwrite in channel.get("permission_overwrites") or []:
        if str(overwrite.get("id")) == str(overwrite_id):
            return overwrite
    return None


def _create_channel(
    token: str, guild_id: str, name: str,
    channel_type: str = "text", topic: str = "", parent_id: str = "", **_kw: Any) -> str:
    """Create a channel in a guild.

    Parameters:
        channel_type: One of "text", "voice", "category", "announcement", "forum" (default: "text").
        topic: Channel topic string (optional, shown in channel header for text channels).
        parent_id: Category channel ID to nest this channel under (optional).
    """
    type_id = _CHANNEL_TYPES.get((channel_type or "").strip().lower())
    if type_id is None:
        return json.dumps({
            "success": False,
            "error": f"Unknown channel_type: {channel_type!r}. Valid: {', '.join(_CHANNEL_TYPES)}."})
    if topic and type_id not in _TOPIC_CHANNEL_TYPES:
        return json.dumps({
            "success": False,
            "error": f"channel_type {channel_type!r} does not support topic "
                     "(Discord answers 400 Invalid Form Body); topic is only valid on "
                     "text, announcement, and forum channels."})
    body: dict[str, Any] = {"name": name, "type": type_id}
    if topic:
        body["topic"] = topic
    if parent_id:
        body["parent_id"] = parent_id
    ch = _discord_request("POST", f"/guilds/{guild_id}/channels", token, body=body)
    return json.dumps({"success": True, "channel_id": ch["id"], "name": ch.get("name"), "type": ch.get("type")})


def _edit_channel(
    token: str, channel_id: str, name: str = "", topic: str = "",
    parent_id: str = "", **_kw: Any) -> str:
    """Edit a channel's properties (only non-empty fields are sent).

    Only fields with non-empty values are included in the API request, so existing
    fields that are not provided remain unchanged. Passing all empty values returns
    an error with no fields to update. ``topic`` is refused for channel types Discord
    rejects it on (voice, category, ...) instead of forwarding a guaranteed 400.
    """
    body: dict[str, Any] = {}
    if name:
        body["name"] = name
    if parent_id:
        body["parent_id"] = parent_id
    if topic:
        channel_type = _discord_request("GET", f"/channels/{channel_id}", token).get("type")
        if channel_type not in _TOPIC_CHANNEL_TYPES:
            return json.dumps({
                "success": False,
                "error": f"Channel {channel_id} is a {_channel_type_name(channel_type)} channel "
                         "and does not support topic (Discord answers 400 Invalid Form Body)."})
        body["topic"] = topic
    if not body:
        return json.dumps({"success": False, "error": "No fields to update."})
    ch = _discord_request("PATCH", f"/channels/{channel_id}", token, body=body)
    return json.dumps({"success": True, "channel_id": ch["id"], "name": ch.get("name")})


def _delete_channel(token: str, channel_id: str, **_kw: Any) -> str:
    """Delete a channel. This action is irreversible — all messages and data in the
    channel are permanently removed."""
    _discord_request("DELETE", f"/channels/{channel_id}", token)
    return json.dumps({"success": True, "message": f"Channel {channel_id} deleted."})


def _create_role(
    token: str, guild_id: str, name: str, color: str = "",
    hoist: Optional[bool] = None, mentionable: Optional[bool] = None, **_kw: Any) -> str:
    """Create a role in a guild.

    Parameters:
        color: Role color as a hex string, e.g. "#FF5733" or "FF5733" (optional).
        hoist: If True, the role is displayed separately in the member list.
        mentionable: If True, the role can be @mentioned by anyone.

    ``hoist``/``mentionable`` are sent only when explicitly provided: Discord expects
    booleans there, and the dispatcher's untyped defaults are None.
    """
    body: dict[str, Any] = {"name": name}
    if hoist is not None:
        body["hoist"] = bool(hoist)
    if mentionable is not None:
        body["mentionable"] = bool(mentionable)
    if color:
        value, error = _parse_color(color)
        if error:
            return json.dumps({"success": False, "error": error})
        body["color"] = value
    role = _discord_request("POST", f"/guilds/{guild_id}/roles", token, body=body)
    return json.dumps({"success": True, "role_id": role["id"], "name": role.get("name")})


def _edit_role(
    token: str, guild_id: str, role_id: str, name: str = "",
    color: str = "", hoist: Optional[bool] = None,
    mentionable: Optional[bool] = None, **_kw: Any) -> str:
    """Edit a role's properties (only provided fields are sent).

    Partial update: only fields that are explicitly provided (non-empty for strings,
    non-None for booleans) are included in the request. Omitted fields are left
    unchanged. Passing all empty/None values returns an error.
    """
    body: dict[str, Any] = {}
    if name:
        body["name"] = name
    if color:
        value, error = _parse_color(color)
        if error:
            return json.dumps({"success": False, "error": error})
        body["color"] = value
    if hoist is not None:
        body["hoist"] = hoist
    if mentionable is not None:
        body["mentionable"] = mentionable
    if not body:
        return json.dumps({"success": False, "error": "No fields to update."})
    role = _discord_request("PATCH", f"/guilds/{guild_id}/roles/{role_id}", token, body=body)
    return json.dumps({"success": True, "role_id": role["id"], "name": role.get("name")})


def _edit_server(
    token: str, guild_id: str, name: str = "",
    verification_level: Optional[int] = None, **_kw: Any) -> str:
    """Edit server properties (only non-empty fields are sent).

    Parameters:
        verification_level: 0=None, 1=Email, 2=5min, 3=10min, 4=Bot verification.
    """
    body: dict[str, Any] = {}
    if name:
        body["name"] = name
    if verification_level is not None:
        body["verification_level"] = verification_level
    if not body:
        return json.dumps({"success": False, "error": "No fields to update."})
    g = _discord_request("PATCH", f"/guilds/{guild_id}", token, body=body)
    return json.dumps({"success": True, "name": g.get("name")})


def _edit_channel_permissions(
    token: str, channel_id: str, overwrite_id: str,
    overwrite_type: str = "role", allow: str = "", deny: str = "",
    **_kw: Any) -> str:
    """Edit permission overwrites for a channel (PUT replaces the whole overwrite).

    Parameters:
        allow: Comma-separated permission names to allow (e.g. "VIEW_CHANNEL,SEND_MESSAGES").
        deny: Comma-separated permission names to deny.
        overwrite_type: "role" (default) or "member".
        At least one of allow/deny is required. The side you omit is copied from the
        overwrite currently on the channel, so permissions you never mentioned keep
        their existing value; pass "0" explicitly for a side you want empty.
    """
    if not allow and not deny:
        return json.dumps({
            "success": False,
            "error": "edit_channel_permissions needs 'allow' and/or 'deny': sending neither "
                     "resets the overwrite to no permissions and revokes permissions the "
                     "caller never mentioned."})
    type_int = 0 if (overwrite_type or "").strip().lower() == "role" else 1
    parsed_allow = _parse_permission_flags(allow) if allow else None
    parsed_deny = _parse_permission_flags(deny) if deny else None
    unknown: list[str] = []
    if parsed_allow is not None:
        unknown += parsed_allow[1]
    if parsed_deny is not None:
        unknown += parsed_deny[1]
    if unknown:
        return json.dumps({
            "success": False,
            "error": f"Unknown permission name(s): {', '.join(unknown)}. Valid names: "
                     f"{', '.join(sorted(_PERMISSION_FLAGS))}."})
    given_allow = parsed_allow[0] if parsed_allow is not None else None
    given_deny = parsed_deny[0] if parsed_deny is not None else None
    if given_allow is not None and given_deny is not None:
        allow_bits, deny_bits = given_allow, given_deny
    else:
        existing = _existing_overwrite(token, channel_id, overwrite_id)
        existing_allow = int(existing.get("allow", "0") or 0) if existing else 0
        existing_deny = int(existing.get("deny", "0") or 0) if existing else 0
        allow_bits = given_allow if given_allow is not None else existing_allow
        deny_bits = given_deny if given_deny is not None else existing_deny
    body = {"allow": str(allow_bits), "deny": str(deny_bits), "type": type_int}
    _discord_request("PUT", f"/channels/{channel_id}/permissions/{overwrite_id}", token, body=body)
    return json.dumps({
        "success": True,
        "message": f"Permissions updated for {overwrite_id} (allow={allow_bits}, deny={deny_bits})."})


# ── action dispatch + metadata ───────────────────────────────────────────────
# Single source of truth: (action, handler, required-param signature, description). Order is
# the schema/enum order; the signature drives runtime required-param validation.
_ACTION_MANIFEST = [
    ("list_guilds", _list_guilds, "()", "list servers the bot is in"),
    ("server_info", _server_info, "(guild_id)", "server details + member counts"),
    ("list_channels", _list_channels, "(guild_id)", "all channels grouped by category"),
    ("channel_info", _channel_info, "(channel_id)", "single channel details"),
    ("list_roles", _list_roles, "(guild_id)", "roles sorted by position"),
    ("member_info", _member_info, "(guild_id, user_id)", "lookup a specific member"),
    ("search_members", _search_members, "(guild_id, query)", "find members by name prefix"),
    ("fetch_messages", _fetch_messages, "(channel_id)", "recent messages; optional before/after snowflakes"),
    ("list_pins", _list_pins, "(channel_id)", "pinned messages in a channel"),
    ("pin_message", _pin_message, "(channel_id, message_id)", "pin a message"),
    ("unpin_message", _unpin_message, "(channel_id, message_id)", "unpin a message"),
    ("delete_message", _delete_message, "(channel_id, message_id)", "delete a message"),
    ("create_thread", _create_thread, "(channel_id, name)", "create a public thread; optional message_id anchor"),
    ("add_role", _add_role, "(guild_id, user_id, role_id)", "assign a role"),
    ("remove_role", _remove_role, "(guild_id, user_id, role_id)", "remove a role"),
    ("create_channel", _create_channel, "(guild_id, name)", "create a channel; optional channel_type, topic, parent_id"),
    ("edit_channel", _edit_channel, "(channel_id)", "edit channel; optional name, topic, parent_id (empty values are omitted — a field cannot be cleared)"),
    ("delete_channel", _delete_channel, "(channel_id)", "delete a channel"),
    ("create_role", _create_role, "(guild_id, name)", "create a role; optional color, hoist, mentionable"),
    ("edit_role", _edit_role, "(guild_id, role_id)", "edit a role; optional name, color, hoist, mentionable (empty values are omitted — a field cannot be cleared)"),
    ("edit_server", _edit_server, "(guild_id)", "edit server; optional name, verification_level (absent values are omitted — a field cannot be cleared)"),
    ("edit_channel_permissions", _edit_channel_permissions, "(channel_id, overwrite_id)", "edit permission overwrites; needs allow and/or deny (never both omitted)"),
]
_ACTIONS = {name: fn for name, fn, _sig, _desc in _ACTION_MANIFEST}
_REQUIRED_PARAMS: dict[str, list[str]] = {
    name: [p.strip() for p in sig.strip("()").split(",") if p.strip()]
    for name, _fn, sig, _desc in _ACTION_MANIFEST}

# Two tools share one action table: ``discord`` (core, the participation trio every bot
# user wants) and ``discord_admin`` (everything else).
_CORE_ACTION_NAMES = frozenset({"fetch_messages", "search_members", "create_thread"})
_CORE_ACTIONS = {k: v for k, v in _ACTIONS.items() if k in _CORE_ACTION_NAMES}
_ADMIN_ACTIONS = {k: v for k, v in _ACTIONS.items() if k not in _CORE_ACTION_NAMES}

# Actions that require the GUILD_MEMBERS privileged intent.
_INTENT_GATED_MEMBERS = frozenset({"member_info", "search_members"})


def _load_allowed_actions_config() -> Optional[list[str]]:
    """``discord.server_actions`` allowlist (comma string or YAML list), or ``None`` when
    unrestricted. Unknown names are dropped with a warning."""
    try:
        from hermes_cli.config import load_config
        cfg = load_config()
    except Exception as exc:
        logger.debug("discord: could not load config (%s); allowing all actions.", exc)
        return None
    raw = (cfg.get("discord") or {}).get("server_actions")
    if raw is None or raw == "":
        return None
    if isinstance(raw, str):
        raw = raw.split(",")
    elif not isinstance(raw, (list, tuple)):
        logger.warning("discord.server_actions: unexpected type %s; ignoring.", type(raw).__name__)
        return None
    names = [str(n).strip() for n in raw if str(n).strip()]
    invalid = [n for n in names if n not in _ACTIONS]
    if invalid:
        logger.warning(
            "discord.server_actions: unknown action(s) ignored: %s. Known: %s",
            ", ".join(invalid), ", ".join(_ACTIONS.keys()))
    return [n for n in names if n in _ACTIONS]


def _available_actions(caps: dict[str, Any], allowlist: Optional[list[str]]) -> list[str]:
    """Visible actions from intents + config allowlist, in :data:`_ACTIONS` order."""
    members_ok = caps.get("has_members_intent", True)
    return [
        name for name in _ACTIONS
        if (members_ok or name not in _INTENT_GATED_MEMBERS) and (allowlist is None or name in allowlist)]


# ── schema construction ──────────────────────────────────────────────────────
_TOOL_DESCRIPTIONS = {
    "discord_admin": (
        "Manage a Discord server via the REST API.",
        "Call list_guilds first to discover guild_ids, then list_channels for "
        "channel_ids. Runtime errors will tell you if the bot lacks a specific "
        "per-guild permission (e.g. MANAGE_ROLES for add_role).",
    ),
    "discord": (
        "Read and participate in a Discord server.",
        "Use the channel_id from the current conversation context. "
        "Use search_members to look up user IDs by name prefix.",
    ),
}

_SCHEMA_PROPERTIES: dict[str, Any] = {
    "guild_id": {"type": "string", "description": "Discord server (guild) ID."},
    "channel_id": {"type": "string", "description": "Discord channel ID."},
    "user_id": {"type": "string", "description": "Discord user ID."},
    "role_id": {"type": "string", "description": "Discord role ID."},
    "message_id": {"type": "string", "description": "Discord message ID."},
    "query": {"type": "string", "description": "Member name prefix to search for (search_members)."},
    "name": {"type": "string", "description": "New thread name (create_thread)."},
    "limit": {
        "type": "integer",
        "minimum": 1,
        "maximum": 100,
        "description": "Max results (default 50). Applies to fetch_messages, search_members.",
    },
    "before": {"type": "string", "description": "Snowflake ID for reverse pagination (fetch_messages)."},
    "after": {"type": "string", "description": "Snowflake ID for forward pagination (fetch_messages)."},
    "auto_archive_duration": {
        "type": "integer",
        "enum": [60, 1440, 4320, 10080],
        "description": "Thread archive duration in minutes (create_thread, default 1440).",
    },
    "topic": {"type": "string", "description": "Channel topic (create_channel, edit_channel)."},
    "channel_type": {
        "type": "string",
        "enum": ["text", "voice", "category", "announcement", "forum"],
        "description": "Channel type (create_channel, default: text).",
    },
    "parent_id": {"type": "string", "description": "Parent category ID (create_channel, edit_channel)."},
    "color": {"type": "string", "description": "Role color as #RRGGBB hex (create_role, edit_role)."},
    "hoist": {"type": "boolean", "description": "Display role separately in member list (create_role, edit_role)."},
    "mentionable": {"type": "boolean", "description": "Allow mentioning this role (create_role, edit_role)."},
    "verification_level": {
        "type": "integer",
        "enum": [0, 1, 2, 3, 4],
        "description": "Server verification level (edit_server): 0=None, 1=Email, 2=5min, 3=10min, 4=Bot.",
    },
    "overwrite_id": {"type": "string", "description": "Target role or member ID for permission overwrite (edit_channel_permissions)."},
    "overwrite_type": {
        "type": "string",
        "enum": ["role", "member"],
        "description": "Permission overwrite target type (edit_channel_permissions, default: role).",
    },
    "allow": {
        "type": "string",
        "description": "Comma-separated allowed permissions (edit_channel_permissions); "
                       "provide allow and/or deny — omitting a side keeps that side's "
                       "existing value, omitting both is an error.",
    },
    "deny": {
        "type": "string",
        "description": "Comma-separated denied permissions (edit_channel_permissions); "
                       "provide allow and/or deny — omitting a side keeps that side's "
                       "existing value, omitting both is an error.",
    },
}

_CONTENT_NOTE = (
    "\n\nNOTE: Bot does NOT have the MESSAGE_CONTENT privileged intent. "
    "{names} will return message metadata (author, "
    "timestamps, attachments, reactions, pin state) but `content` will be "
    "empty for messages not sent as a direct mention to the bot or in DMs. "
    "Enable the intent in the Discord Developer Portal to see all content."
)


def _build_schema(
    actions: list[str], caps: Optional[dict[str, Any]] = None, tool_name: str = "discord",
) -> Optional[dict[str, Any]]:
    """Tool schema for the filtered action list; ``None`` when empty (drop the tool)."""
    caps = caps or {}
    if not actions:
        return None
    manifest_block = "\n".join(
        f"  {name}{sig}  — {desc}" for name, _fn, sig, desc in _ACTION_MANIFEST if name in actions)
    content_note = ""
    affected_actions = {"fetch_messages", "list_pins"} & set(actions)
    if affected_actions and caps.get("detected") and caps.get("has_message_content") is False:
        content_note = _CONTENT_NOTE.format(names=" and ".join(sorted(affected_actions)))
    lead, guidance = _TOOL_DESCRIPTIONS.get(tool_name, _TOOL_DESCRIPTIONS["discord"])
    return {
        "name": tool_name,
        "description": f"{lead}\n\nAvailable actions:\n{manifest_block}\n\n{guidance}{content_note}",
        "parameters": {
            "type": "object",
            "properties": {"action": {"type": "string", "enum": actions}, **_SCHEMA_PROPERTIES},
            "required": ["action"]}}


def _get_dynamic_schema(action_subset: dict[str, Any], tool_name: str) -> Optional[dict[str, Any]]:
    """Build a dynamic schema for *action_subset* filtered by intents + config."""
    token = _get_bot_token()
    if not token:
        return None
    caps = _detect_capabilities_nonblocking(token)
    actions = [a for a in _available_actions(caps, _load_allowed_actions_config()) if a in action_subset]
    return _build_schema(actions, caps, tool_name=tool_name) if actions else None


get_dynamic_schema_core = functools.partial(_get_dynamic_schema, _CORE_ACTIONS, "discord")
get_dynamic_schema_admin = functools.partial(_get_dynamic_schema, _ADMIN_ACTIONS, "discord_admin")


# ── 403 error enrichment ─────────────────────────────────────────────────────
_NO_MANAGE_MESSAGES = "Bot lacks MANAGE_MESSAGES permission in this channel"
_VIEW_HISTORY = "Bot cannot view this channel (missing VIEW_CHANNEL or READ_MESSAGE_HISTORY)."
_ROLE_HIERARCHY = "Either the bot lacks MANAGE_ROLES, or the target role sits higher than the bot's highest role."

# Per-action guidance for a call-time 403 (per-guild permissions are never pre-checked).
_ACTION_403_HINT = {
    "pin_message": (
        f"{_NO_MANAGE_MESSAGES}. "
        "Ask the server admin to grant the bot a role that has MANAGE_MESSAGES, or a per-channel overwrite."),
    "unpin_message": f"{_NO_MANAGE_MESSAGES}.",
    "delete_message": f"{_NO_MANAGE_MESSAGES}, or cannot view the channel/message.",
    "create_thread": "Bot lacks CREATE_PUBLIC_THREADS in this channel, or cannot view it.",
    "add_role": (
        f"{_ROLE_HIERARCHY} Roles can only be assigned below the bot's own position in the role hierarchy."),
    "remove_role": _ROLE_HIERARCHY,
    "fetch_messages": _VIEW_HISTORY,
    "list_pins": _VIEW_HISTORY,
    "channel_info": "Bot cannot view this channel (missing VIEW_CHANNEL).",
    "search_members": (
        "Likely missing the Server Members privileged intent — enable it in the Discord Developer Portal "
        "under your bot's settings."),
    "member_info": "Bot cannot see this guild member (missing Server Members intent or insufficient permissions).",
    "create_channel": "Bot lacks MANAGE_CHANNELS permission in this guild.",
    "edit_channel": "Bot lacks MANAGE_CHANNELS permission in this channel.",
    "delete_channel": "Bot lacks MANAGE_CHANNELS permission in this channel.",
    "create_role": "Bot lacks MANAGE_ROLES permission in this guild.",
    "edit_role": "Bot must have MANAGE_ROLES, and the target role must sit below the bot's highest role.",
    "edit_server": "Bot lacks MANAGE_GUILD permission in this guild.",
    "edit_channel_permissions": "Bot lacks MANAGE_CHANNELS permission in this channel."}


def _enrich_403(action: str, body: str) -> str:
    """Return a user-friendly guidance string for a 403 on ``action``."""
    hint = _ACTION_403_HINT.get(action)
    base = f"Discord API 403 (forbidden) on '{action}'."
    return f"{base} {hint} (Raw: {body})" if hint else f"{base} (Raw: {body})"


def check_discord_tool_requirements() -> bool:
    """Tool is available only when a Discord bot token is configured."""
    return bool(_get_bot_token())


# ── handlers ─────────────────────────────────────────────────────────────────
_HANDLER_DEFAULTS = {
    "guild_id": "", "channel_id": "", "user_id": "", "role_id": "", "message_id": "", "query": "",
    "name": "", "limit": 50, "before": "", "after": "", "auto_archive_duration": 1440,
    "topic": "", "channel_type": "text", "parent_id": "", "color": "", "hoist": None,
    "mentionable": None, "verification_level": None, "overwrite_id": "", "overwrite_type": "role",
    "allow": "", "deny": ""}


def _run_discord_action(action: str, valid_actions: dict[str, Any], tool_label: str, **params: Any) -> str:
    """Shared handler logic for both discord tools (``params`` default per :data:`_HANDLER_DEFAULTS`)."""
    token = _get_bot_token()
    if not token:
        return tool_error("DISCORD_BOT_TOKEN not configured.")
    action_fn = valid_actions.get(action)
    if not action_fn:
        return tool_error(f"Unknown action: {action}", available_actions=list(valid_actions.keys()))
    # Config-level allowlist gate (defense in depth): a stale cached schema from a prior
    # config must not let denied actions through.
    allowlist = _load_allowed_actions_config()
    if allowlist is not None and action not in allowlist:
        return tool_error(
            f"Action '{action}' is disabled by config (discord.server_actions). "
            f"Allowed: {', '.join(allowlist) if allowlist else '<none>'}")
    kwargs = {k: params.get(k, v) for k, v in _HANDLER_DEFAULTS.items()}
    missing = [p for p in _REQUIRED_PARAMS.get(action, []) if not kwargs.get(p)]
    if missing:
        return tool_error(f"Missing required parameters for '{action}': {', '.join(missing)}")
    try:
        return action_fn(token=token, **kwargs)
    except ValueError as e:
        logger.warning("Invalid parameter in %s action '%s': %s", tool_label, action, e)
        return tool_error(str(e))
    except DiscordAPIError as e:
        logger.warning("Discord API error in %s action '%s': %s", tool_label, action, e)
        return tool_error(_enrich_403(action, e.body) if e.status == 403 else str(e))
    except Exception as e:
        logger.exception("Unexpected error in %s action '%s'", tool_label, action)
        return tool_error(f"Unexpected error: {e}")


# ``discord`` = core participation trio; ``discord_admin`` = server management.
discord_core = functools.partial(_run_discord_action, valid_actions=_CORE_ACTIONS, tool_label="discord")
discord_admin_handler = functools.partial(
    _run_discord_action, valid_actions=_ADMIN_ACTIONS, tool_label="discord_admin")


# Static (un-detected) schemas at import; the intent/config-filtered ones come from
# get_dynamic_schema_core/admin via model_tools' dynamic schema overrides.
for _name, _actions, _handler in (
    ("discord", _CORE_ACTIONS, discord_core), ("discord_admin", _ADMIN_ACTIONS, discord_admin_handler),
):
    _static_schema = _build_schema(list(_actions), caps={"detected": False}, tool_name=_name)
    assert _static_schema is not None
    registry.register(
        name=_name,
        toolset=_name,
        schema=_static_schema,
        handler=lambda args, _h=_handler, **kw: _h(**{"action": "", **args}),
        check_fn=check_discord_tool_requirements,
        requires_env=["DISCORD_BOT_TOKEN"])
