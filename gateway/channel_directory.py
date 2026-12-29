"""Channel directory -- cached map of reachable channels/contacts per platform.

Built on gateway startup, refreshed every 5 min, saved to ``<HERMES_HOME>/channel_directory.json``.
send_message reads it to resolve friendly channel names to IDs.
"""

import asyncio
import contextlib
import json
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from hermes_cli.config import get_hermes_home
from utils import atomic_json_write

logger = logging.getLogger(__name__)

# Paths resolve lazily: a multiplexed gateway serves several profile homes from one
# process, so an import-time constant would pin every profile to whichever home imported
# first. These globals are explicit overrides (tests patch them); None = current home.
DIRECTORY_PATH: Optional[Path] = None
# User-maintained friendly-name overlay {"<platform>": {"<chat_id>": "<friendly name>"}},
# re-applied on every build AND load (hand-edits to the regenerated
# channel_directory.json don't survive); also lets a chat be pre-named before first traffic.
CHANNEL_ALIASES_PATH: Optional[Path] = None

# Slack refresh failures recur on every timed rebuild (missing scope, revoked
# token); warn once per (team, error detail) per interval, then DEBUG.
_SLACK_DIRECTORY_WARNING_INTERVAL_SECONDS = 3600
_slack_directory_warning_last: dict[tuple[str, str], float] = {}

# Platforms whose historical session origins must never become send targets.
_SKIP_SESSION_DISCOVERY = frozenset({"local", "api_server", "webhook"})
_SLACK_RAW_ID_PREFIXES = ("C0", "D0", "G0")


def _directory_path() -> Path:
    return DIRECTORY_PATH or get_hermes_home() / "channel_directory.json"


def _aliases_path() -> Path:
    return CHANNEL_ALIASES_PATH or get_hermes_home() / "channel_aliases.json"


def _read_json(path: Path) -> Any:
    # utf-8-sig: Windows editors may leave a BOM that plain utf-8 json.load rejects (pm-era fix).
    with open(path, encoding="utf-8-sig") as f:
        return json.load(f)


def _load_json_dict(path: Path) -> dict[str, Any]:
    """Read a JSON object from *path*; {} when missing, unreadable, or not a dict."""
    if not path.exists():
        return {}
    try:
        data = _read_json(path)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _apply_channel_aliases(platforms: dict[str, Any]) -> None:
    """Overlay friendly names onto directory entries by chat_id, in place.

    An aliased id not yet discovered gets a placeholder entry so a freshly-created
    group is addressable by name before its first message.
    """
    for plat_name, id_map in _load_json_dict(_aliases_path()).items():
        if not isinstance(id_map, dict):
            continue
        entries = platforms.setdefault(plat_name, [])
        if not isinstance(entries, list):
            continue
        for chat_id, friendly in id_map.items():
            if not isinstance(friendly, str) or not friendly.strip():
                continue
            chat_id, friendly = str(chat_id), friendly.strip()
            matches = [e for e in entries if isinstance(e, dict) and e.get("id") == chat_id]
            for e in matches:
                e["name"] = friendly
            if not matches:
                entries.append({"id": chat_id, "name": friendly, "thread_id": None,
                                "type": "group" if chat_id.endswith("@g.us") else "dm"})


def _normalize_channel_query(value: str) -> str:
    return value.lstrip("#").strip().lower()


def _channel_target_name(platform_name: str, channel: dict[str, Any]) -> str:
    """Human-facing target label for a channel entry."""
    name = channel["name"]
    if platform_name == "discord":
        return f"#{name}" if channel.get("guild") else name
    return f"{name} ({channel['type']})" if channel.get("type") else name


def _decode_session_value(value: Any) -> Any:
    """Convert legacy SQLite BLOB values into JSON-safe text recursively."""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, dict):
        return {
            str(_decode_session_value(key)): _decode_session_value(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_decode_session_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_decode_session_value(item) for item in value)
    return value


def _session_entry_id(origin: dict[str, Any]) -> Optional[str]:
    chat_id = _decode_session_value(origin.get("chat_id"))
    if not chat_id:
        return None
    thread_id = _decode_session_value(origin.get("thread_id"))
    return f"{chat_id}:{thread_id}" if thread_id else str(chat_id)


def _session_entry_name(origin: dict[str, Any]) -> str:
    chat_id = _decode_session_value(origin.get("chat_id"))
    base_name = (
        _decode_session_value(origin.get("chat_name"))
        or _decode_session_value(origin.get("user_name"))
        or str(chat_id)
    )
    thread_id = _decode_session_value(origin.get("thread_id"))
    if not thread_id:
        return str(base_name)
    topic = _decode_session_value(origin.get("chat_topic"))
    return f"{base_name} / {topic or f'topic {thread_id}'}"


def _report_slack_failure(team_id: str, error_code: Optional[str], detail: str) -> None:
    """missing_scope is expected (session-history fallback); anything else warns once per interval."""
    if error_code == "missing_scope":
        logger.debug("Channel directory: Slack team %s lacks channels:read; using session history only", team_id)
        return
    key = (str(team_id), str(detail))
    now = time.monotonic()
    last = _slack_directory_warning_last.get(key)
    if last is None or now - last >= _SLACK_DIRECTORY_WARNING_INTERVAL_SECONDS:
        _slack_directory_warning_last[key] = now
        logger.warning("Channel directory: failed to list Slack channels for team %s: %s", team_id, detail)
    else:
        logger.debug("Channel directory: suppressed repeated Slack channel list failure for team %s: %s", team_id, detail)


# --- Build / refresh -------------------------------------------------------

async def build_channel_directory(adapters: dict[Any, Any]) -> dict[str, Any]:
    """Build the directory from connected adapters + session data and persist it."""
    from gateway.config import Platform
    platforms: dict[str, list[dict[str, str]]] = {}
    for platform, adapter in adapters.items():
        try:
            list_channels = getattr(adapter, "list_channels", None)
            if callable(list_channels):
                platform_channels = await list_channels()
                if platform_channels is not None:
                    platforms[platform.value] = _normalize_adapter_channels(platform_channels)
                    continue
            if platform == Platform.DISCORD:
                platforms["discord"] = await asyncio.to_thread(_build_discord, adapter)
            elif platform == Platform.SLACK:
                platforms["slack"] = await _build_slack(adapter)
        except Exception as e:
            logger.warning("Channel directory: failed to build %s: %s", platform.value, e)
    # Platforms without channel enumeration get session-based discovery, but only when
    # connected in THIS gateway process: origins for disabled or decommissioned
    # platforms must not resurface as stale send targets.
    adapter_platform_names = {getattr(p, "value", str(p)) for p in adapters}
    async def _discover(plat_name: str) -> None:
        if plat_name in _SKIP_SESSION_DISCOVERY or plat_name in platforms or plat_name not in adapter_platform_names:
            return
        platforms[plat_name] = await asyncio.to_thread(_build_from_sessions, plat_name)
    for plat in Platform:
        await _discover(plat.value)
    # Plugin platforms are dynamic enum members missing from Platform.__members__. Only connected
    # adapters are discovered, so loaded entries suffice (never import an unused adapter here).
    with contextlib.suppress(Exception):
        from gateway.platform_registry import platform_registry
        for entry in platform_registry.loaded_entries():
            await _discover(entry.name)
    _merge_configured_channels(adapters, platforms)
    _apply_channel_aliases(platforms)
    directory = {"updated_at": datetime.now().isoformat(), "platforms": platforms}
    try:
        await asyncio.to_thread(atomic_json_write, _directory_path(), directory)
    except Exception as e:
        logger.warning("Channel directory: failed to write: %s", e)
    return directory


def _merge_configured_channels(adapters: dict[Any, Any], platforms: dict[str, list[dict[str, Any]]]) -> None:
    """Add the targets an adapter's own config declares (``configured_channels()``, e.g. Telegram
    ``extra.dm_topics``) after discovery: session history alone drops them once their sessions are
    pruned (#52629). Discovered entries win on an id collision; label clashes are id-qualified."""
    for platform, adapter in adapters.items():
        configured = getattr(adapter, "configured_channels", None)
        if not callable(configured):
            continue
        try:
            entries = _normalize_adapter_channels(configured())
        except Exception as e:
            logger.warning("Channel directory: configured channels for %s failed: %s", platform.value, e, exc_info=True)
            continue
        known = platforms.setdefault(platform.value, [])
        seen = {entry.get("id") for entry in known}
        added = [entry for entry in entries if entry["id"] not in seen]
        known.extend(added)
        _qualify_label_clashes(platform.value, known, {id(entry) for entry in added})


def _qualify_label_clashes(platform_name: str, entries: list[dict[str, Any]], added: set[int]) -> None:
    """Prefix the id onto every entry whose label resolves (``resolve_channel_name`` step 1) like a
    different target's, when one of them is a just-merged configured entry: the bare name then
    resolves to nothing rather than to whichever chat was listed first. Discovered-only clashes keep
    their labels."""
    by_key: dict[str, list[dict[str, Any]]] = {}
    for entry in entries:
        labels = {_normalize_channel_query(entry["name"]), _normalize_channel_query(_channel_target_name(platform_name, entry))}
        for key in labels:
            by_key.setdefault(key, []).append(entry)
    clashing = {id(e): e for group in by_key.values()
                if len({e["id"] for e in group}) > 1 and any(id(e) in added for e in group) for e in group}
    for entry in clashing.values():
        # A leading Telegram chat:thread would claim the whole label as a named DM topic.
        prefix = f"[{entry['id']}]" if platform_name == "telegram" and ":" in entry["id"] else entry["id"]
        entry["name"] = f"{prefix} / {entry['name']}"


def _build_discord(adapter) -> list[dict[str, str]]:
    """Enumerate text + forum channels the Discord bot can see, plus session DMs."""
    channels = []
    client = getattr(adapter, "_client", None)
    if not client:
        return channels
    try:
        import discord as _discord
    except ImportError:
        return channels
    from gateway.platforms.helpers import is_discord_channel_obfuscated

    for guild in client.guilds:
        # Forum channels (type 15): creating a message auto-spawns a thread post.
        forums = getattr(guild, "forum_channels", None) or []
        for chs, ch_type in ((guild.text_channels, "channel"), (forums, "forum")):
            for ch in chs:
                # Obfuscated placeholders (no VIEW_CHANNEL) can never be posted to. #90154
                if is_discord_channel_obfuscated(ch):
                    continue
                channels.append({"id": str(ch.id), "name": ch.name, "guild": guild.name, "type": ch_type})
    # DM-capable users aren't reachable via guild enumeration; they come from sessions.
    channels.extend(_build_from_sessions("discord"))
    return channels


def _slack_api_error_code(error: Exception) -> Optional[str]:
    """Slack Web API error code from SlackApiError-like exceptions."""
    with contextlib.suppress(Exception):
        value = error.response.get("error")
        return str(value) if value else None
    return None


def _normalize_adapter_channels(raw_channels: Any) -> list[dict[str, Any]]:
    """Validate and dedupe entries returned by an adapter's ``list_channels()`` hook."""
    channels: list[dict[str, Any]] = []
    seen_ids = set()
    for raw in raw_channels if isinstance(raw_channels, list) else ():
        if not isinstance(raw, dict):
            continue
        channel_id = str(raw.get("id") or "").strip()
        name = str(raw.get("name") or channel_id).strip()
        if not channel_id or not name or channel_id in seen_ids:
            continue
        entry: dict[str, Any] = {"id": channel_id, "name": name, "type": str(raw.get("type") or "dm")}
        entry.update({key: str(raw[key]) for key in ("thread_id", "guild") if raw.get(key)})
        channels.append(entry)
        seen_ids.add(channel_id)
    return channels


def _slack_base_id(entry_id: str) -> str:
    """Thread-qualified IDs (``C0xxx:ts``) are internal routing keys, not Slack API IDs."""
    return entry_id.split(":", 1)[0]


def _slack_has_raw_name(entry: dict[str, Any]) -> bool:
    return entry.get("name", "").startswith(_SLACK_RAW_ID_PREFIXES)


async def _slack_team_channels(team_id: str, client, seen_ids: set) -> list[dict[str, Any]]:
    """``users.conversations`` for one workspace (public + private member channels), paginated."""
    channels: list[dict[str, Any]] = []
    try:
        cursor: Optional[str] = None
        for _page in range(20):  # safety cap on pagination
            response = await client.users_conversations(
                types="public_channel,private_channel", exclude_archived=True, limit=200, cursor=cursor,
            )
            if not response.get("ok"):
                error_code = response.get("error", "unknown")
                _report_slack_failure(team_id, error_code, f"users.conversations not ok: {error_code}")
                break
            for ch in response.get("channels", []):
                cid, name = ch.get("id"), ch.get("name")
                if not cid or not name or cid in seen_ids:
                    continue
                seen_ids.add(cid)
                channels.append({"id": cid, "name": name, "type": "private" if ch.get("is_private") else "channel"})
            cursor = (response.get("response_metadata") or {}).get("next_cursor")
            if not cursor:
                break
    except Exception as e:
        _report_slack_failure(team_id, _slack_api_error_code(e), str(e))
    return channels


async def _slack_resolve_raw_names(client, channels: list[dict[str, Any]]) -> None:
    """Name remaining raw-ID entries (DMs, channels outside bot scope) via
    conversations.info + users.info once per base conversation, concurrently."""
    unresolved_by_base: dict[str, list] = {}
    for entry in channels:
        if _slack_has_raw_name(entry):
            unresolved_by_base.setdefault(_slack_base_id(entry["id"]), []).append(entry)
    if not unresolved_by_base:
        return
    async def _resolve_base(base_id: str, entries: list) -> None:
        try:
            resp = await client.conversations_info(channel=base_id)
            if not resp.get("ok"):
                return
            ch_info = resp.get("channel", {})
            resolved_name = resolved_type = None
            if not ch_info.get("is_im"):
                resolved_name = ch_info.get("name") or ch_info.get("name_normalized")
            elif ch_info.get("user", ""):
                user_resp = await client.users_info(user=ch_info["user"])
                if user_resp.get("ok"):
                    u = user_resp["user"]
                    resolved_name = u.get("profile", {}).get("display_name") or u.get("real_name") or u.get("name")
                    resolved_type = "dm"
            for entry in entries if resolved_name else ():
                entry["name"] = resolved_name
                if resolved_type:
                    entry["type"] = resolved_type
        except Exception as e:
            logger.debug("Channel directory: failed to resolve %s: %s", base_id, e)
    await asyncio.gather(*[_resolve_base(bid, ents) for bid, ents in unresolved_by_base.items()])


async def _build_slack(adapter) -> list[dict[str, Any]]:
    """List Slack channels the bot has joined across all workspaces, merged with
    session-history DMs. Missing channels:read falls back to session history quietly."""
    team_clients = getattr(adapter, "_team_clients", None) or {}
    if not team_clients:
        return await asyncio.to_thread(_build_from_sessions, "slack")
    channels: list[dict[str, Any]] = []
    seen_ids: set = set()
    for team_id, client in team_clients.items():
        channels.extend(await _slack_team_channels(team_id, client, seen_ids))
    # Merge session-history DM/group entries, naming raw-ID entries from the
    # API-discovered channels where the base conversation ID is known.
    api_name_lookup = {ch["id"]: ch["name"] for ch in channels}
    for entry in await asyncio.to_thread(_build_from_sessions, "slack"):
        eid = entry.get("id")
        if not isinstance(eid, str) or eid in seen_ids:
            continue
        if _slack_has_raw_name(entry) and _slack_base_id(eid) in api_name_lookup:
            entry["name"] = api_name_lookup[_slack_base_id(eid)]
        channels.append(entry)
        seen_ids.add(eid)
    await _slack_resolve_raw_names(next(iter(team_clients.values())), channels)
    return channels


def _build_from_sessions(platform_name: str) -> list[dict[str, str]]:
    """Known channels/contacts from session origins: state.db first, sessions.json fallback (pre-migration).

    state.db is the primary source (#9006): gateway session rows persist origin_json.
    """
    return _build_from_sessions_db(platform_name) or _build_from_sessions_json(platform_name)


def _entries_from_origins(platform_name: str, source: str, origins_fn) -> list[dict[str, Any]]:
    """Deduped entries for the (origin, chat_type) pairs from ``origins_fn()``; a mid-iteration
    failure keeps entries read so far."""
    entries: list[dict[str, Any]] = []
    try:
        seen_ids = set()
        for origin, chat_type in origins_fn():
            origin = _decode_session_value(origin)
            if not isinstance(origin, dict):
                continue
            chat_type = _decode_session_value(chat_type)
            entry_id = _session_entry_id(origin)
            if not entry_id or entry_id in seen_ids:
                continue
            seen_ids.add(entry_id)
            entries.append({
                "id": entry_id, "name": _session_entry_name(origin),
                "type": chat_type, "thread_id": origin.get("thread_id"),
            })
    except Exception as e:
        logger.debug("Channel directory: %s for %s: %s", source, platform_name, e)
    return entries


def _build_from_sessions_db(platform_name: str) -> list[dict[str, str]]:
    """Pull channels/contacts from state.db gateway session rows."""
    def _origins() -> Iterable[tuple[dict[str, Any], Any]]:
        from persistence_assembly import open_persistence, profile_scope
        with open_persistence(profile_scope()) as store:
            entries = store.sessions.list_gateway_sessions(platform=platform_name, active_only=False)
        for entry in entries:
            session = entry.session
            origin = _decode_session_value(session.origin)
            if not isinstance(origin, dict) or not origin:
                origin = {
                    "chat_id": _decode_session_value(session.chat_id),
                    "thread_id": _decode_session_value(session.thread_id),
                    "chat_name": _decode_session_value(session.display_name),
                }
            yield origin, _decode_session_value(session.chat_type) or "dm"
    return _entries_from_origins(platform_name, "state.db session read failed", _origins)


def _build_from_sessions_json(platform_name: str) -> list[dict[str, str]]:
    """Legacy fallback: pull channels/contacts from sessions.json origin data."""
    sessions_path = get_hermes_home() / "sessions" / "sessions.json"
    if not sessions_path.exists():
        return []
    def _origins() -> Iterable[tuple[dict[str, Any], Any]]:
        for _key, session in _read_json(sessions_path).items():
            # Keys starting with "_" (e.g. the gateway's "_README") are metadata sentinels.
            if str(_key).startswith("_") or not isinstance(session, dict):
                continue
            origin = session.get("origin") or {}
            if origin.get("platform") == platform_name:
                yield origin, session.get("chat_type", "dm")
    return _entries_from_origins(platform_name, "failed to read sessions", _origins)


# --- Read / resolve --------------------------------------------------------

def load_directory() -> dict[str, Any]:
    """Load the cached directory from disk, with aliases re-applied on read."""
    directory_path = _directory_path()
    if directory_path.exists():
        with contextlib.suppress(Exception):
            data = _read_json(directory_path)
            # Aliases apply on read too, so new names take effect between timed rebuilds.
            _apply_channel_aliases(data.setdefault("platforms", {}))
            return data
    base = {"updated_at": None, "platforms": {}}
    _apply_channel_aliases(base["platforms"])
    return base


def lookup_channel_type(platform_name: str, chat_id: str) -> Optional[str]:
    """Channel ``type`` string (e.g. ``"channel"``, ``"forum"``) for *chat_id*, or None if unknown."""
    channels = load_directory().get("platforms", {}).get(platform_name, [])
    return next((ch.get("type") for ch in channels if ch.get("id") == chat_id), None)


def resolve_channel_name(platform_name: str, name: str) -> Optional[str]:
    """Resolve a friendly channel name (e.g. "bot-home", "#bot-home", "GuildName/bot-home",
    Slack "#engineering") to an ID; case-insensitive, first match wins."""
    channels = load_directory().get("platforms", {}).get(platform_name, [])
    if not channels:
        return None
    # 0. Exact ID match — case-sensitive, no normalization, so raw platform IDs (e.g. Slack
    # "C0B0QV5434G") work even when _parse_target_ref's format guard didn't recognize them.
    raw = name.strip()
    for ch in channels:
        if ch.get("id") == raw:
            return ch["id"]
    query = _normalize_channel_query(name)
    # 1. Exact name match, including the display labels shown by `hermes send --list`
    for ch in channels:
        if query in (_normalize_channel_query(ch["name"]), _normalize_channel_query(_channel_target_name(platform_name, ch))):
            return ch["id"]
    # 2. Guild-qualified match for Discord ("GuildName/channel")
    if "/" in query:
        guild_part, ch_part = query.rsplit("/", 1)
        for ch in channels:
            guild = ch.get("guild", "").strip().lower()
            if guild == guild_part and _normalize_channel_query(ch["name"]) == ch_part:
                return ch["id"]
    # 3. Partial prefix match (only if unambiguous)
    matches = [ch for ch in channels if _normalize_channel_query(ch["name"]).startswith(query)]
    return matches[0]["id"] if len(matches) == 1 else None


def format_directory_for_display(platforms: Optional[dict[str, Any]] = None) -> str:
    """Format the channel directory as a human-readable list for the model.

    ``platforms`` overrides the on-disk directory (``hermes send --list`` merges in
    configured-but-undiscovered platforms); an empty channel list renders a "(no channels
    discovered yet)" hint because the platform is still a valid send target.
    """
    if platforms is None:
        platforms = load_directory().get("platforms", {})
    if not platforms:
        return "No messaging platforms connected or no channels discovered yet."
    lines = ["Available messaging targets:\n"]
    for plat_name, channels in sorted(platforms.items()):
        if not channels:
            lines.append(f"{plat_name.title()}:")
            lines.append(
                f"  (no channels discovered yet — send directly with "
                f"{plat_name}:<chat_id>, or bare '{plat_name}' for the home channel)"
            )
        elif plat_name == "discord":
            # Group Discord channels by guild (sorted by name); DMs last, in discovery order.
            guilds: dict[str, list] = {}
            dms: list = []
            for ch in channels:
                (guilds.setdefault(ch["guild"], []) if ch.get("guild") else dms).append(ch)
            groups = [(f"Discord ({g}):", sorted(chs, key=lambda c: c["name"])) for g, chs in sorted(guilds.items())]
            if dms:
                groups.append(("Discord (DMs):", dms))
            for header, group in groups:
                lines.append(header)
                lines.extend(f"  discord:{_channel_target_name(plat_name, ch)}" for ch in group)
        else:
            lines.append(f"{plat_name.title()}:")
            lines.extend(f"  {plat_name}:{_channel_target_name(plat_name, ch)}" for ch in channels)
        lines.append("")
    lines.append('Use these as the "target" parameter when sending.')
    lines.append('Bare platform name (e.g. "telegram") sends to home channel.')
    return "\n".join(lines)
