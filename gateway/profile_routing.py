"""Profile-based routing: route senders/locations to different profiles.

Matching is conjunctive; the highest additive specificity wins (``gateway.profile_routes``
in config.yaml): user_id 16, thread_id 8, chat_id 4, guild_id 2, else the default profile.
For Discord threads/forum posts ``parent_chat_id`` carries the direct parent, so a
channel route also matches any thread/post under it.

A route applies only to messages received by the bot of its ``bot_profile`` (default: the
default profile's shared bot). Telegram DM ``chat_id == user_id`` for EVERY bot, so without
this a ``chat_id`` route meant for the shared bot would re-home the same user's DM with a
dedicated secondary bot into another profile (#104933).

``gateway.require_profile_route`` lists platforms whose messages to the default profile's bot
must match a route: no match, no multiplexing or an error resolving the route refuses the
message instead of running it in that bot's profile.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)

# Baileys and Cloud share phone/JID/LID identity rules; other platforms compare exactly.
_WHATSAPP_IDENTITY_PLATFORMS = {"whatsapp", "whatsapp_cloud"}
_WHATSAPP_NON_USER_SUFFIXES = ("@g.us", "@broadcast", "@newsletter")


def _is_whatsapp_non_user_chat(chat_id: Optional[str]) -> bool:
    """True for group / broadcast / newsletter JIDs — not a sender identity."""
    return bool(chat_id) and str(chat_id).strip().lower().endswith(_WHATSAPP_NON_USER_SUFFIXES)


def _whatsapp_user_chat_ids_match(platform: str, left: Optional[str], right: Optional[str]) -> bool:
    """True when two WhatsApp *user* chat_ids refer to the same person.

    Uses ``expand_whatsapp_aliases`` (same helper as session keys and adapter allowlists) so a bare
    number, JID and LID collapse to one identity. Group/broadcast JIDs are chats, not senders;
    non-WhatsApp platforms → False.
    """
    if (
        (platform or "").strip().lower() not in _WHATSAPP_IDENTITY_PLATFORMS
        or not left or not right
        or _is_whatsapp_non_user_chat(left) or _is_whatsapp_non_user_chat(right)
    ):
        return False
    from gateway.whatsapp_identity import expand_whatsapp_aliases

    left_aliases = expand_whatsapp_aliases(str(left))
    return bool(left_aliases and left_aliases & expand_whatsapp_aliases(str(right)))


class ProfileRouteRejected(RuntimeError):
    """An explicit route matched a profile this gateway does not serve (``profile``, when known), or
    a platform that requires a route had none (``unrouted``) or failed to resolve one (``error``)."""

    @property
    def profile(self):
        return self.args[1] if len(self.args) > 1 else None

    def __str__(self):
        return str(self.args[0]) if self.args else ''


@dataclass(frozen=True)
class ProfileRoute:
    """A single routing rule that maps a platform scope to a profile."""

    name: str
    platform: str
    profile: str
    guild_id: Optional[str] = None
    chat_id: Optional[str] = None
    thread_id: Optional[str] = None
    enabled: bool = True
    bot_profile: Optional[str] = None  # None = the default profile's bot
    user_id: Optional[str] = None

    @property
    def specificity(self) -> int:
        """Higher value = more specific match."""
        return 2 * bool(self.guild_id) + 4 * bool(self.chat_id) + 8 * bool(self.thread_id) + 16 * bool(self.user_id)

    def matches(
        self, platform: str, guild_id: Optional[str] = None, chat_id: Optional[str] = None,
        thread_id: Optional[str] = None, parent_chat_id: Optional[str] = None,
        adapter_profile: Optional[str] = None, user_id: Optional[str] = None,
    ) -> bool:
        """True if every discriminator the route declares holds (AND).

        ``chat_id`` matches the channel directly or as the parent of a thread/forum post; WhatsApp
        ``chat_id`` also matches across number/JID/LID after the exact check (groups/broadcasts stay exact-only).
        ``adapter_profile`` is the profile owning the receiving bot (``None`` = default); it must equal
        the route's ``bot_profile``.
        """
        if not self.enabled or self.platform != platform:
            return False
        if _bot_profile_key(self.bot_profile) != _bot_profile_key(adapter_profile):
            return False
        if self.user_id is not None and (not self.user_id.strip() or self.user_id != user_id):
            return False
        if self.thread_id and self.thread_id != thread_id:
            return False
        if (
            self.chat_id
            and self.chat_id not in (chat_id, parent_chat_id)
            and not _whatsapp_user_chat_ids_match(platform, self.chat_id, chat_id)
            and not _whatsapp_user_chat_ids_match(platform, self.chat_id, parent_chat_id)
        ):
            return False
        return not (self.guild_id and self.guild_id != guild_id)


def _bot_profile_key(name: Optional[str]) -> Optional[str]:
    """``None`` for the default profile, else the profile name (mirrors ``set_owner_profile``)."""
    name = (name or "").strip()
    return None if not name or name == "default" else name


def _coerce_route_id(value: Any) -> Optional[str]:
    """Normalize a route discriminator to str for strict equality matching.

    YAML loads unquoted numeric IDs as ``int`` while ``SessionSource`` fields are ``str``. Only
    ``int`` (not ``bool``) is coerced; floats stringify to something (``"123.0"``) that can never
    match, so they get a load-time warning instead.

    ``bool`` is an ``int`` subclass but never a valid id; floats and other types stringify to something
    (``"123.0"``) that can never equal an inbound id — recreating the silent no-match this exists to fix —
    so they are passed through with a load-time warning instead of being silently "fixed" (#86470).
    """
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    logger.warning(
        "Profile route discriminator %r (type %s) can never match an inbound "
        "id — quote it in config.yaml (e.g. chat_id: \"%s\").",
        value, type(value).__name__, value,
    )
    return str(value)


def parse_profile_routes(raw: Optional[list[dict[str, Any]]]) -> list[ProfileRoute]:
    """Parse profile_routes from config.yaml, sorted most-specific-first."""
    if not raw:
        return []
    routes: list[ProfileRoute] = []
    for entry in raw:
        if not isinstance(entry, dict):
            continue
        name = entry.get("name", "")
        platform = entry.get("platform", "")
        profile = entry.get("profile", "")
        if not platform or not profile:
            logger.warning("Skipping profile route %s: missing platform or profile", name)
            continue
        # Validate profile name to prevent path traversal (lazy import: cycle).
        try:
            from hermes_cli.profiles import normalize_profile_name, validate_profile_name

            profile = normalize_profile_name(profile)
            validate_profile_name(profile)
        except (ValueError, ImportError):
            logger.warning("Skipping profile route %s: invalid profile name %r", name, profile)
            continue
        has_user_id, user_id = "user_id" in entry, entry.get("user_id")
        if has_user_id and (user_id is None or isinstance(user_id, str) and not user_id.strip()):
            logger.warning("Skipping profile route %s: user_id cannot be null or empty", name)
            continue
        routes.append(ProfileRoute(
            name=name, platform=platform, profile=profile,
            guild_id=_coerce_route_id(entry.get("guild_id")),
            chat_id=_coerce_route_id(entry.get("chat_id")),
            thread_id=_coerce_route_id(entry.get("thread_id")),
            user_id=_coerce_route_id(user_id),
            enabled=entry.get("enabled", True),
            bot_profile=_bot_profile_key(entry.get("bot_profile")),
        ))
    routes.sort(key=lambda r: r.specificity, reverse=True)
    logger.debug("Loaded %d profile routes (most-specific-first)", len(routes))
    return routes


def match_profile_route(
    routes: list[ProfileRoute], platform: str, guild_id: Optional[str] = None, chat_id: Optional[str] = None,
    thread_id: Optional[str] = None, parent_chat_id: Optional[str] = None,
    adapter_profile: Optional[str] = None, user_id: Optional[str] = None,
) -> Optional[ProfileRoute]:
    """Return the first (most specific) matching route, or None."""
    for route in routes:
        if route.matches(platform, guild_id=guild_id, chat_id=chat_id, thread_id=thread_id,
                         parent_chat_id=parent_chat_id, adapter_profile=adapter_profile,
                         user_id=user_id):
            return route
    return None


def served_route_profile(name: str, profile: str, served: Callable[[], set]) -> str:
    """*profile*, selected by route *name*, when this gateway serves it; else ``ProfileRouteRejected``
    (logged). An explicit route never runs its message in another profile, so an unreadable served
    set (*served* raises) refuses too."""
    try:
        names = served()
    except Exception as exc:
        logger.warning(
            "Rejecting profile route %r because the served-profile set could not be resolved",
            name, exc_info=True)
        raise ProfileRouteRejected(name) from exc
    if profile not in names:
        logger.warning("Rejecting profile route %r: target profile %r is not served", name, profile)
        raise ProfileRouteRejected(name, profile)
    return profile


# ``gateway.require_profile_route`` value Hermes cannot read as platform names: every platform.
EVERY_PLATFORM = "*"


def parse_required_route_platforms(raw: Any) -> frozenset:
    """``gateway.require_profile_route``: a list of platform names (case-insensitive; a string of
    names separated by commas or spaces, or the JSON-array string ``hermes config set`` stores, also
    reads; :func:`agent.skill_utils.parse_platform_names`). Unset, ``false``, an empty text or list
    name none; any other value (another type, ``0`` or a mapping included, an array string that does
    not parse) reads restrictively, as every platform. A name no platform answers to is kept and
    warned about: while none does, :func:`route_required` reads the list as every platform."""
    from agent.skill_utils import parse_platform_names
    items = parse_platform_names(raw)
    if items is None:
        logger.warning(
            "gateway.require_profile_route %r is not a list of platform names; "
            "every platform now requires a profile route", raw)
        return frozenset({EVERY_PLATFORM})
    from gateway.config import Platform, platform_value
    names = frozenset(platform_value(name) for name in items) - {""}
    for name in sorted(names - {EVERY_PLATFORM}):
        try:
            Platform(name)
        except ValueError:
            logger.warning("gateway.require_profile_route lists %r, which names no platform; until a plugin "
                           "registers it, every platform requires a profile route", name)
    return names


def _names_no_platform(required: frozenset) -> list:
    """The names in *required* no platform answers to now (``Platform(name)`` fails: a misspelling, or
    a plugin platform no plugin has registered here). Looked up per message, not when the setting is
    read: a plugin can register its platform, and the gateway start its adapter, after that. Every
    adapter's platform answers, so no message comes from such a name. A lookup that fails is no answer."""
    from gateway.config import Platform
    names = []
    for name in sorted(required - {EVERY_PLATFORM}):
        try:
            Platform(name)
        except ValueError:
            names.append(name)
        except Exception:
            logger.debug("Looking up platform %r for gateway.require_profile_route failed", name, exc_info=True)
            names.append(name)
    return names


def _route_requirement(config: Any, source: Any, adapter_profile: Optional[str]) -> Optional[str]:
    """Why *source* must match a profile route (:func:`route_required`), as the log says it; else ``None``."""
    required = getattr(config, "require_profile_route", None)
    if not isinstance(required, frozenset) or not required:
        return None
    if isinstance(adapter_profile, str) and _bot_profile_key(adapter_profile) is not None:
        return None
    platform = getattr(source, "platform", None)
    platform = str(getattr(platform, "value", platform))
    if platform in required:
        return "lists the platform"
    if EVERY_PLATFORM in required:
        return "lists every platform"
    names = _names_no_platform(required)
    return f"lists a name no platform answers to ({', '.join(map(repr, names))})" if names else None


def route_required(config: Any, source: Any, adapter_profile: Optional[str]) -> bool:
    """True when *source* must match a profile route: ``gateway.require_profile_route`` lists its
    platform, ``*`` or a name no platform answers to, and the default profile's bot received it. A
    secondary profile's own bot serves its own profile; routes only re-home the default bot's messages."""
    return _route_requirement(config, source, adapter_profile) is not None


def _where(source: Any) -> tuple:
    return getattr(getattr(source, "platform", None), "value", "?"), getattr(source, "chat_id", "?")


def unrouted(config: Any, source: Any, adapter_profile: Optional[str], why: str) -> None:
    """``None`` (the receiving bot's own profile) for a message no route selects, unless
    :func:`route_required`: then ``ProfileRouteRejected("unrouted")``, logged with *why*."""
    if (requirement := _route_requirement(config, source, adapter_profile)) is not None:
        logger.warning("Refusing %s/%s: gateway.require_profile_route %s and %s",
                       *_where(source), requirement, why)
        raise ProfileRouteRejected("unrouted")


def refuse_unresolved(config: Any, source: Any, adapter_profile: Optional[str], exc: Exception) -> None:
    """Resolving *source*'s profile raised *exc*: when :func:`route_required`, refuse
    (``ProfileRouteRejected("error")``) instead of letting the caller fall back to the bot's profile."""
    if route_required(config, source, adapter_profile):
        logger.warning("Refusing %s/%s: resolving its profile route failed", *_where(source), exc_info=exc)
        raise ProfileRouteRejected("error") from exc
