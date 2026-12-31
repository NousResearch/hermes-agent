"""Author classification and fresh membership checks for owner-held durable native inputs."""
import asyncio
from typing import Any, Callable

from plugins.platforms.discord.adapter_config_readers import _read_dm_role_auth_guild


def is_automated_message(message) -> bool:
    """True for bot- or webhook-authored messages. Discord only guarantees ``webhook_id`` on
    webhook posts (the author object is the webhook's id/name/avatar, with ``bot`` optional), so
    ``author.bot`` alone admits a flagless webhook as a person and bypasses DISCORD_ALLOW_BOTS."""
    return bool(getattr(getattr(message, "author", None), "bot", False)
                or isinstance(getattr(message, "webhook_id", None), int))


def bot_id_allowed(message, allowed: set[str]) -> bool:
    """A webhook's author ID is its webhook ID. Never treat a missing ID as a match."""
    author_id = getattr(getattr(message, "author", None), "id", None)
    return not allowed or (author_id is not None and str(author_id) in allowed)


class DiscordAuthorizationMixin:
    _client: Any
    bot_sender_ids: Callable[[], set[str]]
    _guild_member_has_role: Callable[..., bool]

    def _allowed_reply_message(self, target):
        """Filter both embedded and REST-fetched quotes before reading their text or files."""
        if is_automated_message(target) and getattr(target, "author", None) != self._client.user:
            if not bot_id_allowed(target, self.bot_sender_ids()):
                return None
        return target

    def _role_grants(self, user_id: str, author=None, *, guild=None, is_dm: bool = False) -> bool:
        """True only when a DISCORD_ALLOWED_ROLES role admits this actor; this is what an event's
        ``role_authorized`` means. A user-ID or pairing admit is not a role grant: the gateway
        re-checks those against its live allowlist. Role checks are scoped to ``guild``; a DM
        counts only through ``discord.dm_role_auth_guild``. Callers have refreshed the live gate
        (``_is_allowed_user`` or the slash gate), so one check sees one policy."""
        allowed_roles = getattr(self, "_allowed_role_ids", set())
        if not allowed_roles:
            return False
        # DM path: roles need explicit opt-in via ``discord.dm_role_auth_guild`` (else cross-guild leakage).
        if is_dm or guild is None:
            dm_guild_id = _read_dm_role_auth_guild()
            if dm_guild_id is None or self._client is None:
                return False
            dm_guild = self._client.get_guild(dm_guild_id)
            return dm_guild is not None and self._guild_member_has_role(dm_guild, user_id, allowed_roles)
        # Guild path: scoped to THIS guild. 1) Prefer the passed Member (correct guild by construction).
        direct_roles = getattr(author, "roles", None) if author is not None else None
        author_guild = getattr(author, "guild", None)
        if direct_roles and (author_guild is None or author_guild.id == guild.id):
            if any(getattr(r, "id", None) in allowed_roles for r in direct_roles):
                return True
        # 2) Fallback: resolve Member in this guild only — NEVER scan other mutual guilds.
        return self._guild_member_has_role(guild, user_id, allowed_roles)

    async def reauthorize_native_roles(self, source):
        from plugins.platforms.discord.adapter import _read_dm_role_auth_guild
        from gateway.config import Platform, PlatformConfig, load_gateway_config
        from discord import HTTPException

        # Recovery reads current transport-scoped policy, resolved like ingress: the same gate
        # resolver over the Discord config the loader builds now. An operator's env/.env value
        # still wins; a YAML-bridged env copy is refreshed by that load, so a role removed from
        # config.yaml is revoked at once, as for ingress (DiscordLiveGatesMixin).
        def policy():
            current = load_gateway_config().platforms.get(Platform.DISCORD) or PlatformConfig()
            raw = self._gate_raw('allowed_roles', 'DISCORD_ALLOWED_ROLES', config=current)
            roles = {int(str(item).strip()) for item in self._gate_csv_set(raw)
                     if str(item).strip().isdigit()}
            guild_id = _read_dm_role_auth_guild() if source.chat_type == 'dm' else source.scope_id
            return roles, guild_id

        roles, guild_id = policy()
        if not roles or guild_id is None or self._client is None:
            return False
        try:
            guild = self._client.get_guild(int(guild_id))
            uid = int(source.user_id)
        except (TypeError, ValueError):
            return False
        if guild is None:
            return False
        client = self._client
        try:
            member = await asyncio.wait_for(guild.fetch_member(uid), timeout=10)
        except (HTTPException, TimeoutError, OSError):
            return False
        # The entry-time ContextVar contains a secret snapshot, and an enclosing
        # admission prefetch caches it on the event loop (#153063). Reload the
        # transport home in a worker thread after SDK I/O so an intervening .env
        # edit is observed without reading profile files on the loop.
        from gateway.run import _profile_runtime_scope
        from hermes_constants import get_hermes_home
        transport_home = get_hermes_home()

        def _reload_policy():
            with _profile_runtime_scope(transport_home):
                return policy()

        current_policy = await asyncio.to_thread(_reload_policy)
        if self._client is not client or current_policy != (roles, guild_id):
            return False
        return (member.id == uid and member.guild.id == int(guild_id)
                and any(role.id in roles for role in member.roles))
