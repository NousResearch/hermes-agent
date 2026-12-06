"""Author classification and fresh membership checks for owner-held durable native inputs."""
import asyncio


def is_automated_message(message) -> bool:
    """True for bot- or webhook-authored messages. Discord only guarantees ``webhook_id`` on
    webhook posts (the author object is the webhook's id/name/avatar, with ``bot`` optional), so
    ``author.bot`` alone admits a flagless webhook as a person and bypasses DISCORD_ALLOW_BOTS."""
    return bool(getattr(getattr(message, "author", None), "bot", False)
                or isinstance(getattr(message, "webhook_id", None), int))


class DiscordAuthorizationMixin:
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
