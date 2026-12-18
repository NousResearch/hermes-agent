"""Author classification, guild-scoped role checks and fresh membership checks for owner-held durable
native inputs, and the adapter's side of access groups (``gateway.access_groups``), which it reaches
only through the gateway runner's ``_access_group_intake`` and ``_access_group_recheck``."""
import asyncio
from typing import Any, Callable

from plugins.platforms.discord.adapter_config_readers import _read_dm_role_auth_guild


def is_automated_message(message) -> bool:
    """True for bot- or webhook-authored messages. Discord only guarantees ``webhook_id`` on
    webhook posts (the author object is the webhook's id/name/avatar, with ``bot`` optional), so
    ``author.bot`` alone admits a flagless webhook as a person and bypasses DISCORD_ALLOW_BOTS."""
    return bool(getattr(getattr(message, "author", None), "bot", False)
                or isinstance(getattr(message, "webhook_id", None), int))


def member_role_ids(author, guild, user_id=None):
    """The role ids (``frozenset[str]``) the sender holds in *guild* (a guild, or its id when the client
    has no guild object), as ``build_source(sender_role_ids=)`` and access groups take them: *author*'s
    when it is that guild's member, else the guild's member cache's; ``None`` (unknown) without a
    guild or when neither knows the sender there. Another server's roles never count."""
    guild_id = getattr(guild, "id", guild)
    if guild_id is None:
        return None
    try:
        member = author if str(getattr(getattr(author, "guild", None), "id", None)) == str(guild_id) else None
        if getattr(member, "roles", None) is None:
            member = guild.get_member(int(user_id if user_id is not None else author.id))
        roles = getattr(member, "roles", None)
        return None if roles is None else frozenset(
            str(role.id) for role in roles if getattr(role, "id", None) is not None)
    except (AttributeError, TypeError, ValueError):
        return None


def cached_bot(guild, user_id) -> bool:
    """Whether *guild*'s member cache knows *user_id* as a bot: how a voice speaker, who brings no message
    to classify, is told apart. A speaker missing from the cache is no bot here, and its roles are unknown."""
    try:
        return getattr(guild.get_member(int(user_id)), "bot", None) is True
    except (AttributeError, TypeError, ValueError):
        return False


class DiscordAuthorizationMixin:
    _client: Any

    @staticmethod
    def _guild_member_has_role(guild, user_id: str, allowed_roles: set) -> bool:
        """Look ``user_id`` up as a member of ``guild`` only and test its roles."""
        try:
            uid_int = int(user_id)
        except (TypeError, ValueError):
            return False
        m = guild.get_member(uid_int)
        if m is None:
            return False
        m_roles = getattr(m, "roles", None) or []
        return any(getattr(r, "id", None) in allowed_roles for r in m_roles)

    def _access_group_admission(self, user_id, author=None, guild=None, *, is_bot: bool = False):
        """Access groups at intake: ``None`` when *guild* is no governed server (or there is none), and
        the adapter's own allowlists decide; else ``(admitted, via_role)`` for the sender with its roles
        in *guild* (a guild, or its id; a bot or webhook, also one the member cache knows as a bot: listed
        users only). Only the runner's answer says a server is governed; anything but ``None`` or a pair
        (a test's mock runner) counts as not governed."""
        intake = getattr(getattr(self, "gateway_runner", None), "_access_group_intake", None)
        scope_id = getattr(guild, "id", guild if isinstance(guild, (int, str)) else None)
        if scope_id is None or not callable(intake):
            return None
        is_bot = is_bot or cached_bot(guild, user_id)
        roles = None if is_bot else member_role_ids(author, guild, user_id)
        answer = intake(self, scope_id=scope_id, user_id=user_id, role_ids=roles, is_bot=is_bot)
        if not (isinstance(answer, tuple) and len(answer) == 2):
            return None
        return answer[0] is True, answer[1] is True

    def _access_group_refuses_bot(self, message) -> bool:
        """A bot or webhook message in a governed server whose author no group lists; ``allow_bots``
        and the mention rules still drop bots there, but admit none."""
        access = self._access_group_admission(str(message.author.id), guild=getattr(message, "guild", None), is_bot=True)
        return access is not None and not access[0]

    def _role_grant(self, user_id, author=None, guild=None, *, is_dm: bool = False) -> bool:
        """``role_authorized`` for an admitted sender: a request to check its roles again, fresh, before
        a queued run, never a grant. In a governed server (*guild*: a guild, or its id), whether a role
        group admitted it; elsewhere, whether an allowed role admits it (:meth:`_role_grants`)."""
        access = self._access_group_admission(user_id, author, None if is_dm else guild)
        if access is not None:
            return access[1]
        return self._role_grants(user_id, author, guild=None if isinstance(guild, (int, str)) else guild, is_dm=is_dm)

    @staticmethod
    def _interaction_server(interaction):
        """*interaction*'s server: its guild, or the guild id when the client holds no guild object for it."""
        return getattr(interaction, "guild", None) or getattr(interaction, "guild_id", None)

    def _message_role_ids(self, message, guild):
        """``build_source(sender_role_ids=)`` for a message: none for a bot or webhook, which a group
        admits only by its user id."""
        return None if is_automated_message(message) else member_role_ids(message.author, guild, message.author.id)

    def _interaction_role_ids(self, interaction):
        """``build_source(sender_role_ids=)`` for an event built from *interaction*."""
        user = getattr(interaction, "user", None)
        return member_role_ids(user, self._interaction_server(interaction), getattr(user, "id", None))

    def _cached_role_ids(self, guild_id, user_id):
        """*user_id*'s role ids in server *guild_id* from the client's member cache (``None``: unknown)."""
        client = getattr(self, "_client", None)
        try:
            guild = client.get_guild(int(guild_id)) if client is not None and guild_id else None
        except (AttributeError, TypeError, ValueError):
            return None
        return member_role_ids(None, guild, user_id)

    def _component_access(self, interaction):
        """A component click's access-group verdict (``_component_check_auth``): ``None`` outside a
        governed server, else whether a group admits the clicker with its roles in this server."""
        user = getattr(interaction, "user", None)
        access = self._access_group_admission(str(getattr(user, "id", "")), user, self._interaction_server(interaction))
        return None if access is None else access[0]

    async def _access_group_reauthorize(self, source):
        """A queued admission's fresh role check in a governed server: ``None`` when *source*'s server
        is not governed (the role allowlist decides), else whether a group admits the sender with the
        roles Discord reports now (``fetch_member``, never the cache) and runs it in ``source.profile``."""
        runner = getattr(self, "gateway_runner", None)
        intake = getattr(runner, "_access_group_intake", None)
        if runner is None or not source.scope_id or not callable(intake):
            return None
        if not isinstance(intake(self, scope_id=source.scope_id, user_id=source.user_id), tuple):
            return None  # asked before any fetch: an ungoverned server keeps the path below
        from discord import HTTPException  # ty: ignore[missing-module-member]  # discord.py exports it
        client = getattr(self, "_client", None)
        try:
            guild = client.get_guild(int(source.scope_id)) if client is not None else None
            uid = int(source.user_id)
            member = await asyncio.wait_for(guild.fetch_member(uid), timeout=10) if guild is not None else None
        except (HTTPException, TimeoutError, OSError, TypeError, ValueError):
            return False
        if member is None or guild is None or getattr(self, "_client", None) is not client:
            return False
        if member.id != uid or member.guild.id != guild.id:
            return False
        verdict = runner._access_group_recheck(source, [role.id for role in member.roles])
        return verdict if verdict is True or verdict is False else None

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
        if (governed := await self._access_group_reauthorize(source)) is not None:
            return governed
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
