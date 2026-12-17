"""Per-platform slash command access control.

A second axis beside ``allow_from``: of the users allowed to talk to the gateway, which may run
which slash commands. Two lists per scope (DM vs group, mirroring ``allow_from`` /
``group_allow_from``): ``allow_admin_from`` (user IDs that get every registered command, built-in
and plugin) and ``user_allowed_commands`` (names non-admins may run; empty/unset -> only the
``_ALWAYS_ALLOWED_FOR_USERS`` floor). No ``allow_admin_from`` for a scope => gating disabled there,
so existing installs are unaffected until an operator lists an admin. Applied at the dispatch
site in ``gateway/run.py`` via the live registry; never affects plain chat.
"""

from __future__ import annotations

import logging
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, FrozenSet, Iterable, Optional

from gateway import access_groups
from gateway.session_identity import receiving_bridge_home
from gateway.whatsapp_identity import whatsapp_principals

logger = logging.getLogger(__name__)

# Read-only floor every allowed user keeps under gating, so a non-admin can still discover what
# they can do. ``user_allowed_commands`` only adds to this set, never restricts it.
_ALWAYS_ALLOWED_FOR_USERS: frozenset[str] = frozenset({"help", "whoami"})

_DM_CHAT_TYPES = frozenset({"dm", "direct", "private", ""})

# Forms of an allowed command that also need their own ``user_allowed_commands`` key (each was its
# own command before it folded in): ``goal-add`` (/goal add|remove|subgoals), ``model-runtime``
# (/model --runtime), ``status-egress`` (the egress block of /status), ``help-pages`` (/help <page>),
# ``reload-mcp`` / ``reload-skills`` (/reload mcp|skills, which ``reload`` also admits).
# A list written before the fold still names the retired command: it grants what replaced it.
_RETIRED_COMMAND_KEYS = {"subgoal": "goal-add", "codex-runtime": "model-runtime", "egress": "status-egress",
                         "commands": "help-pages", "topup": "billing",
                         "reload-mcp": "reload-mcp", "reload-skills": "reload-skills"}
_RELOAD_KEYS = {"mcp": "reload-mcp", "skills": "reload-skills"}


def display_command(key: str) -> str:
    """``/name`` for a command, or the invocation a folded permission key admits (never the key)."""
    from hermes_cli.commands import FOLDED_PERMISSION_FORMS
    return FOLDED_PERMISSION_FORMS.get(key, f"/{key}")


def invocation_keys(canonical: str, args: str) -> tuple[str, ...]:
    """The permission keys, any one of which admits ``/<canonical> <args>``: a folded form needs its
    own key and NOT its parent command's (``goal-add`` alone runs /goal add|remove|subgoals but never
    sets or clears the goal; ``model-runtime`` alone runs /model --runtime but never switches models).
    /status also admits ``status-egress`` alone, which answers only what /egress showed. /reload
    mcp|skills also admit ``reload-mcp`` / ``reload-skills`` alone, the commands they replaced. /help
    pages stay on the always-allowed /help: its handler falls back to the one-page help without
    ``help-pages``."""
    if canonical == "goal":
        from hermes_cli.goal_command import is_subgoal_form
        return ("goal-add",) if is_subgoal_form(args) else (canonical,)
    if canonical == "model":
        from hermes_cli.codex_runtime_switch import runtime_flag_args
        return ("model-runtime",) if runtime_flag_args(args) is not None else (canonical,)
    if canonical == "status":
        return ("status", "status-egress")
    if canonical == "reload" and (key := _RELOAD_KEYS.get((args.split() or [""])[0].lower())):
        return ("reload", key)
    return (canonical,)

# scope -> (admin list key, user command list key)
_SCOPE_KEYS = {
    "dm": ("allow_admin_from", "user_allowed_commands"),
    "group": ("group_allow_admin_from", "group_user_allowed_commands"),
}


@dataclass(frozen=True)
class SlashAccessPolicy:
    """Resolved access policy for one (platform, scope) pair; scope is ``"dm"`` or ``"group"``."""

    enabled: bool  # gating active for this scope?
    admin_user_ids: frozenset[str]
    user_allowed_commands: frozenset[str]
    # (sender id, admin ids) -> same principal under another form of the id, for platforms whose
    # senders arrive under a different id than operators list (WhatsApp LID vs phone). None: the raw
    # id must be listed as-is.
    same_principal: Optional[Callable[[str, frozenset[str]], bool]] = field(
        default=None, compare=False, repr=False)

    def is_admin(self, user_id: Optional[str]) -> bool:
        # Gating disabled -> everyone is admin so callers can use is_admin/can_run uniformly.
        if not self.enabled:
            return True
        if not user_id:
            return False
        uid = str(user_id)
        return uid in self.admin_user_ids or (
            self.same_principal is not None and self.same_principal(uid, self.admin_user_ids))

    @property
    def user_runnable_commands(self) -> frozenset[str]:
        """What a non-admin may run: ``user_allowed_commands``, plus ``deny`` for an ``approve``
        holder (whoever may approve a pending approval may also refuse it). Excludes the
        ``_ALWAYS_ALLOWED_FOR_USERS`` floor."""
        allowed = self.user_allowed_commands
        return allowed | {"deny"} if "approve" in allowed else allowed

    def can_run(self, user_id: Optional[str], canonical_cmd: str) -> bool:
        if self.is_admin(user_id):
            return True
        return bool(canonical_cmd) and (
            canonical_cmd in _ALWAYS_ALLOWED_FOR_USERS or canonical_cmd in self.user_runnable_commands
        )


_DISABLED_POLICY = SlashAccessPolicy(
    enabled=False, admin_user_ids=frozenset(), user_allowed_commands=frozenset()
)
# Gated with nobody on the admin list: only the ``_ALWAYS_ALLOWED_FOR_USERS`` floor runs.
_FAIL_CLOSED_POLICY = SlashAccessPolicy(
    enabled=True, admin_user_ids=frozenset(), user_allowed_commands=frozenset()
)


def _coerce_list(raw: Any, normalize: Callable[[str], str] = str) -> frozenset[str]:
    """Normalize a YAML-loaded value (None, list/tuple/set, comma string, or scalar) into a
    frozenset of stripped, non-empty strings, applying ``normalize`` to each."""
    if raw is None:
        return frozenset()
    if isinstance(raw, (list, tuple, set, frozenset)):
        items: Iterable[Any] = raw
    elif isinstance(raw, str):
        items = (s for s in raw.split(",") if s.strip())
    else:
        items = (raw,)  # single scalar (int user id, etc.)
    return frozenset(s for s in (normalize(str(it).strip()) for it in items) if s)


def _coerce_id_list(raw: Any) -> frozenset[str]:
    """Normalize an admin/user id list into a frozenset of strings."""
    return _coerce_list(raw)


def _coerce_command_list(raw: Any) -> frozenset[str]:
    """Command allowlist: strip leading slashes (``/help`` or ``help``) and lowercase to match
    how ``resolve_command()`` stores names; a retired name becomes the key that replaced it."""
    def _key(s: str) -> str:
        name = s.lstrip("/").lower()
        return _RETIRED_COMMAND_KEYS.get(name.replace("_", "-"), name)
    return _coerce_list(raw, _key)


def policy_from_extra(extra: dict, scope: str) -> SlashAccessPolicy:
    """Build a policy from a platform's ``extra`` dict for one scope.

    DM scope falls back to ``group_user_allowed_commands`` ONLY for the command list, and only
    when DM didn't set its own. Admin lists are NOT cross-scope: a DM admin is not a group admin.
    """
    admin_key, cmd_key = _SCOPE_KEYS.get(scope, _SCOPE_KEYS["dm"])
    admin_ids = _coerce_id_list(extra.get(admin_key))
    cmds = _coerce_command_list(extra.get(cmd_key))
    if scope == "dm" and not cmds:
        cmds = _coerce_command_list(extra.get("group_user_allowed_commands"))
    return SlashAccessPolicy(enabled=bool(admin_ids), admin_user_ids=admin_ids, user_allowed_commands=cmds)


def policy_for_source(gateway_config: Any, source: Any) -> SlashAccessPolicy:
    """Resolve the slash-gating policy for a SessionSource.

    Disabled (allow-everything) when gateway_config/source is None, the platform has no
    PlatformConfig, or no admin list is set for the scope. Gates slash commands only, never chat.
    """
    if gateway_config is None or source is None:
        return _DISABLED_POLICY
    policy = policy_for_chat_type(_platform_extra(gateway_config, source), getattr(source, "chat_type", None))
    platform = getattr(source, "platform", None)
    if policy.enabled and str(getattr(platform, "value", platform)) in _WHATSAPP_PLATFORMS:
        return replace(policy, same_principal=_whatsapp_principal_matcher(receiving_bridge_home(source)))
    return policy


def _platform_extra(gateway_config: Any, source: Any) -> dict:
    """The ``extra`` block of *source*'s platform in *gateway_config* (``{}`` when it has none)."""
    platforms = getattr(gateway_config, "platforms", None)
    platform_config = None
    if platforms is not None:
        try:
            platform_config = platforms.get(source.platform)
        except Exception:  # health: allow BLE001 -- moved unchanged from policy_for_source: an unreadable platforms map is no platform config
            platform_config = None
    # ``extra`` from a PlatformConfig-like object, or a bare dict as some test harnesses pass.
    extra = getattr(platform_config, "extra", None)
    if not isinstance(extra, dict):
        extra = platform_config if isinstance(platform_config, dict) else {}
    return extra


_WHATSAPP_PLATFORMS = frozenset({"whatsapp", "whatsapp_cloud"})


def _whatsapp_principal_matcher(bridge_home: Optional[Path]) -> Callable[[str, frozenset[str]], bool]:
    """WhatsApp hands a group sender over as a LID (``<id>@lid``) and a DM sender as a phone JID,
    while operators list phone numbers: a LID is that admin only when the bridge that received the
    message mapped it to the listed phone. Digits alone never cross from LID to phone, since an
    unmapped LID can spell a listed number."""
    def matches(user_id: str, admin_ids: frozenset[str]) -> bool:
        sender = whatsapp_principals(user_id, bridge_home)
        return bool(sender) and any(sender & whatsapp_principals(a, bridge_home) for a in admin_ids)
    return matches


def policy_for_chat_type(extra: Any, chat_type: Any) -> SlashAccessPolicy:
    """The scope policy of one platform ``extra`` block for a chat of ``chat_type``: the single rule
    every surface uses to pick DM vs group admins (slash commands, ``/approve``, approval buttons)."""
    if not isinstance(extra, dict):
        extra = {}
    normalized = str(chat_type).strip().lower() if chat_type is not None else ""
    if normalized:
        scope = "dm" if normalized in _DM_CHAT_TYPES else "group"
        return policy_from_extra(extra, scope)
    # Blank/None chat_type is ambiguous (relay frames may send "" / null; restored rows keep a
    # stored empty value verbatim). _DM_CHAT_TYPES lists "" but a truthiness guard made it
    # unreachable: resolve to whichever scope is gated so an ambiguous source never lands in an
    # ungated allow-everything scope; keep the historical group scope on a tie.
    dm_policy = policy_from_extra(extra, "dm")
    group_policy = policy_from_extra(extra, "group")
    if dm_policy.enabled and group_policy.enabled:
        # Both scopes gated: the source could be either scope, so grant only what BOTH grant.
        # Picking one policy wholesale would let a scope-specific admin (or command list) act
        # across the scope boundary the operator drew.
        return SlashAccessPolicy(
            enabled=True,
            admin_user_ids=dm_policy.admin_user_ids & group_policy.admin_user_ids,
            user_allowed_commands=dm_policy.user_allowed_commands
            & group_policy.user_allowed_commands,
        )
    return dm_policy if dm_policy.enabled else group_policy


__all__ = ["SlashAccessPolicy", "policy_for_chat_type", "policy_for_source", "policy_from_extra"]


# What a server admin of a governed server (a user of an ``admin: true`` access group who is not one of
# the bot's owners) may run: commands whose effect stays in the caller's own session, chat or server.
# A server admin is not trusted with the host a bot shares with other servers, so everything else
# stays with the bot's owners: restart, update, ``exec`` quick commands, approval settings and
# permanent approvals, and whatever writes configuration, plugins, skills, memory or credentials of
# the host, reads other sessions or the profile's memory (``/save`` exports the system prompt), lifts
# a host limit (``/loop --forever``) or persists past the session (``/model --global``). A command
# missing here, among them every command added later and every plugin or quick command, is the
# owners' alone.
SERVER_ADMIN_COMMANDS: frozenset[str] = frozenset({
    "approve", "bg", "branch", "btw", "compress", "context", "deny", "discard", "goal", "goal-add", "moa",
    "mute", "new", "plan", "policy", "queue", "retry", "review", "start", "status", "steer", "stop", "title",
    "undo", "voice",
})


def governed_slash_policy(runner: Any, source: Any) -> Optional[SlashAccessPolicy]:
    """Slash gating for a source from a server ``gateway.access_groups`` governs: always on there,
    whatever the scope lists say. The bot's owners (:func:`gateway.access_groups.bot_owner_ids`) are
    its admins; a server admin who is no owner runs :data:`SERVER_ADMIN_COMMANDS`, everyone else only
    the always-allowed floor (the policy is the sender's: built for ``source.user_id``). ``None`` for
    an ungoverned server, and for a missing *runner* or *source* (an approval callback outside a
    turn): the scope lists decide. An error resolving the source leaves only the floor."""
    if runner is None or source is None:
        return None
    try:
        access = access_groups.source_resolution(runner, source)
        if not access.governed:
            return None
        platform = str(getattr(source.platform, "value", source.platform))
        owners = access_groups.bot_owner_ids(runner, platform)
        server_admin = str(getattr(source, "user_id", None) or "") in _server_admin_ids(
            runner, platform, getattr(source, "scope_id", None))
        commands = _server_admin_commands() if server_admin else frozenset()
    except Exception:
        logger.warning("Slash gating for %s/%s: access group resolution failed, only %s run",
                       getattr(source, "platform", None), getattr(source, "chat_id", None),
                       sorted(_ALWAYS_ALLOWED_FOR_USERS), exc_info=True)
        return _FAIL_CLOSED_POLICY
    return SlashAccessPolicy(enabled=True, admin_user_ids=owners, user_allowed_commands=commands)


def _server_admin_commands() -> frozenset[str]:
    """:data:`SERVER_ADMIN_COMMANDS` that name a core command now (or a folded form of one): a plugin
    or quick command never borrows a listed name, such as ``policy`` before the core has it."""
    from hermes_cli.commands import FOLDED_PERMISSION_FORMS, resolve_command

    return frozenset(name for name in SERVER_ADMIN_COMMANDS if name in FOLDED_PERMISSION_FORMS
                     or getattr(resolve_command(name), "name", None) == name)


def acts_on_host(runner: Any, source: Any) -> bool:
    """Whether *source*'s sender may act on the host as such, on what every session of the process
    shares: anyone outside a governed server, and there only the bot's owners."""
    policy = governed_slash_policy(runner, source)
    return policy is None or policy.is_admin(getattr(source, "user_id", None))


def host_command_refusal(runner: Any, source: Any, command: Optional[str]) -> Optional[str]:
    """The refusal of a command that acts on the host as such (a ``type: exec`` quick command) for a
    sender of a governed server who is not one of the bot's owners; ``None`` otherwise."""
    if acts_on_host(runner, source):
        return None
    from agent.i18n import t
    return t("gateway.unauthorized.admin_only", command=command, suffix="").strip()


def _server_admin_ids(runner: Any, platform: str, scope_id: Any) -> frozenset[str]:
    """The users of the governed server's admin groups (``admin: true``)."""
    policy = access_groups.server_policy(runner, platform, scope_id)
    return access_groups.admin_ids(policy) if policy is not None else frozenset()


def skill_command_refusal(runner: Any, source: Any, command: str) -> Optional[str]:
    """The reply refusing ``/<command>`` when it names a skill or a skill bundle and *source* is
    from a governed server (``gateway.access_groups``) where no unrestricted group admits it: a
    restricted group runs no skill or bundle command. ``None`` otherwise, decided before any skill
    lookup for every source of an ungoverned server. An error refuses."""
    try:
        access = access_groups.source_resolution(runner, source)
        if not access.governed or (access.admitted and access.group is not None and access.group.restricted is False):
            return None
        from agent.skill_bundles import resolve_bundle_command_key
        from agent.skill_commands import resolve_skill_command_key
        if resolve_bundle_command_key(command) is None and resolve_skill_command_key(command) is None:
            return None
    except Exception:
        logger.warning("Refusing /%s: access group resolution failed", command, exc_info=True)
    from agent.i18n import t
    return t("gateway.skills.restricted_group", command=command)


def govern_prompt_authority(authority: dict, source: Any = None) -> dict:
    """*authority* (``approval.context.prompt_authority``) for a prompt raised in a server
    ``gateway.access_groups`` governs: ``admins`` records the server's admins and the bot's owners,
    who answer in place of the platform's admin lists (``gateway.approval_actor``); a wildcard in
    ``approvers`` is dropped, so only the requester, listed approvers and those admins answer; and
    a restricted group's requester may only deny (``approvers_only``). *source*: the chat of a
    prompt raised outside a turn (a slash confirm), else the turn's. A governed server's prompt
    whose source no group runs in the turn's profile any more (paused, regrouped, refused), or whose
    sender's roles are unknown there (an internal event's turn), is approved by those admins alone.
    Every other prompt keeps *authority* as is; an error leaves only listed approvers to approve."""
    from gateway.session_context import access_source_scope, session_access_source
    listed = True
    try:
        with access_source_scope(source) if source is not None else nullcontext():
            access, bound = access_groups.current_access(), session_access_source()
        if access is None and bound is None:
            return authority
        from gateway.run import _gateway_runner_ref
        runner = _gateway_runner_ref()
        if access is None and not access_groups.source_resolution(runner, bound).governed:
            return authority
        platform, scope_id = (access.platform, access.scope_id) if access is not None else \
            (str(getattr(bound.platform, "value", bound.platform)), bound.scope_id)
        owners = access_groups.bot_owner_ids(runner, platform)
        admins = owners | _server_admin_ids(runner, platform, scope_id)
        restricted, listed = access is None or access.restricted is not False, access is not None
    except Exception:
        logger.warning("Approval prompt: access group resolution failed, only listed approvers approve it",
                       exc_info=True)
        owners, admins, restricted = frozenset(), frozenset(), True
    approvers = sorted(a for a in _coerce_id_list(authority.get("approvers")) if a != "*" and listed)
    return {**authority, "approvers": approvers, "admins": sorted(admins), "owners": sorted(owners),
            **({"approvers_only": True} if restricted else {})}


def policy_for_runner_source(runner: Any, source: Any) -> SlashAccessPolicy:
    """Slash-gating policy from the profile whose bot received ``source``.

    Under ``multiplex_profiles`` the runner's ``config`` is the launch profile's alone, so a platform
    configured only in a secondary profile had no PlatformConfig there and every caller came back
    unrestricted (#121705). Authorization follows the transport (bot-owning) profile, the owner
    ``RoutingIdentity.authorization_home`` already names; a served profile whose config is not cached
    fails closed instead of inheriting the launch profile's open policy. A governed server's access
    groups set the policy there (:func:`governed_slash_policy`).
    """
    if (governed := governed_slash_policy(runner, source)) is not None:
        return governed
    config = getattr(runner, "config", None)
    if not getattr(config, "multiplex_profiles", False) or source is None:
        return policy_for_source(config, source)
    from gateway.session_identity import identity_of

    identity = identity_of(source)
    owner = identity.transport_profile if identity is not None else getattr(source, "profile", None)
    primary = getattr(runner, "_primary_profile_name", None) or "default"
    if owner and owner != primary:
        config = (getattr(runner, "_profile_configs", None) or {}).get(owner)
        if config is None:
            return _FAIL_CLOSED_POLICY
    return policy_for_source(config, source)
