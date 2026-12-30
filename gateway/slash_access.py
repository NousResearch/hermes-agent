"""Per-platform slash command access control.

A second axis beside ``allow_from``: of the users allowed to talk to the gateway, which may run
which slash commands. Two lists per scope (DM vs group, mirroring ``allow_from`` /
``group_allow_from``): ``allow_admin_from`` (user IDs that get every registered command, built-in
and plugin) and ``user_allowed_commands`` (names non-admins may run; empty/unset -> only the
``_ALWAYS_ALLOWED_FOR_USERS`` floor). No ``allow_admin_from`` for a scope (or a key with no
value) => gating disabled there, so existing installs are unaffected until an operator sets a list;
an empty list => gated with nobody as admin. Applied at the dispatch site in ``gateway/run.py`` via
the live registry; never affects plain chat.

A sender known to be a bot (``SessionSource.is_bot``) is gated in every scope, with or without an
admin list: it runs only what ``allow_admin_from`` or ``user_allowed_commands`` permits. Skill and bundle
commands are the exception: without an admin list a bot runs them like everyone else (``bots_only``).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, FrozenSet, Iterable, Optional

from agent.i18n import t
from gateway.session_identity import BROADCAST_DM_PLATFORMS, identity_of, receiving_bridge_home
from gateway.whatsapp_identity import whatsapp_principals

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
    ``help-pages``. ``/memory approval on|off`` and ``/skills approval on|off`` write the profile's
    config (``mode`` is an alias), so allowing the review commands does not allow them; the entries
    ``memory approval`` and ``skills approval`` do. Without a value they only show the setting, so
    either entry admits them."""
    if canonical == "goal":
        from hermes_cli.goal_command import is_subgoal_form
        return ("goal-add",) if is_subgoal_form(args) else (canonical,)
    if canonical == "model":
        from hermes_cli.codex_runtime_switch import runtime_flag_args
        return ("model-runtime",) if runtime_flag_args(args) is not None else (canonical,)
    if canonical == "status":
        return ("status", "status-egress")
    if canonical in {"memory", "skills"}:
        words = args.split()
        if words and words[0].lower() in {"approval", "mode"}:
            return (f"{canonical} approval",) if len(words) > 1 else (canonical, f"{canonical} approval")
        return (canonical,)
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
    # The command list as the operator wrote it, no retired name replaced by its permission key. Skill and
    # bundle names are matched against this one: a skill may carry a key's name (``goal-add``).
    listed_names: frozenset[str] = frozenset()
    # Enabled only because the sender is a bot: no admin list restricts the scope. Skills stay open there.
    bots_only: bool = False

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


def admin_only_reply(policy: SlashAccessPolicy, command: str) -> str:
    """The refusal of ``/<command>`` to a non-admin, with what they may run instead."""
    allowed_preview = sorted(policy.user_runnable_commands)
    if allowed_preview:
        suffix = (
            t("gateway.unauthorized.admin_only_can_run") + ", ".join(map(display_command, allowed_preview[:12]))
            + ("…" if len(allowed_preview) > 12 else "") + t("gateway.unauthorized.admin_only_whoami_hint")
        )
    else:
        suffix = t("gateway.unauthorized.admin_only_none")
    return t("gateway.unauthorized.admin_only", command=command, suffix=suffix)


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


def _coerce_name_list(raw: Any) -> frozenset[str]:
    """The same list's names as written: no slash, lowercase, ``_`` spelled ``-`` (Telegram shows ``_``)."""
    return _coerce_list(raw, lambda s: s.lstrip("/").lower().replace("_", "-"))


def policy_from_extra(extra: dict, scope: str, *, is_bot: bool = False) -> SlashAccessPolicy:
    """Build a policy from a platform's ``extra`` dict for one scope.

    DM scope falls back to ``group_user_allowed_commands`` ONLY for the command list, and only
    when DM didn't set its own. Admin lists are NOT cross-scope: a DM admin is not a group admin.
    A bot (*is_bot*) is gated even without an admin list, and for it an empty DM list is set: it
    permits nothing. People keep the group list there, as they always have.
    """
    admin_key, cmd_key = _SCOPE_KEYS.get(scope, _SCOPE_KEYS["dm"])
    admin_ids = _coerce_id_list(extra.get(admin_key))
    raw_cmds = extra.get(cmd_key)
    if scope == "dm" and not _coerce_command_list(raw_cmds) and not (is_bot and raw_cmds is not None):
        raw_cmds = extra.get("group_user_allowed_commands")
    # A list that names nobody still restricts the scope: "no admins" must not read as "no restriction".
    has_admin_list = bool(admin_ids) or isinstance(extra.get(admin_key), list)
    return SlashAccessPolicy(
        enabled=is_bot or has_admin_list, admin_user_ids=admin_ids,
        user_allowed_commands=_coerce_command_list(raw_cmds), listed_names=_coerce_name_list(raw_cmds),
        bots_only=is_bot and not has_admin_list)


def policy_for_source(gateway_config: Any, source: Any) -> SlashAccessPolicy:
    """Resolve the slash-gating policy for a SessionSource.

    Disabled (allow-everything) when gateway_config/source is None, or when the platform has no
    PlatformConfig or no admin list is set for the scope and the sender is not a bot. Gates slash
    commands only, never chat.
    """
    if gateway_config is None or source is None:
        return _DISABLED_POLICY
    platforms = getattr(gateway_config, "platforms", None)
    platform_config = None
    if platforms is not None:
        try:
            platform_config = platforms.get(source.platform)
        except Exception:
            platform_config = None
    # ``extra`` from a PlatformConfig-like object, or a bare dict as some test harnesses pass.
    extra = getattr(platform_config, "extra", None)
    if not isinstance(extra, dict):
        extra = platform_config if isinstance(platform_config, dict) else {}
    policy = policy_for_chat_type(extra, getattr(source, "chat_type", None), is_bot=is_peer_bot(source))
    platform = getattr(source, "platform", None)
    if policy.enabled and str(getattr(platform, "value", platform)) in _WHATSAPP_PLATFORMS:
        return replace(policy, same_principal=_whatsapp_principal_matcher(receiving_bridge_home(source)))
    return policy


# Telegram sends a person who posts anonymously (as the group) or as a channel under these two stand-in
# accounts, flagged as bots. No other bot can post through them.
_TELEGRAM_PERSON_STAND_INS = frozenset({"1087968824", "136817688"})  # GroupAnonymousBot, Channel_Bot


def is_peer_bot(source: Any) -> bool:
    """Whether slash access treats the sender as a bot: flagged as one, and not a person's stand-in."""
    if getattr(source, "is_bot", False) is not True:
        return False
    platform = getattr(source, "platform", None)
    return not (str(getattr(platform, "value", platform)) == "telegram"
                and str(getattr(source, "user_id", None)) in _TELEGRAM_PERSON_STAND_INS)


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


def policy_for_chat_type(extra: Any, chat_type: Any, *, is_bot: bool = False) -> SlashAccessPolicy:
    """The scope policy of one platform ``extra`` block for a chat of ``chat_type``: the single rule
    every surface uses to pick DM vs group admins (slash commands, ``/approve``, approval buttons).
    For a bot (*is_bot*) both scopes are gated even without an admin list."""
    if not isinstance(extra, dict):
        extra = {}
    normalized = str(chat_type).strip().lower() if chat_type is not None else ""
    if normalized:
        scope = "dm" if normalized in _DM_CHAT_TYPES else "group"
        return policy_from_extra(extra, scope, is_bot=is_bot)
    # Blank/None chat_type is ambiguous (relay frames may send "" / null; restored rows keep a
    # stored empty value verbatim). _DM_CHAT_TYPES lists "" but a truthiness guard made it
    # unreachable: resolve to whichever scope is gated so an ambiguous source never lands in an
    # ungated allow-everything scope; keep the historical group scope on a tie.
    dm_policy = policy_from_extra(extra, "dm", is_bot=is_bot)
    group_policy = policy_from_extra(extra, "group", is_bot=is_bot)
    if dm_policy.enabled and group_policy.enabled:
        # Both scopes gated: the source could be either scope, so grant only what BOTH grant.
        # Picking one policy wholesale would let a scope-specific admin (or command list) act
        # across the scope boundary the operator drew.
        return SlashAccessPolicy(
            enabled=True,
            admin_user_ids=dm_policy.admin_user_ids & group_policy.admin_user_ids,
            user_allowed_commands=dm_policy.user_allowed_commands
            & group_policy.user_allowed_commands,
            listed_names=dm_policy.listed_names & group_policy.listed_names,
            bots_only=dm_policy.bots_only and group_policy.bots_only,
        )
    return dm_policy if dm_policy.enabled else group_policy


__all__ = ["SlashAccessPolicy", "is_private_chat", "policy_for_chat_type", "policy_for_source", "policy_from_extra"]


def is_private_chat(source: Any) -> bool:
    """True when a reply to ``source`` reaches one person only: a direct chat with a chat id on a
    platform whose "dm" really is one-to-one. A Slack group DM keys "dm" but is ``shared_session``."""
    platform = str(getattr(getattr(source, "platform", None), "value", getattr(source, "platform", None))).lower()
    return (getattr(source, "chat_type", None) in {"dm", "private"} and bool(getattr(source, "chat_id", None))
            and getattr(source, "shared_session", False) is not True
            and platform not in BROADCAST_DM_PLATFORMS)


def may_claim_home_notices(runner: Any, source: Any) -> bool:
    """A private recipient explicitly trusted to administer the home that queued the notice."""
    from gateway.bot_peer_notices import automatic_notices_allowed

    if not is_private_chat(source) or not automatic_notices_allowed(source):
        return False
    identity = identity_of(source)
    if identity is None and getattr(getattr(runner, "config", None), "multiplex_profiles", False):
        return False
    if identity and (identity.transport_inferred or identity.authorization_home != identity.runtime_home):
        return False
    policy = policy_for_runner_source(runner, source)
    # With gating disabled is_admin() admits everyone; that's not proof of ownership.
    return policy.enabled and policy.is_admin(getattr(source, "user_id", None))


def primary_profile(runner: Any) -> str:
    return getattr(runner, "_primary_profile_name", None) or "default"


def authorizing_profile(runner: Any, source: Any) -> str:
    """The profile whose config decides ``source``'s admins under ``multiplex_profiles``: the receiving
    bot's. What an admin check opens must be scoped to this profile, not to the one running the turn."""
    identity = identity_of(source)
    owner = identity.transport_profile if identity is not None else getattr(source, "profile", None)
    return owner or primary_profile(runner)


def policy_for_runner_source(runner: Any, source: Any) -> SlashAccessPolicy:
    """Slash-gating policy from the profile whose bot received ``source``.

    Under ``multiplex_profiles`` the runner's ``config`` is the launch profile's alone, so a platform
    configured only in a secondary profile had no PlatformConfig there and every caller came back
    unrestricted (#121705). Authorization follows the transport (bot-owning) profile, the owner
    ``RoutingIdentity.authorization_home`` already names; a served profile whose config is not cached
    fails closed instead of inheriting the launch profile's open policy.
    """
    config = getattr(runner, "config", None)
    if not getattr(config, "multiplex_profiles", False) or source is None:
        return policy_for_source(config, source)
    owner = authorizing_profile(runner, source)
    if owner != primary_profile(runner):
        config = (getattr(runner, "_profile_configs", None) or {}).get(owner)
        if config is None:
            return _FAIL_CLOSED_POLICY
    return policy_for_source(config, source)
