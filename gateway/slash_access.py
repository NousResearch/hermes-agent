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

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, FrozenSet, Iterable, Optional

from gateway.session_identity import receiving_bridge_home
from gateway.whatsapp_identity import whatsapp_principals

# Floor every allowed user keeps under gating; ``user_allowed_commands`` only adds to it, never
# restricts it. ``help`` and ``whoami`` let a non-admin discover what they can do. ``discard`` is
# the way out the lost-turn pause notice gives every chat user (``session_ingress.pause_notice``):
# it only acknowledges this chat's own turn lost in a restart, never replays it, and lets messages
# that were already admitted run, so it grants nothing new. Without it a gated non-admin's paused
# conversation stays stuck until an admin discards it for them.
ALWAYS_ALLOWED_FOR_USERS: tuple[str, ...] = ("help", "whoami", "discard")
_ALWAYS_ALLOWED_FOR_USERS: frozenset[str] = frozenset(ALWAYS_ALLOWED_FOR_USERS)

_DM_CHAT_TYPES = frozenset({"dm", "direct", "private", ""})

# Forms of an allowed command that also need their own ``user_allowed_commands`` key (each was its
# own command before it folded in): ``goal-add`` (/goal add|remove|subgoals), ``model-runtime``
# (/model --runtime), ``status-egress`` (the egress block of /status), ``help-pages`` (/help <page>).
# A list written before the fold still names the retired command: it grants what replaced it.
_RETIRED_COMMAND_KEYS = {"subgoal": "goal-add", "codex-runtime": "model-runtime", "egress": "status-egress",
                         "commands": "help-pages", "topup": "billing"}


def display_command(key: str) -> str:
    """``/name`` for a command, or the invocation a folded permission key admits (never the key)."""
    from hermes_cli.commands import FOLDED_PERMISSION_FORMS
    return FOLDED_PERMISSION_FORMS.get(key, f"/{key}")


def invocation_keys(canonical: str, args: str) -> tuple[str, ...]:
    """The permission keys, any one of which admits ``/<canonical> <args>``: a folded form needs its
    own key and NOT its parent command's (``goal-add`` alone runs /goal add|remove|subgoals but never
    sets or clears the goal; ``model-runtime`` alone runs /model --runtime but never switches models).
    /status also admits ``status-egress`` alone, which answers only what /egress showed. /help pages
    stay on the always-allowed /help: its handler falls back to the one-page help without
    ``help-pages``."""
    if canonical == "goal":
        from hermes_cli.goal_command import is_subgoal_form
        return ("goal-add",) if is_subgoal_form(args) else (canonical,)
    if canonical == "model":
        from hermes_cli.codex_runtime_switch import runtime_flag_args
        return ("model-runtime",) if runtime_flag_args(args) is not None else (canonical,)
    if canonical == "status":
        return ("status", "status-egress")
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
    policy = policy_for_chat_type(extra, getattr(source, "chat_type", None))
    platform = getattr(source, "platform", None)
    if policy.enabled and str(getattr(platform, "value", platform)) in _WHATSAPP_PLATFORMS:
        return replace(policy, same_principal=_whatsapp_principal_matcher(receiving_bridge_home(source)))
    return policy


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


__all__ = ["ALWAYS_ALLOWED_FOR_USERS", "SlashAccessPolicy", "policy_for_chat_type", "policy_for_source",
           "policy_from_extra"]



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
    from gateway.session_identity import identity_of

    identity = identity_of(source)
    owner = identity.transport_profile if identity is not None else getattr(source, "profile", None)
    primary = getattr(runner, "_primary_profile_name", None) or "default"
    if owner and owner != primary:
        config = (getattr(runner, "_profile_configs", None) or {}).get(owner)
        if config is None:
            return _FAIL_CLOSED_POLICY
    return policy_for_source(config, source)
