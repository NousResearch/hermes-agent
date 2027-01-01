"""RBAC toolset policy core for the top-level ``toolset_rbac`` config block.

Stage 1 / step A: the policy model only. Nothing here is wired into the turn,
agent-factory or cron paths yet; those seams call these functions in step B.

Design: ``dispatches/berichte/seniorfullstack_rbac_design_fall2_final_20261229.md``
(§1 schema/validation, §2 subject formats, §3 owner definition), requirements
1-24 of ``rbac_requirements_fall2_20261229.md``.

Contract:
* no ``toolset_rbac`` key -> :func:`load_toolset_policy` returns ``None``: gating
  is off and every check below passes, exactly like before RBAC.
* key present but empty or invalid -> an active deny policy (``invalid=True``,
  empty roles/subjects) plus exactly one WARNING. A present block is never
  read as "switched off".
* stdlib only, no import-time side effects. Log lines carry a hashed subject
  id only (gateway rule: no user content at INFO+).
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
import hashlib
import json
import logging
import re
from types import MappingProxyType
from typing import Any, Iterable, Mapping, Optional

logger = logging.getLogger(__name__)

__all__ = [
    "NON_OWNER_ALLOWED_TOOLSETS",
    "NON_OWNER_POSITIVE_TOOLSETS",
    "OS_EQUAL_TOOLSETS",
    "OWNER_REFUSAL_MARKER",
    "PROFILE_WRITE_TOOLSETS",
    "PROFILE_WRITE_TOOL_NAMES",
    "AccessSubject",
    "OwnerRequired",
    "ToolsetPolicy",
    "actor_subject_from_request",
    "apply_role",
    "bind_source_agent_rbac",
    "classify_ticket_subject",
    "cron_actor_from_context",
    "cron_actor_scope",
    "cron_actor_stamp",
    "cron_creation_origin",
    "cron_creator_subject",
    "cron_modifier_subject",
    "cron_role_cap",
    "cron_write_allowed",
    "current_os_subject_id",
    "current_subject",
    "dashboard_forward_actor",
    "dashboard_login_proof",
    "deny_policy",
    "explicit_role_entry",
    "forward_actor_subject",
    "forward_login_scope",
    "is_owner",
    "is_owner_refusal",
    "load_policy_from_config",
    "load_toolset_policy",
    "local_surface_entry",
    "local_surface_permits",
    "local_surface_policy",
    "local_surface_subject",
    "local_surface_toolsets",
    "login_subject_from_forward",
    "owner_only_http_detail",
    "peer_actor_subject",
    "permits",
    "permits_profile_write",
    "profile_write_refusal",
    "require_owner",
    "requires_owner_write",
    "role_key",
    "subject_format",
    "subject_from_origin",
    "subject_from_record",
    "ticket_access_subject",
    "validate_subject_id",
]

# A control-socket owner gate refuses a forwarded verb with this error text
# (``OwnerRequired: owner-only action``); HTTP routers map it to 403.
OWNER_REFUSAL_MARKER = "OwnerRequired: owner-only action"

# --- subject surfaces (design §2, requirement 22) ---------------------------------
LOGIN_SURFACES = frozenset({"tui", "desktop", "web"})  # dashboard login: auth:v1:[...]
OS_SURFACES = frozenset({"acp", "local"})  # local:<os-subject>
MESSAGING_SURFACES = frozenset({
    "telegram", "discord", "slack", "whatsapp", "whatsapp_cloud", "signal", "email",
    "mattermost", "matrix", "sms", "bluebubbles", "webhook", "msgraph_webhook", "relay",
})
CLOSED_SURFACES = frozenset({"api_server", "hosted_room"})  # stage 1: no subject at all
NON_SUBJECT_SURFACES = frozenset({"cron", "subagent", "cli", "batch", "kanban"})
NO_DEFAULT_ROLE_SURFACES = frozenset({"local"})  # only by explicit subjects.local entry

AUTH_SUBJECT_PREFIX = "auth:v1:"
LOCAL_SUBJECT_PREFIX = "local:"

# --- roles and toolsets (design §1, requirements 14/19/20) ------------------------
WILDCARD = "*"
OWNER_ROLE_NAMES = frozenset({"owner", "*"})
NON_OWNER_POSITIVE_TOOLSETS = frozenset({"web", "vision", "todo", "clarify", "tts", "image_gen"})
PROFILE_WRITE_TOOLSETS = frozenset({"memory", "skills"})  # readable, writing is owner-only
NON_OWNER_ALLOWED_TOOLSETS = NON_OWNER_POSITIVE_TOOLSETS | PROFILE_WRITE_TOOLSETS
OS_EQUAL_TOOLSETS = frozenset({"terminal", "file", "code_execution"})

# Canonical names of the static toolsets in ``tools/toolsets.py::TOOLSETS`` (plus the
# retired core bundles). Step B should pass ``tools.toolsets.get_toolset_names()``
# through ``known_toolsets`` so plugin toolsets resolve without touching this list.
BUILTIN_TOOLSET_NAMES = frozenset({
    "web", "search", "x_search", "vision", "video", "image_gen", "video_gen",
    "computer_use", "terminal", "skills", "browser", "cronjob", "file", "tts", "todo",
    "memory", "context_engine", "session_search", "connections", "project", "bot_room",
    "desktop_ui", "onboarding", "catalog", "clarify", "code_execution", "delegation",
    "kanban", "discord", "discord_admin", "debugging", "safe", "coding", "hermes-acp",
    "hermes-api-server", "hermes-cli", "hermes-cron", "hermes-telegram", "hermes-discord",
    "hermes-whatsapp", "hermes-slack", "hermes-signal", "hermes-bluebubbles",
    "hermes-email", "hermes-mattermost", "hermes-matrix", "hermes-sms", "hermes-webhook",
    "hermes-gateway",
})

_BLOCK_KEYS = frozenset({"toolset_roles", "subjects", "default_role"})
_ROLE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
_MCP_TOOLSET_RE = re.compile(r"^mcp-[A-Za-z0-9][A-Za-z0-9_.-]*$")


@dataclass(frozen=True)
class AccessSubject:
    """One identity, built once per ingress seam (design §2)."""

    surface: str
    subject_id: str
    verified: bool = False
    provenance: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.surface, str) or not isinstance(self.subject_id, str):
            raise TypeError("AccessSubject surface and subject_id must be strings")
        if not isinstance(self.verified, bool):
            raise TypeError("AccessSubject verified must be a bool")
        if not isinstance(self.provenance, str):
            raise TypeError("AccessSubject provenance must be a string")


@dataclass(frozen=True)
class ToolsetPolicy:
    """Parsed ``toolset_rbac`` block. ``invalid`` marks a present-but-rejected block."""

    roles: Mapping[str, frozenset] = field(default_factory=lambda: MappingProxyType({}))
    subjects: Mapping[str, Mapping[str, str]] = field(default_factory=lambda: MappingProxyType({}))
    default_role: Optional[str] = None
    invalid: bool = False

    def __post_init__(self) -> None:
        roles = MappingProxyType({str(name): frozenset(tools) for name, tools in dict(self.roles).items()})
        subjects = MappingProxyType({
            str(surface): MappingProxyType(dict(entries))
            for surface, entries in dict(self.subjects).items()
        })
        object.__setattr__(self, "roles", roles)
        object.__setattr__(self, "subjects", subjects)


class OwnerRequired(PermissionError):
    """Raised by :func:`require_owner` for an owner-only action."""


# --- subject id formats (design §2) ------------------------------------------------

def subject_format(surface: str) -> Optional[str]:
    """Canonical id format of a ``subjects.<surface>`` key, or None when it has none."""
    if not isinstance(surface, str) or surface in CLOSED_SURFACES or surface in NON_SUBJECT_SURFACES:
        return None
    if surface in LOGIN_SURFACES:
        return "auth:v1:[provider,issuer,user]"
    if surface in OS_SURFACES:
        return "local:<os-subject>"
    return "<adapter-canonical-user-id>"


def validate_subject_id(surface: str, subject_id: Any) -> bool:
    """True when *subject_id* is in the canonical format of *surface* (any other surface counts as messaging)."""
    if not isinstance(subject_id, str) or not subject_id:
        return False
    if surface in CLOSED_SURFACES or surface in NON_SUBJECT_SURFACES:
        return False
    if surface in LOGIN_SURFACES:
        return _valid_auth_subject(subject_id)
    if surface in OS_SURFACES:
        return _valid_os_subject(subject_id)
    return _valid_adapter_id(subject_id)


def _printable_token(text: str) -> bool:
    return bool(text) and all(ch.isprintable() and not ch.isspace() for ch in text)


def _valid_auth_subject(value: str) -> bool:
    """``auth:v1:[provider,issuer,user]`` in the exact form session_identity mints."""
    if not value.startswith(AUTH_SUBJECT_PREFIX):
        return False
    try:
        parts = json.loads(value[len(AUTH_SUBJECT_PREFIX):])
    except ValueError:
        return False
    if not (isinstance(parts, list) and len(parts) == 3 and all(isinstance(p, str) for p in parts)):
        return False
    if not parts[0] or not parts[2]:
        return False
    return value == AUTH_SUBJECT_PREFIX + json.dumps(parts, separators=(",", ":"), ensure_ascii=True)


def _valid_os_subject(value: str) -> bool:
    if not value.startswith(LOCAL_SUBJECT_PREFIX):
        return False
    rest = value[len(LOCAL_SUBJECT_PREFIX):]
    return _printable_token(rest) and ":" not in rest


def _valid_adapter_id(value: str) -> bool:
    if value.startswith(AUTH_SUBJECT_PREFIX) or value.startswith(LOCAL_SUBJECT_PREFIX):
        return False
    return _printable_token(value)


# --- config parsing (design §1) ----------------------------------------------------

def _log_id(value: Optional[str]) -> str:
    if not value:
        return "-"
    return hashlib.sha256(value.encode("utf-8", "replace")).hexdigest()[:12]


def _warn_deny(reason: str, surface: str, subject_id: Optional[str] = None) -> None:
    logger.warning("toolset_rbac deny: %s (surface=%s subject=%s)", reason, surface or "-", _log_id(subject_id))


def _deny_warn(policy: ToolsetPolicy, reason: str, surface: str, subject_id: Optional[str] = None) -> None:
    """One WARN per cause (I1): a rejected block already warned at load, so no extra deny WARN."""
    if not policy.invalid:
        _warn_deny(reason, surface, subject_id)


def current_os_subject_id() -> str:
    """``local:<os-subject>`` of the running process user (design §2); never a role by itself."""
    import getpass
    import os
    candidates = [os.environ.get(var, "") for var in ("USERNAME", "USER", "LOGNAME")]
    try:
        candidates.append(getpass.getuser())
    except Exception:
        pass
    try:
        candidates.append(os.getlogin())
    except Exception:
        pass
    user = ""
    for candidate in candidates:
        cleaned = "".join(ch for ch in str(candidate or "") if ch.isprintable() and not ch.isspace() and ch != ":")
        if cleaned:
            user = cleaned
            break
    return f"local:{user}" if user else "local:"


def load_policy_from_config(config: Any) -> Optional[ToolsetPolicy]:
    """``load_toolset_policy`` with the live toolset registry and platform list as known names.

    Plugin toolsets come from ``tools.toolsets.get_toolset_names()`` and plugin platforms
    from the ``Platform`` enum, so a valid plugin name is not rejected as unknown.
    """
    try:
        from tools.toolsets import get_toolset_names
        known = get_toolset_names()
    except Exception:
        known = ()
    try:
        from gateway.config import Platform
        surfaces = [p.value for p in Platform]
    except Exception:
        surfaces = ()
    return load_toolset_policy(config, known_toolsets=known, extra_surfaces=surfaces)


def _warn_rejected(reasons: list) -> None:
    head = "; ".join(reasons[:3])
    more = f" (+{len(reasons) - 3} more)" if len(reasons) > 3 else ""
    logger.warning("toolset_rbac rejected, gating stays active with deny: %s%s", head, more)


def _deny_policy() -> ToolsetPolicy:
    return ToolsetPolicy(invalid=True)


def deny_policy() -> ToolsetPolicy:
    """Fail-closed policy used when an active ``toolset_rbac`` block cannot be loaded/parsed."""
    return _deny_policy()


def load_toolset_policy(config: Any, *, known_toolsets: Optional[Iterable[str]] = None,
                        extra_surfaces: Optional[Iterable[str]] = None) -> Optional[ToolsetPolicy]:
    """Parse the top-level ``toolset_rbac`` block: None = no gating, invalid = deny all."""
    if not isinstance(config, Mapping) or "toolset_rbac" not in config:
        return None
    block = config["toolset_rbac"]
    if not isinstance(block, Mapping) or not block:
        _warn_rejected(["toolset_rbac must be a non-empty mapping"])
        return _deny_policy()
    known = BUILTIN_TOOLSET_NAMES | frozenset(known_toolsets or ())
    surfaces = MESSAGING_SURFACES | frozenset(extra_surfaces or ())
    reasons: list = []
    unknown_keys = sorted(str(key) for key in set(block) - _BLOCK_KEYS)
    if unknown_keys:
        reasons.append(f"unknown block key(s): {', '.join(unknown_keys)}")
    roles, role_reasons = _parse_roles(block.get("toolset_roles"), known)
    reasons += role_reasons
    subjects, subject_reasons = _parse_subjects(block.get("subjects"), roles, surfaces)
    reasons += subject_reasons
    default_role, default_reasons = _parse_default_role(block.get("default_role"), roles)
    reasons += default_reasons
    reasons += _non_owner_reasons(subjects, roles, default_role)
    if reasons:
        _warn_rejected(reasons)
        return _deny_policy()
    return ToolsetPolicy(roles=roles, subjects=subjects, default_role=default_role)


def _valid_role_name(name: Any) -> bool:
    return isinstance(name, str) and (name == WILDCARD or bool(_ROLE_NAME_RE.match(name)))


def _valid_toolset_name(name: Any, known: frozenset) -> bool:
    if not isinstance(name, str) or not name:
        return False
    return name == WILDCARD or name in known or bool(_MCP_TOOLSET_RE.match(name))


def _parse_roles(raw: Any, known: frozenset) -> tuple:
    if raw is None:
        return {}, ["toolset_roles is missing"]
    if not isinstance(raw, Mapping) or not raw:
        return {}, ["toolset_roles must be a non-empty mapping"]
    roles, reasons = {}, []
    for name, entries in raw.items():
        if not _valid_role_name(name):
            reasons.append(f"toolset_roles[{name!r}]: invalid role name")
            continue
        if not isinstance(entries, (list, tuple)) or not entries:
            reasons.append(f"toolset_roles.{name}: must be a non-empty list of toolset names")
            continue
        bad = [entry for entry in entries if not _valid_toolset_name(entry, known)]
        if bad:
            reasons.append(f"toolset_roles.{name}: unknown or invalid toolset name(s) {bad!r}")
            continue
        roles[name] = frozenset(entries)
    return roles, reasons


def _surface_rejection(surface: Any, messaging: frozenset) -> Optional[str]:
    if not isinstance(surface, str) or not surface:
        return "surface must be a non-empty string"
    if surface in CLOSED_SURFACES:
        return f"surface {surface!r} is closed in stage 1 (no subject)"
    if surface in NON_SUBJECT_SURFACES:
        return f"surface {surface!r} has no own subject keys"
    if surface in LOGIN_SURFACES or surface in OS_SURFACES or surface in messaging:
        return None
    return f"unknown surface {surface!r}"


def _parse_subjects(raw: Any, roles: Mapping, messaging: frozenset) -> tuple:
    if raw is None:
        return {}, []
    if not isinstance(raw, Mapping):
        return {}, ["subjects must be a mapping of surface to subject entries"]
    subjects, reasons = {}, []
    for surface, entries in raw.items():
        rejection = _surface_rejection(surface, messaging)
        if rejection is not None:
            reasons.append(f"subjects: {rejection}")
            continue
        if not isinstance(entries, Mapping):
            reasons.append(f"subjects.{surface}: must be a mapping of subject id to role")
            continue
        parsed = {}
        for subject_id, role in entries.items():
            if not validate_subject_id(surface, subject_id):
                reasons.append(
                    f"subjects.{surface}[{_log_id(subject_id if isinstance(subject_id, str) else '')}]: "
                    f"not in canonical format {subject_format(surface)}"
                )
                continue
            if not isinstance(role, str) or role not in roles:
                reasons.append(f"subjects.{surface}[{_log_id(subject_id)}]: unknown role")
                continue
            parsed[subject_id] = role
        subjects[surface] = parsed
    return subjects, reasons


def _role_is_owner(role: str, toolsets) -> bool:
    return role in OWNER_ROLE_NAMES or WILDCARD in toolsets


def _parse_default_role(raw: Any, roles: Mapping) -> tuple:
    if raw is None:
        return None, []
    if not isinstance(raw, str) or raw not in roles:
        return None, ["default_role must name a role defined in toolset_roles"]
    if _role_is_owner(raw, roles[raw]):
        return None, ["default_role must not grant owner or a wildcard role"]
    return raw, []


def _non_owner_reasons(subjects: Mapping, roles: Mapping, default_role: Optional[str]) -> list:
    reasons = []
    if default_role is not None:
        reasons += _non_owner_role_reasons(default_role, roles, "default_role")
    for surface, entries in subjects.items():
        for subject_id, role in entries.items():
            where = f"subjects.{surface}[{_log_id(subject_id)}]"
            reasons += _non_owner_role_reasons(role, roles, where)
    return reasons


def _non_owner_role_reasons(role: str, roles: Mapping, where: str) -> list:
    toolsets = roles.get(role)
    if toolsets is None or _role_is_owner(role, toolsets):
        return []
    forbidden = sorted(t for t in toolsets if t not in NON_OWNER_ALLOWED_TOOLSETS)
    if not forbidden:
        return []
    kind = "OS-equal " if any(t in OS_EQUAL_TOOLSETS for t in forbidden) else ""
    return [f"{where}: role {role!r} grants {kind}non-owner-forbidden toolset(s) {', '.join(forbidden)}"]


# --- checks (design §3, §4 P1/P2) ---------------------------------------------------

def _verified(subject: Any) -> bool:
    return (isinstance(subject, AccessSubject) and subject.verified is True
            and bool(subject.subject_id) and bool(subject.surface))


def _role_of(policy: ToolsetPolicy, subject: AccessSubject, surface: str):
    """(role name, toolsets) for a verified identity under an active policy, else None."""
    entries = policy.subjects.get(surface) or {}
    role = entries.get(subject.subject_id)
    if role is None:
        if surface in NO_DEFAULT_ROLE_SURFACES:
            return None
        role = policy.default_role
    if role is None:
        return None
    toolsets = policy.roles.get(role)
    return None if toolsets is None else (role, toolsets)


def is_owner(policy: Optional[ToolsetPolicy], subject: Any) -> bool:
    """Owner definition (requirement 14): verified + explicit entry + owner/wildcard role.

    Without an active policy (``None``) gating is off and the answer is True so
    owner-only call sites keep today's behaviour; ``default_role`` never counts.
    """
    if policy is None:
        return True
    if not _verified(subject):
        _deny_warn(policy, "subject missing or not verified", getattr(subject, "surface", ""))
        return False
    entries = policy.subjects.get(subject.surface) or {}
    role = entries.get(subject.subject_id)
    if role is None:
        _deny_warn(policy, "no explicit subject entry", subject.surface, subject.subject_id)
        return False
    toolsets = policy.roles.get(role)
    if toolsets is None or not _role_is_owner(role, toolsets):
        _deny_warn(policy, "role is not owner", subject.surface, subject.subject_id)
        return False
    return True


def _intersect(base: list, allowed: Optional[frozenset]) -> list:
    if allowed is None:
        return list(dict.fromkeys(base))
    return list(dict.fromkeys(tool for tool in base if tool in allowed))


def _allowed_for_role(role: str, toolsets) -> Optional[frozenset]:
    """Toolset cap of a role: None = wildcard (owner only), else the non-owner cap applies."""
    if _role_is_owner(role, toolsets):
        return None if WILDCARD in toolsets else toolsets
    return frozenset(t for t in toolsets if t in NON_OWNER_ALLOWED_TOOLSETS)


def apply_role(policy: Optional[ToolsetPolicy], subject: Any, surface: Optional[str],
               base_toolsets: Iterable[str]) -> list:
    """P1: the role-filtered toolset list for one session; a role never widens *base*."""
    base = list(base_toolsets or ())
    if policy is None:
        return base
    lookup_surface = surface or getattr(subject, "surface", "")
    if not _verified(subject):
        _deny_warn(policy, "subject missing or not verified", str(lookup_surface or ""))
        return []
    resolved = _role_of(policy, subject, str(lookup_surface))
    if resolved is None:
        _deny_warn(policy, "no role for subject", str(lookup_surface), subject.subject_id)
        return []
    role, toolsets = resolved
    return _intersect(base, _allowed_for_role(role, toolsets))


def permits(policy: Optional[ToolsetPolicy], subject: Any, toolset: str,
            *, surface: Optional[str] = None) -> bool:
    """P2: may this identity use this toolset? Unresolvable toolset or role -> deny."""
    if policy is None:
        return True
    lookup_surface = surface or getattr(subject, "surface", "")
    if not isinstance(toolset, str) or not toolset:
        return False
    if not _verified(subject):
        _deny_warn(policy, "subject missing or not verified", str(lookup_surface or ""))
        return False
    resolved = _role_of(policy, subject, str(lookup_surface))
    if resolved is None:
        _deny_warn(policy, "no role for subject", str(lookup_surface), subject.subject_id)
        return False
    role, toolsets = resolved
    if _role_is_owner(role, toolsets):
        return WILDCARD in toolsets or toolset in toolsets
    return toolset in NON_OWNER_ALLOWED_TOOLSETS and toolset in toolsets


def role_key(policy: Optional[ToolsetPolicy], subject: Any, surface: Optional[str] = None) -> str:
    """Agent-cache pin key (design §4): '' without gating, else the resolved role name.

    A role change must rebuild the cached agent, the same role must hit the cache; a
    missing/unverified subject pins its own key so it never collides with a role.
    """
    if policy is None:
        return ""
    lookup_surface = str(surface or getattr(subject, "surface", "") or "")
    if not _verified(subject):
        return f"unverified:{lookup_surface}"
    resolved = _role_of(policy, subject, lookup_surface)
    if resolved is None:
        return "deny"
    return f"role:{resolved[0]}"


def require_owner(policy: Optional[ToolsetPolicy], subject: Any) -> None:
    """Raise :class:`OwnerRequired` unless :func:`is_owner` holds (one WARN on refusal)."""
    if not is_owner(policy, subject):
        raise OwnerRequired("owner-only action")


def requires_owner_write(toolset: Any) -> bool:
    """True for surfaces that write profile-wide state (memory tool, skills, curator)."""
    return toolset in PROFILE_WRITE_TOOLSETS


def permits_profile_write(policy: Optional[ToolsetPolicy], subject: Any) -> bool:
    """Requirement 18: profile-wide writes are owner-only, independent of role permits()."""
    return is_owner(policy, subject)


# --- profile-wide write tools (requirement 18) -------------------------------------
# Tools that write profile-wide state (MEMORY.md/USER.md, skill_manage). The read-only
# skills tools (skill_view/skills_list) stay permitted for non-owners.
PROFILE_WRITE_TOOL_NAMES = frozenset({"memory", "skill_manage"})


def profile_write_refusal(policy: Optional[ToolsetPolicy], subject: Any, tool_name: str) -> Optional[str]:
    """Tool-error text when *tool_name* writes profile-wide state without an owner subject."""
    if policy is None or tool_name not in PROFILE_WRITE_TOOL_NAMES:
        return None
    if is_owner(policy, subject):
        return None
    _warn_deny(
        f"profile-wide write denied for tool {tool_name}",
        getattr(subject, "surface", "") or "",
        getattr(subject, "subject_id", None),
    )
    return f"Tool '{tool_name}' writes profile-wide state and is restricted to the owner."


# --- cron subject helpers (design §10/§14, requirements 10, 23) --------------------

def subject_from_record(data: Any) -> Optional[AccessSubject]:
    """Rebuild a verified AccessSubject from a stored ``last_modified_by`` dict."""
    if not isinstance(data, Mapping):
        return None
    try:
        subject = AccessSubject(
            str(data.get("surface") or ""),
            str(data.get("subject_id") or ""),
            data.get("verified") is True,
            str(data.get("provenance") or ""),
        )
    except TypeError:
        return None
    return subject if _verified(subject) else None


def subject_from_origin(origin_platform: Any, origin_user_id: Any) -> Optional[AccessSubject]:
    """Verified creator subject from a job's stored origin (canonical id format required)."""
    platform = str(origin_platform or "")
    user_id = str(origin_user_id or "")
    if not platform or not user_id or platform in CLOSED_SURFACES or platform in NON_SUBJECT_SURFACES:
        return None
    if not validate_subject_id(platform, user_id):
        return None
    return AccessSubject(platform, user_id, True, "cron-origin")


def _origin_parts(job: Any) -> tuple:
    if not isinstance(job, Mapping):
        return "", ""
    origin = job.get("origin") if isinstance(job.get("origin"), Mapping) else {}
    platform = job.get("origin_platform") or origin.get("platform") or ""
    return platform, origin.get("user_id") or ""


def cron_creator_subject(job: Any) -> Optional[AccessSubject]:
    """Verified creator of a cron job from its stored origin; None when missing/unverifiable."""
    return subject_from_origin(*_origin_parts(job))


def cron_modifier_subject(job: Any) -> Optional[AccessSubject]:
    """Verified last modifier of a cron job (Req 10c); None when missing/unverified."""
    if not isinstance(job, Mapping):
        return None
    return subject_from_record(job.get("last_modified_by"))


def explicit_role_entry(policy: Optional[ToolsetPolicy], subject: Any) -> Optional[tuple]:
    """``(role, toolsets)`` from an EXPLICIT subjects entry (never default_role); None = deny."""
    if policy is None or not _verified(subject):
        return None
    role = (policy.subjects.get(subject.surface) or {}).get(subject.subject_id)
    if role is None:
        return None
    toolsets = policy.roles.get(role)
    return None if toolsets is None else (role, toolsets)


def cron_role_cap(policy: Optional[ToolsetPolicy], subject: Any) -> tuple:
    """``(ok, cap)`` for a cron creator/modifier under *policy*; cap None = wildcard/unrestricted."""
    if policy is None:
        return True, None
    if not _verified(subject):
        _warn_deny("cron subject missing or not verified", getattr(subject, "surface", "") or "cron")
        return False, None
    entry = explicit_role_entry(policy, subject)
    if entry is None:
        _warn_deny("cron subject has no explicit role entry", subject.surface, subject.subject_id)
        return False, None
    role, toolsets = entry
    return True, _allowed_for_role(role, toolsets)


def cron_write_allowed(policy: Optional[ToolsetPolicy], actor: Any, job: Any = None) -> bool:
    """Requirement 10c: create (``job is None``) needs a verified subject with a role entry;
    changing or triggering an existing job requires the creator or an owner."""
    if policy is None:
        return True
    if not _verified(actor):
        _warn_deny("cron write without verified subject", getattr(actor, "surface", "") or "cron")
        return False
    if job is not None:
        # Owner without ``is_owner``'s deny WARN: the refusal below is the ONE WARN of this path (I1).
        entry = explicit_role_entry(policy, actor)
        if entry is not None and _role_is_owner(*entry):
            return True
        creator = cron_creator_subject(job)
        if (creator is not None and creator.surface == actor.surface
                and creator.subject_id == actor.subject_id
                and entry is not None):
            return True
        _warn_deny("cron write by non-creator non-owner", actor.surface, actor.subject_id)
        return False
    if explicit_role_entry(policy, actor) is None:
        _warn_deny("cron create without role entry", actor.surface, actor.subject_id)
        return False
    return True


def cron_actor_stamp(subject: Any) -> Optional[dict]:
    """Stored ``last_modified_by`` record of a verified subject (Req 10c), else None."""
    if not _verified(subject):
        return None
    return {
        "surface": subject.surface,
        "subject_id": subject.subject_id,
        "verified": True,
        "provenance": subject.provenance,
    }


def cron_creation_origin(subject: Any, existing: Optional[Mapping] = None) -> Optional[dict]:
    """Complete an origin dict with the verified creator (canonical format, design §2)."""
    if not _verified(subject):
        return None
    origin = dict(existing or {})
    origin["platform"] = subject.surface
    origin["user_id"] = subject.subject_id
    origin.setdefault("chat_id", "")
    return origin


_cron_actor_ctx: ContextVar[Optional[AccessSubject]] = ContextVar("cron_rbac_actor", default=None)


@contextmanager
def cron_actor_scope(subject: Any):
    """Pin the acting subject for a cron write path that has no tool-call ContextVar (RPC/HTTP)."""
    token = _cron_actor_ctx.set(subject if isinstance(subject, AccessSubject) else None)
    try:
        yield
    finally:
        _cron_actor_ctx.reset(token)


def cron_actor_from_context() -> Optional[AccessSubject]:
    """Acting subject of a cron write: explicit scope, bound tool-call context, else session env."""
    subject = _cron_actor_ctx.get()
    if subject is not None:
        return subject
    try:
        from tools import calls as _calls
        subject = _calls._rbac_subject.get()
    except Exception:
        subject = None
    if subject is not None:
        return subject
    try:
        from gateway.session_context import get_session_env
        return subject_from_origin(
            get_session_env("HERMES_SESSION_PLATFORM"),
            get_session_env("HERMES_SESSION_USER_ID"),
        )
    except Exception:
        return None


def actor_subject_from_request(request: Any, surface: str = "tui") -> AccessSubject:
    """Dashboard HTTP login subject from the verified session (Req 17); unverified when absent.

    Design §2: tui/desktop/web are ONE login surface, so every dashboard login (TUI RPC,
    Desktop, web) resolves its subject under ``subjects.tui``."""
    session = getattr(getattr(request, "state", None), "session", None) if request is not None else None
    if session is None:
        return AccessSubject(surface, "", False, "no-login")
    from gateway.login_proof import proof_from_identity

    proof = proof_from_identity({
        "user_id": getattr(session, "user_id", ""),
        "provider": getattr(session, "provider", ""),
        "issuer": getattr(session, "issuer", ""),
    })
    if proof.verified and proof.subject and validate_subject_id(surface, proof.subject):
        return AccessSubject(surface, proof.subject, True, "dashboard-login")
    return AccessSubject(surface, "", False, "dashboard-login")


#: Forwarded login the gateway control server VERIFIED for the current request (Req 21b): set
#: only around a dispatched handler after ``TicketStore.verify_forward`` accepted the call's
#: ``actor_subject_token`` for exactly this subject. Never a dict field a caller can set (I5).
_forward_login_ctx: ContextVar[Optional[str]] = ContextVar("rbac_forward_login", default=None)


@contextmanager
def forward_login_scope(subject: Any):
    """Mark the forwarded ``actor_subject`` of this control-socket request gateway-verified.

    The gateway control server alone enters this scope (after verifying ``actor_subject_token``);
    an empty/None value means no verified forwarded login for the request.
    """
    token = _forward_login_ctx.set(subject if isinstance(subject, str) and subject else None)
    try:
        yield
    finally:
        _forward_login_ctx.reset(token)


def login_subject_from_forward(value: Any) -> AccessSubject:
    """Dashboard login forwarded on a control-socket call (Req 17): only a person login counts.

    Only the canonical ``auth:v1`` of a person-login provider that THIS gateway verified for the
    current request (``actor_subject_token`` -> :func:`forward_login_scope`) is verified
    (:func:`gateway.login_proof.classify_login_subject`). A claim without the gateway's own
    signature, an OS subject (``local:...``), a peer label, a deployment login, a bare label or a
    host-owner/principal value stays unverified, so a forward without a verified login is refused
    instead of falling back to the webserver's OS user.
    """
    # Only a canonical auth:v1 of a person-login provider counts (gateway.login_proof), and only
    # when the control server verified the gateway-signed forward token for exactly this subject.
    from gateway.login_proof import classify_login_subject

    if (isinstance(value, str) and classify_login_subject(value) == "login"
            and _forward_login_ctx.get() == value):
        return AccessSubject("tui", value, True, "dashboard-forward")
    return AccessSubject("tui", "", False, "dashboard-forward")


def peer_actor_subject(peer_subject: Any) -> AccessSubject:
    """AccessSubject of the control-socket peer (design §7/§8): ``local:<os-user>`` or unverified."""
    if not peer_subject:
        return AccessSubject("local", "", False, "no-peer")
    name = ""
    try:
        import pwd  # POSIX only
        uid = getattr(peer_subject, "login_uid", None)
        if uid is None and str(peer_subject).startswith("uid:"):
            uid = int(str(peer_subject).split(":", 1)[1])
        if uid is not None:
            name = pwd.getpwuid(int(uid)).pw_name
    except Exception:
        name = ""
    if not name:
        return AccessSubject("local", "", False, "no-peer")
    subject_id = f"local:{name}"
    return AccessSubject("local", subject_id, validate_subject_id("local", subject_id), "control-peer")


def forward_actor_subject(params: Any, peer_subject: Any = None) -> AccessSubject:
    """Acting subject of a forwarded control-socket verb (Req 17).

    A call carrying the ``actor_subject`` key is judged ONLY by that forwarded dashboard login,
    even when empty or invalid: the webserver's own peer subject never stands in for the
    signed-in user. Calls without the key (direct socket clients, CLI) keep the peer path.
    """
    if isinstance(params, Mapping) and "actor_subject" in params:
        return login_subject_from_forward(params.get("actor_subject"))
    return peer_actor_subject(peer_subject)


def dashboard_forward_actor(request: Any) -> str:
    """Canonical login string a dashboard HTTP route forwards as ``actor_subject`` (Req 17).

    Read from the verified session only (``request.state.session``); headers, body, query and
    Forwarded never count and principal/host-owner identities are never substituted (I5).
    Empty string when there is no verified login.
    """
    subject = actor_subject_from_request(request, "tui")
    return subject.subject_id if subject.verified else ""


def dashboard_login_proof(request: Any) -> tuple[str, Optional[str]]:
    """``(subject, credential)`` of a dashboard request's verified person login (Req 21b).

    ``subject`` comes only from ``request.state.session`` (D6a); ``credential`` is the session's
    access token the gateway re-verifies before signing a forward token for a forwarded
    ``actor_subject``. Unverified requests and non-person logins (deployment token, loopback)
    answer ``("", None)``. The credential is never logged (callers hand it only to the gateway).
    """
    subject = actor_subject_from_request(request, "tui")
    if not subject.verified:
        return "", None
    session = getattr(getattr(request, "state", None), "session", None) if request is not None else None
    credential = getattr(session, "access_token", None)
    if not isinstance(credential, str) or not credential.strip():
        return subject.subject_id, None
    return subject.subject_id, credential


def classify_ticket_subject(subject: Any) -> str:
    """One entry point for every caller classifying a ticket/grant/forward subject string."""
    from gateway.login_proof import classify_login_subject

    return classify_login_subject(subject)


def ticket_access_subject(grant: Any) -> Optional[AccessSubject]:
    """RBAC subject of a redeemed bootstrap-ticket grant (Req 21d); None means deny + one WARN.

    The subject is classified by :func:`gateway.login_proof.classify_login_subject`:

    * ``login``: the gateway-proven person login on surface ``tui`` (verified, provenance
      ``ticket``).
    * ``peer``: the local path as before - ``local:<os-subject>`` directly, or a
      ``uid:``/``sid:`` peer label (the legacy ``desktop`` literal included) through
      :func:`peer_actor_subject`, unverified on a host without a resolvable peer and never
      owner.
    * ``deployment``: a non-person login subject (deployment token, loopback, internal or
      display provider) is refused with exactly one WARN.
    * ``invalid``: a bare label, a non-string or a malformed form is refused with one WARN.

    Principal/host-owner identities are never consulted (I5).
    """
    subject = grant.get("subject") if isinstance(grant, Mapping) else None
    if not isinstance(subject, str) or not subject or len(subject) > 256:
        _warn_deny("ticket grant without subject", "ticket")
        return None
    kind = classify_ticket_subject(subject)
    if kind == "login":
        return AccessSubject("tui", subject, True, "ticket")
    if kind == "peer":
        if subject.startswith(LOCAL_SUBJECT_PREFIX):
            return AccessSubject("local", subject, True, "ticket")
        return peer_actor_subject(subject)
    if kind == "deployment":
        _warn_deny("ticket grant with non-person login subject", "tui", subject)
        return None
    if subject.startswith(AUTH_SUBJECT_PREFIX):
        _warn_deny("ticket grant with malformed login subject", "tui", subject)
        return None
    if subject.startswith(LOCAL_SUBJECT_PREFIX):
        _warn_deny("ticket grant with malformed local subject", "local", subject)
        return None
    _warn_deny("ticket grant with non-canonical subject", "ticket", subject)
    return None


def is_owner_refusal(error: Any) -> bool:
    """True when a control-socket error string is :class:`OwnerRequired` from an owner gate."""
    return isinstance(error, str) and OWNER_REFUSAL_MARKER in error


def owner_only_http_detail() -> dict:
    """The HTTP 403 detail every dashboard router answers for an owner-gate refusal (Req 17)."""
    return {"code": "owner_only",
            "message": "This action is restricted to the owner while a toolset_rbac policy is active."}


def current_subject() -> AccessSubject:
    """Best subject of a non-turn entry point (curator/CLI): bound subject, else OS process."""
    subject = cron_actor_from_context()
    if subject is not None:
        return subject
    return AccessSubject("local", current_os_subject_id(), True, "os-process")


# --- local OS-process surfaces (design §2: CLI/batch/Kanban) ----------------------
# Local surfaces carry the OS process subject and take a role ONLY through an explicit
# ``subjects.local`` entry (``local`` is in NO_DEFAULT_ROLE_SURFACES). These helpers keep
# every local caller on the one policy core instead of rebuilding role checks (I2).

def local_surface_subject() -> AccessSubject:
    """Verified OS-process subject of a local surface (CLI/batch/Kanban, design §2)."""
    return AccessSubject("local", current_os_subject_id(), True, "os-process")


# Content signatures of rejected ``toolset_rbac`` blocks already warned about, keyed by
# profile home (I1: one WARN per profile and cause, so multiplexed profiles each warn once).
_rejected_local_policies: set = set()


def _local_policy_signature(config: Any) -> str:
    """Stable hash of the ``toolset_rbac`` block so a repeated read does not re-warn."""
    try:
        block = config.get("toolset_rbac") if isinstance(config, Mapping) else None
        payload = json.dumps(block, sort_keys=True, default=str)
    except Exception:
        payload = repr(block)
    return hashlib.sha256(payload.encode("utf-8", "replace")).hexdigest()[:16]


def _rejected_policy_key(signature: str) -> str:
    """Signature bound to the active profile home (``get_hermes_home`` in the profile scope)."""
    from hermes_constants import get_hermes_home
    return f"{get_hermes_home()}|{signature}"


def local_surface_policy() -> Optional[ToolsetPolicy]:
    """Active policy of the running profile for a local surface; None = gating off.

    An unreadable or unparseable profile config counts as ACTIVE gating (deny policy + one WARN,
    I1), never as "switched off". An invalid ``toolset_rbac`` block yields the loader's deny policy
    and warns once per profile home and distinct block content (``_warn_rejected``).
    """
    try:
        from hermes_cli.config import load_config
        cfg = load_config() or {}
    except (Exception, SystemExit):  # ConfigBackendUnavailable is a SystemExit: deny, never "off"
        _warn_deny("local policy unavailable", "local")
        return _deny_policy()
    from hermes_cli.config_read_errors import FailedConfigRead, get_active_config_parse_failure
    failure = get_active_config_parse_failure()
    if isinstance(cfg, FailedConfigRead) or failure is not None:
        key = _rejected_policy_key(
            _local_policy_signature({"failure": failure or getattr(cfg, "fallback", "read-error")}))
        if key not in _rejected_local_policies:
            _rejected_local_policies.add(key)
            _warn_deny("local config unreadable or unparseable, gating stays active with deny", "local")
        return _deny_policy()
    key = _rejected_policy_key(_local_policy_signature(cfg))
    if key in _rejected_local_policies:
        return _deny_policy()  # this exact block was rejected and warned already
    policy = load_policy_from_config(cfg)
    if policy is not None and policy.invalid:
        _rejected_local_policies.add(key)
    return policy


def local_surface_entry(policy: Optional[ToolsetPolicy], subject: Any = None,
                        *, warn: bool = True) -> Optional[tuple]:
    """``(role, toolsets)`` of the EXPLICIT ``subjects.local`` entry for the OS process, else None.

    ``default_role`` is never read (:func:`explicit_role_entry`). A miss inside an active policy is
    a deny; it logs one WARN unless *warn* is False (caller already logged it) or the policy was
    rejected on load (that rejection is the one WARN).
    """
    if policy is None:
        return None
    subject = subject if isinstance(subject, AccessSubject) else local_surface_subject()
    entry = explicit_role_entry(policy, subject)
    if entry is None and warn and not policy.invalid:
        _warn_deny("no explicit subjects.local entry for the OS process", subject.surface, subject.subject_id)
    return entry


def local_surface_toolsets(policy: Optional[ToolsetPolicy], base_toolsets: Iterable[str],
                           subject: Any = None) -> list:
    """P1 for a local surface: the role-filtered toolset list; a role never widens *base*."""
    if policy is None:
        return list(base_toolsets or ())
    subject = subject if isinstance(subject, AccessSubject) else local_surface_subject()
    if local_surface_entry(policy, subject) is None:
        return []
    return apply_role(policy, subject, subject.surface, base_toolsets)


def local_surface_permits(policy: Optional[ToolsetPolicy], toolset: str, subject: Any = None,
                          *, warn: bool = True) -> bool:
    """P2 for a local surface: may this OS-process subject use *toolset* under *policy*?"""
    if policy is None:
        return True
    subject = subject if isinstance(subject, AccessSubject) else local_surface_subject()
    if local_surface_entry(policy, subject, warn=warn) is None:
        return False
    if permits(policy, subject, toolset, surface=subject.surface):
        return True
    if warn:
        _warn_deny(f"toolset {toolset} is not in the role of the OS process", subject.surface, subject.subject_id)
    return False


def bind_source_agent_rbac(owner: Any, agent: Any, source: Any) -> None:
    """Design §6: a compaction/hygiene agent carries the origin session's subject and the policy."""
    try:
        from hermes_cli.config import load_config
        policy = load_policy_from_config(load_config() or {})
    except Exception:
        logger.warning("toolset_rbac policy unavailable; binding deny policy", exc_info=True)
        policy = deny_policy()
    if policy is None:
        return
    subject = None
    builder = getattr(owner, "_rbac_subject_for_source", None)
    if callable(builder):
        try:
            subject = builder(source)
        except Exception:
            subject = None
    agent._toolset_policy = policy
    agent._rbac_subject = subject
