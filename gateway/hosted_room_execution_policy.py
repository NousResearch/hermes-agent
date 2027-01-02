"""Target-issued execution authority for RoomLink member turns."""

from __future__ import annotations

import hashlib
import logging
from contextvars import ContextVar, Token
from dataclasses import asdict, dataclass
from typing import Any, Mapping

from gateway.hosted_rooms_common import bounded_int, compact_json, identifier

logger = logging.getLogger(__name__)

POLICY_VERSION = 1
MAX_POLICY_TOOLSETS = 128
MAX_POLICY_ITERATIONS = (1 << 53) - 1
_POLICY_FIELDS = {"version", "target_profile", "enabled_toolsets", "approval_mode", "max_iterations", "policy_digest"}


class RoomExecutionPolicyError(ValueError): """A RoomLink execution policy is malformed or no longer current."""


def _policy_digest(unsigned: Mapping[str, Any]) -> str:
    return hashlib.sha256(compact_json(unsigned).encode("ascii")).hexdigest()


def _identifier(value: Any, *, field: str) -> str:
    # Stringifies first (``None`` -> ""), so non-strings also fail as "is invalid".
    return identifier(str(value or ""), label=field, error=RoomExecutionPolicyError, invalid=f"{field} is invalid")


@dataclass(frozen=True)
class RoomExecutionPolicy:
    """Immutable target policy applied at the agent and approval boundaries."""
    version: int
    target_profile: str
    enabled_toolsets: tuple[str, ...]
    approval_mode: str
    max_iterations: int
    policy_digest: str

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> RoomExecutionPolicy:
        if not isinstance(value, Mapping) or set(value) != _POLICY_FIELDS:
            raise RoomExecutionPolicyError("execution policy fields are invalid")
        if value["version"] != POLICY_VERSION:
            raise RoomExecutionPolicyError("execution policy version is unsupported")
        target_profile = _identifier(value["target_profile"], field="target_profile")
        raw_toolsets = value["enabled_toolsets"]
        if not isinstance(raw_toolsets, list) or not 1 <= len(raw_toolsets) <= MAX_POLICY_TOOLSETS:
            raise RoomExecutionPolicyError("enabled_toolsets are invalid")
        toolsets = tuple(sorted(_identifier(item, field="enabled_toolset") for item in raw_toolsets))
        if len(set(toolsets)) != len(toolsets) or "bot_room" not in toolsets:
            raise RoomExecutionPolicyError("enabled_toolsets are invalid")
        approval_mode = str(value["approval_mode"] or "").strip().lower()
        if approval_mode not in {"manual", "smart", "off"}:
            raise RoomExecutionPolicyError("approval_mode is invalid")
        max_iterations = bounded_int(
            value["max_iterations"], error=RoomExecutionPolicyError, message="max_iterations is invalid", low=1,
            high=MAX_POLICY_ITERATIONS)
        unsigned = {
            "version": POLICY_VERSION, "target_profile": target_profile, "enabled_toolsets": list(toolsets),
            "approval_mode": approval_mode, "max_iterations": max_iterations}
        supplied = str(value["policy_digest"] or "").strip().lower()
        if supplied != _policy_digest(unsigned):
            raise RoomExecutionPolicyError("policy_digest does not match the execution policy")
        return cls(**unsigned, policy_digest=supplied)

    def as_mapping(self) -> dict[str, Any]:
        return {**asdict(self), "enabled_toolsets": list(self.enabled_toolsets)}


def _served_profile_scope(target_profile: str):
    """Runtime scope of the SERVED profile: a no-op when it is the active home, else the profile's
    own home + secret scope (fail closed on an unknown profile). The advertised policy is signed
    for ``target_profile``, so its config and credentials must be read there, never from the
    launch profile's env or whatever home happens to be active (#116900)."""
    from contextlib import nullcontext
    from hermes_cli.profiles import get_profile_dir, normalize_profile_name, profile_exists, profile_matches_home
    # "default" is the launch home (a `-p x` multiplexer hosts it too), never a switch to ~/.hermes.
    if normalize_profile_name(target_profile) == "default" or profile_matches_home(target_profile):
        return nullcontext()
    if not profile_exists(target_profile):
        raise RoomExecutionPolicyError(f"target_profile {target_profile!r} is not a live profile")
    from gateway.run import _profile_runtime_scope
    return _profile_runtime_scope(get_profile_dir(target_profile))


def execution_policy_mapping(*, target_profile: str, config: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Resolve the effective API-server policy from the served ``target_profile``'s own config."""
    target_profile = _identifier(target_profile, field="target_profile")
    if config is None:
        from gateway.run import _load_gateway_config
        with _served_profile_scope(target_profile):
            config = _load_gateway_config()
            return execution_policy_mapping(target_profile=target_profile, config=config)
    if not isinstance(config, Mapping):
        raise RoomExecutionPolicyError("gateway config is invalid")
    from hermes_cli.config import resolve_turn_limit
    from tools.toolsets import _get_platform_tools
    from approval.gate import _YOLO_MODE_FROZEN
    from approval.context import _normalize_approval_mode
    toolsets = sorted({*_get_platform_tools(dict(config), "api_server"), "bot_room"})
    agent = config.get("agent") if isinstance(config.get("agent"), Mapping) else {}
    raw_approvals = config.get("approvals")
    approvals = raw_approvals if isinstance(raw_approvals, Mapping) else {}
    mode = _normalize_approval_mode(approvals.get("mode", "manual"))
    unsigned = {
        "version": POLICY_VERSION, "target_profile": _identifier(target_profile, field="target_profile"),
        "enabled_toolsets": toolsets,
        # Another machine's room never runs unprompted: a profile with approvals off lends as manual,
        # which the turn's bound policy enforces. Process-wide YOLO outranks that policy, so it stays
        # "off" and the catalog refuses it.
        "approval_mode": "off" if _YOLO_MODE_FROZEN else "manual" if mode == "off" else mode,
        "max_iterations": min(resolve_turn_limit(agent.get("max_turns")), MAX_POLICY_ITERATIONS)}
    value = {**unsigned, "policy_digest": _policy_digest(unsigned)}
    return RoomExecutionPolicy.from_mapping(value).as_mapping()


_CURRENT_POLICY: ContextVar[RoomExecutionPolicy | None] = ContextVar("hosted_room_execution_policy", default=None)
_PROFILE_ROUTED: ContextVar[bool] = ContextVar("hosted_room_profile_routed", default=False)


def bind_room_execution_policy(policy: RoomExecutionPolicy) -> Token:
    return _CURRENT_POLICY.set(policy)


def reset_room_execution_policy(token: Token) -> None:
    _CURRENT_POLICY.reset(token)


def current_room_execution_policy() -> RoomExecutionPolicy | None:
    return _CURRENT_POLICY.get()


def bind_profile_routed() -> Token:
    """Mark this scope as a subagent routed to another profile.

    The room policy was signed for the room MEMBER's profile; a child the member delegates to a
    different profile executes as that profile, so its approval mode is the stricter of the room's
    and that profile's own (``approval.context._get_approval_mode``). The mark is set by the
    profile route's own scope, never inferred from profile-name comparisons: a ``-p x`` gateway
    serves its launch home as ``default``."""
    return _PROFILE_ROUTED.set(True)


def reset_profile_routed(token: Token) -> None:
    _PROFILE_ROUTED.reset(token)


def profile_routed() -> bool:
    return _PROFILE_ROUTED.get()


STAGE1_ROOM_CLOSED_TEXT = (
    "Hosted rooms are disabled while the toolset_rbac policy is active "
    "(stage 1: no verified per-user identity on this surface).")


def stage1_room_closed_refusal() -> str | None:
    """Refusal text while an active ``toolset_rbac`` block closes hosted rooms (Req 6/11).

    None means gating is off and the room surface keeps today's behaviour exactly (Req 2).
    Fail-closed: a config that cannot be loaded or parsed counts as active. Stage 1 closes
    the whole room surface — a room member turn carries no verified per-user subject, so no
    role, no ``default_role`` and no owner fallback can ever apply. Callers deny room turns
    (``run_turn_runner``) and room task approvals (``groups.approve``) with this text.
    """
    try:
        from hermes_cli.config import load_config
        from gateway.toolset_access import load_policy_from_config
        policy = load_policy_from_config(load_config() or {})
    except Exception:
        logger.warning("toolset_rbac policy unavailable; denying hosted room action", exc_info=True)
        return STAGE1_ROOM_CLOSED_TEXT
    if policy is None:
        return None
    logger.warning("toolset_rbac deny: hosted room surface closed in stage 1 "
                    "(surface=hosted_room subject=-)")
    return STAGE1_ROOM_CLOSED_TEXT


__all__ = [
    "MAX_POLICY_ITERATIONS", "POLICY_VERSION", "STAGE1_ROOM_CLOSED_TEXT", "RoomExecutionPolicy",
    "RoomExecutionPolicyError", "bind_profile_routed", "bind_room_execution_policy",
    "current_room_execution_policy", "execution_policy_mapping", "profile_routed",
    "reset_profile_routed", "reset_room_execution_policy", "stage1_room_closed_refusal"]
