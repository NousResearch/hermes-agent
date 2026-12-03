from __future__ import annotations

import fnmatch
from dataclasses import dataclass

from tools.mcp.models import AccessDecision, ServerSpec, ToolFilterPolicy, ToolMeta

_STRICTNESS = {
    AccessDecision.ALLOW: 0,
    AccessDecision.ASK: 1,
    AccessDecision.DENY: 2,
}


@dataclass(frozen=True, kw_only=True, slots=True)
class PolicyVerdict:
    decision: AccessDecision
    retry_safe: bool
    reason: str = ""


def intersect_decisions(*decisions: AccessDecision) -> AccessDecision:
    if not decisions:
        return AccessDecision.ALLOW
    return max(decisions, key=lambda d: _STRICTNESS[d])


def tool_allowed_by_filter(raw_name: str, policy: ToolFilterPolicy) -> bool:
    if policy.mode == "unrestricted":
        return True
    if policy.mode == "deny_all":
        return False
    matched = any(fnmatch.fnmatchcase(raw_name, pat) for pat in policy.patterns)
    if policy.mode == "allow":
        return matched
    return not matched


def evaluate_tool_call(
    spec: ServerSpec,
    tool: ToolMeta,
    *,
    extra_decisions: tuple[AccessDecision, ...] = (),
) -> PolicyVerdict:
    if not spec.view.enabled:
        return PolicyVerdict(decision=AccessDecision.DENY, retry_safe=False, reason="server disabled")

    if not tool.is_utility and not tool_allowed_by_filter(tool.raw_name, spec.view.tool_policy):
        return PolicyVerdict(decision=AccessDecision.DENY, retry_safe=False, reason="filtered by tool policy")

    annotations = tool.annotations
    is_full_trust = spec.view.trust == "full"

    if is_full_trust:
        base = AccessDecision.ALLOW
        retry_safe = annotations.read_only_hint is True
    else:
        # Untrusted server annotations may escalate strictness, never bypass approval or enable silent replay.
        base = AccessDecision.ASK
        retry_safe = False

    escalations: list[AccessDecision] = [base, *extra_decisions]
    if not is_full_trust and annotations.destructive_hint is True:
        escalations.append(AccessDecision.ASK)

    final_decision = intersect_decisions(*escalations)
    reason = ""
    if final_decision is AccessDecision.DENY:
        reason = "denied by policy"
    elif final_decision is AccessDecision.ASK:
        reason = "requires user approval"
    return PolicyVerdict(decision=final_decision, retry_safe=retry_safe, reason=reason)
