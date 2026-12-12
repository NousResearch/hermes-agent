// Runtime-info ownership for applyRuntimeInfo: the approval-mode cache is keyed
// by agent (connection, profile), so a runtime reconciles the agent that
// produced it. A route-owned runtime names that agent; a bare profile (or no
// owner) names only a profile, so it reconciles the ACTIVE gateway's agent and
// only while that gateway is the one it ran on. This mirrors the session.info
// event rule, except that a missing connection id counts as `local` here (that
// rule keys on registryBackendScopeKey, where the two differ). Another agent's
// `approvals.mode` written under the active agent shows "Manual" on an agent
// that auto-approves, or the reverse.
import { type ApprovalOwner, reconcileApprovalModeForOwner } from '@/store/approval-mode'
import { activeGatewayConnectionId, isActivePrimary } from '@/store/gateway'
import { $activeGatewayProfile, normalizeProfileKey } from '@/store/profile'
import { isSessionOwnerRoute, type SessionOwnerRoute, type SessionOwnerScope } from '@/store/session-request-router'
import { knownOwnerForSession } from '@/store/session-states'
import type { SessionRuntimeInfo } from '@/types/hermes'

// A bare profile dials the profile door (the primary, or a connection-less pool
// socket), so it is the active gateway only while that door is active, never
// while a registry connection serving a same-named profile is.
function bareOwnerIsActiveGateway(owner: null | string | undefined): boolean {
  if (!owner) {
    return true
  }

  return (
    normalizeProfileKey(owner) === normalizeProfileKey($activeGatewayProfile.get()) &&
    (isActivePrimary() || activeGatewayConnectionId() === null)
  )
}

/** Reconcile `info`'s approval mode into the agent that produced it: a route
 *  owner is that agent (a bot tile, a branch of a bot chat, an All-profiles
 *  resume on another gateway); a bare or missing owner is the active agent, and
 *  only when the active gateway ran it. */
export function reconcileOwnerApprovalMode(info: SessionRuntimeInfo, owner: SessionOwnerScope): void {
  if (info.approval_mode === undefined) {
    return
  }

  if (owner && typeof owner === 'object') {
    reconcileApprovalModeForOwner(
      { connectionId: owner.connectionId, profile: owner.profile, targetProfile: owner.targetProfile },
      info.approval_mode
    )

    return
  }

  if (!bareOwnerIsActiveGateway(owner)) {
    return
  }

  reconcileApprovalModeForOwner(
    { connectionId: activeGatewayConnectionId(), profile: $activeGatewayProfile.get() },
    info.approval_mode
  )
}

/** applyRuntimeInfo options for a runtime that must NOT publish into the main
 *  pane's composer (a session tile, a background branch): the owner is the
 *  create's route when the caller dialled one, else its profile. */
export function backgroundRuntimeOptions(
  route: null | SessionOwnerRoute | undefined,
  profile: null | string | undefined
): { foreground: false; owner: SessionOwnerScope } {
  return { foreground: false, owner: runtimeOwner(route, profile) }
}

/** The owner of a create's runtime: the dialled route, else its profile. */
export function runtimeOwner(
  route: null | SessionOwnerRoute | undefined,
  profile: null | string | undefined
): SessionOwnerScope {
  return route ?? profile
}

/** The profile a create's runtime lives in: the dialled route's backend
 *  profile, else the requested one. */
export function runtimeOwnerProfile(route: null | SessionOwnerRoute | undefined, profile: string): string {
  return route ? route.targetProfile || route.profile : profile
}

/** The agent a session.info event's approval mode belongs to: the event's (connection, profile),
 *  plus the backend profile its runtime's route serves when a remote override maps that
 *  Desktop-side profile to another name (the key a tile composer and the chip read). */
export function sessionInfoApprovalOwner(
  runtimeId: null | string,
  connectionId: null | string | undefined,
  profile: string
): ApprovalOwner {
  const owner: ApprovalOwner = { connectionId: connectionId ?? activeGatewayConnectionId(), profile }
  const route = knownOwnerForSession(runtimeId)

  const sameAgent =
    isSessionOwnerRoute(route) &&
    (route.connectionId.trim() || 'local') === (owner.connectionId?.trim() || 'local') &&
    normalizeProfileKey(route.profile) === normalizeProfileKey(profile)

  return sameAgent && route.targetProfile ? { ...owner, targetProfile: route.targetProfile } : owner
}
