import { agentNotificationPolicy, agentSidebarKey } from './agent-sidebar-preferences'
import type { NativeNotificationKind } from './native-notifications'
import type { SessionOwnerScope } from './session-request-router'

// Per-agent notification level, set from the agent's menu in the sidebar and
// keyed like Hide (machine + profile), so a same-named agent on another machine
// keeps its own. It filters this Desktop's OS notifications only; unread counts
// and attention dots are untouched.
//
//  - 'all'        every kind (the default, today's behaviour)
//  - 'needs-you'  blocking prompts (approval, clarify) and failed turns
//  - 'off'        nothing routine; blocking prompts still alert unless the
//                 agent also has `muteBlockers`, since a silenced approval
//                 leaves the agent stuck with nobody told
export type NotificationLevel = 'all' | 'needs-you' | 'off'

export const NOTIFICATION_LEVELS: readonly NotificationLevel[] = ['all', 'needs-you', 'off']

export interface NotificationPolicy {
  level: NotificationLevel
  /** With `level: 'off'`, also silence approvals and clarify questions. */
  muteBlockers?: boolean
}

/** Prompts that block the agent until the user answers. */
const BLOCKER_KINDS = new Set<NativeNotificationKind>(['approval', 'input'])

export function notificationPolicyAllows(policy: NotificationPolicy | null | undefined, kind: NativeNotificationKind) {
  if (!policy || policy.level === 'all') {
    return true
  }

  if (BLOCKER_KINDS.has(kind)) {
    return !(policy.level === 'off' && policy.muteBlockers)
  }

  return policy.level === 'needs-you' && kind === 'turnError'
}

/** The sidebar key of a session's owner, the way the agent rows key it (backend profile). */
function ownerKey(owner: SessionOwnerScope): null | string {
  if (!owner) {
    return null
  }

  return typeof owner === 'string'
    ? agentSidebarKey({ connectionId: null, profile: owner })
    : agentSidebarKey({ connectionId: owner.connectionId || null, profile: owner.targetProfile || owner.profile })
}

/** The policy the session's owning agent carries, or null when it has none (or no known owner). */
export function sessionNotificationPolicy(owner: SessionOwnerScope): NotificationPolicy | null {
  const key = ownerKey(owner)

  return key ? agentNotificationPolicy(key) : null
}
