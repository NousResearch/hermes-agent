import type { SessionInfo } from '@/hermes'
import type { AgentChatOrder } from '@/store/agent-sidebar-preferences'
import type { SidebarOrdering } from '@/store/layout'
import { normalizeProfileKey } from '@/store/profile'
import { type SessionDotState, sessionStatusBucket, type SessionStatusBucket, sessionStatusRank } from '@/store/session-dot-state'
import { sessionCostUsd } from '@/store/sidebar-archive'

import { orderAgentChats } from './agent-chat-order'

const activityOf = (row: SessionInfo): number => row.last_active ?? row.started_at ?? 0
/** Classic's `manual` ordering tracks Classic's flat-list drag ids; Redesign treats it as `updated`. */
export function effectivePortalOrdering(ordering: SidebarOrdering): SidebarOrdering {
  return ordering === 'manual' ? 'updated' : ordering
}

export function hasPortalSessionFilter(
  statusFilter: readonly SessionStatusBucket[],
  showArchived: boolean,
  profileFilter: readonly string[] = []
): boolean {
  return statusFilter.length > 0 || showArchived || profileFilter.length > 0
}

export function isPortalFilterViewCustomized(
  statusFilter: readonly SessionStatusBucket[],
  showArchived: boolean,
  ordering: SidebarOrdering,
  profileFilter: readonly string[] = []
): boolean {
  return (
    hasPortalSessionFilter(statusFilter, showArchived, profileFilter) ||
    effectivePortalOrdering(ordering) !== 'updated'
  )
}
/** Narrow sessions to those matching any selected status bucket (no-op when empty). */
export function filterPortalSessions(
  rows: readonly SessionInfo[],
  statusFilter: readonly SessionStatusBucket[],
  dotStates: Readonly<Record<string, SessionDotState>>
): SessionInfo[] {
  if (statusFilter.length === 0) {
    return [...rows]
  }

  return rows.filter(row => statusFilter.includes(sessionStatusBucket(dotStates[row.id])))
}

/** Narrow rows to the chosen agents.
 *
 * The shared `$sidebarProfileFilter` holds PROFILE NAMES (Classic's key space), so the
 * redesign narrows by the profile half of a row's agent identity: the profile its backend
 * serves, exactly what `sessionAgentKey` files the row under. A row without a profile of its
 * own belongs to `default` — the same key `sessionAgentKey` gives it — so it narrows with the
 * default agent rather than vanishing under every filter.
 *
 * Narrowing by name (not by machine) is what keeps one selection meaningful in BOTH shells:
 * Classic knows profiles by name only, and the same persisted names must select the same
 * rows here.
 */
export function filterPortalSessionsByProfile(
  rows: readonly SessionInfo[],
  profileFilter: readonly string[]
): SessionInfo[] {
  if (profileFilter.length === 0) {
    return [...rows]
  }

  return rows.filter(row => profileFilter.includes(normalizeProfileKey(row.profile)))
}

/** The agent names the filter offers: every profile a chat can be filed under — the roster's
 *  agents (by the profile they SERVE, the half of their identity a chat row carries), the
 *  gateway's own profile list, and the profiles of the chats already loaded. Without the
 *  loaded rows an agent whose profile the roster never named would have no selectable name,
 *  and its chats could never be singled out.
 */
export function portalProfileFilterNames(sources: {
  agents: readonly { profile: string; targetProfile?: string }[]
  profiles: readonly { name: string }[]
  sessions: readonly SessionInfo[]
}): string[] {
  const names = new Set<string>()

  for (const agent of sources.agents) {
    names.add(normalizeProfileKey(agent.targetProfile || agent.profile))
  }

  for (const profile of sources.profiles) {
    names.add(normalizeProfileKey(profile.name))
  }

  for (const session of sources.sessions) {
    names.add(normalizeProfileKey(session.profile))
  }

  return [...names].sort()
}

function sortKeyOf(
  ordering: SidebarOrdering,
  dotStates: Readonly<Record<string, SessionDotState>>
): null | ((row: SessionInfo) => number) {
  switch (ordering) {
    case 'cost':
      return row => -sessionCostUsd(row)

    case 'created':
      return row => -(row.started_at ?? 0)

    case 'status':
      return row => sessionStatusRank(dotStates[row.id])

    case 'tokens':
      return row => -((row.input_tokens ?? 0) + (row.output_tokens ?? 0))

    default:
      return null
  }
}

/** Order one agent's (or Pinned's) sessions by the active sort key; `updated`/`manual` preserve drag order. */
export function sortPortalSessions(
  rows: readonly SessionInfo[],
  ordering: SidebarOrdering,
  dotStates: Readonly<Record<string, SessionDotState>>,
  manualOrder?: AgentChatOrder
): SessionInfo[] {
  const rank = sortKeyOf(ordering, dotStates)

  if (!rank) {
    return orderAgentChats([...rows], manualOrder)
  }

  return [...rows].sort((a, b) => rank(a) - rank(b) || activityOf(b) - activityOf(a))
}
