import type { SessionInfo } from '@/hermes'
import type { AgentChatOrder } from '@/store/agent-sidebar-preferences'
import type { SidebarOrdering } from '@/store/layout'
import {
  type SessionDotState,
  sessionStatusBucket,
  type SessionStatusBucket,
  sessionStatusRank
} from '@/store/session-dot-state'
import { sessionCostUsd } from '@/store/sidebar-archive'

import { orderAgentChats } from './agent-chat-order'

const activityOf = (row: SessionInfo): number => row.last_active ?? row.started_at ?? 0
/** Classic's `manual` ordering tracks Classic's flat-list drag ids; Redesign treats it as `updated`. */
export function effectivePortalOrdering(ordering: SidebarOrdering): SidebarOrdering {
  return ordering === 'manual' ? 'updated' : ordering
}

export function hasPortalSessionFilter(statusFilter: readonly SessionStatusBucket[], showArchived: boolean): boolean {
  return statusFilter.length > 0 || showArchived
}

export function isPortalFilterViewCustomized(
  statusFilter: readonly SessionStatusBucket[],
  showArchived: boolean,
  ordering: SidebarOrdering
): boolean {
  return hasPortalSessionFilter(statusFilter, showArchived) || effectivePortalOrdering(ordering) !== 'updated'
}
function effectiveDotState(
  row: SessionInfo,
  dotStates: Readonly<Record<string, SessionDotState>>
): SessionDotState | undefined {
  return dotStates[row.id] ?? (row.is_active ? 'working' : undefined)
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

  return rows.filter(row => statusFilter.includes(sessionStatusBucket(effectiveDotState(row, dotStates))))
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
      return row => sessionStatusRank(effectiveDotState(row, dotStates))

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
