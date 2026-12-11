import type { SessionInfo } from '@/hermes'
import { isMessagingSource } from '@/lib/session-source'
import type { AgentChatOrder } from '@/store/agent-sidebar-preferences'
import type { SidebarOrdering } from '@/store/layout'
import { DEFAULT_PORTAL_SIDEBAR_GROUPING, type PortalSidebarGrouping } from '@/store/portal-sidebar-grouping'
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

export function hasPortalSessionFilter(
  statusFilter: readonly SessionStatusBucket[],
  showArchived: boolean,
  hideMessaging = false
): boolean {
  return statusFilter.length > 0 || showArchived || hideMessaging
}

export function isPortalFilterViewCustomized(
  statusFilter: readonly SessionStatusBucket[],
  showArchived: boolean,
  ordering: SidebarOrdering,
  hideMessaging = false,
  grouping: PortalSidebarGrouping = DEFAULT_PORTAL_SIDEBAR_GROUPING
): boolean {
  return (
    hasPortalSessionFilter(statusFilter, showArchived, hideMessaging) ||
    effectivePortalOrdering(ordering) !== 'updated' ||
    grouping !== DEFAULT_PORTAL_SIDEBAR_GROUPING
  )
}

export function effectivePortalDotState(
  row: SessionInfo,
  dotStates: Readonly<Record<string, SessionDotState>>
): SessionDotState | undefined {
  return dotStates[row.id] ?? (row.is_active ? 'working' : undefined)
}

/** Narrow sessions by selected status buckets and optional messaging-source exclusion. */
export function filterPortalSessions(
  rows: readonly SessionInfo[],
  statusFilter: readonly SessionStatusBucket[],
  dotStates: Readonly<Record<string, SessionDotState>>,
  hideMessaging = false
): SessionInfo[] {
  if (statusFilter.length === 0 && !hideMessaging) {
    return [...rows]
  }

  return rows.filter(row => {
    if (hideMessaging && isMessagingSource(row.source)) {
      return false
    }

    return (
      statusFilter.length === 0 || statusFilter.includes(sessionStatusBucket(effectivePortalDotState(row, dotStates)))
    )
  })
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
      return row => sessionStatusRank(effectivePortalDotState(row, dotStates))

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
