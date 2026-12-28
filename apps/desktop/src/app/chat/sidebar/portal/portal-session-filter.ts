import type { SessionInfo } from '@/hermes'
import { isMessagingSource } from '@/lib/session-source'
import type { AgentChatOrder } from '@/store/agent-sidebar-preferences'
import type { SidebarOrdering } from '@/store/layout'
import {
  type SessionDotState,
  sessionStatusBucket,
  type SessionStatusBucket,
  sessionStatusRank
} from '@/store/session-dot-state'
import { sessionCostUsd } from '@/store/sidebar-archive'

import { orderAgentChats, type TurnActivity } from './agent-chat-order'

const activityOf = (row: SessionInfo): number => row.last_active ?? row.started_at ?? 0
/** Classic's `manual` ordering tracks Classic's flat-list drag ids; Redesign treats it as `updated`. */
export function effectivePortalOrdering(ordering: SidebarOrdering): SidebarOrdering {
  return ordering === 'manual' ? 'updated' : ordering
}

const STATUS_BUCKETS: Record<SessionStatusBucket, true> = {
  draft: true,
  idle: true,
  'needs-input': true,
  unread: true,
  working: true
}

/** Every bucket ticked narrows nothing, so it reads as no status filter at all (HADESK-792). */
export function narrowingStatusFilter(statusFilter: readonly SessionStatusBucket[]): readonly SessionStatusBucket[] {
  const ticked = new Set(statusFilter)

  return Object.keys(STATUS_BUCKETS).every(bucket => ticked.has(bucket as SessionStatusBucket)) ? [] : statusFilter
}

export function hasPortalSessionFilter(
  statusFilter: readonly SessionStatusBucket[],
  showArchived: boolean,
  hideMessaging = false
): boolean {
  return narrowingStatusFilter(statusFilter).length > 0 || showArchived || hideMessaging
}

export function isPortalFilterViewCustomized(
  statusFilter: readonly SessionStatusBucket[],
  showArchived: boolean,
  ordering: SidebarOrdering,
  hideMessaging = false
): boolean {
  return (
    hasPortalSessionFilter(statusFilter, showArchived, hideMessaging) || effectivePortalOrdering(ordering) !== 'updated'
  )
}
function effectiveDotState(
  row: SessionInfo,
  dotStates: Readonly<Record<string, SessionDotState>>
): SessionDotState | undefined {
  return dotStates[row.id] ?? (row.is_running ? 'working' : undefined)
}

/** Narrow sessions by selected status buckets and optional messaging-source exclusion. */
export function filterPortalSessions(
  rows: readonly SessionInfo[],
  statusFilter: readonly SessionStatusBucket[],
  dotStates: Readonly<Record<string, SessionDotState>>,
  hideMessaging = false
): SessionInfo[] {
  const buckets = narrowingStatusFilter(statusFilter)

  if (buckets.length === 0 && !hideMessaging) {
    return [...rows]
  }

  return rows.filter(row => {
    if (hideMessaging && isMessagingSource(row.source)) {
      return false
    }

    return buckets.length === 0 || buckets.includes(sessionStatusBucket(effectiveDotState(row, dotStates)))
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
      return row => sessionStatusRank(effectiveDotState(row, dotStates))

    case 'tokens':
      return row => -((row.input_tokens ?? 0) + (row.output_tokens ?? 0))

    default:
      return null
  }
}

/** Order one agent's (or Pinned's) sessions by the active sort key; `updated`/`manual` preserve drag order.
 *  Unsent drafts (provisional "Untitled chat" rows) are not chats: they lead the list in arrival
 *  order under every sort key, so neither a drag arrangement nor a cost/status rank sinks them.
 *  Archived chats reach a list only through a search with the Archived filter off: search still
 *  finds them, but they trail every active match (HADESK-792). In the Archived view every row is
 *  archived, so the order there is the sort key's alone. */
export function sortPortalSessions(
  rows: readonly SessionInfo[],
  ordering: SidebarOrdering,
  dotStates: Readonly<Record<string, SessionDotState>>,
  manualOrder?: AgentChatOrder,
  turnActivity?: TurnActivity
): SessionInfo[] {
  const drafts = rows.filter(row => row.provisional)
  const chats = rows.filter(row => !row.provisional)
  const rank = sortKeyOf(ordering, dotStates)
  const sorted = rank
    ? chats.sort((a, b) => rank(a) - rank(b) || activityOf(b) - activityOf(a))
    : orderAgentChats(chats, manualOrder, turnActivity)

  return [...drafts, ...sorted.filter(row => !row.archived), ...sorted.filter(row => row.archived)]
}
