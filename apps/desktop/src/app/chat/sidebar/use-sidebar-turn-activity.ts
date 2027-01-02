import { useStore } from '@nanostores/react'
import { computed } from 'nanostores'
import { useMemo } from 'react'

import type { SessionInfo } from '@/hermes'
import {
  $portalLocalProjectSessions,
  $portalNonExplicitShelfSessions,
  $portalProjectSessions
} from '@/store/portal-projects'
import {
  $portalCarriedSessions,
  $portalNoProjectPreviewSessions,
  sidebarPortalCarriedRows,
  sidebarPortalNoProjectPreviewRows
} from '@/store/portal-projects-carried'
import {
  $messagingSessions,
  $sessions,
  $unlistedSessionOwnerRows,
  activityMs,
  listedTurnRunning,
  preTurnActivity,
  sessionPinId
} from '@/store/session'
import { $ownedSessionStatus, $sessionDotStateById, hasLiveTurn } from '@/store/session-dot-state'
import { isSessionOwnerRoute } from '@/store/session-request-router'
import { $runtimeSessionOwnersVersion, runtimeSessionOwner } from '@/store/session-runtime-owners'
import { ownerUnreadId } from '@/store/session-unread'
import { isSidebarSnapshotRow } from '@/store/sidebar-snapshot'

import { chatActivity, type TurnActivity } from './portal/agent-chat-order'
import { $runtimeSignals, indexSidebarSessions, runtimeOwnerKey } from './use-agent-sidebar-attention'
import { sessionAgentKey } from './use-simplified-agents'

interface TurnRank {
  activity: number
  cached?: boolean
  fromReply?: boolean
}

const unchanged: TurnActivity = new Map()

// Collect live evidence before choosing the preferred copy. A project
// page can be the only source of the running flag for a loaded chat.
function runningListings(
  rows: SessionInfo[],
  owner: string | null,
  active: ReadonlyMap<string, number | null>,
  observed: WeakSet<SessionInfo>
) {
  const listedRunning = new Set<string>()
  for (const row of rows) {
    if (!listedTurnRunning(row)) {
      continue
    }
    const chat = `${sessionAgentKey(row, owner)}\u0000${sessionPinId(row)}`
    if (active.has(chat)) {
      observed.add(row)
    } else if (!observed.has(row)) {
      listedRunning.add(chat)
    }
  }

  return listedRunning
}

function hasRunningListing(row: SessionInfo, running: boolean, listed: boolean) {
  return running && (listed || listedTurnRunning(row))
}

// A snapshot may predate a reply received while away. Trust the first live
// reply clock, then hold it through progress, approvals and job handoffs.
function rankForTurn(
  row: SessionInfo,
  listedLive: boolean,
  runtimeStart: number | null | undefined,
  prior?: TurnRank
): TurnRank {
  const cached = isSidebarSnapshotRow(row)
  if (prior?.fromReply) {
    // A reply and the next send can fall between two polls. Progress from the
    // current turn cannot qualify: its timestamp is at or after the boundary.
    const reply = row.last_completed_at
    const start = row.turn_started_at || runtimeStart
    if (!cached && reply && start && activityMs(prior.activity) < activityMs(reply) && activityMs(reply) < activityMs(start)) {
      return { activity: reply, fromReply: true }
    }
    return prior
  }
  if (row.last_completed_at !== undefined && !cached) {
    return { activity: chatActivity(row), fromReply: true }
  }

  // Without a start clock, the exact same timestamp in a provisional cache
  // and a running listing isn't evidence of an earlier finished reply.
  const boundary = runtimeStart || (listedLive && prior?.cached ? row.last_active : null)
  const fallback = prior?.activity ?? (listedLive ? row.started_at || 0 : chatActivity(row))
  const activity = preTurnActivity(row, fallback, boundary)
  return prior?.activity === activity ? prior : { activity, cached }
}

/** Keep the last settled activity through sends, tool writes and job handoffs.
 *  Cold opens use the same completed reply as a warm sidebar, not a tool write. */
function sidebarTurnActivity(owner: string | null) {
  // A terminal runtime event outranks the same stale running snapshot. A new
  // snapshot can announce another turn before its runtime has even attached.
  const observed = new WeakSet<SessionInfo>()
  let ranks = new Map<string, TurnRank>()
  let runtimeChats = new Map<string, { owner: string; chat: string }>()
  let published = unchanged

  return computed(
    [
      $runtimeSignals,
      $sessions,
      $messagingSessions,
      $portalProjectSessions,
      $portalNonExplicitShelfSessions,
      $portalCarriedSessions,
      $portalNoProjectPreviewSessions,
      $portalLocalProjectSessions,
      $unlistedSessionOwnerRows,
      $sessionDotStateById,
      $ownedSessionStatus,
      $runtimeSessionOwnersVersion
    ],
    (signals, sessions, messaging, projects, shelves, carried, previews, localProjects, unlisted, dots, owned) => {
      const live = Object.entries(signals).filter(([id, signal]) => {
        if (signal.running || signal.needsInput) {
          return true
        }
        // A parent can be idle while its children or shell jobs still run.
        const route = runtimeSessionOwner(id)
        if (!isSessionOwnerRoute(route)) {
          return false
        }
        const key = ownerUnreadId(
          signal.storedSessionId || id,
          route.targetProfile || route.profile,
          route.connectionId
        )
        return hasLiveTurn(owned[key] ?? 'idle')
      })

      const previous = ranks
      const previousChats = runtimeChats
      ranks = new Map()
      runtimeChats = new Map()

      // The same running chat can move from recents to Home preview and back between
      // refreshes. Prefer the visible copy in the same order as useAgentSidebar.
      const rows = [
        ...sessions,
        ...messaging,
        ...sidebarPortalCarriedRows(carried, owner),
        ...Object.values(shelves).flat(),
        ...Object.values(projects).flatMap(entry => entry.shelfSessions ?? []),
        ...sidebarPortalNoProjectPreviewRows(previews, owner),
        ...Object.values(projects).flatMap(entry => entry.sessions ?? []),
        ...Object.values(localProjects).flatMap(entry => entry.rows.map(({ row }) => row))
      ]
      // A draft stub can identify an owner, but cannot establish an activity time.
      const index = indexSidebarSessions([...rows, ...unlisted], owner)
      const active = new Map<string, number | null>()
      const overrides = new Map<SessionInfo, number>()
      for (const [id, signal] of live) {
        const storedId = signal.storedSessionId || id
        const key = runtimeOwnerKey(id, storedId, index)
        const match = index.rowsByOwnerAndId.get(`${key}\u0000${storedId}`)
        let binding = previousChats.get(id)

        if (key && match) {
          binding = { owner: key, chat: `${key}\u0000${sessionPinId(match)}` }
        } else if (!binding || (key ? key !== binding.owner : index.ownersById.has(storedId))) {
          // Never infer an owner from a previous turn or break an ambiguous alias tie.
          continue
        }

        // A compression can announce a new tip before its list entry arrives.
        runtimeChats.set(id, binding)
        active.set(binding.chat, signal.turnStartedAt)
      }

      const listedRunning = runningListings(rows, owner, active, observed)
      for (const row of rows) {
        const agent = sessionAgentKey(row, owner)
        const chat = `${agent}\u0000${sessionPinId(row)}`
        const running =
          active.has(chat) ||
          (row.is_running !== false && listedRunning.has(chat)) ||
          (index.ownersById.get(row.id)?.size === 1 && hasLiveTurn(dots[row.id]))
        const rank =
          ranks.get(chat) ??
          rankForTurn(
            row,
            hasRunningListing(row, running, listedRunning.has(chat)),
            active.get(chat),
            running ? previous.get(chat) : undefined
          )
        ranks.set(chat, rank)
        if (running && rank.activity !== chatActivity(row)) {
          overrides.set(row, rank.activity)
        }
      }

      if (overrides.size === published.size && [...overrides].every(([row, at]) => published.get(row) === at)) {
        return published
      }

      return (published = overrides)
    }
  )
}

export function useSidebarTurnActivity(owner: string | null) {
  return useStore(useMemo(() => sidebarTurnActivity(owner), [owner]))
}
