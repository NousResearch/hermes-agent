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
import { $messagingSessions, $sessions, $unlistedSessionOwnerRows, sessionPinId } from '@/store/session'
import { $runtimeSessionOwnersVersion } from '@/store/session-runtime-owners'

import type { TurnActivity, TurnRank } from './portal/agent-chat-order'
import { $runtimeSignals, indexSidebarSessions, runtimeOwnerKey } from './use-agent-sidebar-attention'

interface Turn {
  rank: TurnRank
  admissionId: string | null
  startedAt: number | null
}

const unchanged: TurnActivity = new Map()

function initialRank(row: SessionInfo, listed: ReadonlySet<SessionInfo>, serverStartedAt: number | null): TurnRank {
  const activity = row.last_active ?? row.started_at

  // Queue drains have no optimistic send. Their start can beat the persisted list delta.
  return serverStartedAt === null
    ? { activity, projectPage: !listed.has(row) }
    : { activity: Math.max(activity, serverStartedAt), projectPage: false }
}

function needsOverride(row: SessionInfo, rank: TurnRank, listed: ReadonlySet<SessionInfo>) {
  return rank.activity !== (row.last_active ?? row.started_at) || (rank.projectPage && listed.has(row))
}

// A missing stamp can arrive mid-turn. Only a replacement proves another turn.
function sameTurn(prior: Turn, admissionId: string | null, startedAt: number | null) {
  return admissionId && prior.admissionId
    ? admissionId === prior.admissionId
    : startedAt === null || prior.startedAt === null || startedAt === prior.startedAt
}

/** Updated ranks a live chat by its first observed activity, not each tool write. Keep the
 *  send's optimistic bump (or the loaded position on reconnect) until the turn ends. Only
 *  publish exceptions to the real clocks: a status change alone needn't redraw the list. */
function sidebarTurnActivity(owner: string | null) {
  let turns = new Map<string, Turn>()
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
      $runtimeSessionOwnersVersion
    ],
    (signals, sessions, messaging, projects, shelves, carried, previews, localProjects, unlisted) => {
      const live = Object.entries(signals).filter(([, signal]) => signal.running || signal.needsInput)

      const previous = turns
      const previousChats = runtimeChats
      turns = new Map()
      runtimeChats = new Map()

      if (!live.length) {
        return (published = unchanged)
      }

      // The same running chat can move from recents to Home preview and back between
      // refreshes. Prefer the visible copy in the same order as useAgentSidebar.
      const listed = new Set([
        ...sessions,
        ...messaging,
        ...sidebarPortalCarriedRows(carried, owner),
        ...Object.values(shelves).flat(),
        ...Object.values(projects).flatMap(entry => entry.shelfSessions ?? []),
        ...sidebarPortalNoProjectPreviewRows(previews, owner)
      ])
      const index = indexSidebarSessions(
        [
          ...listed,
          ...Object.values(projects).flatMap(entry => entry.sessions ?? []),
          ...Object.values(localProjects).flatMap(entry => entry.rows.map(({ row }) => row)),
          ...unlisted
        ],
        owner
      )
      const overrides = new Map<SessionInfo, TurnRank>()
      const listedRow = (key: string) => {
        // A draft stub can identify its owner, but its creation time isn't the first send.
        const row = index.rowsByOwnerAndId.get(key)

        return row && !unlisted.includes(row) ? row : undefined
      }

      for (const [id, signal] of live) {
        const storedId = signal.storedSessionId || id
        const key = runtimeOwnerKey(id, storedId, index)
        const { admissionId, turnStartedAt: startedAt } = signal
        const match = key ? listedRow(`${key}\u0000${storedId}`) : undefined
        let binding = previousChats.get(id)

        if (key && match) {
          binding = { owner: key, chat: `${key}\u0000${sessionPinId(match)}` }
        } else if (!binding || (key ? key !== binding.owner : index.ownersById.has(storedId))) {
          // Never infer an owner from a previous turn or break an ambiguous alias tie.
          continue
        }

        // Compression may announce the new id before the list knows it (or its owner).
        // Bridge that gap only for the same live turn, using the old owner-scoped row.
        const { chat } = binding
        const prior = previous.get(chat)
        const continuing = prior && sameTurn(prior, admissionId, startedAt)
        const row = match ?? listedRow(chat)
        const rank = continuing ? prior.rank : match && initialRank(match, listed, signal.serverStartedAt)

        if (!rank) {
          continue
        }

        runtimeChats.set(id, binding)
        turns.set(chat, { rank, admissionId, startedAt })

        if (row && needsOverride(row, rank, listed)) {
          overrides.set(row, rank)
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
