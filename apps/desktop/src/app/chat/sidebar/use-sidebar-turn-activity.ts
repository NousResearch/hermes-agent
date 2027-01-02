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
import { $ownedSessionStatus, $sessionDotStateById, hasLiveTurn, type SessionDotState } from '@/store/session-dot-state'
import { isSessionOwnerRoute } from '@/store/session-request-router'
import { $runtimeSessionOwnersVersion, runtimeSessionOwner } from '@/store/session-runtime-owners'
import { ownerUnreadId } from '@/store/session-unread'
import { isSidebarSnapshotRow } from '@/store/sidebar-snapshot'

import { chatActivity, type TurnActivity } from './portal/agent-chat-order'
import { $runtimeSignals, indexSidebarSessions, runtimeOwnerKey } from './use-agent-sidebar-attention'
import { sessionAgentKey } from './use-simplified-agents'

type LiveSignal = ReturnType<typeof $runtimeSignals.get>[string]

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

/** The runtime's own running turns. A parent can be idle while its children or shell jobs still run. */
function liveTurns(
  signals: Readonly<Record<string, LiveSignal>>,
  owned: Readonly<Record<string, SessionDotState | null>>
) {
  return Object.entries(signals).filter(([id, signal]) => {
    if (signal.running || signal.needsInput) {
      return true
    }
    const route = runtimeSessionOwner(id)
    if (!isSessionOwnerRoute(route)) {
      return false
    }
    const key = ownerUnreadId(signal.storedSessionId || id, route.targetProfile || route.profile, route.connectionId)
    return hasLiveTurn(owned[key] ?? 'idle')
  })
}

/** Nothing is running and nothing ran on the previous pass: no rank can be published, so the order already
 *  follows each row's own reply clock and this tick needn't re-key and re-rank the list. */
/** Nothing is running and nothing ran on the previous pass: no rank can be published, so the order already
 *  follows each row's own reply clock and this tick needn't re-key and re-rank the list. Everything it asks is
 *  already memoized (`listedRows`), so an idle dot/status tick allocates and scans no rows. */
function isIdlePass(
  live: readonly unknown[],
  ranLastPass: boolean,
  listed: ListedRows,
  dots: Readonly<Record<string, SessionDotState>>
) {
  return !live.length && !ranLastPass && !Object.values(dots).some(hasLiveTurn) && !listed.hasListedRunning
}

/** The rows a pass ranks, and the index that addresses them, built only when a row store changes (never on a
 *  dot, status or signal tick). */
interface ListedRows {
  rows: SessionInfo[]
  index: ReturnType<typeof indexSidebarSessions>
  hasListedRunning: boolean
  /** Per chat, the activity its row showed while idle: what a turn that starts on it must keep. */
  idleActivity: ReadonlyMap<string, number>
}

/** The rank a chat held while it was idle, which a turn starting on it starts from (no pass ranks an idle chat). */
const idleRank = (activity: number | undefined): TurnRank | undefined =>
  activity === undefined ? undefined : { activity }

/** The chat each live turn is bound to, plus its start clock. A compression can announce a new tip before its
 *  list entry arrives, so a binding survives on the previous pass's chat while the same turn continues. */
function bindLiveTurns(
  live: ReturnType<typeof liveTurns>,
  index: ReturnType<typeof indexSidebarSessions>,
  previousChats: ReadonlyMap<string, { owner: string; chat: string }>
) {
  const active = new Map<string, number | null>()
  const chats = new Map<string, { owner: string; chat: string }>()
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

    chats.set(id, binding)
    active.set(binding.chat, signal.turnStartedAt)
  }
  return { active, chats }
}

/** One rank per listed chat, and the exceptions to publish: a running row keeps the activity it was first
 *  observed with, so a tool write never reorders the list. */
function rankRows(
  rows: readonly SessionInfo[],
  owner: string | null,
  active: ReadonlyMap<string, number | null>,
  listedRunning: ReadonlySet<string>,
  index: ReturnType<typeof indexSidebarSessions>,
  dots: Readonly<Record<string, SessionDotState>>,
  previous: ReadonlyMap<string, TurnRank>,
  idleActivity: ReadonlyMap<string, number>
) {
  const ranks = new Map<string, TurnRank>()
  const overrides = new Map<SessionInfo, number>()
  let ran = false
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
        running ? (previous.get(chat) ?? idleRank(idleActivity.get(chat))) : undefined
      )
    ranks.set(chat, rank)
    ran = ran || running
    if (running && rank.activity !== chatActivity(row)) {
      overrides.set(row, rank.activity)
    }
  }
  return { overrides, ran, ranks }
}

function sameOverrides(published: TurnActivity, overrides: TurnActivity) {
  return overrides.size === published.size && [...overrides].every(([row, at]) => published.get(row) === at)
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
  // A rank is only published for a row that is running, so the pass that settles a turn publishes nothing:
  // dropping the ranks is how that transition reaches the list. Only a turn that ran on the previous pass
  // can settle between two ticks, so an idle pass is only worth its row scan once after one did.
  let ranLastPass = false
  // Per chat, the activity its row last showed while idle. Kept outside the pass because no pass ranks an idle
  // chat (the fast path), yet the turn that starts on one must hold the rank the user was looking at.
  const idleActivity = new Map<string, number>()

  // Built only from the row stores: a dot, status or signal tick must not allocate, key or scan a row.
  const listing = computed(
    [
      $sessions,
      $messagingSessions,
      $portalProjectSessions,
      $portalNonExplicitShelfSessions,
      $portalCarriedSessions,
      $portalNoProjectPreviewSessions,
      $portalLocalProjectSessions,
      $unlistedSessionOwnerRows
    ],
    (sessions, messaging, projects, shelves, carried, previews, localProjects, unlisted): ListedRows => {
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
      const chats = rows.map(row => `${sessionAgentKey(row, owner)}\u0000${sessionPinId(row)}`)
      // Any copy of a chat that is running speaks for the whole chat: the copy this pass looks at may be the stale one.
      const runningChats = new Set(chats.filter((_, index) => listedTurnRunning(rows[index])))
      // Only the preferred (first) copy of a chat no copy runs for records the activity it showed while idle, so a
      // turn starting on it keeps the rank the user was looking at. A snapshot's stamp is a guess that the
      // authoritative listing replaced, so it records nothing.
      const listed = new Set<string>()
      for (const [index, row] of rows.entries()) {
        const chat = chats[index]
        const first = !listed.has(chat)
        listed.add(chat)
        if (first && !runningChats.has(chat) && !isSidebarSnapshotRow(row)) {
          idleActivity.set(chat, chatActivity(row))
        }
      }
      for (const chat of idleActivity.keys()) {
        if (!listed.has(chat)) {
          idleActivity.delete(chat)
        }
      }
      return {
        rows,
        index: indexSidebarSessions([...rows, ...unlisted], owner),
        hasListedRunning: runningChats.size > 0,
        idleActivity
      }
    }
  )

  return computed(
    [$runtimeSignals, listing, $sessionDotStateById, $ownedSessionStatus, $runtimeSessionOwnersVersion],
    (signals, listed, dots, owned) => {
      const live = liveTurns(signals, owned)
      if (isIdlePass(live, ranLastPass, listed, dots)) {
        return published
      }

      const previous = ranks
      const previousChats = runtimeChats
      ranks = new Map()
      runtimeChats = new Map()
      const bound = bindLiveTurns(live, listed.index, previousChats)
      runtimeChats = bound.chats
      const listedRunning = runningListings(listed.rows, owner, bound.active, observed)
      const ranked = rankRows(
        listed.rows,
        owner,
        bound.active,
        listedRunning,
        listed.index,
        dots,
        previous,
        listed.idleActivity
      )
      ranks = ranked.ranks
      ranLastPass = ranked.ran

      if (sameOverrides(published, ranked.overrides)) {
        return published
      }

      return (published = ranked.overrides)
    }
  )
}

export function useSidebarTurnActivity(owner: string | null) {
  return useStore(useMemo(() => sidebarTurnActivity(owner), [owner]))
}
