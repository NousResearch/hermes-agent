import { atom } from 'nanostores'

import type { SessionInfo } from '@/hermes'
import { agentSidebarKey, type AgentSidebarOwner } from '@/store/agent-sidebar-preferences'
import {
  captureSessionTombstoneGenerations,
  sessionRemovalIntersected,
  type SessionTombstoneGenerationSnapshot,
  tombstoneRowIds
} from '@/store/session-removal'

interface CarriedPortalSession {
  agent: string
  row: SessionInfo
  /** Tombstone generations when it was carried: archiving or deleting the chat since then hides it,
   *  also after a refresh prunes the tombstone. */
  tombstones: SessionTombstoneGenerationSnapshot
}

/** Chats older than the `$sessions` window that a membership write in this window moved. Local-only
 *  projects and the loose list render only loaded rows, and the backend cannot list a local-only
 *  project's chats, so such a chat keeps its confirmed row here for this window's lifetime (a reload
 *  loses it). A loaded row for the chat replaces it. */
export const $portalCarriedSessions = atom<Readonly<Record<string, CarriedPortalSession>>>({})

/** Bumped when an owner's carried chats are rekeyed or dropped: a write captured before then must
 *  not carry its row under the old owner, which would bring that agent back. */
const ownerEpochs = new Map<string, number>()

function bumpOwnerEpoch(owner: AgentSidebarOwner): void {
  const agent = agentSidebarKey(owner)
  ownerEpochs.set(agent, (ownerEpochs.get(agent) ?? 0) + 1)
}

/** What a membership write knows about its chat before it is sent: this owner's hydrated copy and
 *  the tombstone generations then. An archive started while the write is in flight must count. */
export interface PortalCarrySource {
  epoch: number
  row?: SessionInfo
  tombstones: SessionTombstoneGenerationSnapshot
}

export function capturePortalCarrySource(owner: AgentSidebarOwner, row: SessionInfo | undefined): PortalCarrySource {
  return { epoch: ownerEpochs.get(agentSidebarKey(owner)) ?? 0, row, tombstones: captureSessionTombstoneGenerations() }
}

/** The captured row, unless its owner was renamed or deleted since the capture. */
export function currentPortalCarryRow(owner: AgentSidebarOwner, source?: PortalCarrySource): SessionInfo | undefined {
  return source && source.epoch === (ownerEpochs.get(agentSidebarKey(owner)) ?? 0) ? source.row : undefined
}

function carriedKey(owner: AgentSidebarOwner, sessionId: string): string {
  return `${agentSidebarKey(owner)}\0${sessionId}`
}

/** Record a confirmed membership for one chat. With no loaded row, the chat's carried copy (or else
 *  `hydrated`, this owner's hydrated copy) takes `projectId`; a loaded row drops the carried copy.
 *  `tombstones` is the write's own baseline, taken before it was sent. */
export function carryPortalSession(
  owner: AgentSidebarOwner,
  sessionId: string,
  projectId: null | string,
  source: { hydrated?: SessionInfo; loaded: boolean; tombstones?: SessionTombstoneGenerationSnapshot }
): void {
  const key = carriedKey(owner, sessionId)
  const current = $portalCarriedSessions.get()
  const entry = current[key]

  if (source.loaded) {
    if (entry) {
      const next = { ...current }
      delete next[key]
      $portalCarriedSessions.set(next)
    }

    return
  }

  const row = entry?.row ?? source.hydrated

  if (!row) {
    return
  }

  $portalCarriedSessions.set({
    ...current,
    [key]: {
      agent: agentSidebarKey(owner),
      row: { ...row, project_id: projectId },
      tombstones: entry?.tombstones ?? source.tombstones ?? captureSessionTombstoneGenerations()
    }
  })
}

/** The carried rows the sidebar renders: chats archived or deleted since they were carried stay out. */
export function visiblePortalCarriedRows(carried: Readonly<Record<string, CarriedPortalSession>>): SessionInfo[] {
  return Object.values(carried)
    .filter(entry => !tombstoneRowIds(entry.row).some(id => sessionRemovalIntersected(entry.tombstones, id)))
    .map(entry => entry.row)
}

/** A carried chat's membership is this window's newest confirmed one, so a pin overlay's snapshot of
 *  that chat (taken before the move) keeps its pin state but takes the carried `project_id`. */
export function withPortalCarriedMembership(
  rows: readonly SessionInfo[],
  carriedRows: readonly SessionInfo[],
  keyFor: (row: SessionInfo) => string
): SessionInfo[] {
  const membership = new Map(carriedRows.map(row => [keyFor(row), row.project_id]))

  return rows.map(row => {
    const key = keyFor(row)

    return membership.has(key) ? { ...row, project_id: membership.get(key) } : row
  })
}

/** Follow a renamed profile: its carried chats move to the new agent under the new profile name, or
 *  they would bring back an agent for the old one. */
export function rekeyPortalCarriedSessions(from: AgentSidebarOwner, to: AgentSidebarOwner): void {
  bumpOwnerEpoch(from)
  const fromAgent = agentSidebarKey(from)
  const current = $portalCarriedSessions.get()
  const next: Record<string, CarriedPortalSession> = {}
  let changed = false

  for (const [key, entry] of Object.entries(current)) {
    if (entry.agent !== fromAgent) {
      next[key] = entry

      continue
    }

    changed = true
    next[carriedKey(to, key.slice(fromAgent.length + 1))] = {
      ...entry,
      agent: agentSidebarKey(to),
      row: { ...entry.row, profile: to.profile }
    }
  }

  if (changed) {
    $portalCarriedSessions.set(next)
  }
}

/** Drop a deleted profile's carried chats, so they bring back no agent for it. */
export function dropPortalCarriedSessions(owner: AgentSidebarOwner): void {
  bumpOwnerEpoch(owner)
  const agent = agentSidebarKey(owner)
  const current = $portalCarriedSessions.get()
  const next = Object.fromEntries(Object.entries(current).filter(([, entry]) => entry.agent !== agent))

  if (Object.keys(next).length !== Object.keys(current).length) {
    $portalCarriedSessions.set(next)
  }
}
