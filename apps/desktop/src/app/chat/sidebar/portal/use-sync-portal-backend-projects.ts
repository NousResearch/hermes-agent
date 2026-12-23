import { useStore } from '@nanostores/react'
import { useEffect, useRef } from 'react'

import { agentSidebarKey, type AgentSidebarOwner } from '@/store/agent-sidebar-preferences'
import { changeNoticeOwnerKey, normalizeChangeConnectionId } from '@/store/change-notice-keys'
import {
  $projectsChangeTick,
  $sessionsChangeTick,
  type ProjectsChangeNotice,
  projectsChangeNoticeForTick,
  type SessionsChangeNotice,
  sessionsChangeNoticeForTick
} from '@/store/live-sync'
import { observePortalBackendSessionsSupport } from '@/store/portal-projects'
import { syncPortalAgentProjects } from '@/store/portal-projects-sync'
import { $projects } from '@/store/projects'

import { agentKey, agentOwner } from '../use-simplified-agents'

const LIVE_TICK_COALESCE_MS = 800

export interface PortalSyncAgentRef {
  connectionId: null | string
  profile: string
  targetProfile?: string
}

/** Bounded owner-only accumulator for Portal project syncs. Steady-state chat
 *  deltas (`treeChanged: false, fullRefresh: false`) add nothing here, so a
 *  mounted sidebar never retains changed row IDs across quiet hours. */
export interface PortalProjectSyncQueue {
  owners: Set<string>
  unscoped: boolean
  unscopedConnections: Set<null | string>
}

export function createPortalProjectSyncQueue(): PortalProjectSyncQueue {
  return { owners: new Set(), unscoped: false, unscopedConnections: new Set() }
}

/** Record only the `(connectionId, profile)` owners whose project tree could have
 *  changed from a `sessions.changed` notice. Returns true when any owner was dirtied. */
export function recordSessionsNoticeForPortalSync(
  queue: PortalProjectSyncQueue,
  notice: SessionsChangeNotice
): boolean {
  if (notice.connectionId === null && notice.profiles === null) {
    queue.unscoped = true

    return true
  }

  if (notice.profiles === null || !notice.changes) {
    queue.unscopedConnections.add(notice.connectionId)

    return true
  }

  let added = false

  for (const change of notice.changes) {
    if (!change.fullRefresh && !change.treeChanged) {
      continue
    }

    queue.owners.add(changeNoticeOwnerKey(notice.connectionId, change.profile))
    added = true
  }

  return added
}

/** Record only the `(connectionId, profile)` owners affected by a `projects.changed` notice. */
export function recordProjectsNoticeForPortalSync(
  queue: PortalProjectSyncQueue,
  notice: ProjectsChangeNotice
): boolean {
  if (notice.connectionId === null && notice.profiles === null) {
    queue.unscoped = true

    return true
  }

  if (notice.profiles === null) {
    queue.unscopedConnections.add(notice.connectionId)

    return true
  }

  let added = false

  for (const profile of notice.profiles) {
    queue.owners.add(changeNoticeOwnerKey(notice.connectionId, profile))
    added = true
  }

  return added
}

/** Pick the visible Portal sidebar agent owners that actually need a backend
 *  `projects.list` + `projects.tree` sync for accumulated dirty owners. */
export function selectPortalOwnersForSyncQueue(
  agents: readonly PortalSyncAgentRef[],
  queue: PortalProjectSyncQueue
): AgentSidebarOwner[] {
  const seen = new Set<string>()
  const targets: AgentSidebarOwner[] = []

  for (const agent of agents) {
    const owner = agentOwner(agent)
    const key = agentSidebarKey(owner)

    if (seen.has(key)) {
      continue
    }

    const normConn = normalizeChangeConnectionId(owner.connectionId)
    const ownerKey = changeNoticeOwnerKey(owner.connectionId, owner.profile)
    const needsSync =
      queue.unscoped || queue.unscopedConnections.has(normConn) || queue.owners.has(ownerKey)

    if (needsSync) {
      seen.add(key)
      targets.push(owner)
    }
  }

  return targets
}

const PORTAL_SYNC_CONCURRENCY = 2

function runPortalSyncQueue(
  owners: readonly AgentSidebarOwner[],
  isCancelled: () => boolean
): void {
  let cursor = 0

  const worker = async () => {
    while (!isCancelled() && cursor < owners.length) {
      const owner = owners[cursor++]

      try {
        await syncPortalAgentProjects(owner)
      } catch {
        // syncPortalAgentProjects already degrades quietly
      }
    }
  }

  const count = Math.min(PORTAL_SYNC_CONCURRENCY, owners.length)

  for (let i = 0; i < count; i += 1) {
    void worker()
  }
}

/** Sync backend `projects.db` records into `$portalAgentProjects` for every visible agent and
 *  re-sync on coalesced live `sessions.changed` / `projects.changed` ticks — scoped to ONLY
 *  the affected `(connectionId, profile)` owners when S5 metadata is present. */
export function useSyncPortalBackendProjects(
  gatewayState: string,
  agents: readonly PortalSyncAgentRef[],
  sessionsByAgent: ReadonlyMap<string, readonly { project_id?: null | string }[]>,
  activeConnection: null | string,
  activeProfile: string
) {
  const activeBackendProjects = useStore($projects)
  const agentSyncKeys = agents.map(agent => agentSidebarKey(agentOwner(agent))).join('|')
  const agentsRef = useRef(agents)
  agentsRef.current = agents

  useEffect(() => {
    for (const agent of agents) {
      const owner = agentOwner(agent)
      const rows = sessionsByAgent.get(agentKey(agent as Parameters<typeof agentKey>[0]))

      if (rows && rows.length > 0) {
        observePortalBackendSessionsSupport(owner, rows)
      }
    }
  }, [agents, sessionsByAgent])

  useEffect(() => {
    if (gatewayState !== 'open') {
      return
    }

    const seen = new Set<string>()
    const owners: AgentSidebarOwner[] = []
    const activeOwner: AgentSidebarOwner = { connectionId: activeConnection ?? null, profile: activeProfile || 'default' }
    const activeKey = agentSidebarKey(activeOwner)

    for (const agent of agentsRef.current) {
      const owner = agentOwner(agent)
      const key = agentSidebarKey(owner)

      if (!seen.has(key)) {
        seen.add(key)

        if (key === activeKey) {
          owners.unshift(owner)
        } else {
          owners.push(owner)
        }
      }
    }

    let cancelled = false
    runPortalSyncQueue(owners, () => cancelled)

    return () => {
      cancelled = true
    }
  }, [agentSyncKeys, gatewayState])

  useEffect(() => {
    if (gatewayState !== 'open') {
      return
    }

    let disposed = false
    let timer: null | number = null
    let pendingQueue = createPortalProjectSyncQueue()

    const flush = () => {
      timer = null
      const queue = pendingQueue
      pendingQueue = createPortalProjectSyncQueue()

      runPortalSyncQueue(selectPortalOwnersForSyncQueue(agentsRef.current, queue), () => disposed)
    }

    const schedule = () => {
      if (timer === null) {
        timer = window.setTimeout(flush, LIVE_TICK_COALESCE_MS)
      }
    }

    const unsubSessions = $sessionsChangeTick.listen(tick => {
      if (tick <= 0) {
        return
      }

      if (
        recordSessionsNoticeForPortalSync(pendingQueue, sessionsChangeNoticeForTick(tick)) &&
        selectPortalOwnersForSyncQueue(agentsRef.current, pendingQueue).length > 0
      ) {
        schedule()
      }
    })

    const unsubProjects = $projectsChangeTick.listen(tick => {
      if (tick <= 0) {
        return
      }

      if (
        recordProjectsNoticeForPortalSync(pendingQueue, projectsChangeNoticeForTick(tick)) &&
        selectPortalOwnersForSyncQueue(agentsRef.current, pendingQueue).length > 0
      ) {
        schedule()
      }
    })

    return () => {
      disposed = true
      unsubSessions()
      unsubProjects()

      if (timer !== null) {
        window.clearTimeout(timer)
      }
    }
  }, [gatewayState])

  useEffect(() => {
    if (gatewayState !== 'open') {
      return
    }

    void syncPortalAgentProjects({ connectionId: activeConnection ?? null, profile: activeProfile || 'default' })
  }, [activeBackendProjects, activeConnection, activeProfile, gatewayState])
}
