import { useStore } from '@nanostores/react'
import { useEffect, useRef } from 'react'

import { agentSidebarKey, type AgentSidebarOwner } from '@/store/agent-sidebar-preferences'
import {
  $projectsChangeTick,
  $sessionsChangeTick,
  changeNoticeOwnerKey,
  createProjectsChangeBatch,
  createSessionsChangeBatch,
  type MergedProjectsChangeBatch,
  type MergedSessionsChangeBatch,
  mergeProjectsChangeBatch,
  mergeSessionsChangeBatch,
  normalizeChangeConnectionId,
  projectsChangeNoticeForTick,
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

/** Pick the visible Portal sidebar agent owners that actually need a backend
 *  `projects.list` + `projects.tree` sync for accumulated S5 change notices.
 *  Steady-state chat row deltas (`treeChanged: false, fullRefresh: false`) skip
 *  tree rebuilds completely; scoped notices touch only the named `(connectionId, profile)`. */
export function selectPortalOwnersForChangeBatches(
  agents: readonly PortalSyncAgentRef[],
  sessionsBatch: MergedSessionsChangeBatch,
  projectsBatch: MergedProjectsChangeBatch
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
    const sessionDelta = sessionsBatch.byOwner.get(ownerKey)
    const needsSync =
      sessionsBatch.unscoped ||
      projectsBatch.unscoped ||
      sessionsBatch.unscopedConnections.has(normConn) ||
      projectsBatch.unscopedConnections.has(normConn) ||
      projectsBatch.owners.has(ownerKey) ||
      Boolean(sessionDelta && (sessionDelta.fullRefresh || sessionDelta.treeChanged))

    if (needsSync) {
      seen.add(key)
      targets.push(owner)
    }
  }

  return targets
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

    for (const agent of agentsRef.current) {
      const owner = agentOwner(agent)
      const key = agentSidebarKey(owner)

      if (!seen.has(key)) {
        seen.add(key)
        void syncPortalAgentProjects(owner)
      }
    }
  }, [agentSyncKeys, gatewayState])

  useEffect(() => {
    if (gatewayState !== 'open') {
      return
    }

    let timer: null | number = null
    let pendingSessions = createSessionsChangeBatch()
    let pendingProjects = createProjectsChangeBatch()

    const flush = () => {
      timer = null
      const sBatch = pendingSessions
      const pBatch = pendingProjects
      pendingSessions = createSessionsChangeBatch()
      pendingProjects = createProjectsChangeBatch()

      for (const owner of selectPortalOwnersForChangeBatches(agentsRef.current, sBatch, pBatch)) {
        void syncPortalAgentProjects(owner)
      }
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

      mergeSessionsChangeBatch(pendingSessions, sessionsChangeNoticeForTick(tick))

      if (selectPortalOwnersForChangeBatches(agentsRef.current, pendingSessions, pendingProjects).length > 0) {
        schedule()
      }
    })

    const unsubProjects = $projectsChangeTick.listen(tick => {
      if (tick <= 0) {
        return
      }

      mergeProjectsChangeBatch(pendingProjects, projectsChangeNoticeForTick(tick))

      if (selectPortalOwnersForChangeBatches(agentsRef.current, pendingSessions, pendingProjects).length > 0) {
        schedule()
      }
    })

    return () => {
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
