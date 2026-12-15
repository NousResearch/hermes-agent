// How many rows each open agent card spends in the portal sidebar: its chats resolved into projects,
// the project rows it shows, and the cap that fits them into the sidebar's current height.
import type { SessionInfo } from '@/hermes'
import { forkParentId } from '@/lib/session-branch-tree'
import { agentSidebarKey, type AgentSidebarOwner } from '@/store/agent-sidebar-preferences'
import {
  type $portalAgentProjects,
  type $portalLocalProjectSessions,
  type $portalProjectSessions,
  activePortalProjects,
  agentPortalProjectsFor,
  backendProjectOwnerMapForAgent,
  mergePortalProjectView,
  ownerSupportsProjectMembership,
  portalOptimisticKey,
  resolvePortalProjectForSession
} from '@/store/portal-projects'
import { portalProjectSessionsEntry } from '@/store/portal-projects-local'

import { sessionRowKey } from '../simplified-session-identity'
import type { useAgentSidebar } from '../use-agent-sidebar'
import { agentKey, agentOwner } from '../use-simplified-agents'

import { computeAgentChatLimits } from './agent-chat-cap'
import { countPortalTopLevelClusters } from './portal-branch-groups'
import { filterPortalSessions } from './portal-session-filter'

export function isOwnerSessionPinned(
  pinnedKeys: ReadonlySet<string>,
  owner: AgentSidebarOwner,
  id: string,
  row?: { connection_id?: string; id: string; profile?: string }
): boolean {
  if (row && pinnedKeys.has(sessionRowKey(row))) {
    return true
  }

  const profile = owner.profile || 'default'

  if (pinnedKeys.has(sessionRowKey({ connection_id: owner.connectionId ?? undefined, id, profile }))) {
    return true
  }

  return owner.connectionId === 'local' && pinnedKeys.has(sessionRowKey({ connection_id: undefined, id, profile }))
}

/** Per-row project filter predicate (undefined when neither status nor hide-messaging narrows rows). */
export function projectSessionFilter(
  statusFilter: ReturnType<typeof useAgentSidebar>['statusFilter'],
  dotStates: ReturnType<typeof useAgentSidebar>['dotStates'],
  hideMessaging: boolean
): ((row: SessionInfo) => boolean) | undefined {
  if (statusFilter.length === 0 && !hideMessaging) {
    return undefined
  }

  return row => filterPortalSessions([row], statusFilter, dotStates, hideMessaging).length > 0
}

export function resolveAgentProjectSessions(
  agentProjects: ReturnType<typeof agentPortalProjectsFor>,
  agentSessions: readonly SessionInfo[],
  backendOwnerMap?: ReadonlyMap<string, string>,
  options?: {
    backendSupportsProjectId?: boolean
    optimisticMap?: Readonly<Record<string, string | null | undefined>>
    owner?: AgentSidebarOwner
  }
): { looseCount: number; map: Map<string, string | null> } {
  const map = new Map<string, string | null>()

  for (const row of agentSessions) {
    const optimistic =
      options?.owner && options.optimisticMap
        ? options.optimisticMap[portalOptimisticKey(options.owner, row.id)]
        : undefined
    const pid = resolvePortalProjectForSession(agentProjects, row, backendOwnerMap, {
      backendSupportsProjectId: options?.backendSupportsProjectId,
      optimistic
    })
    map.set(row.id, pid)
  }

  // Keep a branch without its own explicit project assignment beside its parent's project.
  const byId = new Map<string, string>()

  for (const row of agentSessions) {
    const pid = map.get(row.id)

    if (!pid) {
      continue
    }

    byId.set(row.id, pid)

    if (row._lineage_root_id?.trim()) {
      byId.set(row._lineage_root_id.trim(), pid)
    }
  }

  const loose: SessionInfo[] = []

  for (const row of agentSessions) {
    let pid = map.get(row.id) ?? null

    if (!pid && row.project_id !== '') {
      const parentId = forkParentId(row)
      const inherited = parentId ? byId.get(parentId) : undefined

      if (inherited) {
        pid = inherited
        map.set(row.id, inherited)
      }
    }

    if (!pid) {
      loose.push(row)
    }
  }

  return { looseCount: countPortalTopLevelClusters(loose), map }
}

export function countExpandedProjectRows(
  projects: readonly { id: string }[],
  expandedProjects: Record<string, boolean>,
  resolvedMap: Map<string, string | null>,
  projectCounts?: ReadonlyMap<string, number>
): number {
  let rows = projects.length

  for (const project of projects) {
    if (!expandedProjects[project.id]) {
      continue
    }

    let inProject = projectCounts?.get(project.id) ?? 0

    if (projectCounts === undefined) {
      for (const pid of resolvedMap.values()) {
        if (pid === project.id) {
          inProject += 1
        }
      }
    }

    rows += Math.max(1, inProject)
  }

  return rows
}

/** What every agent's cap is measured from: its resolved projects and the rows its open card
 *  spends. Selection-independent, so it is memoized on these inputs alone. */
export function measureAgentChats(params: {
  agents: ReturnType<typeof useAgentSidebar>['agents']
  allProjects: ReturnType<typeof $portalAgentProjects.get>
  backendSupport: Readonly<Record<string, boolean>>
  optimisticMap: Readonly<Record<string, string | null | undefined>>
  projectSessionsCache: ReturnType<typeof $portalProjectSessions.get>
  localProjectSessions: ReturnType<typeof $portalLocalProjectSessions.get>
  removedIds: ReadonlySet<string>
  archivedIds: ReadonlySet<string>
  expanded: Record<string, boolean>
  expandedProjects: Record<string, boolean>
  activeConnection: string | null
  activeProfile: string | null
  /** Chats the Pinned section owns: an agent's resting list, and its cap, leaves them out. */
  pinnedKeys: ReadonlySet<string>
}) {
  const machineIds = new Set(params.agents.agents.map(a => a.connectionId))
  const openAgents: { key: string; count: number; showAll: boolean; active: boolean }[] = []
  const resolvedProjectsByAgent = new Map<string, Map<string, string | null>>()
  const backendOwnersByAgent = new Map<string, Map<string, string>>()
  let collapsedAgentCount = 0
  let projectRowsOverhead = 0
  let provisionalRowsOverhead = 0

  for (const agent of params.agents.agents) {
    const isOpen = params.expanded[agentKey(agent)] ?? true
    const owner = agentOwner(agent)
    const key = agentSidebarKey(owner)
    const agentProjects = agentPortalProjectsFor(params.allProjects, owner)
    const validProjectIds = new Set(agentProjects.projects.filter(p => !p.archived).map(project => project.id))
    const backendOwnerMap = backendProjectOwnerMapForAgent(params.projectSessionsCache, owner, validProjectIds)
    backendOwnersByAgent.set(agentKey(agent), backendOwnerMap)
    const agentRows = params.agents.sessionsByAgent.get(agentKey(agent)) ?? []
    // Open unsent drafts are rendered rows, not chats: they must not take a
    // project slot or move a project's count.
    const rawAgentSessions = agentRows.filter(row => !row.provisional)
    const backendSupportsProjectId = ownerSupportsProjectMembership(owner, rawAgentSessions, params.backendSupport)
    const allAgentSessionsById = new Map(rawAgentSessions.map(row => [row.id, row]))
    // Pinned chats live in the Pinned section alone: they never spend an agent's rows or its cap.
    const agentSessions = rawAgentSessions.filter(row => !params.pinnedKeys.has(sessionRowKey(row)))
    const resolved = resolveAgentProjectSessions(agentProjects, agentSessions, backendOwnerMap, {
      backendSupportsProjectId,
      optimisticMap: params.optimisticMap,
      owner
    })
    resolvedProjectsByAgent.set(agentKey(agent), resolved.map)

    if (!isOpen) {
      collapsedAgentCount += 1
      continue
    }

    provisionalRowsOverhead += agentRows.length - rawAgentSessions.length

    const projectCounts = new Map<string, number>()

    for (const project of agentProjects.projects) {
      const loaded = agentSessions.filter(row => !row.provisional && resolved.map.get(row.id) === project.id)
      const view = mergePortalProjectView({
        agentProjects,
        allAgentSessionsById,
        archivedIds: params.archivedIds,
        backendEntry: portalProjectSessionsEntry(
          project,
          owner,
          params.projectSessionsCache,
          params.localProjectSessions
        ),
        backendOwnerMap,
        backendSupportsProjectId,
        isPinned: (id, row) => isOwnerSessionPinned(params.pinnedKeys, owner, id, row),
        loadedProjectSessions: loaded,
        optimisticMap: params.optimisticMap,
        owner,
        project,
        removedIds: params.removedIds,
        searching: false
      })
      projectCounts.set(project.id, view.hasMore ? view.sessions.length + 1 : view.count)
    }

    projectRowsOverhead += countExpandedProjectRows(
      activePortalProjects(agentProjects.projects),
      params.expandedProjects,
      resolved.map,
      projectCounts
    )
    openAgents.push({
      key,
      count: resolved.looseCount,
      showAll: false,
      active: agent.connectionId === params.activeConnection && agent.profile === params.activeProfile
    })
  }

  return {
    backendOwnersByAgent,
    collapsedAgentCount,
    machineCount: machineIds.size,
    openAgents,
    projectRowsOverhead,
    provisionalRowsOverhead,
    resolvedProjectsByAgent
  }
}

/** Each open agent's chat cap: the measured rows fitted into the sidebar's current height. */
export function buildAgentChatLimits(
  measured: ReturnType<typeof measureAgentChats>,
  layout: {
    agentsViewportHeight: number
    compact: boolean
    groupRows: number
    pinnedRows: number
    screenChromePx: number
    sectionsHeight: number
  }
) {
  const projectPx = measured.projectRowsOverhead * (layout.compact ? 32 : 40)
  const provisionalPx = measured.provisionalRowsOverhead * (layout.compact ? 32 : 40)

  return computeAgentChatLimits({
    agentsViewportHeight: layout.agentsViewportHeight > 0 ? Math.max(0, layout.agentsViewportHeight - projectPx) : 0,
    availableHeight: Math.max(0, layout.sectionsHeight - projectPx),
    collapsedAgentCount: measured.collapsedAgentCount,
    compact: layout.compact,
    extraChromePx: layout.screenChromePx + provisionalPx,
    groupRows: layout.groupRows,
    machineCount: measured.machineCount,
    openAgents: measured.openAgents,
    pinnedRows: layout.pinnedRows
  })
}
