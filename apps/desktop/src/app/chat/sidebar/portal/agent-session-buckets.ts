import type { SessionInfo } from '@/hermes'
import type { AgentSidebarOwner } from '@/store/agent-sidebar-preferences'
import { type AgentPortalProjects, portalOptimisticKey, resolvePortalProjectForSession } from '@/store/portal-projects'

export interface AgentSessionBuckets<Row> {
  /** Unsent drafts by the project their first send files them into: rendered there, never counted. */
  draftsByProject: Map<string, Row[]>
  /** Stored chats by project. */
  loadedByProject: Map<string, Row[]>
  /** Chats listed under the agent itself. */
  looseSessions: Row[]
}

/**
 * Files one agent's ordered rows. A stored chat goes to its resolved project (or stays
 * loose); an unsent draft goes to the project its folder will file it into, so its row
 * never changes parent when the first message lands (HADESK-705). A draft has no stored
 * session, so it is kept apart from the stored chats a project counts and pages.
 * While searching or filtering, drafts stay loose like before.
 */
/** A loose row whose stored membership names one of its own agent's archived projects says so; a
 *  row with no membership (an older gateway's search hit) or another agent's id names nothing, so a
 *  chat never borrows a project it was not filed under. */
function withArchivedProject<Row extends SessionInfo>(row: Row, agentProjects: AgentPortalProjects): Row {
  const id = typeof row.project_id === 'string' ? row.project_id : ''
  const project = id ? agentProjects.projects.find(candidate => candidate.archived && candidate.id === id) : undefined

  return project ? { ...row, archived_project: project.name } : row
}

export function bucketAgentSessions<Row extends SessionInfo>(
  ordered: readonly Row[],
  context: {
    agentProjects: AgentPortalProjects
    backendOwnerMap?: ReadonlyMap<string, string>
    backendSupportsProjectId: boolean
    draftsLoose: boolean
    optimisticMap: Readonly<Record<string, string | null | undefined>>
    owner: AgentSidebarOwner
    resolvedMap?: ReadonlyMap<string, string | null>
  }
): AgentSessionBuckets<Row> {
  const buckets: AgentSessionBuckets<Row> = {
    draftsByProject: new Map(),
    loadedByProject: new Map(),
    looseSessions: []
  }

  const projectOf = (row: Row): null | string => {
    if (row.provisional && context.draftsLoose) {
      return null
    }

    if (!row.provisional && context.resolvedMap?.has(row.id)) {
      return context.resolvedMap.get(row.id) ?? null
    }

    return resolvePortalProjectForSession(context.agentProjects, row, context.backendOwnerMap, {
      backendSupportsProjectId: context.backendSupportsProjectId,
      optimistic: context.optimisticMap[portalOptimisticKey(context.owner, row.id)]
    })
  }

  for (const row of ordered) {
    const projectId = projectOf(row)

    if (!projectId) {
      buckets.looseSessions.push(context.draftsLoose ? withArchivedProject(row, context.agentProjects) : row)
      continue
    }

    const bucket = row.provisional ? buckets.draftsByProject : buckets.loadedByProject
    bucket.set(projectId, [...(bucket.get(projectId) ?? []), row])
  }

  return buckets
}
