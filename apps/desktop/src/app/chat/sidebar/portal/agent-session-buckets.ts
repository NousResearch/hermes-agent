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
      buckets.looseSessions.push(row)
      continue
    }

    const bucket = row.provisional ? buckets.draftsByProject : buckets.loadedByProject
    bucket.set(projectId, [...(bucket.get(projectId) ?? []), row])
  }

  return buckets
}

/** The project a bucketed row was filed into, or null when it is listed under the agent. */
export function bucketedProjectOf<Row>(buckets: AgentSessionBuckets<Row>, row: Row): null | string {
  for (const bucket of [buckets.draftsByProject, buckets.loadedByProject]) {
    for (const [projectId, rows] of bucket) {
      if (rows.includes(row)) {
        return projectId
      }
    }
  }

  return null
}
