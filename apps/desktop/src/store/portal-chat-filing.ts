/** Where a chat is filed among its agent's sidebar projects, and the one move both ways of filing
 *  it make: the row's "Move to project" menu and a drop on the project in the sidebar. */
import { triggerHaptic } from '@/lib/haptics'
import type { AgentSidebarOwner } from '@/store/agent-sidebar-preferences'
import { notify } from '@/store/notifications'
import {
  $portalAgentProjects,
  $portalOptimisticSessionProject,
  $portalProjectBackendSupport,
  $portalProjectSessions,
  type AgentPortalProjects,
  agentPortalProjectsFor,
  ownerSupportsProjectMembership,
  portalOptimisticKey,
  type PortalProject,
  resolvePortalProjectForSession
} from '@/store/portal-projects'
import { $portalCarriedSessions, visiblePortalCarriedRows } from '@/store/portal-projects-carried'
import {
  moveSessionToPortalProjectSynced,
  portalSessionRowFor,
  restorePortalSessionMembershipSynced
} from '@/store/portal-projects-sync'
import { $sessions } from '@/store/session'
import type { SessionOwnerRoute } from '@/store/session-request-router'

/** The chat a move names: its stored id and the owner its row carries, when it carries one. */
export interface PortalChatRef {
  ownerRoute?: SessionOwnerRoute
  profile?: string
  sessionId: string
}

export interface PortalChatFiling {
  backendSupportsProjectId: boolean
  currentProjectId: null | string | undefined
  entry: AgentPortalProjects
  owner: AgentSidebarOwner
  session: ReturnType<typeof portalSessionRowFor>
}

const readFilingStores = () => ({
  backendSupport: $portalProjectBackendSupport.get(),
  carried: $portalCarriedSessions.get(),
  hydratedRows: $portalProjectSessions.get(),
  liveRows: $sessions.get(),
  optimistic: $portalOptimisticSessionProject.get(),
  projects: $portalAgentProjects.get()
})

/** Resolve a chat's owner and current project. A component passes the store values it subscribed to;
 *  a gesture reads them as they are now. */
export function portalChatFiling(
  { ownerRoute, profile, sessionId }: PortalChatRef,
  stores: ReturnType<typeof readFilingStores> = readFilingStores()
): PortalChatFiling {
  const owner = {
    connectionId: ownerRoute?.connectionId ?? null,
    profile: ownerRoute?.targetProfile || ownerRoute?.profile || profile || 'default'
  }
  const session = portalSessionRowFor(stores.liveRows, stores.hydratedRows, owner, sessionId, {
    carried: visiblePortalCarriedRows(stores.carried),
    unrouted: !ownerRoute
  })
  const entry = agentPortalProjectsFor(stores.projects, owner)
  const backendSupportsProjectId = ownerSupportsProjectMembership(
    owner,
    session ? [session] : undefined,
    stores.backendSupport
  )
  const currentProjectId = resolvePortalProjectForSession(
    entry,
    {
      cwd: session?.cwd,
      git_repo_root: session?.git_repo_root,
      id: sessionId,
      ...(session && Object.hasOwn(session, 'project_id') ? { project_id: session.project_id } : {})
    },
    undefined,
    { backendSupportsProjectId, optimistic: stores.optimistic[portalOptimisticKey(owner, sessionId)] }
  )

  return { backendSupportsProjectId, currentProjectId, entry, owner, session }
}

/** File the chat in `project` and offer Undo once the move landed. `reveal: false` leaves a
 *  collapsed project collapsed. */
export async function filePortalChat(
  { backendSupportsProjectId, currentProjectId, entry, owner, session }: PortalChatFiling,
  sessionId: string,
  project: PortalProject,
  options?: { reveal: boolean }
): Promise<void> {
  triggerHaptic('selection')

  const prior = {
    backendSupported: backendSupportsProjectId,
    fallbackProject: entry.projects.find(item => item.id === currentProjectId) ?? null,
    movedTo: project.backend
      ? { storedProjectId: project.id }
      : { localProjectId: project.id, storedProjectId: null },
    storedProjectId: session?.project_id
  }

  if (await moveSessionToPortalProjectSynced(owner, sessionId, project, options)) {
    notify({
      action: {
        label: 'Undo',
        onClick: () => void restorePortalSessionMembershipSynced(owner, sessionId, prior)
      },
      durationMs: 4_000,
      kind: 'success',
      message: `Moved to ${project.name}.`
    })
  }
}
