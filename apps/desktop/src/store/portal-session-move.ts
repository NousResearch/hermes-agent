import { getSessionMutationSnapshot } from '@/api/sessions'
import type { AgentSidebarOwner } from '@/store/agent-sidebar-preferences'
import {
  $portalAgentProjects,
  $portalOptimisticSessionProject,
  $portalProjectBackendSupport,
  $portalProjectSessions,
  agentPortalProjectsFor,
  DETACHED_PORTAL_PROJECT,
  ownerSupportsProjectMembership,
  portalOptimisticKey,
  type PortalProject,
  resolvePortalProjectForSession
} from '@/store/portal-projects'
import { $portalCarriedSessions, visiblePortalCarriedRows } from '@/store/portal-projects-carried'
import { type PortalMembershipUndoTarget, portalSessionRowFor, scopeForPortalOwner } from '@/store/portal-projects-sync'
import { $sessions } from '@/store/session'

/** Where one chat sits among its own agent's projects, and what an Undo of a move from there puts back. */
export interface PortalSessionMoveState {
  currentProjectId: null | string
  /** Whether the chat's stored `project_id` is known here: false when no loaded row carries it. */
  storedKnown: boolean
  backendSupported: boolean
  /** The Undo target of moving this chat into `project` (null = out of every project). */
  undoTarget: (project: null | Pick<PortalProject, 'backend' | 'id'>) => PortalMembershipUndoTarget
}

/** Read once from the live stores, the way the chat's row resolves its project. Both the chat menu's
 *  Move to project and the search results' batch move take their Undo target from here. */
export function portalSessionMoveState(
  owner: AgentSidebarOwner,
  sessionId: string,
  options: { unrouted?: boolean } = {}
): PortalSessionMoveState {
  const session = portalSessionRowFor($sessions.get(), $portalProjectSessions.get(), owner, sessionId, {
    carried: visiblePortalCarriedRows($portalCarriedSessions.get()),
    unrouted: options.unrouted
  })

  const entry = agentPortalProjectsFor($portalAgentProjects.get(), owner)

  const backendSupported = ownerSupportsProjectMembership(
    owner,
    session ? [session] : undefined,
    $portalProjectBackendSupport.get()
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
    {
      backendSupportsProjectId: backendSupported,
      optimistic: $portalOptimisticSessionProject.get()[portalOptimisticKey(owner, sessionId)]
    }
  )

  const fallbackProject = currentProjectId ? (entry.projects.find(item => item.id === currentProjectId) ?? null) : null

  return {
    backendSupported,
    currentProjectId,
    storedKnown: Boolean(session && Object.hasOwn(session, 'project_id')),
    undoTarget: project => ({
      backendSupported,
      fallbackProject,
      movedTo: !project
        ? { storedProjectId: DETACHED_PORTAL_PROJECT }
        : project.backend
          ? { storedProjectId: project.id }
          : { localProjectId: project.id, storedProjectId: null },
      storedProjectId: session?.project_id
    })
  }
}

/** The Undo target of moving this chat into `project`, from a membership confirmed before the move.
 *  A chat with no loaded row (an older one found only through search) has its stored membership
 *  read from its gateway first; when that can't be read it resolves null and must not be moved,
 *  since an unknown membership saved as "none" would make Undo empty the chat's project. */
export async function confirmedPortalSessionMoveUndo(
  owner: AgentSidebarOwner,
  sessionId: string,
  project: null | Pick<PortalProject, 'backend' | 'id'>
): Promise<null | PortalMembershipUndoTarget> {
  const state = portalSessionMoveState(owner, sessionId)
  const undo = state.undoTarget(project)

  if (!state.backendSupported || state.storedKnown) {
    return undo
  }

  const snapshot = await getSessionMutationSnapshot(sessionId, scopeForPortalOwner(owner)).catch(() => null)

  if (!snapshot?.exists || !Object.hasOwn(snapshot, 'project_id')) {
    return null
  }

  const storedProjectId = snapshot.project_id ?? null
  const entry = agentPortalProjectsFor($portalAgentProjects.get(), owner)
  const stored = storedProjectId ? entry.projects.find(item => item.id === storedProjectId) : undefined

  return { ...undo, fallbackProject: stored ?? undo.fallbackProject, storedProjectId }
}
