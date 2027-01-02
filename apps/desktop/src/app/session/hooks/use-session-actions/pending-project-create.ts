import { randomUuid } from '@hermes/shared'

import type { WorkspaceMode } from '@/contrib/types'
import type { SessionCreateResponse } from '@/hermes'
import { agentSidebarKey, type AgentSidebarOwner } from '@/store/agent-sidebar-preferences'
import { noteDraftTabFolder } from '@/store/fresh-draft-cwd'
import { activeGatewayConnectionId } from '@/store/gateway'
import { draftDetachedFor } from '@/store/portal-project-draft'
import {
  $pendingPortalProjectForNewChat,
  $portalProjectBackendSupport,
  clearPendingPortalProjectNewChat,
  moveSessionToPortalProject,
  type PendingPortalProjectNewChat,
  recordPortalBackendProjectSupport
} from '@/store/portal-projects'
import { moveSessionToPortalProjectSynced, patchLoadedSessionProjectId, syncPortalAgentProjects } from '@/store/portal-projects-sync'
import type { AgentProfileRoute } from '@/store/profile'
import { $currentCwdExplicit } from '@/store/session'

import { createGatewaySession, desktopSessionCreateParams, type DroppableCreateField } from './session-create-request'

type RequestGateway = <T = unknown>(method: string, params?: Record<string, unknown>, timeoutMs?: number) => Promise<T>

export interface PreparedPendingProjectCreate {
  pending: PendingPortalProjectNewChat | null
  sendOwner: AgentSidebarOwner
  requestedProjectId?: string
  droppedByOlderBackend: boolean
  /** No project was chosen on the draft's composer. */
  detach?: boolean
}

export function preparePendingProjectForCreate(
  capturedRoute: AgentProfileRoute | null,
  capturedProfile: string | undefined
): PreparedPendingProjectCreate {
  const sendOwner: AgentSidebarOwner = {
    connectionId: capturedRoute?.connectionId ?? activeGatewayConnectionId() ?? null,
    profile: capturedRoute?.targetProfile || capturedRoute?.profile || capturedProfile || 'default'
  }

  const pending = $pendingPortalProjectForNewChat.get()
  const matches = pending !== null && agentSidebarKey(pending.owner) === agentSidebarKey(sendOwner)

  if (!matches) {
    return { droppedByOlderBackend: false, pending: null, sendOwner }
  }

  const supported = $portalProjectBackendSupport.get()[agentSidebarKey(sendOwner)]
  const requestedProjectId = pending.backend !== false && supported !== false ? pending.projectId : undefined

  return { droppedByOlderBackend: false, pending, requestedProjectId, sendOwner }
}

export function handlePendingProjectCreateFieldDropped(
  prepared: PreparedPendingProjectCreate,
  field: DroppableCreateField
): void {
  if (field === 'project_id') {
    prepared.droppedByOlderBackend = true
    recordPortalBackendProjectSupport(prepared.sendOwner, false)
  }
}

/** A tab-created New chat that answers the armed project row: build its create params (with
 *  `project_id` when the backend supports it) and the pending association it settles after the
 *  create, so a project's New chat still lands in that project when it opens as its own tab. */
export async function buildNewSessionTileCreate(
  cwd: string,
  capturedRoute: AgentProfileRoute | null,
  capturedProfile: string | undefined,
  options: { claimPendingProject?: boolean; cwd?: string | null; route?: AgentProfileRoute | null } | undefined,
  defaultTarget: { route: AgentProfileRoute | null } | null,
  workspaceMode: WorkspaceMode
): Promise<{ params: Record<string, unknown>; pendingProject: PreparedPendingProjectCreate | null }> {
  const pendingProject = options?.claimPendingProject
    ? preparePendingProjectForCreate(capturedRoute, capturedProfile)
    : null

  try {
    return {
      params: {
        ...(await desktopSessionCreateParams(
          cwd,
          capturedRoute,
          capturedProfile,
          options?.route === null || defaultTarget?.route === null,
          { cwdExplicit: typeof options?.cwd === 'string', includeComposerSelection: workspaceMode !== 'bots' }
        )),
        ...(pendingProject?.requestedProjectId ? { project_id: pendingProject.requestedProjectId } : {}),
        request_id: randomUuid()
      },
      pendingProject
    }
  } catch (error) {
    discardPendingProjectCreate(pendingProject)
    throw error
  }
}

/** Disarm a tab create's armed project when no session landed: the next unrelated chat must not
 *  inherit a phantom "New chat" draft row. */
export function discardPendingProjectCreate(prepared: PreparedPendingProjectCreate | null): void {
  if (prepared?.pending) {
    clearPendingPortalProjectNewChat(prepared.pending.id)
  }
}

/** Create the tab's session, resending without a field the backend predates when the armed
 *  project asked for it (`project_id`). A failed or empty create disarms that project's pending
 *  entry instead of leaking a phantom draft row. */
export async function createNewSessionTile(
  capturedRoute: AgentProfileRoute | null,
  params: Record<string, unknown>,
  requestGateway: RequestGateway,
  pendingProject: PreparedPendingProjectCreate | null
): Promise<SessionCreateResponse> {
  try {
    let folder = typeof params.cwd === 'string' ? params.cwd : ''
    let refusedDefault = ''
    const created = await createGatewaySession(capturedRoute, params, requestGateway, {
      onFieldDropped(field) {
        if (field === 'cwd') {
          refusedDefault = folder
          folder = ''
        } else if (pendingProject) {
          handlePendingProjectCreateFieldDropped(pendingProject, field)
        }
      }
    })

    if (!created.stored_session_id) {
      discardPendingProjectCreate(pendingProject)
    } else {
      noteDraftTabFolder(created.session_id, folder, refusedDefault)
    }

    return created
  } catch (error) {
    discardPendingProjectCreate(pendingProject)
    throw error
  }
}

export async function buildSendSessionCreate(
  cwd: string,
  capturedRoute: AgentProfileRoute | null,
  capturedProfile: string | undefined,
  legacyProfileIntent: boolean,
  requestId: string
): Promise<{ params: Record<string, unknown>; pendingProject: PreparedPendingProjectCreate }> {
  const pendingProject = preparePendingProjectForCreate(capturedRoute, capturedProfile)
  pendingProject.detach = !pendingProject.pending && draftDetachedFor(pendingProject.sendOwner)

  const base = await desktopSessionCreateParams(cwd, capturedRoute, capturedProfile, legacyProfileIntent, {
    cwdExplicit: $currentCwdExplicit.get()
  })

  const params: Record<string, unknown> = {
    ...base,
    ...(pendingProject.requestedProjectId ? { project_id: pendingProject.requestedProjectId } : {}),
    request_id: requestId
  }

  return { params, pendingProject }
}

export function createGatewaySessionForSend(
  capturedRoute: AgentProfileRoute | null,
  params: Record<string, unknown>,
  requestGateway: RequestGateway,
  pendingProject: PreparedPendingProjectCreate
): Promise<SessionCreateResponse> {
  return createGatewaySession(capturedRoute, params, requestGateway, {
    onFieldDropped: field => handlePendingProjectCreateFieldDropped(pendingProject, field)
  })
}

// The project each New chat opened in this run was started for, by stored id.
const newChatProjects = new Map<string, string>()

/** An unsent chat was filed in another project (null: none), so a "+" goes back to it from there. */
export function noteNewChatProject(storedSessionId: string, projectId: null | string): void {
  if (projectId) {
    newChatProjects.set(storedSessionId, projectId)
  } else {
    newChatProjects.delete(storedSessionId)
  }
}

/** The project a chat was started for with that project's New chat, if any. */
export function newChatProject(storedSessionId: string): string | undefined {
  return newChatProjects.get(storedSessionId)
}

export function settlePendingProjectAfterCreate(
  prepared: PreparedPendingProjectCreate | null,
  stored: string
): Promise<unknown> | undefined {
  // The caller waits for this one before the first message: once a turn runs, the gateway refuses the write.
  if (prepared?.detach) {
    return moveSessionToPortalProjectSynced(prepared.sendOwner, stored, null, { detach: true })
  }

  if (!prepared?.pending) {
    return
  }

  newChatProjects.set(stored, prepared.pending.projectId)

  if (prepared.requestedProjectId && !prepared.droppedByOlderBackend) {
    patchLoadedSessionProjectId(prepared.sendOwner, stored, prepared.requestedProjectId)
    clearPendingPortalProjectNewChat(prepared.pending.id)
    void syncPortalAgentProjects(prepared.sendOwner)

    return
  }

  moveSessionToPortalProject(prepared.pending.owner, stored, prepared.pending.projectId)
  clearPendingPortalProjectNewChat(prepared.pending.id)
}
