import { randomUuid } from '@hermes/shared'

import type { WorkspaceMode } from '@/contrib/types'
import type { SessionCreateResponse } from '@/hermes'
import { agentSidebarKey, type AgentSidebarOwner } from '@/store/agent-sidebar-preferences'
import { resolveFreshDraftCwd } from '@/store/fresh-draft-cwd'
import { activeGatewayConnectionId } from '@/store/gateway'
import {
  $pendingPortalProjectForNewChat,
  $portalProjectBackendSupport,
  clearPendingPortalProjectNewChat,
  moveSessionToPortalProject,
  type PendingPortalProjectNewChat,
  recordPortalBackendProjectSupport
} from '@/store/portal-projects'
import { patchLoadedSessionProjectId, syncPortalAgentProjects } from '@/store/portal-projects-sync'
import {
  $activeGatewayProfile,
  $newChatProfile,
  type AgentProfileRoute,
  isLegacyNewChatProfile,
  normalizeProfileKey,
  resolveNewChatOwnerRoute
} from '@/store/profile'

import { createGatewaySession, desktopSessionCreateParams, type DroppableCreateField } from './session-create-request'

type RequestGateway = <T = unknown>(method: string, params?: Record<string, unknown>, timeoutMs?: number) => Promise<T>

export interface PreparedPendingProjectCreate {
  pending: PendingPortalProjectNewChat | null
  sendOwner: AgentSidebarOwner
  requestedProjectId?: string
  droppedByOlderBackend: boolean
}

// Capture the exact route and the folder before the first await. The create,
// owner hint and failure cleanup must all refer to that same machine and profile.
export function prepareFreshDraftSend(createIntent: string) {
  const cwd = resolveFreshDraftCwd()
  const capturedRoute = resolveNewChatOwnerRoute()
  const capturedProfile = $newChatProfile.get() || normalizeProfileKey($activeGatewayProfile.get())
  const preparation = buildSendSessionCreate(
    cwd,
    capturedRoute,
    capturedProfile,
    isLegacyNewChatProfile(capturedProfile),
    createIntent
  )

  return { capturedRoute, capturedProfile, preparation }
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
  options: { claimPendingProject?: boolean; route?: AgentProfileRoute | null } | undefined,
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
          workspaceMode !== 'bots'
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
    const created = pendingProject
      ? await createGatewaySessionForSend(capturedRoute, params, requestGateway, pendingProject)
      : await createGatewaySession(capturedRoute, params, requestGateway)

    if (!created.stored_session_id) {
      discardPendingProjectCreate(pendingProject)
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
  const base = await desktopSessionCreateParams(cwd, capturedRoute, capturedProfile, legacyProfileIntent)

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

export function settlePendingProjectAfterCreate(prepared: PreparedPendingProjectCreate | null, stored: string): void {
  if (!prepared?.pending) {
    return
  }

  if (prepared.requestedProjectId && !prepared.droppedByOlderBackend) {
    patchLoadedSessionProjectId(prepared.sendOwner, stored, prepared.requestedProjectId)
    clearPendingPortalProjectNewChat(prepared.pending.id)
    void syncPortalAgentProjects(prepared.sendOwner)

    return
  }

  moveSessionToPortalProject(prepared.pending.owner, stored, prepared.pending.projectId)
  clearPendingPortalProjectNewChat(prepared.pending.id)
}
