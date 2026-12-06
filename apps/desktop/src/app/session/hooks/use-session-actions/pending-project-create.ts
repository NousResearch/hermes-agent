import type { SessionCreateResponse } from '@/hermes'
import { agentSidebarKey, type AgentSidebarOwner } from '@/store/agent-sidebar-preferences'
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
import type { AgentProfileRoute } from '@/store/profile'

import { createGatewaySession, desktopSessionCreateParams, type DroppableCreateField } from './session-create-request'

type RequestGateway = <T = unknown>(method: string, params?: Record<string, unknown>, timeoutMs?: number) => Promise<T>

export interface PreparedPendingProjectCreate {
  pending: PendingPortalProjectNewChat | null
  sendOwner: AgentSidebarOwner
  requestedProjectId?: string
  droppedByOlderBackend: boolean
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

export function settlePendingProjectAfterCreate(prepared: PreparedPendingProjectCreate, stored: string): void {
  if (!prepared.pending) {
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
