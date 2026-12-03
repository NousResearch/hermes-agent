import type { SidebarProjectTree } from '@/app/chat/sidebar/projects/workspace-groups'
import type { SessionInfo } from '@/hermes'
import { agentSidebarKey, type AgentSidebarOwner } from '@/store/agent-sidebar-preferences'
import { activeGatewayConnectionId, requestGatewayForAgent } from '@/store/gateway'
import { notifyError } from '@/store/notifications'
import {
  $portalProjectExpanded,
  $portalProjectSessions,
  applyBackendProjectTreeCounts,
  type BackendProjectRecord,
  createPortalProject,
  type CreatePortalProjectResult,
  deletePortalProject,
  dropPortalProjectSessions,
  mergeBackendPortalProjects,
  moveSessionToPortalProject,
  patchPortalProject,
  PORTAL_PROJECT_NAME_MAX,
  type PortalProject,
  portalProjectCacheKey,
  projectInfoToPortalProject,
  renamePortalProject,
  setPortalProjectSessionsFailed,
  setPortalProjectSessionsLoaded,
  setPortalProjectSessionsLoading,
  upsertPortalProject
} from '@/store/portal-projects'
import { $activeGatewayProfile } from '@/store/profile'
import { refreshProjects, refreshProjectTree } from '@/store/projects'
import { $sessions, sessionMatchesStoredId } from '@/store/session'

const SYNC_TIMEOUT_MS = 8_000
const TREE_SYNC_TIMEOUT_MS = 15_000
const inFlightSync = new Map<string, Promise<void>>()
const inFlightProjectSessions = new Map<string, Promise<void>>()

function isActiveOwner(owner: AgentSidebarOwner): boolean {
  const activeConn = activeGatewayConnectionId()
  const activeProfile = ($activeGatewayProfile.get() || 'default').trim().toLowerCase()
  const ownerProfile = (owner.profile || 'default').trim().toLowerCase()

  return (owner.connectionId ?? null) === (activeConn ?? null) && ownerProfile === activeProfile
}

function refreshActiveProjectStores(owner: AgentSidebarOwner): void {
  if (!isActiveOwner(owner)) {
    return
  }

  void refreshProjects()
  void refreshProjectTree()
}

function isOfflineOrUnsupportedRpc(err: unknown): boolean {
  const msg = err instanceof Error ? err.message : String(err ?? '')

  return /not open|not connected|timed out|connection closed|method not found|unknown method|-32601/i.test(msg)
}

/** Owner-routed `session.workspace.move`: updates the backend session's workspace `cwd` directly
 *  on the owning machine/profile without depending on the active gateway's `$projectTree`. */
async function moveWorkspaceSession(owner: AgentSidebarOwner, sessionId: string, cwd: string): Promise<void> {
  await requestGatewayForAgent(
    owner.connectionId,
    owner.profile,
    'session.workspace.move',
    { cwd, profile: owner.profile, session_key: sessionId },
    SYNC_TIMEOUT_MS,
    undefined,
    { spawnPriority: 'foreground' }
  )

  $sessions.set(
    $sessions
      .get()
      .map(row =>
        sessionMatchesStoredId(row, sessionId) &&
        (row.connection_id ?? null) === (owner.connectionId ?? null) &&
        (row.profile || 'default').toLowerCase() === (owner.profile || 'default').toLowerCase()
          ? { ...row, cwd }
          : row
      )
  )
  refreshActiveProjectStores(owner)
}

function tagPortalProjectSession(session: SessionInfo, owner: AgentSidebarOwner): SessionInfo {
  const profile = session.profile?.trim() || owner.profile || 'default'
  const connectionId = session.connection_id?.trim() || owner.connectionId || undefined

  return {
    ...session,
    profile,
    ...(connectionId ? { connection_id: connectionId } : {})
  }
}

function flattenProjectTreeSessions(project: SidebarProjectTree, owner: AgentSidebarOwner): SessionInfo[] {
  const seen = new Map<string, SessionInfo>()

  for (const repo of project.repos ?? []) {
    for (const group of repo.groups ?? []) {
      for (const row of group.sessions ?? []) {
        if (row?.id && !seen.has(row.id)) {
          seen.set(row.id, tagPortalProjectSession(row, owner))
        }
      }
    }
  }

  return [...seen.values()].sort(
    (a, b) => Number(b.last_active || b.started_at || 0) - Number(a.last_active || a.started_at || 0)
  )
}

/** Fetch the complete session list for one backend project from its owning `(connectionId, profile)`.
 *  Never reads the active gateway's unscoped `$projectTree`. */
export function fetchPortalProjectSessions(
  owner: AgentSidebarOwner,
  projectId: string,
  options: { force?: boolean } = {}
): Promise<void> {
  const key = portalProjectCacheKey(owner, projectId)
  const existing = inFlightProjectSessions.get(key)

  if (existing) {
    return existing
  }

  const cached = $portalProjectSessions.get()[key]

  if (!options.force && cached?.sessions !== null && cached?.sessions !== undefined) {
    return Promise.resolve()
  }

  setPortalProjectSessionsLoading(owner, projectId, true)

  const job = requestGatewayForAgent<{ project?: SidebarProjectTree | null }>(
    owner.connectionId,
    owner.profile,
    'projects.project_sessions',
    { profile: owner.profile, project_id: projectId },
    TREE_SYNC_TIMEOUT_MS
  )
    .then(payload => {
      const node = payload?.project ?? null
      const rows = node ? flattenProjectTreeSessions(node, owner) : []
      const sessionIds = node?.sessionIds?.length ? node.sessionIds.filter(Boolean) : rows.map(row => row.id)

      const sessionCount =
        typeof node?.sessionCount === 'number' && Number.isFinite(node.sessionCount)
          ? Math.max(rows.length, node.sessionCount)
          : rows.length

      setPortalProjectSessionsLoaded(owner, projectId, rows, sessionIds, sessionCount)
    })
    .catch(() => {
      setPortalProjectSessionsFailed(owner, projectId)
    })
    .finally(() => {
      inFlightProjectSessions.delete(key)
    })

  inFlightProjectSessions.set(key, job)

  return job
}

/** Pull backend `projects.db` projects AND authoritative `projects.tree` counts/membership for an agent.
 *  Deduplicates concurrent requests per agent and degrades quietly when offline or on older backends. */
export function syncPortalAgentProjects(owner: AgentSidebarOwner): Promise<void> {
  const key = agentSidebarKey(owner)
  const existing = inFlightSync.get(key)

  if (existing) {
    return existing
  }

  const job = Promise.allSettled([
    requestGatewayForAgent<{ projects?: BackendProjectRecord[] }>(
      owner.connectionId,
      owner.profile,
      'projects.list',
      { profile: owner.profile },
      SYNC_TIMEOUT_MS
    ),
    requestGatewayForAgent<{ projects?: SidebarProjectTree[] }>(
      owner.connectionId,
      owner.profile,
      'projects.tree',
      { preview_limit: 3, profile: owner.profile },
      TREE_SYNC_TIMEOUT_MS
    )
  ])
    .then(([listResult, treeResult]) => {
      if (listResult.status === 'fulfilled') {
        mergeBackendPortalProjects(owner, listResult.value?.projects ?? [])
      }

      if (treeResult.status === 'fulfilled') {
        const explicit = (treeResult.value?.projects ?? []).filter(node => !node.isAuto && !node.isNoProject)
        const changedHydratedIds = applyBackendProjectTreeCounts(owner, explicit)
        const expanded = $portalProjectExpanded.get()

        for (const projectId of changedHydratedIds) {
          if (expanded[projectId]) {
            void fetchPortalProjectSessions(owner, projectId, { force: true })
          }
        }
      }
    })
    .finally(() => {
      inFlightSync.delete(key)
    })

  inFlightSync.set(key, job)

  return job
}

export interface CreateSyncedProjectOptions {
  folder?: string | null
  moveSessionId?: string
}

/** Create a project backed by `projects.db` (supports both folder-less and folder-backed projects).
 *  Falls back to local persistence if the backend is unavailable. */
export async function createPortalProjectSynced(
  owner: AgentSidebarOwner,
  rawName: string,
  options: CreateSyncedProjectOptions = {}
): Promise<CreatePortalProjectResult | null> {
  const name = rawName.trim()

  if (!name || name.length > PORTAL_PROJECT_NAME_MAX) {
    return null
  }

  const folder = options.folder?.trim() || null

  try {
    const res = await requestGatewayForAgent<{ project?: BackendProjectRecord | null }>(
      owner.connectionId,
      owner.profile,
      'projects.create',
      {
        folders: folder ? [folder] : [],
        name,
        ...(folder ? { primary_path: folder } : {}),
        profile: owner.profile
      },
      SYNC_TIMEOUT_MS,
      undefined,
      { spawnPriority: 'foreground' }
    )

    if (res?.project) {
      const mapped = projectInfoToPortalProject(res.project)
      const result = upsertPortalProject(owner, mapped, options.moveSessionId)

      if (options.moveSessionId && mapped.path) {
        void moveWorkspaceSession(owner, options.moveSessionId, mapped.path).catch(err =>
          notifyError(err, 'Could not move chat folder')
        )
      }

      refreshActiveProjectStores(owner)

      return result
    }
  } catch (err) {
    if (!isOfflineOrUnsupportedRpc(err)) {
      notifyError(err, 'Could not create project')

      return null
    }
  }

  return createPortalProject(owner, name, options.moveSessionId, folder)
}

export function deletePortalProjectSynced(
  owner: AgentSidebarOwner,
  project: Pick<PortalProject, 'backend' | 'id'>,
  restoreMove?: { sessionId: string; previousProjectId?: string; previousProjectPath?: string | null }
): void {
  deletePortalProject(owner, project.id, restoreMove)
  dropPortalProjectSessions(owner, project.id)

  if (restoreMove?.previousProjectPath) {
    void moveWorkspaceSession(owner, restoreMove.sessionId, restoreMove.previousProjectPath).catch(() => {})
  }

  if (!project.backend) {
    return
  }

  void requestGatewayForAgent(
    owner.connectionId,
    owner.profile,
    'projects.delete',
    { id: project.id, profile: owner.profile },
    SYNC_TIMEOUT_MS,
    undefined,
    { spawnPriority: 'foreground' }
  )
    .then(() => refreshActiveProjectStores(owner))
    .catch(err => {
      notifyError(err, 'Could not delete project')
      void syncPortalAgentProjects(owner)
    })
}

export function renamePortalProjectSynced(
  owner: AgentSidebarOwner,
  project: Pick<PortalProject, 'backend' | 'id'>,
  rawName: string
): boolean {
  const ok = renamePortalProject(owner, project.id, rawName)

  if (!ok || !project.backend) {
    return ok
  }

  void requestGatewayForAgent(
    owner.connectionId,
    owner.profile,
    'projects.update',
    { id: project.id, name: rawName.trim(), profile: owner.profile },
    SYNC_TIMEOUT_MS,
    undefined,
    { spawnPriority: 'foreground' }
  )
    .then(() => refreshActiveProjectStores(owner))
    .catch(err => {
      notifyError(err, 'Could not rename project')
      void syncPortalAgentProjects(owner)
    })

  return true
}

export function setPortalProjectAppearanceSynced(
  owner: AgentSidebarOwner,
  project: Pick<PortalProject, 'backend' | 'id'>,
  patch: { color?: null | string; icon?: null | string }
): void {
  patchPortalProject(owner, project.id, patch)

  if (!project.backend) {
    return
  }

  void requestGatewayForAgent(
    owner.connectionId,
    owner.profile,
    'projects.update',
    {
      id: project.id,
      profile: owner.profile,
      ...(patch.color !== undefined ? { color: patch.color ?? '' } : {}),
      ...(patch.icon !== undefined ? { icon: patch.icon ?? '' } : {})
    },
    SYNC_TIMEOUT_MS,
    undefined,
    { spawnPriority: 'foreground' }
  )
    .then(() => refreshActiveProjectStores(owner))
    .catch(err => {
      notifyError(err, 'Could not update project appearance')
      void syncPortalAgentProjects(owner)
    })
}

export function addPortalProjectFolderSynced(
  owner: AgentSidebarOwner,
  project: Pick<PortalProject, 'backend' | 'folders' | 'id' | 'path'>,
  folderPath: string
): void {
  const trimmed = folderPath.trim()

  if (!trimmed) {
    return
  }

  const existing = project.folders?.length ? [...project.folders] : project.path ? [project.path] : []

  if (!existing.includes(trimmed)) {
    existing.push(trimmed)
  }

  const nextPath = project.path || trimmed
  patchPortalProject(owner, project.id, { folders: existing, path: nextPath })

  if (!project.backend) {
    return
  }

  void requestGatewayForAgent(
    owner.connectionId,
    owner.profile,
    'projects.add_folder',
    { id: project.id, is_primary: !project.path, path: trimmed, profile: owner.profile },
    SYNC_TIMEOUT_MS,
    undefined,
    { spawnPriority: 'foreground' }
  )
    .then(() => refreshActiveProjectStores(owner))
    .catch(err => {
      notifyError(err, 'Could not attach folder')
      void syncPortalAgentProjects(owner)
    })
}

/** Move a session to a portal project (or detach back to loose chats when `project` is null).
 *  When moving into a backend folder-backed project, also updates the session's workspace cwd. */
export function moveSessionToPortalProjectSynced(
  owner: AgentSidebarOwner,
  sessionId: string,
  project: Pick<PortalProject, 'backend' | 'id' | 'path'> | null,
  options?: { detach?: boolean }
): string | undefined {
  const previous = moveSessionToPortalProject(owner, sessionId, project?.id ?? null, options)

  if (project?.backend && project.path) {
    void moveWorkspaceSession(owner, sessionId, project.path)
      .then(() => syncPortalAgentProjects(owner))
      .catch(err => notifyError(err, 'Could not move chat folder'))
  }

  return previous
}
