import { atom, type WritableAtom } from 'nanostores'

import type { SessionInfo } from '@/hermes'
import { Codecs, persistentAtom } from '@/lib/persisted'
import { agentSidebarKey, type AgentSidebarOwner } from '@/store/agent-sidebar-preferences'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { matchActiveFolderPortalProject } from '@/store/portal-project-folder-match'
import {
  countUnfetchedLocalProjectIds,
  countUnhydratedPortalProjectIds,
  dropPortalCarriedSessions,
  explicitLocalSessionFiling,
  findLiveSessionByIdentity,
  localFiledSessionIdsForProject,
  pruneRemovedPortalCarriedConnections,
  rekeyPortalCarriedSessions,
  seedMergedLiveRows
} from '@/store/portal-projects-carried'
import {
  $removedSessionIds,
  captureSessionTombstoneGenerations,
  sessionRemovalIntersected,
  type SessionTombstoneGenerationSnapshot,
  tombstoneRowIds
} from '@/store/session-removal'

export interface BackendProjectRecord {
  id: string
  name?: string | null
  slug?: string | null
  primary_path?: string | null
  folders?: readonly { path?: string | null; is_primary?: boolean }[] | null
  color?: string | null
  icon?: string | null
  created_at?: number | null
  archived?: boolean | null
  agents?: null | string[]
}
/** New project names are capped at 25 characters so they fit cleanly in the sidebar (Figma 1715:9972).
 *  Existing names longer than 25 characters remain intact and truncate with a hover tooltip (1719:9980). */
export const PORTAL_PROJECT_NAME_MAX = 25

export interface PortalProject {
  id: string
  name: string
  createdAt: number
  /** Primary workspace folder (absent/null for lightweight chat-group projects). */
  path?: string | null
  /** All workspace folders attached to this project (matches Classic `projects.db`). */
  folders?: string[]
  color?: string | null
  icon?: string | null
  /** True when backed by `projects.db` (`projects.create` / `projects.list`). */
  backend?: boolean
  /** True when archived on the backend (excluded from active membership ownership). */
  archived?: boolean
  /** Agents (profiles) this backend project is shared with; absent on older gateways. */
  agents?: string[]
}
export interface AgentPortalProjects {
  projects: PortalProject[]
  /** Session ID -> project ID membership for this agent. */
  sessionProject: Record<string, string>
}

export interface PortalCreateProjectRequest {
  owner: AgentSidebarOwner
  agentLabel: string
  /** Present for Flow A (chat menu -> Move to project -> New project…): moves this chat on create. */
  session?: {
    id: string
    title: string
  }
  /** Opened from a session menu without an owner route (chat header, tabs): `owner` names no
   *  connection, so the chat's row is looked up by id alone. */
  unrouted?: boolean
}

const EMPTY_AGENT_PROJECTS: AgentPortalProjects = {
  projects: [],
  sessionProject: {}
}

function sanitizePortalProject(value: unknown): PortalProject | null {
  if (!value || typeof value !== 'object') {
    return null
  }

  const raw = value as Record<string, unknown>

  if (typeof raw.id !== 'string' || typeof raw.name !== 'string' || typeof raw.createdAt !== 'number') {
    return null
  }

  const folders = Array.isArray(raw.folders)
    ? raw.folders.filter((entry): entry is string => typeof entry === 'string' && entry.trim().length > 0)
    : undefined

  return {
    id: raw.id,
    name: raw.name,
    createdAt: raw.createdAt,
    ...(typeof raw.path === 'string' && raw.path.trim() ? { path: raw.path.trim() } : {}),
    ...(folders && folders.length > 0 ? { folders } : {}),
    ...(typeof raw.color === 'string' && raw.color.trim() ? { color: raw.color } : {}),
    ...(typeof raw.icon === 'string' && raw.icon.trim() ? { icon: raw.icon } : {}),
    ...(raw.backend === true ? { backend: true } : {}),
    ...(raw.archived === true ? { archived: true } : {}),
    ...(Array.isArray(raw.agents)
      ? {
          agents: Array.from(
            new Set(raw.agents.filter((agent): agent is string => typeof agent === 'string' && !!agent.trim()))
          )
        }
      : {})
  }
}
function parseAgentProjects(value: unknown): AgentPortalProjects | null {
  if (!value || typeof value !== 'object' || Array.isArray(value)) {
    return null
  }

  const raw = value as Record<string, unknown>
  const projects = Array.isArray(raw.projects)
    ? raw.projects.map(sanitizePortalProject).filter((project): project is PortalProject => project !== null)
    : []
  const validIds = new Set(projects.map(project => project.id))
  const sessionProject: Record<string, string> = {}

  if (raw.sessionProject && typeof raw.sessionProject === 'object' && !Array.isArray(raw.sessionProject)) {
    for (const [sessionId, projectId] of Object.entries(raw.sessionProject as Record<string, unknown>)) {
      if (typeof projectId === 'string' && (projectId === '' || validIds.has(projectId))) {
        sessionProject[sessionId] = projectId
      }
    }
  }

  return { projects, sessionProject }
}

/** Redesign-only per-agent projects (Figma 1698:99887), keyed by `agentSidebarKey`. */
export const $portalAgentProjects = persistentAtom<Record<string, AgentPortalProjects>>(
  'hermes.desktop.portalSidebar.agentProjects.v1',
  {},
  Codecs.json(value => {
    if (!value || typeof value !== 'object' || Array.isArray(value)) {
      return {}
    }

    const out: Record<string, AgentPortalProjects> = {}

    for (const [key, entry] of Object.entries(value as Record<string, unknown>)) {
      const parsed = parseAgentProjects(entry)

      if (parsed && parsed.projects.length > 0) {
        out[key] = parsed
      }
    }

    return out
  })
)

/** Redesign-only expand/collapse state per project ID. */
export const $portalProjectExpanded = persistentAtom<Record<string, boolean>>(
  'hermes.desktop.portalSidebar.projectExpanded.v1',
  {},
  Codecs.json(value =>
    value && typeof value === 'object' && !Array.isArray(value)
      ? Object.fromEntries(Object.entries(value).filter(([, open]) => typeof open === 'boolean'))
      : {}
  )
)

/** Modal state for "Create a new project" (Flow A from chat menu, Flow B from agent menu). */
export const $portalCreateProjectDialog = atom<PortalCreateProjectRequest | null>(null)

export interface PendingPortalProjectNewChat {
  /** One per "New chat" click inside a project; it survives `markPendingPortalProjectLeftArmed`
   *  replacing the object, so a create sent from this draft settles only this draft. */
  id: number
  owner: AgentSidebarOwner
  projectId: string
  baselineIds: ReadonlySet<string>
  /** Session ID that was selected at the instant the user clicked "+" / "New chat" inside the
   *  project, so a render before `startSimplifiedAgentSession` clears selection never disarms it. */
  armedAtSessionId: string | null
  /** Becomes true once selection leaves `armedAtSessionId` (e.g. drops to null for the fresh draft). */
  leftArmedSession: boolean
  /** True when the target project is backed by `projects.db` (sends `project_id` on `session.create`). */
  backend?: boolean
}

/** Armed when the user starts a new chat from inside a project; files the first newly created
 *  session for that agent into the project automatically. */
export const $pendingPortalProjectForNewChat = atom<PendingPortalProjectNewChat | null>(null)

let lastPendingPortalProjectNewChatId = 0

export function armPortalProjectNewChat(
  owner: AgentSidebarOwner,
  projectId: string,
  existingSessionIds: Iterable<string>,
  armedAtSessionId: string | null = null,
  options?: { backend?: boolean }
): void {
  setPortalProjectExpanded(projectId, true)
  $pendingPortalProjectForNewChat.set({
    armedAtSessionId,
    ...(options?.backend !== undefined ? { backend: options.backend } : {}),
    baselineIds: new Set(existingSessionIds),
    id: ++lastPendingPortalProjectNewChatId,
    leftArmedSession: armedAtSessionId === null,
    owner,
    projectId
  })
}

export function markPendingPortalProjectLeftArmed(): void {
  const pending = $pendingPortalProjectForNewChat.get()

  if (pending && !pending.leftArmedSession) {
    $pendingPortalProjectForNewChat.set({ ...pending, leftArmedSession: true })
  }
}

/** Disarm the project new chat; with `id`, only while that draft is still the armed one (a create
 *  that lands after the user started a new chat in another project leaves that one armed). */
export function clearPendingPortalProjectNewChat(id?: number): void {
  const pending = $pendingPortalProjectForNewChat.get()

  if (pending !== null && (id === undefined || pending.id === id)) {
    $pendingPortalProjectForNewChat.set(null)
  }
}

export function claimPendingPortalProjectSession(owner: AgentSidebarOwner, sessionId: string): boolean {
  const pending = $pendingPortalProjectForNewChat.get()

  if (!pending || agentSidebarKey(pending.owner) !== agentSidebarKey(owner) || pending.baselineIds.has(sessionId)) {
    return false
  }

  moveSessionToPortalProject(pending.owner, sessionId, pending.projectId)
  $pendingPortalProjectForNewChat.set(null)

  return true
}

/** The first real chat an armed project New chat may claim: one listed after the
 *  click and absent from its baseline. A provisional draft (`__hermes-new-session-draft__`
 *  or an unsent tab stub) has no stored session to file, so it never settles the
 *  arm or enters localStorage membership. */
export function pendingProjectClaimCandidate(
  rows: readonly SessionInfo[],
  baselineIds: ReadonlySet<string>
): SessionInfo | undefined {
  return rows.find(row => row.id.length > 0 && !row.provisional && !baselineIds.has(row.id))
}

export function openPortalCreateProjectDialog(request: PortalCreateProjectRequest): void {
  $portalCreateProjectDialog.set(request)
}

export function closePortalCreateProjectDialog(): void {
  $portalCreateProjectDialog.set(null)
}

/** The projects the sidebar lists: `projects.list` also returns archived rows, which the store keeps
 *  (flagged `archived`) so membership resolution treats them as inactive rather than deleted. */
export function activePortalProjects(projects: readonly PortalProject[]): PortalProject[] {
  return projects.filter(project => !project.archived)
}

export function agentPortalProjectsFor(
  all: Record<string, AgentPortalProjects>,
  owner: AgentSidebarOwner
): AgentPortalProjects {
  return all[agentSidebarKey(owner)] ?? EMPTY_AGENT_PROJECTS
}

/** Sentinel in `sessionProject` meaning the user explicitly detached this session from its
 *  workspace-folder project so `cwd` prefix matching does not silently pull it back in. */
export const DETACHED_PORTAL_PROJECT = ''

/** Positive per-owner capability map: true = backend exposes `sessions.project_id`,
 *  false = positively detected older backend lacking it, absent = undetermined (fail-closed to legacy). */
export const $portalProjectBackendSupport = atom<Record<string, boolean>>({})

/** Per-owner knowledge that the backend can share projects (`projects.set_agents` / `agents` rows).
 *  Only ever ratchets true: an older gateway hides sharing; a transient sync failure does not. */
export const $portalProjectSharingSupport = atom<Record<string, boolean>>({})

export function recordPortalProjectSharingSupport(owner: AgentSidebarOwner, supported: boolean): void {
  const key = agentSidebarKey(owner)
  const current = $portalProjectSharingSupport.get()
  if (current[key] === supported) { return }
  $portalProjectSharingSupport.set({ ...current, [key]: supported })
}
export function ownerSupportsProjectSharing(
  owner: AgentSidebarOwner,
  support: Readonly<Record<string, boolean>> = $portalProjectSharingSupport.get()
): boolean {
  return support[agentSidebarKey(owner)] === true
}

export function recordPortalBackendProjectSupport(owner: AgentSidebarOwner, supported: boolean): void {
  const key = agentSidebarKey(owner)
  const current = $portalProjectBackendSupport.get()

  if (current[key] === supported) {
    return
  }

  $portalProjectBackendSupport.set({ ...current, [key]: supported })
}

export function observePortalBackendSessionsSupport(
  owner: AgentSidebarOwner,
  rows: readonly { project_id?: null | string }[]
): void {
  if (rows.length === 0) {
    return
  }

  const supported = rows.some(row => Object.hasOwn(row, 'project_id'))
  recordPortalBackendProjectSupport(owner, supported)
}

export function ownerSupportsProjectMembership(
  owner: AgentSidebarOwner,
  rows?: readonly { project_id?: null | string }[],
  supportMap: Readonly<Record<string, boolean>> = $portalProjectBackendSupport.get()
): boolean {
  const recorded = supportMap[agentSidebarKey(owner)]

  if (typeof recorded === 'boolean') {
    return recorded
  }

  if (rows && rows.length > 0 && rows.some(row => Object.hasOwn(row, 'project_id'))) {
    return true
  }

  return false
}

/** Non-persisted in-flight optimistic membership overrides keyed by `${agentSidebarKey(owner)}\0${sessionId}`.
 *  `""` = detached, `"p_..."` = assigned, `null` = reset to auto/folder inference. */
export const $portalOptimisticSessionProject = atom<Record<string, string | null | undefined>>({})

export function portalOptimisticKey(owner: AgentSidebarOwner, sessionId: string): string {
  return `${agentSidebarKey(owner)}\0${sessionId}`
}

export function setPortalOptimisticSessionProject(
  owner: AgentSidebarOwner,
  sessionId: string,
  value: string | null
): void {
  const key = portalOptimisticKey(owner, sessionId)
  $portalOptimisticSessionProject.set({ ...$portalOptimisticSessionProject.get(), [key]: value })
}

export function clearPortalOptimisticSessionProject(owner: AgentSidebarOwner, sessionId: string): void {
  const key = portalOptimisticKey(owner, sessionId)
  const current = $portalOptimisticSessionProject.get()

  if (!Object.hasOwn(current, key)) {
    return
  }

  const { [key]: _dropped, ...rest } = current
  $portalOptimisticSessionProject.set(rest)
}

/** Per-owner persistent dismissal of the one-time legacy `localStorage` project-filing import prompt. */
export const $portalProjectImportDismissed = persistentAtom<Record<string, boolean>>(
  'hermes.desktop.portalSidebar.projectImportDismissed.v1',
  {},
  Codecs.json(value =>
    value && typeof value === 'object' && !Array.isArray(value)
      ? Object.fromEntries(Object.entries(value).filter(([, dismissed]) => dismissed === true))
      : {}
  )
)

export function dismissPortalProjectImport(owner: AgentSidebarOwner): void {
  const key = agentSidebarKey(owner)
  $portalProjectImportDismissed.set({ ...$portalProjectImportDismissed.get(), [key]: true })
}

export function resetPortalProjectImportDismissed(owner: AgentSidebarOwner): void {
  const key = agentSidebarKey(owner)
  const current = $portalProjectImportDismissed.get()

  if (!Object.hasOwn(current, key)) {
    return
  }

  const { [key]: _dropped, ...rest } = current
  $portalProjectImportDismissed.set(rest)
}

export interface LegacyPortalImportCandidate {
  sessionId: string
  /** Target project id or `DETACHED_PORTAL_PROJECT` (`""`). */
  projectId: string
}

/** Return legacy `localStorage` session assignments that target an active backend project or
 *  explicit detach (`""`), eligible for the one-time confirmed import on a capable backend. */
export function legacyPortalProjectImportCandidates(
  entry: AgentPortalProjects,
  backendSupported: boolean
): LegacyPortalImportCandidate[] {
  if (!backendSupported) {
    return []
  }

  const activeBackendIds = new Set(
    entry.projects.filter(project => project.backend && !project.archived).map(project => project.id)
  )
  const candidates: LegacyPortalImportCandidate[] = []

  for (const [sessionId, projectId] of Object.entries(entry.sessionProject)) {
    if (projectId === DETACHED_PORTAL_PROJECT || activeBackendIds.has(projectId)) {
      candidates.push({ projectId, sessionId })
    }
  }

  return candidates
}

/** Remove settled legacy `localStorage` `sessionProject` entries for one owner without touching
 *  other local-only projects or unsettled entries. */
export function clearLegacyPortalSessionProjectEntries(
  owner: AgentSidebarOwner,
  sessionIds: Iterable<string>
): void {
  const drop = new Set(sessionIds)

  if (drop.size === 0) {
    return
  }

  const entry = agentPortalProjectsFor($portalAgentProjects.get(), owner)
  let changed = false
  const nextSessionProject: Record<string, string> = {}

  for (const [sessionId, projectId] of Object.entries(entry.sessionProject)) {
    if (drop.has(sessionId)) {
      changed = true
    } else {
      nextSessionProject[sessionId] = projectId
    }
  }

  if (changed) {
    updateAgentEntry(owner, { ...entry, sessionProject: nextSessionProject })
  }
}

/** Runtime backend session membership & hydrated rows for a backend project (not persisted).
 *  Keyed by `${agentSidebarKey(owner)}::${projectId}` so machines/profiles never collide. */
export interface PortalProjectBackendSessions {
  sessionIds: string[]
  sessionCount: number
  sessions: SessionInfo[] | null
  loading: boolean
  failed: boolean
  /** True iff older pages remain on the backend after the currently loaded `sessions`. */
  hasMore?: boolean
  /** Opaque cursor pointing after the last session of the latest loaded page. */
  nextCursor?: null | string
  /** True while an explicit "Load older" page request is in flight. */
  loadingMore?: boolean
  /** True once this entry was populated via S4 paged responses (keeps authoritative backend total
   *  with exclusions even on the final page when `hasMore` flips false). */
  paged?: boolean
  /** Pinned or currently running sessions belonging to this project that fell outside page 1. */
  shelfSessions?: SessionInfo[]
  /** Tombstone generation snapshot when older pages were cached, so removals stay pruned even after
   *  `applyProjectTreePayload` clears `$removedSessionIds`. */
  tailRemovalSnapshot?: SessionTombstoneGenerationSnapshot
}

/** Shelf rows (deep pinned/running sessions) returned on non-explicit tree nodes (Home / auto-projects)
 *  so Portal's Running/Pinned views retain them while keeping the Portal project list explicit-only. */
export const $portalNonExplicitShelfSessions = atom<Record<string, SessionInfo[]>>({})

export function setPortalNonExplicitShelfSessions(owner: AgentSidebarOwner, rows: SessionInfo[]): void {
  const key = agentSidebarKey(owner)
  const tagged = dedupeSessionsById(rows.map(row => tagOwnedSession(row, owner)))
  const current = $portalNonExplicitShelfSessions.get()

  if (tagged.length === 0 && !(key in current)) {
    return
  }

  $portalNonExplicitShelfSessions.set({ ...current, [key]: tagged })
}

function dropPortalNonExplicitShelfSessions(owner: AgentSidebarOwner): void {
  const key = agentSidebarKey(owner)
  const current = $portalNonExplicitShelfSessions.get()

  if (!Object.hasOwn(current, key)) {
    return
  }

  const { [key]: _dropped, ...rest } = current
  $portalNonExplicitShelfSessions.set(rest)
}

export interface PortalSyncEpoch {
  connectionEpoch: number
  connectionId: null | string
  ownerEpoch: number
}

const ownerSyncEpochs = new Map<string, number>()
const connectionSyncEpochs = new Map<string, number>()
let registeredConnectionsSnapshot: Set<string> | null = null

function normalizedRegistryConnectionId(connectionId: null | string | undefined): null | string {
  const trimmed = connectionId?.trim()

  return !trimmed || trimmed === 'local' ? null : trimmed
}

function bumpPortalOwnerEpoch(owner: AgentSidebarOwner): void {
  const key = agentSidebarKey(owner)
  ownerSyncEpochs.set(key, (ownerSyncEpochs.get(key) ?? 0) + 1)
}

function bumpPortalConnectionEpoch(connectionId: string): void {
  connectionSyncEpochs.set(connectionId, (connectionSyncEpochs.get(connectionId) ?? 0) + 1)
}

/** Parse the non-local connection ID out of an `agentSidebarKey` or `portalProjectCacheKey`. */
function connectionIdFromPortalKey(key: string): null | string {
  if (!key.startsWith('["')) {
    return null
  }

  let end = 2

  while (end < key.length) {
    const ch = key[end]

    if (ch === '\\') {
      end += 2
      continue
    }

    if (ch === '"') {
      try {
        const parsed: unknown = JSON.parse(key.slice(1, end + 1))

        return typeof parsed === 'string' && parsed.trim() ? parsed.trim() : null
      } catch {
        return null
      }
    }

    end += 1
  }

  return null
}

/** True unless a loaded connection registry explicitly no longer contains this remote gateway. */
export function isPortalOwnerRegistered(owner: AgentSidebarOwner): boolean {
  const connectionId = normalizedRegistryConnectionId(owner.connectionId)

  if (!connectionId) {
    return true
  }

  const registry = $connectionsRegistry.get()

  return !registry || registry.connections.some(connection => connection.id === connectionId)
}

/** Snapshot sync epochs before an async Portal read so late replies for removed gateways or
 *  deleted/renamed profiles are discarded instead of resurrecting stale sidebar entries. */
export function capturePortalSyncEpoch(owner: AgentSidebarOwner): PortalSyncEpoch {
  const connectionId = normalizedRegistryConnectionId(owner.connectionId)

  return {
    connectionEpoch: connectionId ? (connectionSyncEpochs.get(connectionId) ?? 0) : 0,
    connectionId,
    ownerEpoch: ownerSyncEpochs.get(agentSidebarKey(owner)) ?? 0
  }
}

export function isPortalSyncCurrent(owner: AgentSidebarOwner, snapshot: PortalSyncEpoch): boolean {
  if (!isPortalOwnerRegistered(owner)) {
    return false
  }

  if ((ownerSyncEpochs.get(agentSidebarKey(owner)) ?? 0) !== snapshot.ownerEpoch) {
    return false
  }

  const currentConnectionEpoch = snapshot.connectionId
    ? (connectionSyncEpochs.get(snapshot.connectionId) ?? 0)
    : 0

  return currentConnectionEpoch === snapshot.connectionEpoch
}

function pruneConnectionEntries<T>(
  store: WritableAtom<Record<string, T>>,
  liveConnectionIds: ReadonlySet<string>,
  removedIds: Set<string>
): void {
  const current = store.get()
  const next: Record<string, T> = {}
  let changed = false

  for (const [key, value] of Object.entries(current)) {
    const cid = connectionIdFromPortalKey(key)

    if (cid && !liveConnectionIds.has(cid)) {
      removedIds.add(cid)
      changed = true
      continue
    }

    next[key] = value
  }

  if (changed) {
    store.set(next)
  }
}

/** Drop cached project and non-explicit shelf entries for gateways removed from the registry,
 *  and bump their sync epochs so any late in-flight responses are discarded. */
export function pruneRemovedPortalConnections(liveConnectionIds: ReadonlySet<string>): void {
  const removedIds = new Set<string>()

  if (registeredConnectionsSnapshot) {
    for (const previousId of registeredConnectionsSnapshot) {
      if (previousId !== 'local' && !liveConnectionIds.has(previousId)) {
        removedIds.add(previousId)
      }
    }
  }

  pruneConnectionEntries($portalNonExplicitShelfSessions, liveConnectionIds, removedIds)
  pruneConnectionEntries($portalProjectSessions, liveConnectionIds, removedIds)
  pruneRemovedPortalCarriedConnections(liveConnectionIds, removedIds, connectionIdFromPortalKey)

  for (const removedId of removedIds) {
    bumpPortalConnectionEpoch(removedId)
  }

  registeredConnectionsSnapshot = new Set(liveConnectionIds)
}

export interface BackendProjectTreeSummary {
  id: string
  sessionCount?: number | null
  sessionIds?: readonly string[] | null
  previewSessions?: readonly SessionInfo[] | null
  shelfSessions?: readonly SessionInfo[] | null
  hasMore?: boolean | null
  nextCursor?: string | null
}

export const $portalProjectSessions = atom<Record<string, PortalProjectBackendSessions>>({})

export interface PortalLocalProjectReads {
  /** Filed ids whose lookup failed transiently and are awaiting retry. */
  failedIds?: string[]
  /** True while a by-id lookup batch for this local-only project is in flight. */
  loading?: boolean
  /** `filedId` is the id the chat is filed under, which the read row may report under a later id. */
  rows: { filedId: string; row: SessionInfo; tombstones: SessionTombstoneGenerationSnapshot }[]
  sessionIds: string[]
}

/** Chats filed in a local-only project that `$sessions` had not loaded when the project was opened
 *  (read by id in `portal-projects-local`). Keyed like `$portalProjectSessions`; `sessionIds` are the
 *  filed ids already settled. Each row keeps the tombstone generations from before its read. */
export const $portalLocalProjectSessions = atom<Record<string, PortalLocalProjectReads>>({})

export function portalProjectCacheKey(owner: AgentSidebarOwner, projectId: string): string {
  return `${agentSidebarKey(owner)}::${projectId}`
}

/** Map of sessionId -> projectId from backend `projects.tree` / `projects.project_sessions` for one owner. */
export function backendProjectOwnerMapForAgent(
  cache: Readonly<Record<string, PortalProjectBackendSessions>>,
  owner: AgentSidebarOwner,
  validProjectIds: ReadonlySet<string>
): Map<string, string> {
  const prefix = `${agentSidebarKey(owner)}::`
  const out = new Map<string, string>()

  for (const [key, entry] of Object.entries(cache)) {
    if (!key.startsWith(prefix)) {
      continue
    }

    const projectId = key.slice(prefix.length)

    if (!validProjectIds.has(projectId)) {
      continue
    }

    for (const sid of entry.sessionIds) {
      if (sid && !out.has(sid)) {
        out.set(sid, projectId)
      }
    }
  }

  return out
}

function sameStringList(a: readonly string[], b: readonly string[]): boolean {
  return a.length === b.length && a.every((item, index) => item === b[index])
}

function tagOwnedSession(session: SessionInfo, owner: AgentSidebarOwner): SessionInfo {
  const profile = session.profile?.trim() || owner.profile || 'default'
  const connectionId = session.connection_id?.trim() || owner.connectionId || undefined

  return {
    ...session,
    profile,
    ...(connectionId ? { connection_id: connectionId } : {})
  }
}

function dedupeSessionsById(rows: readonly SessionInfo[]): SessionInfo[] {
  const seen = new Set<string>()
  const out: SessionInfo[] = []

  for (const row of rows) {
    if (row?.id && !seen.has(row.id)) {
      seen.add(row.id)
      out.push(row)
    }
  }

  return out
}

interface PagedPortalHeadInput {
  freshRows: SessionInfo[]
  freshSessionCount: number
  freshSessionIds: string[]
  hasMore: boolean
  loadingMore: boolean
  nextCursor: null | string
  removalSnapshot?: SessionTombstoneGenerationSnapshot
  shelfSessions: SessionInfo[]
}

function isCachedPortalRowRemoved(
  row: SessionInfo,
  removedNow: ReadonlySet<string>,
  snapshot: SessionTombstoneGenerationSnapshot | undefined
): boolean {
  return tombstoneRowIds(row).some(
    id => removedNow.has(id) || (snapshot !== undefined && sessionRemovalIntersected(snapshot, id))
  )
}

function collectRowIdentityIds(rows: readonly SessionInfo[]): Set<string> {
  return new Set(rows.flatMap(row => tombstoneRowIds(row)).filter(Boolean))
}

function rowSharesIdentity(row: SessionInfo, ids: ReadonlySet<string>): boolean {
  return tombstoneRowIds(row).some(id => Boolean(id) && ids.has(id))
}

/** Counts rows that share no identity with an earlier row, so repeated copies and lineage aliases
 *  of one conversation count once. */
function countDistinctConversations(rows: readonly SessionInfo[]): number {
  const seenIds = new Set<string>()
  let count = 0

  for (const row of rows) {
    if (!rowSharesIdentity(row, seenIds)) {
      count += 1
    }

    for (const id of tombstoneRowIds(row)) {
      if (id) {
        seenIds.add(id)
      }
    }
  }

  return count
}

interface PagedTailContext {
  hadLoadedTail: boolean
  locallyRemovedCount: number
  removedNow: ReadonlySet<string>
  survivingPrev: readonly SessionInfo[]
}

/** True when a head refresh makes the cached older tail stale: the backend total shrank by more
 *  than local removals explain, or, for an exhausted cache with a loaded tail, the total grew past
 *  the cached baseline and the cached conversations plus the reply's page 1 and shelf still fall
 *  short of the new total. */
function isStalePagedTail(
  prev: PortalProjectBackendSessions | undefined,
  input: PagedPortalHeadInput,
  ctx: PagedTailContext
): boolean {
  if (prev === undefined) {
    return false
  }

  const unexpectedShrink = input.freshSessionCount < Math.max(0, prev.sessionCount - ctx.locallyRemovedCount)
  // A live delta can insert a chat without updating `sessionCount`, so the distinct surviving cached
  // conversation count floors the baseline. Once the total grows past it, reopen paging if the cached
  // conversations plus every conversation in this reply still cannot account for the new total.
  const survivingKnownRows = [
    ...ctx.survivingPrev,
    ...(prev.shelfSessions ?? []).filter(
      row => !isCachedPortalRowRemoved(row, ctx.removedNow, prev.tailRemovalSnapshot)
    )
  ]
  const growthBaseline = Math.max(prev.sessionCount, countDistinctConversations(survivingKnownRows))
  const unexplainedGrowth =
    prev.hasMore === false &&
    ctx.hadLoadedTail &&
    input.freshSessionCount > growthBaseline &&
    countDistinctConversations([...survivingKnownRows, ...input.freshRows, ...input.shelfSessions]) <
      input.freshSessionCount

  return unexpectedShrink || unexplainedGrowth
}

/** Single pure reducer for first-page paged merges (used by both `projects.tree` and forced
 *  `projects.project_sessions` head refreshes). Drops locally removed rows across tombstone clears,
 *  drops stale tails (`isStalePagedTail`), and resets to page 1 + fresh cursor when a >=page-size
 *  burst leaves no overlap with previously loaded rows (preventing permanent gaps). */
function mergePagedPortalProjectHead(
  prev: PortalProjectBackendSessions | undefined,
  input: PagedPortalHeadInput
): PortalProjectBackendSessions {
  const removedNow = $removedSessionIds.get()
  const freshRows = input.freshRows.filter(row => !isCachedPortalRowRemoved(row, removedNow, input.removalSnapshot))
  const shelfSessions = input.shelfSessions.filter(
    row => !isCachedPortalRowRemoved(row, removedNow, input.removalSnapshot)
  )
  const freshIds = collectRowIdentityIds(freshRows)
  const prevRows = prev?.sessions ?? []
  const prevSnapshot = prev?.tailRemovalSnapshot
  const hadLoadedTail = prevRows.length > freshRows.length
  const survivingPrev = hadLoadedTail
    ? prevRows.filter(row => !isCachedPortalRowRemoved(row, removedNow, prevSnapshot))
    : []
  const locallyRemovedCount = hadLoadedTail ? prevRows.length - survivingPrev.length : 0
  const prevIds = new Set(survivingPrev.map(row => row.id))
  const overlapsPrev = freshRows.some(row => prevIds.has(row.id))
  const contiguous = !input.hasMore || overlapsPrev
  const staleTail = isStalePagedTail(prev, input, { hadLoadedTail, locallyRemovedCount, removedNow, survivingPrev })
  const freshShelfByIdentity = new Map<string, SessionInfo>()

  for (const row of shelfSessions) {
    for (const id of tombstoneRowIds(row)) {
      if (id) {
        freshShelfByIdentity.set(id, row)
      }
    }
  }

  const olderTail =
    hadLoadedTail && contiguous && !staleTail
      ? survivingPrev
          .filter(row => !rowSharesIdentity(row, freshIds))
          .map(row => {
            for (const id of tombstoneRowIds(row)) {
              const refreshed = freshShelfByIdentity.get(id)

              if (refreshed) {
                return refreshed
              }
            }

            return row
          })
      : []
  const keptOlderTail = olderTail.length > 0
  const mergedSessions = keptOlderTail ? dedupeSessionsById([...freshRows, ...olderTail]) : freshRows
  const hasMore = keptOlderTail ? Boolean(prev?.hasMore) : input.hasMore
  const nextCursor = keptOlderTail ? (prev?.nextCursor ?? null) : input.nextCursor
  const combinedIds = Array.from(
    new Set([...input.freshSessionIds, ...mergedSessions.map(row => row.id), ...shelfSessions.map(row => row.id)])
  )
  const tailRemovalSnapshot = keptOlderTail
    ? (prevSnapshot ?? input.removalSnapshot ?? captureSessionTombstoneGenerations())
    : (input.removalSnapshot ?? captureSessionTombstoneGenerations())

  return {
    failed: false,
    hasMore,
    loading: false,
    loadingMore: input.loadingMore,
    nextCursor,
    paged: true,
    sessionCount: Math.max(mergedSessions.length, input.freshSessionCount),
    sessionIds: combinedIds,
    sessions: mergedSessions,
    shelfSessions,
    tailRemovalSnapshot
  }
}

function buildPagedPortalProjectEntry(
  owner: AgentSidebarOwner,
  node: BackendProjectTreeSummary,
  prev: PortalProjectBackendSessions | undefined,
  sessionIds: string[],
  sessionCount: number,
  removalSnapshot?: SessionTombstoneGenerationSnapshot
): PortalProjectBackendSessions {
  const freshRows = dedupeSessionsById((node.previewSessions ?? []).map(row => tagOwnedSession(row, owner)))
  const shelfSessions = dedupeSessionsById((node.shelfSessions ?? []).map(row => tagOwnedSession(row, owner)))

  return mergePagedPortalProjectHead(prev, {
    freshRows,
    freshSessionCount: sessionCount,
    freshSessionIds: sessionIds,
    hasMore: Boolean(node.hasMore),
    loadingMore: prev?.loadingMore ?? false,
    nextCursor: node.nextCursor ?? null,
    removalSnapshot,
    shelfSessions
  })
}

/** Merge authoritative `projects.tree` counts and session IDs for one owner into `$portalProjectSessions`.
 *  Preserves already-hydrated `sessions` rows and returns hydrated project IDs whose backend session set changed.
 *  When a node carries S4 paging metadata (`hasMore` boolean), seeds or head-merges page 1 + `shelfSessions`
 *  directly so expanding the project needs no second RPC and already-loaded older pages stay intact. */
export function applyBackendProjectTreeCounts(
  owner: AgentSidebarOwner,
  nodes: readonly BackendProjectTreeSummary[],
  removalSnapshot?: SessionTombstoneGenerationSnapshot
): string[] {
  const prefix = `${agentSidebarKey(owner)}::`
  const current = $portalProjectSessions.get()
  const next: Record<string, PortalProjectBackendSessions> = {}
  const seenKeys = new Set<string>()
  const changedHydratedIds: string[] = []
  let changed = false

  for (const [key, value] of Object.entries(current)) {
    if (!key.startsWith(prefix)) {
      next[key] = value
    }
  }

  for (const node of nodes) {
    if (!node.id) {
      continue
    }

    const key = `${prefix}${node.id}`
    seenKeys.add(key)
    const sessionIds = Array.isArray(node.sessionIds) ? node.sessionIds.filter(Boolean) : []
    const sessionCount =
      typeof node.sessionCount === 'number' && Number.isFinite(node.sessionCount)
        ? Math.max(0, node.sessionCount)
        : sessionIds.length
    const prev = current[key]

    if (typeof node.hasMore === 'boolean') {
      changed = true
      next[key] = buildPagedPortalProjectEntry(owner, node, prev, sessionIds, sessionCount, removalSnapshot)
      continue
    }

    if (prev) {
      const idsChanged = !sameStringList(prev.sessionIds, sessionIds)
      const countChanged = prev.sessionCount !== sessionCount

      if (!idsChanged && !countChanged) {
        next[key] = prev
      } else {
        changed = true
        next[key] = { ...prev, sessionCount, sessionIds }

        if (prev.sessions !== null && (idsChanged || countChanged)) {
          changedHydratedIds.push(node.id)
        }
      }
    } else {
      changed = true
      next[key] = {
        failed: false,
        loading: false,
        sessionCount,
        sessionIds,
        sessions: null
      }
    }
  }

  for (const key of Object.keys(current)) {
    if (key.startsWith(prefix) && !seenKeys.has(key)) {
      changed = true
    }
  }

  if (changed) {
    $portalProjectSessions.set(next)
  }

  return changedHydratedIds
}

export function setPortalProjectSessionsLoading(owner: AgentSidebarOwner, projectId: string, loading: boolean): void {
  const key = portalProjectCacheKey(owner, projectId)
  const current = $portalProjectSessions.get()
  const prev = current[key]

  if (prev?.loading === loading && !prev.failed) {
    return
  }

  $portalProjectSessions.set({
    ...current,
    [key]: prev
      ? { ...prev, failed: false, loading }
      : { failed: false, loading, sessionCount: 0, sessionIds: [], sessions: null }
  })
}

export function setPortalProjectSessionsLoadingMore(
  owner: AgentSidebarOwner,
  projectId: string,
  loadingMore: boolean
): void {
  const key = portalProjectCacheKey(owner, projectId)
  const current = $portalProjectSessions.get()
  const prev = current[key]

  if (!prev || prev.loadingMore === loadingMore) {
    return
  }

  $portalProjectSessions.set({
    ...current,
    [key]: { ...prev, loadingMore }
  })
}

export interface PortalProjectPagingMeta {
  hasMore?: boolean
  nextCursor?: null | string
  removalSnapshot?: SessionTombstoneGenerationSnapshot
  shelfSessions?: SessionInfo[]
}

export function setPortalProjectSessionsLoaded(
  owner: AgentSidebarOwner,
  projectId: string,
  sessions: SessionInfo[],
  sessionIds: string[],
  sessionCount: number,
  paging?: PortalProjectPagingMeta
): void {
  const key = portalProjectCacheKey(owner, projectId)
  const current = $portalProjectSessions.get()
  const prev = current[key]
  const isPaged = paging !== undefined && typeof paging.hasMore === 'boolean'

  if (isPaged) {
    $portalProjectSessions.set({
      ...current,
      [key]: mergePagedPortalProjectHead(prev, {
        freshRows: sessions,
        freshSessionCount: sessionCount,
        freshSessionIds: sessionIds,
        hasMore: Boolean(paging.hasMore),
        loadingMore: false,
        nextCursor: paging.nextCursor ?? null,
        removalSnapshot: paging.removalSnapshot,
        shelfSessions: paging.shelfSessions ?? prev?.shelfSessions ?? []
      })
    })
    return
  }

  $portalProjectSessions.set({
    ...current,
    [key]: {
      failed: false,
      hasMore: false,
      loading: false,
      loadingMore: false,
      nextCursor: null,
      paged: false,
      sessionCount,
      sessionIds,
      sessions
    }
  })
}

/** Append one cursor-fetched page onto an already-loaded project entry, deduplicating by session id.
 *  When `expectedCursor` is supplied, ignores stale replies whose cursor no longer matches `prev.nextCursor`
 *  so a concurrent head refresh never loses rows between pages; returns whether the page was applied. */
export function appendPortalProjectSessionsPage(
  owner: AgentSidebarOwner,
  projectId: string,
  pageRows: SessionInfo[],
  meta: {
    expectedCursor?: string
    hasMore: boolean
    nextCursor: null | string
    removalSnapshot?: SessionTombstoneGenerationSnapshot
    sessionCount: number
    sessionIds: string[]
  }
): boolean {
  const key = portalProjectCacheKey(owner, projectId)
  const current = $portalProjectSessions.get()
  const prev = current[key]

  if (meta.expectedCursor !== undefined && (!prev || prev.nextCursor !== meta.expectedCursor)) {
    if (prev?.loadingMore) {
      $portalProjectSessions.set({ ...current, [key]: { ...prev, loadingMore: false } })
    }

    return false
  }

  const removedNow = $removedSessionIds.get()
  const prevSnapshot = prev?.tailRemovalSnapshot
  const survivingPrev = (prev?.sessions ?? []).filter(row => !isCachedPortalRowRemoved(row, removedNow, prevSnapshot))
  const survivingPage = pageRows.filter(row => !isCachedPortalRowRemoved(row, removedNow, meta.removalSnapshot))
  const merged = dedupeSessionsById([...survivingPrev, ...survivingPage])
  const shelfSessions = (prev?.shelfSessions ?? []).filter(
    row => !isCachedPortalRowRemoved(row, removedNow, prevSnapshot)
  )
  const combinedIds = Array.from(
    new Set([
      ...(prev?.sessionIds ?? []),
      ...meta.sessionIds,
      ...merged.map(row => row.id),
      ...shelfSessions.map(row => row.id)
    ])
  )

  $portalProjectSessions.set({
    ...current,
    [key]: {
      failed: false,
      hasMore: meta.hasMore,
      loading: false,
      loadingMore: false,
      nextCursor: meta.nextCursor,
      paged: true,
      sessionCount: Math.max(merged.length, meta.sessionCount),
      sessionIds: combinedIds,
      sessions: merged,
      shelfSessions,
      tailRemovalSnapshot: prevSnapshot ?? meta.removalSnapshot ?? captureSessionTombstoneGenerations()
    }
  })

  return true
}

/** Forget a project's fetched rows after its members changed while it was collapsed, so opening it
 *  fetches them again instead of showing the old list. The tree sync that found the change
 *  succeeded, so an earlier failed refresh no longer blocks that fetch. */
export function markPortalProjectSessionsStale(owner: AgentSidebarOwner, projectId: string): void {
  const key = portalProjectCacheKey(owner, projectId)
  const current = $portalProjectSessions.get()
  const entry = current[key]

  if (entry?.sessions) {
    $portalProjectSessions.set({ ...current, [key]: { ...entry, failed: false, sessions: null } })
  }
}

export function setPortalProjectSessionsFailed(owner: AgentSidebarOwner, projectId: string): void {
  const key = portalProjectCacheKey(owner, projectId)
  const current = $portalProjectSessions.get()
  const prev = current[key]
  $portalProjectSessions.set({
    ...current,
    [key]: prev
      ? { ...prev, failed: true, loading: false }
      : { failed: true, loading: false, sessionCount: 0, sessionIds: [], sessions: null }
  })
}

export function dropPortalProjectSessions(owner: AgentSidebarOwner, projectId: string): void {
  const key = portalProjectCacheKey(owner, projectId)
  const current = $portalProjectSessions.get()

  if (!Object.hasOwn(current, key)) {
    return
  }

  const { [key]: _dropped, ...rest } = current
  $portalProjectSessions.set(rest)
}

export interface MergedPortalProjectView {
  sessions: SessionInfo[]
  count: number
  loading: boolean
  hydrated: boolean
  failed: boolean
  hasMore: boolean
  loadingMore: boolean
}

function sessionTimestamp(row: Pick<SessionInfo, 'last_active' | 'started_at'>): number {
  return Number(row.last_active || row.started_at || 0)
}

function computePagedPortalProjectCount(params: {
  allAgentSessionsById: ReadonlyMap<string, SessionInfo>
  backendEntry: PortalProjectBackendSessions
  backendOwnerMap?: ReadonlyMap<string, string>
  backendRows: readonly SessionInfo[]
  excludedByState: (
    id: string,
    row?: Pick<SessionInfo, 'archived' | 'connection_id' | 'cwd' | 'id' | 'profile' | 'project_id'>
  ) => boolean
  loadedProjectSessions: readonly SessionInfo[]
  mergedById: ReadonlyMap<string, SessionInfo>
  projectId: string
  visibleCount: number
}): number {
  const {
    allAgentSessionsById,
    backendEntry,
    backendOwnerMap,
    backendRows,
    excludedByState,
    loadedProjectSessions,
    mergedById,
    projectId,
    visibleCount
  } = params
  const knownBackendRows = new Map<string, SessionInfo | undefined>()

  for (const id of backendEntry.sessionIds) {
    if (id) {
      knownBackendRows.set(id, undefined)
    }
  }

  for (const row of backendRows) {
    if (row.id) {
      knownBackendRows.set(row.id, row)
    }
  }

  const excludedBackendIds = new Set<string>()

  for (const [id, row] of knownBackendRows) {
    if (excludedByState(id, row)) {
      excludedBackendIds.add(id)
    }
  }

  for (const [id, liveRow] of allAgentSessionsById) {
    if (excludedBackendIds.has(id) || knownBackendRows.has(id)) {
      continue
    }

    const ownedHere =
      liveRow.project_id === projectId || (backendOwnerMap?.get(id) === projectId && liveRow.project_id !== '')

    if (ownedHere && excludedByState(id, liveRow)) {
      excludedBackendIds.add(id)
    }
  }

  // On the final page (`hasMore === false`), the backend's `sessionCount` can already include
  // mid-scroll live arrivals that weren't walked in earlier pages — adding `liveAddedCount`
  // would double-count them. Use the greater of authoritative backend total minus exclusions
  // and `visibleCount` instead.
  if (!backendEntry.hasMore) {
    return Math.max(visibleCount, backendEntry.sessionCount - excludedBackendIds.size)
  }

  let liveAddedCount = 0

  for (const row of loadedProjectSessions) {
    if (mergedById.has(row.id) && !knownBackendRows.has(row.id)) {
      liveAddedCount += 1
    }
  }

  return Math.max(visibleCount, backendEntry.sessionCount - excludedBackendIds.size + liveAddedCount)
}

function buildHydratedPortalProjectView(params: {
  allAgentSessionsById: ReadonlyMap<string, SessionInfo>
  backendEntry: PortalProjectBackendSessions
  backendOwnerMap?: ReadonlyMap<string, string>
  excludedByState: (
    id: string,
    row?: Pick<SessionInfo, 'archived' | 'connection_id' | 'cwd' | 'id' | 'profile' | 'project_id'>
  ) => boolean
  filtering?: boolean
  filterSession?: (row: SessionInfo) => boolean
  loadedProjectSessions: readonly SessionInfo[]
  mergedById: Map<string, SessionInfo>
  projectId: string
}): MergedPortalProjectView {
  const {
    allAgentSessionsById,
    backendEntry,
    backendOwnerMap,
    excludedByState,
    filtering,
    filterSession,
    loadedProjectSessions,
    mergedById,
    projectId
  } = params
  const extra: SessionInfo[] = []
  const backendRows = [...(backendEntry.sessions ?? []), ...(backendEntry.shelfSessions ?? [])]

  for (const row of backendRows) {
    if (mergedById.has(row.id) || excludedByState(row.id, row)) {
      continue
    }

    if (filterSession && !filterSession(row)) {
      continue
    }

    mergedById.set(row.id, row)
    extra.push(row)
  }

  extra.sort((a, b) => sessionTimestamp(b) - sessionTimestamp(a))
  const sessions = [...loadedProjectSessions.filter(row => mergedById.has(row.id)), ...extra]
  const hasMore = Boolean(backendEntry.hasMore)
  const count =
    (hasMore || Boolean(backendEntry.paged)) && !filtering
      ? computePagedPortalProjectCount({
          allAgentSessionsById,
          backendEntry,
          backendOwnerMap,
          backendRows,
          excludedByState,
          loadedProjectSessions,
          mergedById,
          projectId,
          visibleCount: sessions.length
        })
      : sessions.length

  return {
    count,
    failed: backendEntry.failed,
    hasMore,
    hydrated: true,
    loading: backendEntry.loading,
    loadingMore: Boolean(backendEntry.loadingMore),
    sessions
  }
}

/** Merge live `$sessions` rows with lazily hydrated `projects.project_sessions` rows and
 *  compute the exact folder count (applying tombstones, archive state, pins, detaches, and moves). */
export function mergePortalProjectView(params: {
  agentProjects: AgentPortalProjects
  project: PortalProject
  loadedProjectSessions: readonly SessionInfo[]
  allAgentSessionsById: ReadonlyMap<string, SessionInfo>
  backendEntry: PortalProjectBackendSessions | undefined
  backendOwnerMap?: ReadonlyMap<string, string>
  backendSupportsProjectId?: boolean
  optimisticMap?: Readonly<Record<string, string | null | undefined>>
  owner?: AgentSidebarOwner
  removedIds: ReadonlySet<string>
  archivedIds: ReadonlySet<string>
  isPinned: (id: string, row?: Pick<SessionInfo, 'connection_id' | 'id' | 'profile'>) => boolean
  searching: boolean
  filtering?: boolean
  filterSession?: (row: SessionInfo) => boolean
}): MergedPortalProjectView {
  const {
    agentProjects,
    allAgentSessionsById,
    archivedIds,
    backendEntry,
    backendOwnerMap,
    backendSupportsProjectId,
    filtering,
    filterSession,
    isPinned,
    loadedProjectSessions,
    optimisticMap,
    owner,
    project,
    removedIds,
    searching
  } = params
  // An unsaved draft is never a project member: it has no session row and
  // settles no project count, so it must not inflate this view's totals.
  const projectSessions = loadedProjectSessions.filter(row => !row.provisional)
  if (searching || (project.backend && !backendEntry)) {
    return {
      count: projectSessions.length,
      failed: false,
      hasMore: false,
      hydrated: searching,
      loading: false,
      loadingMore: false,
      sessions: [...projectSessions]
    }
  }

  const optimisticFor = (id: string): string | null | undefined =>
    owner && optimisticMap ? optimisticMap[portalOptimisticKey(owner, id)] : undefined

  const excludedByState = (
    id: string,
    row?: Pick<SessionInfo, 'archived' | 'connection_id' | 'cwd' | 'id' | 'profile' | 'project_id'>
  ) => {
    if (!id || removedIds.has(id) || archivedIds.has(id) || row?.archived || isPinned(id, row)) {
      return true
    }

    const optimistic = optimisticFor(id)
    const live = findLiveSessionByIdentity(allAgentSessionsById, id)

    if (live && (removedIds.has(live.id) || archivedIds.has(live.id) || live.archived || isPinned(live.id, live))) {
      return true
    }

    return isSessionExcludedFromProject({
      agentProjects,
      backendOwnerMap,
      backendSupportsProjectId,
      id,
      live,
      optimistic,
      projectId: project.id,
      row
    })
  }

  const mergedById = seedMergedLiveRows({
    archivedIds,
    backendEntry,
    filtering,
    loadedProjectSessions: projectSessions,
    optimisticFor,
    projectId: project.id,
    removedIds
  })

  if (backendEntry && backendEntry.sessions !== null) {
    const view = buildHydratedPortalProjectView({
      allAgentSessionsById,
      backendEntry,
      backendOwnerMap,
      excludedByState,
      filtering,
      filterSession,
      loadedProjectSessions: projectSessions,
      mergedById,
      projectId: project.id
    })

    if (project.backend || filtering) {
      return view
    }

    const unfetched = countUnfetchedLocalProjectIds({
      attemptedIds: new Set(backendEntry.sessionIds),
      excludedByState,
      projectId: project.id,
      sessionProject: agentProjects.sessionProject,
      shownIdentities: collectRowIdentityIds(view.sessions)
    })

    return unfetched > 0 ? { ...view, count: view.count + unfetched } : view
  }

  const loading = backendEntry?.loading ?? false
  const baseFlags = {
    failed: backendEntry?.failed ?? false,
    hasMore: Boolean(backendEntry?.hasMore),
    loading,
    loadingMore: Boolean(backendEntry?.loadingMore)
  }

  if (filtering) {
    const sessions = projectSessions.filter(row => mergedById.has(row.id))

    return { ...baseFlags, count: sessions.length, hydrated: false, sessions }
  }

  const candidateIds = project.backend
    ? (backendEntry?.sessionIds ?? [])
    : localFiledSessionIdsForProject(agentProjects.sessionProject, project.id)
  const counted = countUnhydratedPortalProjectIds({
    candidateIds,
    excludedByState,
    loadedIdentities: collectRowIdentityIds([...mergedById.values()]),
    mergedKeys: mergedById.keys()
  })
  const overflow =
    project.backend && backendEntry ? Math.max(0, backendEntry.sessionCount - backendEntry.sessionIds.length) : 0

  return {
    ...baseFlags,
    count: counted + overflow,
    hydrated: !project.backend && !loading && counted === mergedById.size,
    sessions: [...mergedById.values()]
  }
}

function findActivePortalProject(entry: AgentPortalProjects, id: string): PortalProject | undefined {
  return entry.projects.find(project => project.id === id && !project.archived)
}

function isSessionExcludedFromProject(params: {
  agentProjects: AgentPortalProjects
  backendOwnerMap?: ReadonlyMap<string, string>
  backendSupportsProjectId?: boolean
  id: string
  live?: SessionInfo
  optimistic: string | null | undefined
  projectId: string
  row?: Pick<SessionInfo, 'cwd' | 'git_repo_root' | 'id' | 'project_id'>
}): boolean {
  const { agentProjects, backendOwnerMap, backendSupportsProjectId, id, live, optimistic, projectId, row } = params

  if (optimistic !== undefined && optimistic !== null) {
    return optimistic === DETACHED_PORTAL_PROJECT || optimistic !== projectId
  }

  if (optimistic === undefined && !backendSupportsProjectId) {
    const explicit = agentProjects.sessionProject[id]

    if (explicit === DETACHED_PORTAL_PROJECT || (explicit && explicit !== projectId)) {
      return true
    }
  }

  const probe = live ?? (row && (optimistic === null || Object.hasOwn(row, 'project_id')) ? row : undefined)

  if (!probe) {
    return false
  }

  return (
    resolvePortalProjectForSession(agentProjects, probe, backendOwnerMap, {
      backendSupportsProjectId: backendSupportsProjectId ?? Object.hasOwn(probe, 'project_id'),
      optimistic
    }) !== projectId
  )
}

/** Resolve an explicit override (optimistic, backend `project_id`, or eligible localStorage entry).
 *  Returns a project id, `null` (explicitly detached), or `undefined` to fall through to folder inference. */
function resolveExplicitPortalProject(
  entry: AgentPortalProjects,
  session: { _lineage_ids?: null | string[]; _lineage_root_id?: null | string; id: string; project_id?: string | null },
  supportsBackend: boolean,
  optimistic: string | null | undefined
): string | null | undefined {
  if (optimistic !== undefined) {
    if (optimistic === DETACHED_PORTAL_PROJECT) {
      return null
    }

    return typeof optimistic === 'string' && findActivePortalProject(entry, optimistic) ? optimistic : undefined
  }

  if (Object.hasOwn(session, 'project_id') && session.project_id !== undefined) {
    if (session.project_id === DETACHED_PORTAL_PROJECT) {
      return null
    }

    if (typeof session.project_id === 'string' && findActivePortalProject(entry, session.project_id)) {
      return session.project_id
    }
  }

  const explicit = explicitLocalSessionFiling(entry.sessionProject, session)

  if (!supportsBackend) {
    if (explicit === DETACHED_PORTAL_PROJECT) {
      return null
    }

    return explicit && findActivePortalProject(entry, explicit) ? explicit : undefined
  }

  if (explicit && explicit !== DETACHED_PORTAL_PROJECT) {
    const localTarget = findActivePortalProject(entry, explicit)

    if (localTarget && !localTarget.backend) {
      return localTarget.id
    }
  }

  return undefined
}

/** Resolve which active project owns a session (parity with `tui_gateway/project_tree.py`):
 *  1. In-flight optimistic local write (until settled).
 *  2. Authoritative backend `session.project_id`: `""` -> loose (Home); active project id -> that project.
 *  3. Local `localStorage` fallback strictly for local-only (`!backend`) projects or older backends
 *     lacking `project_id` support.
 *  4. Otherwise (`project_id` is `null`, absent, or points to an archived/deleted project):
 *     deepest active workspace folder match across `[cwd, git_repo_root]` -> `backendOwnerMap` -> null. */
export function resolvePortalProjectForSession(
  entry: AgentPortalProjects,
  session: {
    _lineage_ids?: null | string[]
    _lineage_root_id?: null | string
    id: string
    cwd?: string | null
    git_repo_root?: string | null
    project_id?: string | null
  },
  backendOwnerMap?: ReadonlyMap<string, string>,
  options?: { optimistic?: string | null; backendSupportsProjectId?: boolean }
): string | null {
  const supportsBackend = options?.backendSupportsProjectId ?? Object.hasOwn(session, 'project_id')
  const explicit = resolveExplicitPortalProject(entry, session, supportsBackend, options?.optimistic)

  if (explicit !== undefined) {
    return explicit
  }

  const folderOwner = matchActiveFolderPortalProject(entry.projects, [session.cwd, session.git_repo_root])

  if (folderOwner) {
    return folderOwner
  }

  const backendId = backendOwnerMap?.get(session.id)

  return backendId && findActivePortalProject(entry, backendId) ? backendId : null
}

export function projectInfoToPortalProject(project: BackendProjectRecord): PortalProject {
  const folders = (project.folders ?? [])
    .map(folder => folder.path?.trim())
    .filter((folder): folder is string => Boolean(folder))
  const primary = project.primary_path?.trim() || folders[0] || null

  if (primary && !folders.includes(primary)) {
    folders.unshift(primary)
  }

  return {
    ...(project.archived ? { archived: true } : {}),
    backend: true,
    color: project.color ?? null,
    createdAt: project.created_at ?? Date.now(),
    ...(folders.length > 0 ? { folders } : {}),
    icon: project.icon ?? null,
    id: project.id,
    name: project.name || project.id,
    ...(Array.isArray(project.agents)
      ? { agents: Array.from(new Set(project.agents.filter(agent => typeof agent === 'string' && !!agent.trim()))) }
      : {}),
    ...(primary ? { path: primary } : {})
  }
}

function projectSignature(project: PortalProject): string {
  return JSON.stringify([
    project.id,
    project.name,
    project.path ?? null,
    project.folders ?? null,
    project.color ?? null,
    project.icon ?? null,
    project.agents ?? null,
    Boolean(project.backend),
    Boolean(project.archived)
  ])
}

function entriesEqual(a: AgentPortalProjects, b: AgentPortalProjects): boolean {
  if (a.projects.length !== b.projects.length) {
    return false
  }

  for (let i = 0; i < a.projects.length; i += 1) {
    if (projectSignature(a.projects[i]) !== projectSignature(b.projects[i])) {
      return false
    }
  }

  const aKeys = Object.keys(a.sessionProject)
  const bKeys = Object.keys(b.sessionProject)

  if (aKeys.length !== bKeys.length) {
    return false
  }

  return aKeys.every(key => a.sessionProject[key] === b.sessionProject[key])
}

/** Merge authoritative backend projects (`projects.list`) into an agent's cached project list.
 *  Preserves any local-only (`!backend`) fallback projects and valid manual session assignments.
 *  Skips writing `$portalAgentProjects` when nothing semantically changed. */
export function mergeBackendPortalProjects(
  owner: AgentSidebarOwner,
  backendProjects: readonly BackendProjectRecord[]
): void {
  const entry = agentPortalProjectsFor($portalAgentProjects.get(), owner)
  const mapped = backendProjects.map(projectInfoToPortalProject)
  const backendIds = new Set(mapped.map(project => project.id))
  const localOnly = entry.projects.filter(project => !project.backend && !backendIds.has(project.id))
  const merged = [...mapped, ...localOnly]
  const validIds = new Set(merged.map(project => project.id))
  const sessionProject: Record<string, string> = {}

  for (const [sessionId, projectId] of Object.entries(entry.sessionProject)) {
    if (projectId === DETACHED_PORTAL_PROJECT || validIds.has(projectId)) {
      sessionProject[sessionId] = projectId
    }
  }

  const next = { projects: merged, sessionProject }

  if (entriesEqual(entry, next)) {
    return
  }

  updateAgentEntry(owner, next)
}
export function upsertPortalProject(
  owner: AgentSidebarOwner,
  project: PortalProject,
  moveSessionId?: string
): CreatePortalProjectResult {
  const entry = agentPortalProjectsFor($portalAgentProjects.get(), owner)
  const previousProjectId = moveSessionId ? entry.sessionProject[moveSessionId] : undefined
  const exists = entry.projects.some(existing => existing.id === project.id)
  const projects = exists
    ? entry.projects.map(existing => (existing.id === project.id ? project : existing))
    : [...entry.projects, project]
  const sessionProject = moveSessionId ? { ...entry.sessionProject, [moveSessionId]: project.id } : entry.sessionProject

  updateAgentEntry(owner, { projects, sessionProject })

  if (moveSessionId) {
    setPortalProjectExpanded(project.id, true)
  }

  return { previousProjectId, project }
}

export function patchPortalProject(
  owner: AgentSidebarOwner,
  projectId: string,
  patch: Partial<Pick<PortalProject, 'agents' | 'color' | 'folders' | 'icon' | 'name' | 'path'>>
): boolean {
  const entry = agentPortalProjectsFor($portalAgentProjects.get(), owner)

  if (!entry.projects.some(project => project.id === projectId)) {
    return false
  }

  updateAgentEntry(owner, {
    ...entry,
    projects: entry.projects.map(project => (project.id === projectId ? { ...project, ...patch } : project))
  })

  return true
}
function updateAgentEntry(owner: AgentSidebarOwner, next: AgentPortalProjects): void {
  const key = agentSidebarKey(owner)
  const current = $portalAgentProjects.get()

  if (next.projects.length === 0) {
    if (!Object.hasOwn(current, key)) {
      return
    }

    const { [key]: _dropped, ...rest } = current
    $portalAgentProjects.set(rest)

    return
  }

  $portalAgentProjects.set({ ...current, [key]: next })
}

export interface CreatePortalProjectResult {
  project: PortalProject
  previousProjectId: string | undefined
}

export function createPortalProject(
  owner: AgentSidebarOwner,
  rawName: string,
  moveSessionId?: string,
  folder?: string | null
): CreatePortalProjectResult | null {
  const name = rawName.trim()

  if (!name || name.length > PORTAL_PROJECT_NAME_MAX) {
    return null
  }

  const id = `pp_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 7)}`
  const trimmedFolder = folder?.trim() || null
  const project: PortalProject = {
    createdAt: Date.now(),
    ...(trimmedFolder ? { folders: [trimmedFolder], path: trimmedFolder } : {}),
    id,
    name
  }

  return upsertPortalProject(owner, project, moveSessionId)
}

export function deletePortalProject(
  owner: AgentSidebarOwner,
  projectId: string,
  restoreMove?: { sessionId: string; previousProjectId?: string }
): void {
  const entry = agentPortalProjectsFor($portalAgentProjects.get(), owner)
  const projects = entry.projects.filter(project => project.id !== projectId)
  const sessionProject: Record<string, string> = {}

  for (const [sessionId, assignedId] of Object.entries(entry.sessionProject)) {
    if (assignedId !== projectId) {
      sessionProject[sessionId] = assignedId
    }
  }

  if (restoreMove?.previousProjectId && projects.some(p => p.id === restoreMove.previousProjectId)) {
    sessionProject[restoreMove.sessionId] = restoreMove.previousProjectId
  }

  updateAgentEntry(owner, { projects, sessionProject })

  const expanded = $portalProjectExpanded.get()

  if (Object.hasOwn(expanded, projectId)) {
    const { [projectId]: _dropped, ...rest } = expanded
    $portalProjectExpanded.set(rest)
  }
}

export function moveSessionToPortalProject(
  owner: AgentSidebarOwner,
  sessionId: string,
  projectId: string | null,
  options?: { detach?: boolean }
): string | undefined {
  const entry = agentPortalProjectsFor($portalAgentProjects.get(), owner)
  const rawPrevious = entry.sessionProject[sessionId]
  const previousProjectId = rawPrevious && rawPrevious !== DETACHED_PORTAL_PROJECT ? rawPrevious : undefined

  if (projectId === null) {
    if (options?.detach) {
      if (rawPrevious === DETACHED_PORTAL_PROJECT) {
        return previousProjectId
      }

      updateAgentEntry(owner, {
        ...entry,
        sessionProject: { ...entry.sessionProject, [sessionId]: DETACHED_PORTAL_PROJECT }
      })

      return previousProjectId
    }

    if (rawPrevious === undefined) {
      return undefined
    }

    const { [sessionId]: _removed, ...rest } = entry.sessionProject
    updateAgentEntry(owner, { ...entry, sessionProject: rest })

    return previousProjectId
  }

  if (!entry.projects.some(project => project.id === projectId)) {
    return previousProjectId
  }

  updateAgentEntry(owner, {
    ...entry,
    sessionProject: { ...entry.sessionProject, [sessionId]: projectId }
  })
  setPortalProjectExpanded(projectId, true)

  return previousProjectId
}

export function renamePortalProject(owner: AgentSidebarOwner, projectId: string, rawName: string): boolean {
  const name = rawName.trim()

  if (!name || name.length > PORTAL_PROJECT_NAME_MAX) {
    return false
  }

  const entry = agentPortalProjectsFor($portalAgentProjects.get(), owner)

  if (!entry.projects.some(project => project.id === projectId)) {
    return false
  }

  updateAgentEntry(owner, {
    ...entry,
    projects: entry.projects.map(project => (project.id === projectId ? { ...project, name } : project))
  })

  return true
}

export function setPortalProjectExpanded(projectId: string, open: boolean): void {
  $portalProjectExpanded.set({ ...$portalProjectExpanded.get(), [projectId]: open })
}

/** The user just moved the chat on screen from folder `from` to `to`: open the project `to`
 *  files it under in `owner`'s block, as a move through the project menu does. A collapsed
 *  project renders none of its chats, so the moved chat would otherwise have no row. Only a
 *  move into another project opens one: a folder change inside the same project, or a folder
 *  restored at boot (which never runs this), leaves a project the user collapsed as it is.
 *  Another agent's project on the same folder holds none of this chat's rows, so it stays. */
export function openPortalProjectForFolderMove(owner: AgentSidebarOwner, from: string, to: string): void {
  const projects = activePortalProjects(agentPortalProjectsFor($portalAgentProjects.get(), owner).projects)
  const projectId = matchActiveFolderPortalProject(projects, [to])
  const movedIn = projectId !== matchActiveFolderPortalProject(projects, [from])

  if (projectId && movedIn && !$portalProjectExpanded.get()[projectId]) {
    setPortalProjectExpanded(projectId, true)
  }
}

/** Move one owner's `portalProjectCacheKey` entries to `toKey`, or drop them with no `toKey`. */
function rekeyProjectCache<T>(store: WritableAtom<Record<string, T>>, fromKey: string, toKey?: string): void {
  const fromPrefix = `${fromKey}::`
  let changed = false
  const next: Record<string, T> = {}

  for (const [key, value] of Object.entries(store.get())) {
    if (!key.startsWith(fromPrefix)) {
      next[key] = value
      continue
    }

    changed = true

    if (toKey !== undefined) {
      next[`${toKey}::${key.slice(fromPrefix.length)}`] = value
    }
  }

  if (changed) {
    store.set(next)
  }
}

/** Move an agent's project state to another owner (a profile rename), or drop it with no `to`. */
export function rekeyPortalAgentProjects(from: AgentSidebarOwner, to?: AgentSidebarOwner): void {
  bumpPortalOwnerEpoch(from)
  const fromKey = agentSidebarKey(from)
  const toKey = to && agentSidebarKey(to)
  const current = $portalAgentProjects.get()

  if (Object.hasOwn(current, fromKey)) {
    const { [fromKey]: entry, ...rest } = current
    $portalAgentProjects.set(toKey === undefined ? rest : { ...rest, [toKey]: entry })
  }

  // Dropped, not moved: cached backend pages carry the old profile tag (and any in-flight Load
  // older is discarded by the bumped sync epoch, which would otherwise strand `loadingMore: true`).
  // The renamed owner hydrates fresh pages cleanly.
  rekeyProjectCache($portalProjectSessions, fromKey)
  rekeyProjectCache($portalLocalProjectSessions, fromKey)
  dropPortalNonExplicitShelfSessions(from)

  const support = $portalProjectBackendSupport.get()

  if (Object.hasOwn(support, fromKey)) {
    const { [fromKey]: supported, ...rest } = support
    $portalProjectBackendSupport.set(toKey === undefined ? rest : { ...rest, [toKey]: supported })
  }

  const dismissed = $portalProjectImportDismissed.get()

  if (Object.hasOwn(dismissed, fromKey)) {
    const { [fromKey]: flag, ...rest } = dismissed
    $portalProjectImportDismissed.set(toKey === undefined ? rest : { ...rest, [toKey]: flag })
  }

  // An in-flight override is dropped, not moved: its write settles (and clears it) under the owner it
  // was sent for, so under the new name it would outlive the write and hide the backend's membership.
  const optimistic = $portalOptimisticSessionProject.get()
  const optPrefix = `${fromKey}\0`
  const keptOpt = Object.fromEntries(Object.entries(optimistic).filter(([key]) => !key.startsWith(optPrefix)))

  if (Object.keys(keptOpt).length !== Object.keys(optimistic).length) {
    $portalOptimisticSessionProject.set(keptOpt)
  }

  if (to) {
    rekeyPortalCarriedSessions(from, to)
  }
}

/** Drop a deleted profile's projects and their expand state, so a later profile of the
 *  same name starts with a clean sidebar instead of inheriting orphaned rows. */
export function dropPortalAgentProjects(owner: AgentSidebarOwner): void {
  bumpPortalOwnerEpoch(owner)
  dropPortalCarriedSessions(owner)
  dropPortalNonExplicitShelfSessions(owner)
  const key = agentSidebarKey(owner)
  const entry = $portalAgentProjects.get()[key]

  if (!entry) {
    rekeyProjectCache($portalProjectSessions, key)
    rekeyProjectCache($portalLocalProjectSessions, key)

    return
  }

  rekeyPortalAgentProjects(owner)

  const dropped = new Set(entry.projects.map(project => project.id))
  const expanded = $portalProjectExpanded.get()
  const next = Object.fromEntries(Object.entries(expanded).filter(([projectId]) => !dropped.has(projectId)))

  if (Object.keys(next).length !== Object.keys(expanded).length) {
    $portalProjectExpanded.set(next)
  }
}

$connectionsRegistry.subscribe(registry => {
  if (!registry) {
    registeredConnectionsSnapshot = null

    return
  }

  pruneRemovedPortalConnections(new Set(registry.connections.map(connection => connection.id)))
})
