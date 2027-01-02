import type { NewSessionSplitHandler } from '@/app/chat/new-session-drag'
import { type AgentProfileRoute, resolveActiveSourceOwnerRoute } from '@/store/profile'
import { projectProfile } from '@/store/projects'
import type { SessionInfo } from '@/types/hermes'

import {
  branchLaneId,
  NO_PROJECT_ID,
  reconcileEnteredProjectSessions,
  type SessionOwnerKey,
  sessionRecency,
  type SidebarProjectTree,
  type SidebarWorkspaceTree
} from './workspace-groups'

/** The folder a row from another gateway files under: its repo root, else its cwd, else none (Home). */
const rowAnchor = (session: SessionInfo): string => (session.git_repo_root || '').trim() || (session.cwd || '').trim()

const basename = (path: string): string =>
  path
    .replace(/[\\/]+$/, '')
    .split(/[\\/]/)
    .pop() || path

/** Id of a project that exists only on another gateway: [gateway, folder], never a local path,
 *  so a same-named folder on this machine stays a separate project. */
export const gatewayProjectId = (connectionId: string, path: string): string =>
  JSON.stringify(['gateway-project', connectionId, path])

const profileOf = (session: SessionInfo): string => (session.profile || '').trim() || 'default'

/** A row's identity across gateways: two profiles or gateways can each hold the same durable id. */
export const sessionIdentityKey = (owner: string, session: SessionInfo): string =>
  JSON.stringify([owner, profileOf(session), session.id])

/** The rows a tree's overview payload carried (as a preview or a shelf row) that `isHidden` took
 *  off its projects, and so off their counts. */
export function takenOffTree(
  tree: readonly SidebarProjectTree[],
  ownerOf: (s: SessionInfo) => string,
  isHidden: (s: SessionInfo) => boolean
): (session: SessionInfo) => boolean {
  const identity = (session: SessionInfo) => sessionIdentityKey(ownerOf(session), session)
  const carried = new Set(
    tree.flatMap(node => [...(node.previewSessions ?? []), ...(node.shelfSessions ?? [])]).map(identity)
  )

  return session => isHidden(session) && carried.has(identity(session))
}

/** Add another gateway's rows to a window-gateway node. They never repeat the node's own rows
 *  (those belong to the window's gateway, even under the same id), only each other. */
function addToNode(
  node: SidebarProjectTree,
  rows: SessionInfo[],
  ownerOf: (s: SessionInfo) => string
): SidebarProjectTree {
  const seen = new Set<string>()

  const fresh = rows.filter(session => {
    const key = sessionIdentityKey(ownerOf(session), session)

    return !seen.has(key) && Boolean(seen.add(key))
  })

  if (!fresh.length) {
    return node
  }

  const known = node.sessionIds ?? []

  return {
    ...node,
    lastActive: Math.max(node.lastActive ?? 0, ...fresh.map(sessionRecency)),
    previewSessions: [...(node.previewSessions ?? []), ...fresh],
    sessionCount: node.sessionCount + fresh.length,
    sessionIds: [...known, ...fresh.map(session => session.id)]
  }
}

function gatewayProjectNode(connectionId: string, path: string, rows: SessionInfo[]): SidebarProjectTree {
  const id = gatewayProjectId(connectionId, path)
  const label = basename(path)
  const sessions = [...rows].sort((a, b) => sessionRecency(b) - sessionRecency(a))
  // New chats start on the profile last used in this folder on that gateway.
  const profile = profileOf(sessions[0])

  const repo: SidebarWorkspaceTree = {
    id,
    label,
    path,
    groups: [{ id: branchLaneId(path), label, path, isHome: true, isMain: true, sessions }],
    sessionCount: sessions.length
  }

  return {
    id,
    label,
    path,
    isAuto: true,
    connectionId,
    profile,
    repos: [repo],
    sessionCount: sessions.length,
    lastActive: Math.max(0, ...sessions.map(sessionRecency)),
    previewSessions: sessions,
    sessionIds: sessions.map(session => session.id)
  }
}

/**
 * The project tree is served by ONE backend (the window's gateway), so it only knows that gateway's
 * rows. Rows another gateway owns (All profiles across gateways) would otherwise match no project and
 * vanish from Project grouping. File them the way that backend files its own: a folder-less row goes
 * to Home, a row with a folder to a project for that folder on its gateway. A project name two
 * sources share gets the gateway in its label.
 */
export function withGatewayProjectRows(
  tree: SidebarProjectTree[],
  live: SessionInfo[],
  foreignOwner: (session: SessionInfo) => null | string,
  gatewayLabel: (connectionId: string) => string
): SidebarProjectTree[] {
  const home: SessionInfo[] = []
  const byFolder = new Map<string, { connectionId: string; path: string; rows: SessionInfo[] }>()

  for (const session of live) {
    const connectionId = foreignOwner(session)

    if (!connectionId) {
      continue
    }

    const path = rowAnchor(session)

    if (!path) {
      home.push(session)

      continue
    }

    const id = gatewayProjectId(connectionId, path)
    const bucket = byFolder.get(id) ?? { connectionId, path, rows: [] }

    bucket.rows.push(session)
    byFolder.set(id, bucket)
  }

  if (!home.length && !byFolder.size) {
    return tree
  }

  const ownerOf = (session: SessionInfo): string => foreignOwner(session) ?? ''

  let next = tree

  if (home.length) {
    const homeNode = tree.find(node => node.isNoProject)

    next = homeNode
      ? tree.map(node => (node === homeNode ? addToNode(node, home, ownerOf) : node))
      : [
          addToNode(
            { id: NO_PROJECT_ID, isNoProject: true, label: '', path: null, repos: [], sessionCount: 0 },
            home,
            ownerOf
          ),
          ...tree
        ]
  }

  const added = [...byFolder.values()].map(({ connectionId, path, rows }) =>
    gatewayProjectNode(connectionId, path, rows)
  )

  const labelCount = new Map<string, number>()

  for (const node of [...next, ...added]) {
    if (!node.isNoProject) {
      labelCount.set(node.label, (labelCount.get(node.label) ?? 0) + 1)
    }
  }

  return [
    ...next,
    ...added.map(node =>
      (labelCount.get(node.label) ?? 0) > 1
        ? { ...node, label: `${node.label} · ${gatewayLabel(node.connectionId!)}` }
        : node
    )
  ]
}

/** The route a new chat in `project` is created on: the owning gateway profile of a project that
 *  exists only on another gateway, else none (the window's own project tree decides). */
export function projectOwnerRoute(
  project: Pick<SidebarProjectTree, 'connectionId' | 'profile'>
): AgentProfileRoute | undefined {
  return project.connectionId
    ? { connectionId: project.connectionId, profile: project.profile || 'default' }
    : undefined
}

/** Who a project's new chat belongs to: an exact agent, or a profile of the window's own gateway
 *  that only the legacy profile door reaches (`connectionId: null`). */
export type NewSessionOwner = Omit<AgentProfileRoute, 'connectionId'> & { connectionId: null | string }

export const newSessionOwnerRoute = (owner: NewSessionOwner): AgentProfileRoute | null =>
  owner.connectionId ? { ...owner, connectionId: owner.connectionId } : null

/** All profiles folds every profile's chats in one folder into one project, so no profile owns the
 *  row and the live gateway's would be a guess (#168349). Its new chats start on the profile last
 *  used in that folder, the rule another gateway's projects already follow. Home is no folder. */
function lastUsedProfileOwner(project: SidebarProjectTree): NewSessionOwner | undefined {
  if (project.isNoProject || projectProfile()) {
    return undefined
  }

  const rows = [
    ...(project.previewSessions ?? []),
    ...project.repos.flatMap(repo => repo.groups.flatMap(group => group.sessions))
  ].filter(session => session.profile?.trim())

  if (!rows.length) {
    return undefined
  }

  const latest = rows.reduce((a, b) => (sessionRecency(b) > sessionRecency(a) ? b : a))
  const profile = profileOf(latest)

  return resolveActiveSourceOwnerRoute(profile) ?? { connectionId: null, profile }
}

/** A project's "new session" handlers, carrying its owner when the window's live profile is not it. */
export function ownedNewSessionHandlers(
  project: SidebarProjectTree,
  onNewSession?: (path: null | string, owner?: NewSessionOwner) => void,
  onNewSessionSplit?: NewSessionSplitHandler
): { onNewSession?: (path: null | string) => void; onNewSessionSplit?: NewSessionSplitHandler } {
  // Resolved per click: the live profile can change without this row rendering again.
  const ownerOf = () => projectOwnerRoute(project) ?? lastUsedProfileOwner(project)

  return {
    onNewSession:
      onNewSession &&
      (path => {
        const owner = ownerOf()

        return owner ? onNewSession(path, owner) : onNewSession(path)
      }),
    onNewSessionSplit:
      onNewSessionSplit &&
      ((dir, opts) => {
        const owner = ownerOf()

        return onNewSessionSplit(
          dir,
          owner ? { ...opts, profile: owner.profile, route: newSessionOwnerRoute(owner) } : opts
        )
      })
  }
}

/**
 * The live rows an entered project may overlay: a project another gateway owns takes only that
 * gateway's rows, a window-gateway project only the window's, so a chat in the same folder on a
 * different machine never lists in both. Home holds every gateway's folder-less rows.
 */
export function rowsForProjectOwner(
  project: SidebarProjectTree,
  rows: SessionInfo[],
  foreignOwner: (session: SessionInfo) => null | string
): SessionInfo[] {
  if (project.isNoProject) {
    return rows
  }

  const owner = project.connectionId ?? null

  return rows.filter(session => foreignOwner(session) === owner)
}

/** The live rows the entered project overlays: its owner's rows plus its overview previews. */
export function enteredProjectLiveRows(
  project: SidebarProjectTree | undefined,
  live: SessionInfo[],
  owners: { foreignOwner: (session: SessionInfo) => null | string; ownerKey: SessionOwnerKey }
): SessionInfo[] {
  if (!project) {
    return live
  }

  return reconcileEnteredProjectSessions(
    rowsForProjectOwner(project, live, owners.foreignOwner),
    project.previewSessions,
    owners.ownerKey
  )
}
