import { backendScopeKey, LOCAL_CONNECTION_ID } from '@hermes/shared'
import { atom } from 'nanostores'

import type { ClientSessionState } from '@/app/types'
import { sessionRouteOwner } from '@/lib/route-owner'
import { persistString, storedString } from '@/lib/storage'

import { normalizeProfileKey } from './profile'
import { $selectedStoredSessionId, requestSessionResume } from './session'
import type { SessionOwnerScope, SessionProfileRoute } from './session-request-router'
import type { SessionTileDelegate } from './session-states'
import type { StoredTile } from './session-tile-identity'

/** An agent renamed on one machine (This device unless `connectionId` names another). */
export interface AgentRename {
  connectionId?: string
  from: string
  to: string
}

/** An owner route on the renamed agent's machine that named it (as its profile or backend target) names the new
 *  name; any other route, and one the rename does not touch, is returned as is. */
export function renameOwnerRoute(
  owner: SessionProfileRoute | undefined,
  { connectionId = LOCAL_CONNECTION_ID, from, to }: AgentRename
): SessionProfileRoute | undefined {
  if (!owner || (String(owner.connectionId ?? '').trim() || LOCAL_CONNECTION_ID) !== connectionId) {
    return owner
  }

  const profile = normalizeProfileKey(owner.profile) === from ? to : owner.profile
  const targetProfile = normalizeProfileKey(owner.targetProfile) === from ? to : owner.targetProfile

  return profile === owner.profile && targetProfile === owner.targetProfile
    ? owner
    : { ...owner, profile, ...(targetProfile === undefined ? {} : { targetProfile }) }
}

/** The key an agent's tabs, name and own chats are remembered under (`botWorkspaceOwnerKey`). */
export const agentOwnerKey = (connectionId: string, profile: string): string => `bot:${connectionId}::${profile}`

/** The renamed agent's remembered owner key under its new name; any other key as is. */
export function renameAgentOwnerKey(
  key: string | undefined,
  { connectionId = LOCAL_CONNECTION_ID, from, to }: AgentRename
): string | undefined {
  return key === agentOwnerKey(connectionId, from) ? agentOwnerKey(connectionId, to) : key
}

/** The gateway ended the renamed agent's running chats with the old name. What is loaded here takes the new one, so
 *  its next request does not ask for an agent that is gone, and is let go: a tab without its runtime loads its chat
 *  again, and so does the open chat. Returns the chats let go: those of the re-owned `tiles` and of every loaded state the agent owned. */
export function releaseRenamedChats(
  rename: AgentRename,
  tiles: readonly StoredTile[],
  loaded: Record<string, ClientSessionState>,
  cache: null | Pick<SessionTileDelegate, 'dropRuntimeBindings' | 'updateSession'>
): Set<string> {
  const released = new Set(tiles.map(tile => tile.storedSessionId))

  for (const [runtimeId, { owner, storedSessionId }] of Object.entries(loaded)) {
    const next = renameChatOwner(owner, rename)

    if (next === owner) {
      continue
    }

    cache?.updateSession(runtimeId, state => ({ ...state, owner: next }))

    if (storedSessionId) {
      released.add(storedSessionId)
    }
  }

  cache?.dropRuntimeBindings?.(released)
  const open = $selectedStoredSessionId.get()

  // A tab loads by itself; the main chat has to be asked for.
  if (open && released.has(open)) {
    requestSessionResume(open, { connectionId: rename.connectionId ?? LOCAL_CONNECTION_ID, profile: rename.to })
  }

  return released
}

/** The owner a loaded chat is bound to: an exact route, or the bare name of an agent on This device. */
function renameChatOwner(owner: SessionOwnerScope, rename: AgentRename): SessionOwnerScope {
  if (owner && typeof owner === 'object') {
    return renameOwnerRoute(owner, rename)
  }

  const local = (rename.connectionId ?? LOCAL_CONNECTION_ID) === LOCAL_CONNECTION_ID

  return owner && local && normalizeProfileKey(owner) === rename.from ? rename.to : owner
}

/** A tab of the renamed agent follows it: by its owner, or by the scope an ownerless one was opened in. */
export function renameTileOwner<T extends StoredTile>(tile: T, rename: AgentRename): T {
  const opened = tile.openedIn === backendScopeKey(rename.connectionId, rename.from)
  const ownerRoute = renameOwnerRoute(tile.ownerRoute, rename)
  const workspaceOwnerKey = renameAgentOwnerKey(tile.workspaceOwnerKey, rename)

  return !opened && ownerRoute === tile.ownerRoute && workspaceOwnerKey === tile.workspaceOwnerKey
    ? tile
    : {
        ...tile,
        ...(opened ? { openedIn: backendScopeKey(rename.connectionId, rename.to) } : {}),
        ...(workspaceOwnerKey ? { workspaceOwnerKey } : {}),
        ownerRoute
      }
}

/** The last agent this window renamed, once its tabs moved: for the page that remembers the chat address it was opened
 *  from, and for the window's own connection. */
export const $agentRenamed = atom<AgentRename | null>(null)

/** A chat address (`/<id>?profile=<agent>`) of the renamed agent, under its new name. */
export function renameChatPath(path: string, { connectionId = LOCAL_CONNECTION_ID, from, to }: AgentRename): string {
  const [address, hash] = path.split('#')
  const [pathname, search = ''] = address.split('?')
  const owner = sessionRouteOwner(search)

  if (owner?.connectionId !== connectionId || owner.profile !== from) {
    return path
  }

  const params = new URLSearchParams(search)
  params.set('profile', to)

  return `${pathname}?${params}${hash === undefined ? '' : `#${hash}`}`
}

/** What a This device agent saves under its bare name: the folder last picked, and reading positions. */
export function renameAgentStorageKeys({ from, to }: AgentRename): void {
  for (const base of ['hermes.desktop.workspace-cwd', 'hermes.desktop.threadScroll.v1']) {
    const key = (profile: string) => `${base}.profile.${encodeURIComponent(profile)}`
    const value = storedString(key(from))

    if (value !== null) {
      persistString(key(to), value)
      persistString(key(from), null)
    }
  }
}
