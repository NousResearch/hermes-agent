import { isUnroutedRestPath } from '@/lib/gateway-rpc'

import {
  capabilityScoped,
  getApiRequestConnection,
  hermesApi,
  type ProfileScope,
  sessionMutationOwnerPin,
  sessionReadOwnerPin
} from './client'

/** One extracted item as the gateway keeps it. No `href`: that is this client's own address for the file. */
export interface StoredLibraryItem {
  kind: 'file' | 'image' | 'link'
  label: string
  on_user_device?: boolean
  /** A deliberate delivery, exempt from ignore rules. */
  explicit?: boolean
  timestamp: number
  value: string
}

export interface StoredLibraryItems {
  indexed_count?: null | number
  /** Null: nothing kept for the chat as it is now. */
  items: null | StoredLibraryItem[]
  last_row_id?: null | number
  /** The transcript state this answer is about; a write names the one its read started from. */
  revision: string
}

/** Connections whose gateway predates the route, so each refresh does not ask them once per chat. */
const unsupported = new Set<string>()

/** A Settings change can point a connection id at another gateway, so every one is asked again. */
export function resetLibraryItemsCapability(): void {
  unsupported.clear()
}

/** A saved connection now dials another gateway (same id): the old one's missing route says nothing about it. */
export function clearLibraryItemsUnsupported(connectionId: string): void {
  unsupported.delete(connectionId.trim())
}

const connectionOf = (scope: ProfileScope): string =>
  (typeof scope === 'object' && scope?.connectionId?.trim()) || getApiRequestConnection() || ''

function route(id: string, scope: ProfileScope, pin: { connectionId?: string; profile?: string }, version?: number) {
  const { priority: _priority, ...scoped } = capabilityScoped(scope)
  const local = typeof scope === 'object' && scope?.connectionId?.trim() === 'local' ? { connectionId: 'local' } : {}
  const target = { ...scoped, ...local, ...pin }
  const query = new URLSearchParams()

  if (version !== undefined) {
    query.set('version', String(version))
  }

  if (target.profile) {
    query.set('profile', target.profile)
  }

  return { ...target, path: `/api/sessions/${encodeURIComponent(id)}/library-items${query.size ? `?${query}` : ''}` }
}

/** What the chat's gateway keeps for it, or null when that gateway has no such route. */
export async function getLibraryItems(
  id: string,
  scope: ProfileScope,
  version: number
): Promise<null | StoredLibraryItems> {
  const connection = connectionOf(scope)

  if (unsupported.has(connection)) {
    return null
  }

  try {
    return await hermesApi<StoredLibraryItems>(route(id, scope, sessionReadOwnerPin(id, scope), version))
  } catch (error) {
    if (isUnroutedRestPath(error)) {
      unsupported.add(connection)

      return null
    }

    throw error
  }
}

/** File a full read of the chat. The gateway refuses it (409) when the transcript moved on since `revision`. */
export function putLibraryItems(
  id: string,
  scope: ProfileScope,
  body: StoredLibraryItems & { version: number }
): Promise<{ stored: boolean }> {
  return hermesApi<{ stored: boolean }>({
    ...route(id, scope, sessionMutationOwnerPin(id, scope)),
    body,
    method: 'PUT'
  })
}
