import { useStore } from '@nanostores/react'

import { $apiRequestLocalMode, $apiRequestScope, ambientOwnerConnectionId } from '@/api/client'
import type { SessionInfo } from '@/types/hermes'

/** Stored ids and lineage ids are unique only within their gateway/profile. */
export function sessionRowKey(row: Pick<SessionInfo, 'id' | 'profile' | 'connection_id'>, id = row.id): string {
  return JSON.stringify([row.connection_id || '', row.profile?.trim() || 'default', id])
}

/** The owner a collision check compares. A bare (ambient) tag and an explicit `local` tag name the
 *  same machine whenever this window's ambient request is local — the loaded list may stamp one
 *  spelling while a search hit arrives with the other. Comparing the raw tags made one chat look
 *  like the twin of itself, which stood its menus down (HADESK-608). A remote ambient connection is
 *  still distinct from `local` and from every other machine, so genuine twins stay ambiguous.
 *
 *  `installIdOf` folds the routes that reach one gateway into one owner (HADESK-1258): a chat listed
 *  through both a direct address and an SSH connection is one chat, not a twin of itself. Machines
 *  are spelled `install:<installId>` / `connection:<connectionId>` so an install id can never
 *  collide with a connection id. Without it the key is byte-for-byte the raw connection id. */
export function sessionOwnerKey(
  row: Pick<SessionInfo, 'id' | 'profile' | 'connection_id'>,
  id = row.id,
  ambient = ambientOwnerConnectionId(),
  installIdOf?: (connectionId: string) => string | undefined
): string {
  const tag = row.connection_id?.trim()

  let connectionId: string

  if (tag && tag !== 'local') {
    connectionId = tag
  } else if (tag === 'local') {
    connectionId = 'local'
  } else {
    connectionId = ambient && ambient !== 'local' ? ambient : 'local'
  }

  const installId = installIdOf?.(connectionId)?.trim()
  const machine = installId ? `install:${installId}` : installIdOf ? `connection:${connectionId}` : connectionId

  return JSON.stringify([machine, row.profile?.trim() || 'default', id])
}

/** Reactive `ambientOwnerConnectionId`. Owner-derived memos (the twin guard, pin retention,
 *  merged search rows) read the ambient scope while rendering; without the subscription a
 *  connection switch would leave them keyed on the previous machine's identity. */
export function useAmbientOwnerConnectionId(): string | undefined {
  // Both halves of the ambient scope: the registry tag and the local-mode fallback.
  const scope = useStore($apiRequestScope)
  const localMode = useStore($apiRequestLocalMode)

  return scope.connectionId ?? (localMode ? 'local' : undefined)
}
