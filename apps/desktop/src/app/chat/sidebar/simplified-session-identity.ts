import { ambientOwnerConnectionId } from '@/api/client'
import type { SessionInfo } from '@/types/hermes'

/** Stored ids and lineage ids are unique only within their gateway/profile. */
export function sessionRowKey(row: Pick<SessionInfo, 'id' | 'profile' | 'connection_id'>, id = row.id): string {
  return JSON.stringify([row.connection_id || '', row.profile?.trim() || 'default', id])
}

/** The owner a collision check compares. A bare (ambient) tag and an explicit `local` tag name the
 *  same machine whenever this window's ambient request is local — the loaded list may stamp one
 *  spelling while a search hit arrives with the other. Comparing the raw tags made one chat look
 *  like the twin of itself, which stood its menus down (HADESK-608). A remote ambient connection is
 *  still distinct from `local` and from every other machine, so genuine twins stay ambiguous. */
export function sessionOwnerKey(row: Pick<SessionInfo, 'id' | 'profile' | 'connection_id'>, id = row.id): string {
  const tag = row.connection_id?.trim()
  const ambient = ambientOwnerConnectionId()

  let connectionId: string

  if (tag && tag !== 'local') {
    connectionId = tag
  } else if (tag === 'local') {
    connectionId = 'local'
  } else {
    connectionId = ambient && ambient !== 'local' ? ambient : 'local'
  }

  return JSON.stringify([connectionId, row.profile?.trim() || 'default', id])
}
