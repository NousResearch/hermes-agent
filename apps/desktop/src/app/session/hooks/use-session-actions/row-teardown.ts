import type { MutableRefObject } from 'react'

import { $profiles } from '@/store/profile'
import { closeSessionTile, dropSessionState } from '@/store/session-states'

import type { ClientSessionState } from '../../../types'

/** A listed row with no stamped profile, an unresolved owner and more than one
 *  profile: a delete/archive must refuse rather than fall through to the
 *  primary backend (which would answer a fake `already_absent`). */
export function rowOwnerUnresolved(listed: unknown, stampedProfile?: string, profile?: null | string): boolean {
  return Boolean(
    listed && !stampedProfile && !profile?.trim() && $profiles.get().filter(item => item.name.trim()).length > 1
  )
}

/** A deleted or archived session must not outlive its row as a tile: collapse
 *  the pane and evict its mirrored runtime state. Returns the tile's runtime id. */
export function dropTiledSession(
  storedSessionId: string,
  runtimeIdByStoredSessionIdRef: MutableRefObject<Map<string, string>>,
  sessionStateByRuntimeIdRef: MutableRefObject<Map<string, ClientSessionState>>
): string | undefined {
  const tiledRuntimeId = runtimeIdByStoredSessionIdRef.current.get(storedSessionId)
  closeSessionTile(storedSessionId)

  if (tiledRuntimeId) {
    runtimeIdByStoredSessionIdRef.current.delete(storedSessionId)
    sessionStateByRuntimeIdRef.current.delete(tiledRuntimeId)
    dropSessionState(tiledRuntimeId)
  }

  return tiledRuntimeId
}
