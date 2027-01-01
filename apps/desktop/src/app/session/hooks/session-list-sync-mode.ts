import type { ListSyncMode } from '../../../../electron/session-list-sync-mark'

let pending: ListSyncMode | undefined

/** Run a refresh that starts now in `mode`. Refreshes otherwise catch up on what changed. */
export function refreshSessionsAs<T>(mode: ListSyncMode, refresh: () => T): T {
  pending = mode

  try {
    return refresh()
  } finally {
    pending = undefined
  }
}

/** The mode of the refresh starting now. */
export const takeRefreshMode = (): ListSyncMode => pending ?? 'sync'
