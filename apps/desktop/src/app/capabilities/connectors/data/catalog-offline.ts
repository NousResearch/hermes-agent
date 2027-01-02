import { useSyncExternalStore } from 'react'

import type { ProfileScope } from '@/hermes'
import { useMachineLinkOpen } from '@/store/machine-status'

function subscribeOnline(onChange: () => void): () => void {
  window.addEventListener('online', onChange)
  window.addEventListener('offline', onChange)

  return () => {
    window.removeEventListener('online', onChange)
    window.removeEventListener('offline', onChange)
  }
}

/** Why a catalog read failed, when the reason is the line: `owner`'s machine is not connected, or this
 *  computer has no internet. */
export function useCatalogOffline(owner: ProfileScope): boolean {
  const connectionId = owner && typeof owner === 'object' ? (owner.connectionId ?? null) : null
  const linkOpen = useMachineLinkOpen(connectionId)
  const online = useSyncExternalStore(subscribeOnline, () => navigator.onLine)

  return !linkOpen || !online
}
