import { atom } from 'nanostores'

import { storedString, writeKey } from '@/lib/storage'

// Keep this device-local choice separate: a peer editing notification kinds
// must not overwrite it with its own, possibly stale, copy of those settings.
const KEY = 'hermes.desktop.dockBounce'

// Any window can win notification coalescing, even before its storage event
// arrives. Read the current choice on dispatch; the atom drives the UI only.
export function dockBounceEnabled(): boolean {
  return storedString(KEY) !== 'false'
}

export const $dockBounce = atom(dockBounceEnabled())

export function setDockBounce(enabled: boolean) {
  if (!writeKey(KEY, String(enabled))) {
    return false
  }

  $dockBounce.set(enabled)
  return true
}

if (typeof window !== 'undefined') {
  window.addEventListener('storage', event => {
    if (event.key === KEY || event.key === null) {
      $dockBounce.set(dockBounceEnabled())
    }
  })
}
