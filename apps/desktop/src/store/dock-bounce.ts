import { atom } from 'nanostores'

import { storedString, writeKey } from '@/lib/storage'

export const DOCK_BOUNCE_MODES = ['off', 'once', 'persistent'] as const

/** `persistent` bounces until the window is focused. */
export type DockBounceMode = (typeof DOCK_BOUNCE_MODES)[number]

// Keep this device-local choice separate: a peer editing notification kinds
// must not overwrite it with its own, possibly stale, copy of those settings.
const KEY = 'hermes.desktop.dockBounce'

// Any window can win notification coalescing, even before its storage event
// arrives. Read the current choice on dispatch; the atom drives the UI only.
export function dockBounceMode(): DockBounceMode {
  const stored = storedString(KEY)

  return DOCK_BOUNCE_MODES.find(mode => mode === stored) ?? 'persistent'
}

export const $dockBounce = atom(dockBounceMode())

export function setDockBounce(mode: DockBounceMode) {
  if (!writeKey(KEY, mode)) {
    return false
  }

  $dockBounce.set(mode)

  return true
}

if (typeof window !== 'undefined') {
  window.addEventListener('storage', event => {
    if (event.key === KEY || event.key === null) {
      $dockBounce.set(dockBounceMode())
    }
  })
}
