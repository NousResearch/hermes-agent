import { atom } from 'nanostores'

import { hostHas } from '@/lib/host-capabilities'
import { persistBoolean, storedBoolean } from '@/lib/storage'

const KEY = 'hermes.desktop.expandWindowForRightSidebar.v1'

export function rightPaneWindowControl() {
  return hostHas('windowRightPaneSizing') && typeof window !== 'undefined'
    ? window.hermesDesktop?.windowControls?.setRightPaneWidth
    : undefined
}

export const $expandWindowForRightSidebar = atom(storedBoolean(KEY, false))

export function setExpandWindowForRightSidebar(enabled: boolean): void {
  persistBoolean(KEY, enabled)
  $expandWindowForRightSidebar.set(enabled)
}

if (typeof window !== 'undefined') {
  window.addEventListener('storage', event => {
    if (event.key === KEY || event.key === null) {
      $expandWindowForRightSidebar.set(storedBoolean(KEY, false))
    }
  })
}
