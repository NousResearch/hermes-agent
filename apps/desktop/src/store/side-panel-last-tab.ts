import { atom } from 'nanostores'

import { persistBoolean, storedBoolean } from '@/lib/storage'

/** «Close the side panel with its last tab»: in the redesign, closing the last
 *  tab of the right-hand side panel hides the panel instead of leaving it open
 *  on Overview. Overview stays one press of the panel toggle away.
 *  Machine-level UI preference (shared through ui-preferences.json, see
 *  `lib/ui-preferences/keys.ts`); off by default. */
export const CLOSE_SIDE_PANEL_WITH_LAST_TAB_KEY = 'hermes.desktop.closeSidePanelWithLastTab'

export const $closeSidePanelWithLastTab = atom<boolean>(storedBoolean(CLOSE_SIDE_PANEL_WITH_LAST_TAB_KEY, false))

/** Read at call time, not from the atom: the shared-preference boot hydrates
 *  localStorage in this window without a `storage` event. */
export function closeSidePanelWithLastTabEnabled(): boolean {
  return storedBoolean(CLOSE_SIDE_PANEL_WITH_LAST_TAB_KEY, false)
}

export function setCloseSidePanelWithLastTab(enabled: boolean) {
  persistBoolean(CLOSE_SIDE_PANEL_WITH_LAST_TAB_KEY, enabled)
  $closeSidePanelWithLastTab.set(enabled)
}

// Follow a change made in another window (the preference sync announces it
// with a `storage` event).
if (typeof window !== 'undefined') {
  window.addEventListener('storage', event => {
    if (event.key === CLOSE_SIDE_PANEL_WITH_LAST_TAB_KEY) {
      $closeSidePanelWithLastTab.set(storedBoolean(CLOSE_SIDE_PANEL_WITH_LAST_TAB_KEY, false))
    }
  })
}
