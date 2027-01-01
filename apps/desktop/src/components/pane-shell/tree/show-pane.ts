import { togglePaneReveal } from '@/components/pane-shell'
import { contributionById, registry } from '@/contrib/registry'

import { $narrowOverlayPaneIds } from '../narrow-overlay-state'

import { paneChrome } from './renderer/track-model'
import { isNarrowViewport, revealTreePane } from './store'

/** Put a pane the USER just asked for on screen, at any window width.
 *
 *  `revealTreePane` fronts it in the layout, which in a narrow window is not enough: a collapsible pane
 *  has left the grid and shows only as the sheet, so a tool opened from the panel's "+" landed where
 *  nobody could see it. A pane that stays docked there (the terminal) needs the sheet over it gone.
 *  Never for an agent's open or a passive re-select: the sheet covers the message box. */
export function showTreePane(paneId: string): void {
  revealTreePane(paneId)

  if (!isNarrowViewport()) {
    return
  }

  if (paneChrome(contributionById(registry.getArea('panes'), paneId)).collapsible) {
    togglePaneReveal(paneId, 'open')

    return
  }

  const [overlay] = $narrowOverlayPaneIds.get()

  if (overlay) {
    togglePaneReveal(overlay, 'close')
  }
}
