import { prepareDeveloperToolPanel } from '@/app/redesign/developer-tool-panel'
import { togglePaneReveal } from '@/components/pane-shell'
import { $narrowOverlayPaneIds } from '@/components/pane-shell/narrow-overlay-state'
import {
  $narrowViewport,
  isPaneVisible,
  restoreTreePane,
  revealTreePane,
  setTreeSideCollapsed
} from '@/components/pane-shell/tree/store'
import { closeSessionStatus, openSessionStatus, SESSION_STATUS_PANE_ID } from '@/store/session-status'

/** True when the pane is on screen: the active sheet on a narrow viewport, the docked tab otherwise.
 *  `$narrowOverlayPaneIds` lists the revealed pane first followed by its zone mates, so index 0 is
 *  the sheet actually in front (not a background tab behind another pane). */
export function isSessionStatusVisible(): boolean {
  if ($narrowViewport.get()) {
    const [activeSheet] = $narrowOverlayPaneIds.get()

    return activeSheet === SESSION_STATUS_PANE_ID
  }

  return isPaneVisible(SESSION_STATUS_PANE_ID)
}

/** Open the status & materials pane and bring it to the front of the right tool panel.
 *  The one home for every door onto it: keybind, ⌘K row, Context Usage popover, `+` menu. */
export function revealSessionStatusPane(): void {
  openSessionStatus()

  if ($narrowViewport.get()) {
    restoreTreePane(SESSION_STATUS_PANE_ID)
    togglePaneReveal(SESSION_STATUS_PANE_ID, 'open')

    return
  }

  setTreeSideCollapsed('right', false)
  prepareDeveloperToolPanel(SESSION_STATUS_PANE_ID)
  revealTreePane(SESSION_STATUS_PANE_ID)
  restoreTreePane(SESSION_STATUS_PANE_ID)
}

/** Close the pane wherever it is shown. */
export function hideSessionStatusPane(): void {
  if ($narrowViewport.get()) {
    togglePaneReveal(SESSION_STATUS_PANE_ID, 'close')
  }

  closeSessionStatus()
}

/** Flip the pane: reveal when it is not on screen, else close it. */
export function toggleSessionStatusPane(): void {
  if (isSessionStatusVisible()) {
    hideSessionStatusPane()
  } else {
    revealSessionStatusPane()
  }
}
