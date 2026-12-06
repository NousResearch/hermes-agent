import { togglePaneReveal } from '@/components/pane-shell'
import { revealTreePane, setTreeSideCollapsed } from '@/components/pane-shell/tree/store'
import { CHAT_ITEMS_PANE_ID, openChatItems } from '@/store/chat-items'
import { openOverviewPane, OVERVIEW_PANE_ID } from '@/store/overview-pane'
import { $portalShell } from '@/store/shell-variant'

import { prepareDeveloperToolPanel } from '../../redesign/developer-tool-panel'

/** Open the chat's items beside it. In the redesign, Items live inside the Overview tab alongside
 *  Routines (HADESK-311), so revealing Items fronts Overview and scrolls the Items section into
 *  view instead of spawning a separate clipping tab. Classic keeps its dedicated Items pane. */
export function revealChatItems(): void {
  if ($portalShell.get()) {
    openOverviewPane()
    setTreeSideCollapsed('right', false)
    prepareDeveloperToolPanel(OVERVIEW_PANE_ID)
    revealTreePane(OVERVIEW_PANE_ID)

    if (typeof document !== 'undefined') {
      requestAnimationFrame(() => {
        document.querySelector('.portal-overview [data-section="items"]')?.scrollIntoView({ block: 'nearest' })
      })
    }

    return
  }

  openChatItems()
  prepareDeveloperToolPanel(CHAT_ITEMS_PANE_ID)
  revealTreePane(CHAT_ITEMS_PANE_ID)
}

/** Flip the items' sheet on a narrow window, where the pane has left the grid (as Review's does,
 *  store/review.ts): open, so the sheet has a pane to show, then the reveal the sheet listens for. */
export function toggleChatItemsSheet(): void {
  if ($portalShell.get()) {
    openOverviewPane()
    togglePaneReveal(OVERVIEW_PANE_ID)

    return
  }

  openChatItems()
  togglePaneReveal(CHAT_ITEMS_PANE_ID)
}
