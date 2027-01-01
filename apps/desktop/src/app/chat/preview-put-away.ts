/**
 * PUT AWAY AND BACK: a preview the user folded away stays away until a page is
 * opened again, and a Browser that closes gives the layout back.
 *
 * A session switch takes the chat's previews out of the tree and docks them
 * again on return, so what the user did to the pane has to be read from the
 * tree before it goes, and applied when it is back.
 */

import {
  hiddenByPanelToggle,
  inDeveloperToolPanel,
  noteSideBeforePage,
  shutSideOpenedByPage
} from '@/app/redesign/developer-tool-panel'
import { $expandedPane, restoreExpandedPane } from '@/components/pane-shell/tree/expanded-pane'
import { allPaneIds, findGroupOfPane, type LayoutNode } from '@/components/pane-shell/tree/model'
import { showsInSheet } from '@/components/pane-shell/tree/shows-in-sheet'
import {
  $dismissedPanes,
  $layoutTree,
  setTreeGroupMinimized,
  undismissTreePanes
} from '@/components/pane-shell/tree/store'
import { previewTabInAnyProfile } from '@/store/preview'
import { $previewOpening, PREVIEW_TILE_PREFIX, type PreviewOpening } from '@/store/preview-explicit'
import { currentSessionId } from '@/store/preview-ownership'
import { $focusedStoredSessionId } from '@/store/session-focus'

const PREFIX = `${PREVIEW_TILE_PREFIX}:`
const previewPanes = (tree: LayoutNode | null) => (tree ? allPaneIds(tree).filter(id => id.startsWith(PREFIX)) : [])
const tabOf = (paneId: string) => previewTabInAnyProfile(paneId.slice(PREFIX.length))

const zoneOf = (tree: LayoutNode | null, paneId: string) => (tree ? findGroupOfPane(tree, paneId) : null)

/** The user put this preview away (the Browser shortcut, the side's toggle, Minimize), so returning
 *  to its chat must not show it. An open clears all three first (`$previewOpening`). */
export function isPreviewPutAway(paneId: string): boolean {
  return (
    $dismissedPanes.get().has(paneId) ||
    hiddenByPanelToggle(paneId) ||
    Boolean(zoneOf($layoutTree.get(), paneId)?.minimized)
  )
}

/** Panes that left the tree with their chat while their zone was minimized. */
const folded = new Set<string>()

function followTree(tree: LayoutNode | null, prev: LayoutNode | null): void {
  const before = previewPanes(prev)
  const now = previewPanes(tree)

  // All tabs of a zone come back in one change, so they are read together before any is forgotten.
  const back = now.filter(id => !before.includes(id))
  const shut = new Set(back.map(id => zoneOf(tree, id)).filter(zone => zone?.panes.every(id => folded.has(id))))

  back.forEach(id => folded.delete(id))
  shut.forEach(zone => zone && setTreeGroupMinimized(zone.id, true))

  const left = before.filter(id => !now.includes(id))

  for (const id of left) {
    if (tabOf(id) && zoneOf(prev, id)?.minimized) {
      folded.add(id)
    }
  }

  // Closed or put away with the shortcut, not gone with its chat or into its own window.
  if (left.length && !now.length && left.every(id => !tabOf(id) || $dismissedPanes.get().has(id))) {
    shutSideOpenedByPage(left.some(id => zoneOf(prev, id)?.active === id))
  }
}

function noteOpening(opening: null | PreviewOpening): void {
  if (!opening) {
    return
  }

  const paneId = PREFIX + opening.tabId
  const zone = zoneOf($layoutTree.get(), paneId)

  if (opening.browser && (!zone || inDeveloperToolPanel(paneId))) {
    noteSideBeforePage()
  }

  folded.delete(paneId)
  undismissTreePanes([paneId])

  // A link will move a folded target to its source split. Restoring the old
  // split here would make the target look visible and keep it there instead.
  const linkedElsewhere = opening.sourceGroupId && opening.sourceGroupId !== zone?.id
  if (zone?.minimized && !linkedElsewhere && !showsInSheet(paneId)) {
    setTreeGroupMinimized(zone.id, false)
  }
}

/** Another chat came to the front (not the same one under a new id): its layout is its own. */
function followChat(chat: null | string, previous?: null | string): void {
  const paneId = $expandedPane.get()

  if (!paneId || currentSessionId(chat) === currentSessionId(previous)) {
    return
  }

  const becameSaved = !previous && chat && currentSessionId(tabOf(paneId)?.sessionId) === currentSessionId(chat)

  if (!becameSaved) {
    restoreExpandedPane()
  }
}

/** Call once from the preview tiles' root, before the mirror docks anything. */
export function watchPutAwayPreviews(): void {
  $layoutTree.listen(followTree)
  $previewOpening.listen(noteOpening)
  $focusedStoredSessionId.listen(followChat)
}
