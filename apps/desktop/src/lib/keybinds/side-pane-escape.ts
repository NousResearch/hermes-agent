/**
 * Escape in a side pane (files, review, a preview or Browser tile, logs) puts
 * that pane away and hands focus back to the composer, instead of falling
 * through to the chat's global Esc-to-cancel and aborting the running turn.
 *
 * Two presses, two jobs: the first Escape closes the pane you are looking at,
 * the second (now in the composer) stops the reply.
 *
 * The redesign's tool panel hides the way its own button hides it, so Show
 * brings the same tabs back. Any other zone folds to its rail (the zone
 * chevron's minimize).
 */

import { requestComposerFocus } from '@/app/chat/composer/focus'
import { $developerToolShown, isSidePanelZone, toggleDeveloperToolPanel } from '@/app/redesign/developer-tool-panel'
import { findGroup, type GroupNode, isOutsideChatRow } from '@/components/pane-shell/tree/model'
import { $layoutTree, setTreeGroupMinimized } from '@/components/pane-shell/tree/store'
import { registry } from '@/contrib/registry'
import { isTopEscapeLayer } from '@/lib/escape-layers'
import { $previewTabs } from '@/store/preview'
import { $dirtyPreviewUrls } from '@/store/preview-edit'
import { PREVIEW_TILE_PREFIX } from '@/store/preview-explicit'

import { isEditableTarget } from './combo'
import { composerFocusBlockedBySurface } from './composer-focus-keys'

const placementOf = (paneId: string) =>
  (registry.getArea('panes').find(pane => pane.id === paneId)?.data as { placement?: string } | undefined)?.placement

// A chat (workspace, session/route tiles, a group room) is never a side pane.
const isMainSurface = (paneId: string) =>
  paneId === 'workspace' ||
  paneId.startsWith('session-tile:') ||
  paneId.startsWith('route-tile:') ||
  (paneId.startsWith('plugin-workspace:') && placementOf(paneId) === 'main')

// The navigation column (sessions, bots) is chrome you move through, not a
// pane something opened beside the chat; Esc there keeps its old meaning.
const isNavigationPane = (paneId: string) => placementOf(paneId) === 'left'

// A file preview's unsaved text lives in its mounted editor, and putting the
// pane away unmounts it.
const holdsUnsavedEdit = (zone: GroupNode) =>
  $previewTabs
    .get()
    .some(tab => zone.panes.includes(`${PREVIEW_TILE_PREFIX}:${tab.id}`) && $dirtyPreviewUrls.get()[tab.target.url])

/** The side zone this Escape belongs to, or null to leave the key alone. */
function sidePaneZoneForEscape(event: KeyboardEvent): GroupNode | null {
  if (
    event.key !== 'Escape' ||
    event.defaultPrevented ||
    event.isComposing ||
    event.metaKey ||
    event.ctrlKey ||
    event.altKey ||
    event.shiftKey ||
    isEditableTarget(event.target) ||
    // Dialogs, menus, the terminal and full-page routes own their Escape.
    composerFocusBlockedBySurface() ||
    // So does any open app layer (drag, layout edit, sheet, hover card).
    !isTopEscapeLayer(0)
  ) {
    return null
  }

  const zoneId =
    event.target instanceof Element
      ? (event.target.closest<HTMLElement>('[data-tree-group]')?.dataset.treeGroup ?? null)
      : null

  const tree = $layoutTree.get()
  const zone = zoneId && tree ? findGroup(tree, zoneId) : null

  return !zone || zone.minimized || zone.panes.some(id => isMainSurface(id) || isNavigationPane(id)) ? null : zone
}

function putAway(zone: GroupNode): void {
  const tree = $layoutTree.get()

  const inToolPanel =
    $developerToolShown.get() && isSidePanelZone(zone.panes) && tree && !isOutsideChatRow(tree, zone.panes[0])

  if (!inToolPanel || !toggleDeveloperToolPanel()) {
    setTreeGroupMinimized(zone.id, true)
  }
}

export function handleSidePaneEscape(event: KeyboardEvent): void {
  const zone = sidePaneZoneForEscape(event)

  if (!zone) {
    return
  }

  // Claim the key so the chat's bubble-phase Esc-to-cancel stands down.
  event.preventDefault()

  if (!holdsUnsavedEdit(zone)) {
    putAway(zone)
  }

  requestComposerFocus('active')
}
