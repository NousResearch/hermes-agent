/**
 * EXPANDED PANE: one zone grown over the whole layout and back, from a button
 * the pane draws (the Browser's bar).
 *
 * Only paint changes. The zone keeps its track in the tree, so nothing around
 * it is measured, resized or written, and restoring is dropping the flag. Its
 * live body is never moved in the DOM: a `<webview>` that moves reloads.
 *
 * Memory-only on purpose: a restart starts with the normal layout.
 */

import { atom } from 'nanostores'

import { $narrowOverlayPaneIds } from '../narrow-overlay-state'

import { findGroupOfPane } from './model'
import {
  $collapsedTreeSides,
  $dismissedPanes,
  $hiddenTreePanes,
  $layoutTree,
  $narrowViewport,
  isPaneVisible
} from './store'
import { $routeCollapsedPanes } from './store-route-collapse'

export const $expandedPane = atom<null | string>(null)

type SameKind = (paneId: string) => boolean

let isSameKind: SameKind = () => false
/** The layout the pane was expanded in: docked, or a sheet over a narrow window. */
let expandedNarrow = false

/** Grow `paneId`'s zone, or restore it. The zone stays grown while its strip moves to another pane
 *  that is `sameKind` (a page that opens a new tab), and restores itself for anything else. */
export function toggleExpandedPane(paneId: string, sameKind: SameKind): void {
  isSameKind = sameKind
  expandedNarrow = $narrowViewport.get()
  $expandedPane.set($expandedPane.get() === paneId ? null : paneId)
}

export function restoreExpandedPane(): void {
  $expandedPane.set(null)
}

function paneOnScreen(paneId: string): boolean {
  if ($routeCollapsedPanes.get().has(paneId)) {
    return false
  }

  // The set names the sheet on screen from its first entry.
  return $narrowViewport.get() ? [...$narrowOverlayPaneIds.get()][0] === paneId : isPaneVisible(paneId)
}

function settle(): void {
  const paneId = $expandedPane.get()

  if (!paneId || ($narrowViewport.get() === expandedNarrow && paneOnScreen(paneId))) {
    return
  }

  const tree = $layoutTree.get()
  const zone = tree ? findGroupOfPane(tree, paneId) : null
  // A sheet switches its tabs by itself; the tree does not follow.
  const [sheet] = $narrowOverlayPaneIds.get()
  const front = expandedNarrow ? zone?.panes.find(id => id === sheet) : zone?.active

  $expandedPane.set(front && front !== paneId && isSameKind(front) && paneOnScreen(front) ? front : null)
}

let queued = false

/** Watch once from the tree root. Checked after the current change has landed: showing a page fronts
 *  its neighbours on the way, and those steps must not restore the zone. */
export function watchExpandedPane(): () => void {
  const check = () => {
    if (queued || !$expandedPane.get()) {
      return
    }

    queued = true
    queueMicrotask(() => {
      queued = false
      settle()
    })
  }

  const stops = [
    $layoutTree,
    $dismissedPanes,
    $hiddenTreePanes,
    $collapsedTreeSides,
    $routeCollapsedPanes,
    $narrowViewport,
    $narrowOverlayPaneIds
  ].map(store => store.listen(check))

  return () => stops.forEach(stop => stop())
}
