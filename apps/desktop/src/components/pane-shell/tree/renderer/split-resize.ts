/**
 * Keyboard resizing of a pane's zone (view.growTerminal / view.shrinkTerminal).
 *
 * Only a mounted TreeSplit knows its live DOM sizes and view state, so every
 * split registers a resizer under its node id. `resizeTreePane` resizes along
 * a preferred axis first — height for the terminal, like VS Code's panel:
 *
 *  1. the nearest split on that axis where the zone (or the section holding
 *     it) has a visible neighbour: move that seam, as a drag would, through
 *     the drag's own model (TreeSplit's sashModel);
 *  2. else, when the zone is alone in such a split at a fixed size with free
 *     space beside it (the default layout's terminal, bottom-anchored in a
 *     column whose other panes are hidden), resize it into that space;
 *  3. else the nearest seam on the other axis — a terminal that IS a whole
 *     side column resizes its width.
 */

import type { LayoutNode, SplitNode } from '../model'
import { findGroupOfPane, findParentSplit } from '../model'
import {
  $dismissedPanes,
  $hiddenTreePanes,
  $layoutTree,
  isPaneVisible,
  persistTree,
  setTreeGroupMinimized
} from '../store'

/** One keyboard step. The same increment VS Code's resize-view commands use. */
export const PANE_RESIZE_STEP_PX = 60

/**
 * - `resized`: the zone changed (or was already at a clamp — the step is spent).
 * - `no-seam`: nothing to resize here in this mode; keep looking.
 * - `blocked`: the seam exists but can't move (a minimized neighbour, whose
 *   sash is disabled too).
 */
export type SplitResizeOutcome = 'blocked' | 'no-seam' | 'resized'

/** `seam`: move the seam to a visible neighbour. `lone`: resize the split's
 *  only visible child into the free space beside it. */
export type SplitResizeMode = 'lone' | 'seam'

/** Grow (`deltaPx > 0`) or shrink child `childIndex` of the split by `deltaPx`. */
export type SplitResizer = (childIndex: number, deltaPx: number, mode: SplitResizeMode) => SplitResizeOutcome

/**
 * The size a split's only visible track takes for one keyboard step when it
 * has free space beside it: it grows into that space up to its own max (and
 * the container), and shrinks to its floor — or, for a tool panel
 * (`collapseId`), past it, so the commit folds the zone to its rail.
 */
export function loneTrackSize(
  track: { collapseId: null | string; initial: number; max: number; min: number },
  deltaPx: number,
  containerPx: number
): number {
  const requested = track.initial + deltaPx

  if (deltaPx >= 0) {
    return Math.min(requested, Math.max(track.initial, Math.min(track.max, containerPx)))
  }

  return Math.max(requested, track.collapseId ? 0 : track.min)
}

const resizers = new Map<string, SplitResizer>()

/** Register the mounted split `splitId`. Returns the unregister function. */
export function registerSplitResizer(splitId: string, resizer: SplitResizer): () => void {
  resizers.set(splitId, resizer)

  return () => {
    if (resizers.get(splitId) === resizer) {
      resizers.delete(splitId)
    }
  }
}

/**
 * Grow (`deltaPx > 0`) or shrink the zone holding `paneId`, along `axis`
 * first (`column` = height). Acts only while the pane is on screen in the
 * tree (not hidden, floating, behind a stacked sibling or a collapsed side).
 * Shrinking a tool panel past its header folds it to its rail, like a drag;
 * growing a folded zone whose front tab is the pane unfolds it, so the
 * keyboard can always undo its own collapse. Returns whether anything changed.
 */
export function resizeTreePane(paneId: string, deltaPx: number, axis: SplitNode['orientation'] = 'column'): boolean {
  const tree = $layoutTree.get()
  const group = tree ? findGroupOfPane(tree, paneId) : null

  if (!tree || !group || deltaPx === 0) {
    return false
  }

  if (group.minimized) {
    const unfoldable =
      deltaPx > 0 &&
      group.active === paneId &&
      !$hiddenTreePanes.get().has(paneId) &&
      !$dismissedPanes.get().has(paneId)

    if (unfoldable) {
      setTreeGroupMinimized(group.id, false)
      persistTree()
    }

    return unfoldable
  }

  if (!isPaneVisible(paneId)) {
    return false
  }

  // Each ancestor split with the index of the child that leads to the zone.
  const path: { index: number; split: SplitNode }[] = []
  let child: LayoutNode = group

  for (let parent = findParentSplit(tree, child.id); parent; parent = findParentSplit(tree, parent.id)) {
    path.push({ index: parent.children.findIndex(c => c.id === child.id), split: parent })
    child = parent
  }

  const along = path.filter(step => step.split.orientation === axis)
  const across = path.filter(step => step.split.orientation !== axis)

  const attempts: { index: number; mode: SplitResizeMode; split: SplitNode }[] = [
    ...along.map(step => ({ ...step, mode: 'seam' as const })),
    ...along.slice(0, 1).map(step => ({ ...step, mode: 'lone' as const })),
    ...across.map(step => ({ ...step, mode: 'seam' as const }))
  ]

  for (const { index, mode, split } of attempts) {
    const outcome = resizers.get(split.id)?.(index, deltaPx, mode)

    if (outcome !== 'no-seam') {
      return outcome === 'resized'
    }
  }

  return false
}
