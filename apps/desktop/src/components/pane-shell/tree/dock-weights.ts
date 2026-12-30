/**
 * A pane docked on a zone's edge takes its width out of that zone's weight.
 * Closing it hands the width back to every sibling in proportion, so with two
 * chats side by side the divider between them ended up somewhere else.
 *
 * Each such dock remembers its row's weights before and after. When the pane
 * leaves and the row still has the weights the dock gave it, the old ones come
 * back; a divider dragged meanwhile keeps the row as the user left it.
 */

import { allPaneIds, findGroupOfPane, findParentSplit, type LayoutNode, setSplitWeights } from './model'
import { findSplitWeights } from './store-view-splits'
import { followTabOpeners } from './tab-opener'

interface Dock {
  after: number[]
  before: number[]
  splitId: string
}

const docks = new Map<string, Dock>()

const sameWeights = (a: readonly number[], b: readonly number[]) =>
  a.length === b.length && a.every((weight, i) => Math.abs(weight - b[i]) < 1e-9)

function noteDock(prev: LayoutNode, next: LayoutNode, paneId: string): void {
  const zone = findGroupOfPane(next, paneId)
  const row = zone && findParentSplit(next, zone.id)
  const before = row && findSplitWeights(prev, row.id)

  if (row && before && zone.panes.length === 1 && row.weights.length === before.length + 1) {
    docks.set(paneId, { after: row.weights, before, splitId: row.id })
  } else {
    docks.delete(paneId)
  }
}

/** `next` as it should be saved after `prev`: the one pane that left gives its row its old weights. */
function keepDockWeights(prev: LayoutNode | null, next: LayoutNode): LayoutNode {
  if (!prev) {
    return next
  }

  const had = allPaneIds(prev)
  const has = allPaneIds(next)
  const added = has.filter(id => !had.includes(id))
  const [left, ...more] = had.filter(id => !has.includes(id))

  if (added.length === 1 && !left) {
    noteDock(prev, next, added[0])
  }

  const dock = left && !more.length && !added.length ? docks.get(left) : undefined

  if (!dock) {
    return next
  }

  docks.delete(left)

  return sameWeights(findSplitWeights(prev, dock.splitId) ?? [], dock.after) &&
    findSplitWeights(next, dock.splitId)?.length === dock.before.length
    ? setSplitWeights(next, dock.splitId, dock.before)
    : next
}

/** Everything a pane's arrival or departure owes the rest of the tree, applied to each committed change. */
export function settlePaneChange(
  prev: LayoutNode | null,
  next: LayoutNode,
  shownPanes: Parameters<typeof followTabOpeners>[2]
): LayoutNode {
  return keepDockWeights(prev, followTabOpeners(prev, next, shownPanes))
}
