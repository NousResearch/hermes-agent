/**
 * A pane docked on a zone's edge takes its width out of that zone's weight.
 * Closing it hands the width back to every sibling in proportion, so with two
 * chats side by side the divider between them ended up somewhere else.
 *
 * Each such dock remembers its row's weights before and after, under the zone
 * it made: tabs come and go in there in any order. When that zone leaves and
 * the row has the weights the dock gave it, between the same neighbours in the
 * same order, the old ones come back; a divider dragged meanwhile keeps the row
 * as the user left it.
 */

import { allPaneIds, collectGroups, findParentSplit, type LayoutNode, setSplitWeights, type SplitNode } from './model'
import { followTabOpeners } from './tab-opener'

interface Dock {
  after: number[]
  before: number[]
  neighbours: string
  rowId: string
}

const docks = new Map<string, Dock>()

const sameWeights = (a: readonly number[], b: readonly number[]) =>
  a.length === b.length && a.every((weight, i) => Math.abs(weight - b[i]) < 1e-9)

/** The row's members in order, `without` one zone. */
const neighboursIn = (row: SplitNode, without?: string) =>
  row.children
    .map(child => child.id)
    .filter(id => id !== without)
    .join('\n')

function findSplit(node: LayoutNode, id: string): null | SplitNode {
  if (node.type !== 'split') {
    return null
  }

  return node.id === id
    ? node
    : node.children.reduce<null | SplitNode>((hit, child) => hit ?? findSplit(child, id), null)
}

/** Remember each zone that new panes just made in a row that was there before. */
function noteDocks(prev: LayoutNode, next: LayoutNode): void {
  const zones = new Set(collectGroups(prev).map(zone => zone.id))
  const panes = new Set(allPaneIds(prev))

  for (const zone of collectGroups(next)) {
    if (zones.has(zone.id) || zone.panes.some(id => panes.has(id))) {
      continue
    }

    const row = findParentSplit(next, zone.id)
    const was = row && findSplit(prev, row.id)

    if (row && was && neighboursIn(was) === neighboursIn(row, zone.id)) {
      docks.set(zone.id, {
        after: row.weights,
        before: was.weights,
        neighbours: neighboursIn(was),
        rowId: row.id
      })
    }
  }
}

/** `next` as it should be saved after `prev`: a dock that left gives its row the old weights. */
function keepDockWeights(prev: LayoutNode | null, next: LayoutNode): LayoutNode {
  if (!prev) {
    return next
  }

  const zones = new Set(collectGroups(next).map(zone => zone.id))
  let out = next

  for (const [zoneId, dock] of docks) {
    if (zones.has(zoneId)) {
      continue
    }

    docks.delete(zoneId)
    const was = findSplit(prev, dock.rowId)
    const row = findSplit(out, dock.rowId)

    if (was && row && sameWeights(was.weights, dock.after) && neighboursIn(row) === dock.neighbours) {
      out = setSplitWeights(out, dock.rowId, dock.before)
    }
  }

  noteDocks(prev, out)

  return out
}

/** Everything a pane's arrival or departure owes the rest of the tree, applied to each committed change. */
export function settlePaneChange(
  prev: LayoutNode | null,
  next: LayoutNode,
  shownPanes: Parameters<typeof followTabOpeners>[2]
): LayoutNode {
  return keepDockWeights(prev, followTabOpeners(prev, next, shownPanes))
}
