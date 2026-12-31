/**
 * Where a pane the user placed stood when it left the tree for a while (its chat went off screen, or its
 * page into a window of its own), so it comes back there instead of at its default dock. Memory-only:
 * after a relaunch there is nothing to come back to.
 */
import type { AdoptTarget } from './adopt-missing'
import { allPaneIds, type DropPosition, findGroupOfPane, findParentSplit, type LayoutNode } from './model'

type Place = [pane: string, pos: DropPosition, before?: string]

// Best first: a slot in its old strip, else the edge of a neighbour, the nearest one first.
const places = new Map<string, Place[]>()

export function rememberPlace(tree: LayoutNode, paneId: string): void {
  const zone = findGroupOfPane(tree, paneId)!
  const at = zone.panes.indexOf(paneId)
  const found = zone.panes.map((pane, i): Place => [pane, 'center', i > at ? pane : undefined])
  // The tab after it is an exact slot; one before it only names the strip.
  places.set(paneId, [...found.slice(at + 1), ...found.slice(0, at)])

  for (let node: LayoutNode = zone, parent; (parent = findParentSplit(tree, node.id)); node = parent) {
    const index = parent.children.indexOf(node)
    const [after, before]: DropPosition[] = parent.orientation === 'row' ? ['right', 'left'] : ['bottom', 'top']

    const sides = parent.children.flatMap((side, i): [LayoutNode, DropPosition][] =>
      Math.abs(i - index) === 1 ? [[side, i < index ? after! : before!]] : []
    )

    // One zone is an exact edge; beside a split only one of its zones can be named.
    sides.sort(([a], [b]) => Number(a.type === 'split') - Number(b.type === 'split'))
    places.get(paneId)!.push(...sides.flatMap(([side, pos]) => allPaneIds(side).map((pane): Place => [pane, pos])))
  }
}

/** The remembered place as `tree` stands now, once. */
export function takePlace(tree: LayoutNode, paneId: string): AdoptTarget | null {
  const place = places.get(paneId)?.find(([pane]) => findGroupOfPane(tree, pane))
  places.delete(paneId)

  return (
    place && { anchorPaneId: place[0], before: place[2], groupId: findGroupOfPane(tree, place[0])!.id, pos: place[1] }
  ) ?? null
}
