/**
 * Where a pane the user placed stood when it left the tree for a while (its chat went off screen, or its
 * page into a window of its own), so it comes back there instead of at its default dock. Memory-only:
 * after a relaunch there is nothing to come back to.
 */
import { allPaneIds, findGroupOfPane, findParentSplit, insertAtGroup, insertBeside } from './model'
import type { LayoutNode, Neighbour } from './model'

// A slot in its old strip first, else beside a neighbour, the nearest one first.
const places = new Map<string, { neighbours: Neighbour[]; strip: string[] }>()

/** A pane closed for good has no place to come back to. */
export function forgetPlaces(isOpen: (paneId: string) => boolean): void {
  places.forEach((_place, id) => !isOpen(id) && places.delete(id))
}

export function rememberPlace(tree: LayoutNode, paneId: string): void {
  const zone = findGroupOfPane(tree, paneId)!
  const neighbours: Neighbour[] = []

  for (let node: LayoutNode = zone, parent; (parent = findParentSplit(tree, node.id)); node = parent) {
    const { children, orientation, weights } = parent
    const at = children.indexOf(node)

    for (const i of [at - 1, at + 1].filter(index => children[index])) {
      const share = (weights[at] ?? 1) / (weights[i] ?? 1) || 1
      neighbours.push({ after: i < at, id: children[i]!.id, orientation, panes: allPaneIds(children[i]!), share })
    }
  }

  places.set(paneId, { neighbours, strip: zone.panes })
}

/** `tree` with the pane back at its remembered place, once; null when nothing it stood by is left. */
export function returnToPlace(tree: LayoutNode, paneId: string): LayoutNode | null {
  const { neighbours, strip } = places.get(paneId) ?? { neighbours: [], strip: [] }
  const stands = (id: string) => Boolean(findGroupOfPane(tree, id))
  const before = strip.slice(strip.indexOf(paneId) + 1).find(stands)
  const tab = before ?? strip.find(stands)
  const neighbour = neighbours.find(({ panes }) => panes.some(stands))
  places.delete(paneId)

  if (tab) {
    return insertAtGroup(tree, findGroupOfPane(tree, tab)!.id, paneId, 'center', before, false)
  }

  return neighbour ? insertBeside(tree, neighbour, paneId) : null
}
