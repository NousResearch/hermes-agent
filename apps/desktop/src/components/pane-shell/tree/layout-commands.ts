/**
 * Live tree layout commands: read the store's tree, run a pure model op, and
 * commit the result. Split from `store.ts` so the hot store module (which is
 * already over its line cap) does not grow with command wrappers.
 */

import {
  equalizeAllSplits,
  findGroup,
  findGroupOfPane,
  groupLeafIds,
  type GroupNode,
  insertAtRootEdge,
  type LayoutNode,
  mirrorTreeHorizontal,
  type RootEdge,
  setActivePane,
  swapPanes
} from './model'
import {
  $layoutTree,
  commit,
  isPaneVisible,
  markActivePreset,
  markPaneUserPlaced,
  shownPanesInGroup,
  tabTargetGroup
} from './store'

/**
 * The on-screen pane a swap can exchange: the stack's active tab when the
 * strip paints it, else the first visible tab. Null for minimized zones,
 * collapsed sides, and groups whose every tab is chrome-hidden — the default
 * tree carries `review` beside `files`, and swapping with a hidden pane is
 * never what "next pane" means.
 */
function groupSwapPane(group: GroupNode): string | null {
  if (group.minimized) {
    return null
  }

  const shown = shownPanesInGroup(group)
  const paneId = shown.includes(group.active) ? group.active : shown[0]

  return paneId && isPaneVisible(paneId) ? paneId : null
}

/** The titlebar flip toggle (⌘\): mirror the whole layout left↔right. */
export function mirrorLayoutTree() {
  const tree = $layoutTree.get()

  if (tree) {
    commit(mirrorTreeHorizontal(tree))
  }
}

/** Root-edge drop: wrap the whole workspace in a full-edge split holding the
 *  dragged block. Same bookkeeping as `moveTreePanes` — it rearranges panes,
 *  so the preset becomes custom and the panes count as user-placed. */
export function moveTreePanesToRootEdge(paneIds: readonly string[], edge: RootEdge, activeId?: string) {
  const tree = $layoutTree.get()

  if (!tree || paneIds.length === 0) {
    return
  }

  let next = insertAtRootEdge(tree, paneIds, edge)

  if (activeId) {
    const landed = findGroupOfPane(next, activeId)

    if (landed && landed.active !== activeId) {
      next = setActivePane(next, landed.id, activeId)
    }
  }

  if (next === tree) {
    return
  }

  commit(next)
  markActivePreset('custom')

  for (const paneId of paneIds) {
    markPaneUserPlaced(paneId)
  }
}

/** Equalize every split in the layout to uniform shares (the keyboard/palette
 *  counterpart of double-clicking each seam). */
export function equalizeTreeSplits() {
  const tree = $layoutTree.get()

  if (!tree) {
    return
  }

  const next: LayoutNode = equalizeAllSplits(tree)

  if (next !== tree) {
    commit(next)
  }
}

/**
 * Swap the focused zone's active pane with the next zone's active pane in tree
 * order. No-op on the last zone (there is no next pane to exchange with).
 * Geometry is exchanged, not tabs: both zones keep their strips and weights.
 */
export function swapTreePaneWithNext() {
  const tree = $layoutTree.get()

  if (!tree) {
    return
  }

  const current = tabTargetGroup(group => groupSwapPane(group) !== null)
  const paneA = current ? groupSwapPane(current) : null

  if (!current || !paneA) {
    return
  }

  const order = groupLeafIds(tree)
  const at = order.indexOf(current.id)
  let paneB: string | null = null

  for (let i = at + 1; i < order.length && !paneB; i++) {
    const group = findGroup(tree, order[i]!)

    paneB = group ? groupSwapPane(group) : null
  }

  if (!paneB) {
    return
  }

  const next = swapPanes(tree, paneA, paneB)

  if (next === tree) {
    return
  }

  commit(next)
  markActivePreset('custom')
  markPaneUserPlaced(paneA)
  markPaneUserPlaced(paneB)
}
