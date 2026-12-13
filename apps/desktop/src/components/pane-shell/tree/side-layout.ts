import { allPaneIds, type LayoutNode, type SplitNode } from './model'

/** In Terminal deck and Quad the side columns live inside the row above the bottom band. */
export function rowWithMain(tree: LayoutNode | null, isMain: (id: string) => boolean): SplitNode | null {
  if (tree?.type !== 'split') {
    return null
  }

  if (tree.orientation === 'row') {
    return tree
  }

  return tree.children.find(
    (child): child is SplitNode => child.type === 'split' && child.orientation === 'row' && allPaneIds(child).some(isMain)
  ) ?? null
}

/** A side toggle acts on a whole column. A split containing an independently
 *  placed tool must stay up, just like a column containing a chat. */
export function sideOfColumn(
  row: SplitNode | null,
  paneId: string,
  isMain: (id: string) => boolean,
  independent: (id: string) => boolean
): 'left' | 'right' | null {
  if (!row) {
    return null
  }

  const columns = row.children.map(allPaneIds)
  const index = columns.findIndex(ids => ids.includes(paneId))
  const main = columns.flatMap((ids, i) => (ids.some(id => id === 'workspace' || isMain(id)) ? [i] : []))

  if (index < 0 || !main.length) {
    return null
  }

  const side = index < main[0] ? 'left' : index > main[main.length - 1] ? 'right' : null

  return side && columns[index].some(independent) ? null : side
}
