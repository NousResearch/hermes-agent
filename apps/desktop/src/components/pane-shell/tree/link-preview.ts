import { findGroupOfPane, type LayoutNode, movePane } from './model'
import { showsInSheet } from './shows-in-sheet'

/** Move a linked preview that finished in the background to its source split.
 *  A pane shown in the narrow sheet keeps its saved docked location. */
export function previewSourceLayout(
  tree: LayoutNode | null,
  paneId: string,
  preferredGroupId: string | undefined,
  visible: boolean
): LayoutNode | null {
  if (!tree || !preferredGroupId || showsInSheet(paneId)) {
    return null
  }

  const from = findGroupOfPane(tree, paneId)

  return from && from.id !== preferredGroupId && !visible
    ? movePane(tree, paneId, { groupId: preferredGroupId, pos: 'center' })
    : null
}
