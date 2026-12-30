/**
 * A tab whose pane id changes under it (a chat's stored id rotated) is still the SAME tab: it keeps
 * its slot, its place in front and the tab it goes back to when closed. Removing the old pane and
 * adopting the new one instead reads as a close, which fronts another tab (#170378).
 */

import { replaceRememberedPane } from '../workspace-scope'

import { findGroupOfPane, renamePane, setActivePane } from './model'
import { $layoutTree, persistTree } from './store'
import { renameTabOpener } from './tab-opener'

/** Hand `from`'s tab over to `to`. When `to` already has a tab of its own (the chat was open under
 *  both ids), that one survives and comes to the front only if `from` was in front. */
export function renameTreePane(from: string, to: string): void {
  const tree = $layoutTree.get()
  const source = tree ? findGroupOfPane(tree, from) : null

  if (!tree || !source || from === to) {
    return
  }

  const twin = findGroupOfPane(tree, to)

  renameTabOpener(from, to)
  replaceRememberedPane(from, to)

  if (!twin) {
    $layoutTree.set(renamePane(tree, from, to))
  } else if (source.active === from) {
    $layoutTree.set(setActivePane(tree, twin.id, to))
  }

  persistTree()
}
