import { $widthClass } from '@/app/redesign/breakpoints'
import { allPaneIds, findGroupOfPane, type LayoutNode, movePane, type SplitNode } from '@/components/pane-shell/tree/model'
import { $hiddenTreePanes, $layoutTree } from '@/components/pane-shell/tree/store'
import { $portalShell } from '@/store/shell-variant'

const TERMINAL = 'terminal'
const CHAT = 'workspace'

/** The innermost split holding both panes, or null when they share a group or one is missing. */
function splitJoining(node: LayoutNode, a: string, b: string): null | SplitNode {
  if (node.type !== 'split') {
    return null
  }

  const both = node.children.find(child => {
    const ids = allPaneIds(child)

    return ids.includes(a) && ids.includes(b)
  })

  if (both) {
    return splitJoining(both, a, b)
  }

  const ids = allPaneIds(node)

  return ids.includes(a) && ids.includes(b) ? node : null
}

/** The phone layout of `tree`: a shown terminal in a row beside the chat moves under it. Null when
 *  there is nothing to move (a terminal above or below the chat, in a preset's own band, stacked
 *  with it, hidden, or absent). */
export function phoneTerminalTree(tree: LayoutNode, hidden: ReadonlySet<string>): LayoutNode | null {
  const chat = findGroupOfPane(tree, CHAT)

  if (!chat || hidden.has(TERMINAL) || splitJoining(tree, CHAT, TERMINAL)?.orientation !== 'row') {
    return null
  }

  return movePane(tree, TERMINAL, { groupId: chat.id, pos: 'bottom' })
}

/**
 * On a phone (the redesign's compact width class) a terminal beside the chat kept its column's
 * width in the grid and crushed the chat to a sliver (HADESK-665); there it shows under the chat,
 * as classic's bottom terminal does. It is a placement for the viewport, not a layout edit: the
 * tree is set on screen but not saved, the preset and the user-placed pins are untouched, a reload
 * on the phone places it again, and a window that widens out of the phone class gets back the
 * layout it had, unless the user has changed it since. A medium (half-screen) window keeps the
 * user's layout as it is.
 */
export function bindPhoneTerminalDock(): () => void {
  let before: LayoutNode | null = null
  let docked: LayoutNode | null = null

  const sync = () => {
    const tree = $layoutTree.get()

    if (!tree) {
      return
    }

    if (!$portalShell.get() || $widthClass.get() !== 'compact') {
      if (before && tree === docked) {
        $layoutTree.set(before)
      }

      before = docked = null

      return
    }

    const next = phoneTerminalTree(tree, $hiddenTreePanes.get())

    if (next && next !== tree) {
      before = docked && tree === docked ? before : tree
      docked = next
      $layoutTree.set(next)
    }
  }

  const unbind = [$widthClass, $portalShell, $layoutTree, $hiddenTreePanes].map(store => store.listen(sync))

  sync()

  return () => unbind.forEach(off => off())
}
