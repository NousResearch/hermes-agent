import { computed } from 'nanostores'

import { $widthClass } from '@/app/redesign/breakpoints'
import {
  allPaneIds,
  findGroupOfPane,
  type LayoutNode,
  normalize,
  type SplitNode
} from '@/components/pane-shell/tree/model'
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

/** `node` with the group `id` swapped for `next`; null empties it, for `normalize` to drop. */
function replaceGroup(node: LayoutNode, id: string, next: LayoutNode | null): LayoutNode {
  if (node.type === 'group') {
    return node.id === id ? (next ?? { ...node, panes: [] }) : node
  }

  return { ...node, children: node.children.map(child => replaceGroup(child, id, next)) }
}

/**
 * How a phone shows `tree`: a terminal on screen in a row beside the chat is drawn under it, as
 * classic's bottom terminal is. Beside it, its column kept its width and crushed the chat to a sliver
 * (HADESK-665). The terminal's zone keeps its own group, so every zone action still lands on the
 * saved tree. Anything else is drawn as saved: a terminal above or below the chat already, in a
 * preset's own band (Terminal deck, Quad), stacked with the chat, hidden, behind another tab of its
 * zone, or minimized.
 */
export function phoneTerminalView(tree: LayoutNode, hidden: ReadonlySet<string>): LayoutNode {
  const chat = findGroupOfPane(tree, CHAT)
  const terminal = findGroupOfPane(tree, TERMINAL)

  if (
    !chat ||
    !terminal ||
    hidden.has(TERMINAL) ||
    terminal.active !== TERMINAL ||
    terminal.minimized ||
    splitJoining(tree, CHAT, TERMINAL)?.orientation !== 'row'
  ) {
    return tree
  }

  const withoutTerminal = normalize(replaceGroup(tree, terminal.id, null))

  if (!withoutTerminal) {
    return tree
  }

  return replaceGroup(withoutTerminal, chat.id, {
    children: [chat, terminal],
    id: `${chat.id}:phone-terminal`,
    orientation: 'column',
    type: 'split',
    // Classic's bottom terminal: about a fifth of the height under the chat.
    weights: [4, 1]
  })
}

/**
 * The tree the workspace draws. On a phone (the redesign's compact width class) that is the phone
 * view above; everywhere else, and in storage, it is the user's layout as saved. The phone view is
 * never written back, so the preset, the user-placed pins and the saved tree stay the user's, and a
 * wider window or a reload draws their own layout. A medium (half-screen) window draws it as saved.
 */
export const $workspaceLayoutView = computed(
  [$layoutTree, $hiddenTreePanes, $widthClass, $portalShell],
  (tree, hidden, width, portal) => (tree && portal && width === 'compact' ? phoneTerminalView(tree, hidden) : tree)
)
