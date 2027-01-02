import { computed } from 'nanostores'

import { $widthClass } from '@/app/redesign/breakpoints'
import {
  allPaneIds,
  findGroupOfPane,
  type GroupNode,
  type LayoutNode,
  normalize,
  type SplitNode
} from '@/components/pane-shell/tree/model'
import { $hiddenTreePanes, $layoutTree, displayedPaneInGroup } from '@/components/pane-shell/tree/store'
import { $routeCollapsedPanes } from '@/components/pane-shell/tree/store-route-collapse'
import { $viewSplitWeights } from '@/components/pane-shell/tree/store-view-splits'
import { $portalShell } from '@/store/shell-variant'

const TERMINAL = 'terminal'
const CHAT = 'workspace'
// Classic's bottom terminal: about a fifth of the height under the chat.
const STACK_WEIGHTS = [4, 1]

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

/** Every saved split's child count, by id. */
function splitSizes(node: LayoutNode, sizes = new Map<string, number>()): Map<string, number> {
  if (node.type === 'split') {
    sizes.set(node.id, node.children.length)
    node.children.forEach(child => splitSizes(child, sizes))
  }

  return sizes
}

/**
 * A split the view reshaped (it lost the terminal's column, or took a flattened child's) gets a
 * view-only id, so its divider resizes into `weights` and never writes a weight list of the wrong
 * length into the saved split: the loader rejects that tree and the layout falls back to default.
 */
function viewOnlyReshaped(
  node: LayoutNode,
  saved: Map<string, number>,
  weights: ReadonlyMap<string, number[]>
): LayoutNode {
  if (node.type !== 'split') {
    return node
  }

  const children = node.children.map(child => viewOnlyReshaped(child, saved, weights))
  const size = saved.get(node.id)

  if (size === undefined || size === children.length) {
    return { ...node, children }
  }

  const id = `${node.id}:phone-view`
  const kept = weights.get(id)

  return { ...node, children, id, weights: kept?.length === children.length ? kept : node.weights }
}

/**
 * How a phone shows `tree`: a terminal on screen in a row beside the chat is drawn under it, as
 * classic's bottom terminal is. Beside it, its column kept its width and crushed the chat to a sliver
 * (HADESK-665). The terminal's zone keeps its own group, so every zone action still lands on the
 * saved tree. Anything else is drawn as saved: a terminal above or below the chat already, in a
 * preset's own band (Terminal deck, Quad), stacked with the chat, hidden, minimized, or behind
 * another tab its zone paints (`displayed` is the tab a zone paints, as its strip resolves it: a
 * narrow window drops a collapsible tab such as Overview, and the terminal behind it shows).
 */
export function phoneTerminalView(
  tree: LayoutNode,
  hidden: ReadonlySet<string>,
  displayed: (group: GroupNode) => string = group => group.active ?? '',
  weights: ReadonlyMap<string, number[]> = new Map()
): LayoutNode {
  const chat = findGroupOfPane(tree, CHAT)
  const terminal = findGroupOfPane(tree, TERMINAL)

  if (
    !chat ||
    !terminal ||
    hidden.has(TERMINAL) ||
    displayed(terminal) !== TERMINAL ||
    terminal.minimized ||
    splitJoining(tree, CHAT, TERMINAL)?.orientation !== 'row'
  ) {
    return tree
  }

  const lifted = normalize(replaceGroup(tree, terminal.id, null))

  if (!lifted) {
    return tree
  }

  const withoutTerminal = viewOnlyReshaped(lifted, splitSizes(tree), weights)

  const id = `${chat.id}:phone-terminal`

  // Its divider resizes into `weights` ($viewSplitWeights), not the saved tree.
  return replaceGroup(withoutTerminal, chat.id, {
    children: [chat, terminal],
    id,
    orientation: 'column',
    type: 'split',
    weights: weights.get(id) ?? STACK_WEIGHTS
  })
}

/**
 * The tree the workspace draws. On a phone (the redesign's compact width class) that is the phone
 * view above; everywhere else, and in storage, it is the user's layout as saved. The phone view is
 * never written back, so the preset, the user-placed pins and the saved tree stay the user's, and a
 * wider window or a reload draws their own layout. A medium (half-screen) window draws it as saved.
 */
export const $workspaceLayoutView = computed(
  [$layoutTree, $hiddenTreePanes, $routeCollapsedPanes, $viewSplitWeights, $widthClass, $portalShell],
  (tree, hidden, _routeCollapsed, weights, width, portal) =>
    tree && portal && width === 'compact' ? phoneTerminalView(tree, hidden, displayedPaneInGroup, weights) : tree
)
