import { type ComponentProps, memo } from 'react'

import type { LayoutNode } from '../model'

import { useZoneExpansion } from './expanded-zone'
import { TreeGroup } from './tree-group'
import { TreeSplit } from './tree-split'

/** A zone, touching every window edge while it fills the work area: its header then clears the
 *  window controls and moves the window, wherever its track stands. */
function Zone(props: ComponentProps<typeof TreeGroup>) {
  const edges = useZoneExpansion(props.node.active, props.node.minimized).expanded
    ? { bottomEdge: true, leftEdge: true, rightEdge: true, topEdge: true }
    : {}

  return <TreeGroup {...props} {...edges} />
}

/** Dispatch a layout node to its renderer — the split/group recursion point.
 *  `root` marks the tree's top split (side collapse applies only there).
 *  `rootRow` marks the row split that owns the side columns — usually the root
 *  itself, but in a column-root layout (Terminal deck, Quad) it's the row
 *  child holding sessions/workspace/files. Side collapse (⌘B/⌘J) applies here.
 *  `parentAxis` is the containing split's orientation — a group collapses
 *  ALONG that axis, so it picks the minimized form (row → vertical rail,
 *  column → horizontal header). `railSide` is which half of that row the
 *  child sits in — the rail's divider stroke faces the content side.
 *
 *  Memoized at the recursion boundary: a side toggle re-renders the root split,
 *  but a subtree whose node and edge props did not change has nothing to say.
 *  Without this, every ⌘B/⌘J or rail-panel click re-rendered the whole chat and
 *  session list under the tree, which is what made opening the sidebar feel
 *  like a freeze. */
export const TreeNode = memo(function TreeNode({
  node,
  parentAxis,
  railSide,
  root,
  rootRow,
  topEdge = false,
  bottomEdge = false,
  leftEdge = false,
  rightEdge = false
}: {
  node: LayoutNode
  parentAxis?: 'column' | 'row'
  railSide?: 'left' | 'right'
  root?: boolean
  rootRow?: boolean
  topEdge?: boolean
  bottomEdge?: boolean
  leftEdge?: boolean
  rightEdge?: boolean
}) {
  return node.type === 'split' ? (
    <TreeSplit
      bottomEdge={bottomEdge}
      leftEdge={leftEdge}
      node={node}
      rightEdge={rightEdge}
      root={root}
      rootRow={rootRow}
      topEdge={topEdge}
    />
  ) : (
    <Zone
      bottomEdge={bottomEdge}
      leftEdge={leftEdge}
      node={node}
      parentAxis={parentAxis}
      railSide={railSide}
      rightEdge={rightEdge}
      topEdge={topEdge}
    />
  )
})
