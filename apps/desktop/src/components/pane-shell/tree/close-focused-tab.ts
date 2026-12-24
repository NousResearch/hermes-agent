import { registry } from '@/contrib/registry'

import { findGroup, findGroupOfPane, type GroupNode } from './model'
import {
  $activeTreeGroup,
  $collapsedTreeSides,
  $hoveredTreeGroup,
  $layoutTree,
  $panesWithCloser,
  closeTabPane,
  displayedPaneInGroup,
  isHideOnlyPane,
  shownPanesInGroup,
  treeSideOfPane
} from './store'

const paneData = (paneId: string): { placement?: string; uncloseable?: boolean } | undefined =>
  registry.getArea('panes').find(c => c.id === paneId)?.data as
    | { placement?: string; uncloseable?: boolean }
    | undefined

const isRightSidePane = (paneId: string): boolean =>
  paneData(paneId)?.placement === 'right' || treeSideOfPane(paneId) === 'right'

function isGroupVisibleForClose(group: GroupNode): boolean {
  if (shownPanesInGroup(group).length === 0) {
    return false
  }

  const displayed = displayedPaneInGroup(group)
  const side = treeSideOfPane(displayed)

  return !(side && $collapsedTreeSides.get().has(side))
}

function isCloseableFocusedTab(paneId: string): boolean {
  if (!paneId || paneId === 'workspace' || isHideOnlyPane(paneId)) {
    return false
  }

  if (!paneData(paneId)?.uncloseable) {
    return true
  }

  // Pinned right-side panes (Portal's Overview) are uncloseable in the tab strip
  // (no × button), yet own a closer so ⌘W over the selected right pane closes
  // that side pane instead of falling through to close the chat.
  return isRightSidePane(paneId) && $panesWithCloser.get().has(paneId)
}

/** ⌘W target resolver — single owner across chat strips, preview/page zones,
 *  right sidebars / Portal's right tool panel, and bottom tool panels.
 *
 *  Walks the hovered → focused → workspace ladder, evaluating every closeable
 *  zone kind at each rung before falling back to workspace. That prevents a
 *  stacked session tab in main from stealing ⌘W from a focused right pane or
 *  bottom tool panel. Standing left chrome (`hideOnly`: sessions / Bots) and
 *  hidden/collapsed zones are skipped.
 *
 *  Returns false when only the uncloseable workspace tab remains, so
 *  `closeWorkspaceTab` can handle main (or stay a no-op). */
export function closeFocusedTreeTab(): boolean {
  const tree = $layoutTree.get()

  if (!tree) {
    return false
  }

  const candidates: GroupNode[] = []
  const seen = new Set<string>()

  for (const groupId of [$hoveredTreeGroup.get(), $activeTreeGroup.get()]) {
    const group = groupId ? findGroup(tree, groupId) : null

    if (group && !seen.has(group.id)) {
      seen.add(group.id)
      candidates.push(group)
    }
  }

  const main = findGroupOfPane(tree, 'workspace')

  if (main && !seen.has(main.id)) {
    candidates.push(main)
  }

  for (const group of candidates) {
    if (!isGroupVisibleForClose(group)) {
      continue
    }

    const active = displayedPaneInGroup(group)

    if (isCloseableFocusedTab(active)) {
      closeTabPane(active)

      return true
    }
  }

  return false
}
