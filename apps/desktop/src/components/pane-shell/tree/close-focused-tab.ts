import { registry } from '@/contrib/registry'

import { $layoutEditMode, $layoutEditRevealsHidden } from '../edit-mode'
import { $workspaceMode, $workspaceOwnerKey, workspaceScopeKey } from '../workspace-scope'

import { collectGroups, findGroup, type GroupNode } from './model'
import { resolveDisplayedGroupPanes } from './renderer/strip-visibility'
import {
  $collapsedTreeSides,
  $hiddenTreePanes,
  $layoutTree,
  $narrowViewport,
  $panesWithCloser,
  closeTabPane,
  isHideOnlyPane,
  tabTargetGroup,
  treeSideOfPane
} from './store'
import { $routeCollapsedPanes } from './store-route-collapse'

const paneData = (paneId: string): { placement?: string; uncloseable?: boolean } | undefined =>
  registry.getArea('panes').find(c => c.id === paneId)?.data as
    | { placement?: string; uncloseable?: boolean }
    | undefined

function displayedForClose(group: { active?: string; panes: readonly string[] }) {
  const registered = registry.getArea('panes')

  return resolveDisplayedGroupPanes(group, {
    hiddenPanes: $hiddenTreePanes.get(),
    memoryKey: workspaceScopeKey($workspaceMode.get(), $workspaceOwnerKey.get()),
    narrow: $narrowViewport.get(),
    paneFor: id => registered.find(c => c.id === id),
    revealsHidden: $layoutEditRevealsHidden.get(),
    routeCollapsed: $routeCollapsedPanes.get()
  })
}

function isGroupVisibleForClose(group: GroupNode, shown: readonly string[], displayed: string): boolean {
  if (group.minimized || shown.length === 0) {
    return false
  }

  if ($layoutEditMode.get()) {
    return true
  }

  const side = treeSideOfPane(displayed)

  return !(side && $collapsedTreeSides.get().has(side))
}

function isCloseableFocusedTab(paneId: string): boolean {
  if (!paneId || paneId === 'workspace' || isHideOnlyPane(paneId)) {
    return false
  }

  // Any closeable pane closes; a pinned pane (`uncloseable: true`, e.g. Portal's
  // Overview) still closes via ⌘W when it owns a closer.
  return !paneData(paneId)?.uncloseable || $panesWithCloser.get().has(paneId)
}

/** The zone hosting a keyboard-focused `<webview>` guest, if any. While a
 *  guest holds focus the host can only see the `<webview>` element as
 *  `document.activeElement`, and its keys reach the host solely through
 *  main's guest `before-input-event` hook (preview-guest-escape.ts) — so a ⌘W
 *  arriving now was typed INSIDE that page and must close its tab, not the
 *  zone the pointer happens to rest over (#163609). */
function focusedGuestGroup(): GroupNode | null {
  const focused = typeof document === 'undefined' ? null : document.activeElement
  const tree = $layoutTree.get()

  if (!tree || focused?.tagName !== 'WEBVIEW') {
    return null
  }

  const groupId = focused.closest<HTMLElement>('[data-tree-group]')?.dataset.treeGroup

  return groupId ? findGroup(tree, groupId) : null
}

/** ⌘W target resolver — single owner across every pane zone (chat strips,
 *  preview/page zones, sidebars / Portal's side panel, bottom tool panels, and
 *  plugin panes).
 *
 *  A focused `<webview>` guest's zone wins first (see `focusedGuestGroup`).
 *  Otherwise reuses `tabTargetGroup` (hovered → focused → workspace) so ⌘W
 *  follows the exact same ladder as ⌘1…⌘9 and ⌃Tab. Both `'workspace'` and
 *  closeable panes are eligible targets: a hovered workspace claims ⌘W for
 *  `closeWorkspaceTab` instead of falling through to close a previously-focused
 *  split pane. Standing left chrome (`hideOnly`: sessions / Bots) and hidden,
 *  collapsed, or minimized zones are skipped. */
export function closeFocusedTreeTab(): boolean {
  const eligible = (candidate: GroupNode) => {
    const { activeId, shown } = displayedForClose(candidate)

    if (!isGroupVisibleForClose(candidate, shown, activeId)) {
      return false
    }

    return activeId === 'workspace' || isCloseableFocusedTab(activeId)
  }

  const guest = focusedGuestGroup()
  const group = guest && eligible(guest) ? guest : tabTargetGroup(eligible)

  if (!group) {
    return false
  }

  const { activeId: active } = displayedForClose(group)

  if (!isCloseableFocusedTab(active)) {
    return false
  }

  const side = treeSideOfPane(active)
  const wasCollapsed = Boolean(side && $collapsedTreeSides.get().has(side))
  closeTabPane(active)

  // A pane closer that also drives a side-collapse toggle (e.g. Files) can
  // collapse the entire column even when sibling tabs remain shown in the same
  // or another non-minimized zone on that side. Undo only a collapse caused by
  // this close (never a user's pre-existing collapse in layout edit mode),
  // without calling `setTreeSideCollapsed(side, false)` (which would restore
  // dismissed panes).
  if (side && !wasCollapsed && $collapsedTreeSides.get().has(side)) {
    const hasRemainingOnSide = collectGroups($layoutTree.get()).some(candidate => {
      if (candidate.minimized) {
        return false
      }

      const { shown } = displayedForClose(candidate)

      return shown.some(id => id !== active && treeSideOfPane(id) === side)
    })

    if (hasRemainingOnSide) {
      const collapsed = new Set($collapsedTreeSides.get())
      collapsed.delete(side)
      $collapsedTreeSides.set(collapsed)
    }
  }

  return true
}
