import { computed } from 'nanostores'

import { findGroup, findGroupOfPane } from '@/components/pane-shell/tree/model'
import {
  $activeTreeGroup,
  $collapsedTreeSides,
  $dismissedPanes,
  $hiddenTreePanes,
  $layoutTree,
  isPaneVisible
} from '@/components/pane-shell/tree/store'
import { $registryVersion } from '@/contrib/registry'

import { $overviewContributions } from './overview-contributions'
import { $lastApprovalContentPane, isApprovalContentPane } from './session-focus'

// Unlike session focus, the status bar must also distinguish a plugin workspace
// from the private chat remembered behind it, even while Files has focus.
export const $focusedContentPane = computed(
  [
    $activeTreeGroup,
    $layoutTree,
    $lastApprovalContentPane,
    $dismissedPanes,
    $hiddenTreePanes,
    $collapsedTreeSides,
    $registryVersion
  ],
  (groupId, tree, remembered) => {
    const active = tree && groupId ? findGroup(tree, groupId)?.active : undefined
    const visible = (paneId?: null | string) => (paneId && isPaneVisible(paneId) ? paneId : undefined)

    // A preview fronting the remembered pane's group covers it without leaving it.
    const covered = (paneId: null | string) => {
      if (!paneId || !tree || $hiddenTreePanes.get().has(paneId) || $dismissedPanes.get().has(paneId)) {
        return undefined
      }

      const front = findGroupOfPane(tree, paneId)?.active

      return front && !isApprovalContentPane(front) && visible(front) ? paneId : undefined
    }

    return (
      (isApprovalContentPane(active) && visible(active)) ||
      visible(remembered) ||
      covered(remembered) ||
      visible(tree ? findGroupOfPane(tree, 'workspace')?.active : undefined)
    )
  }
)

export const isGroupChatPane = (paneId?: string): boolean =>
  Boolean(paneId?.startsWith('plugin-workspace:hermes-bots:group:'))

export const $groupChatInFront = computed($focusedContentPane, isGroupChatPane)

// A group may be mounted beside another group. Never fall back to the first
// Overview contribution while a room is opening, closing or reconnecting.
export const $focusedGroupWorkspace = computed([$focusedContentPane, $overviewContributions], (pane, entries) =>
  isGroupChatPane(pane) ? Object.values(entries).find(entry => entry.paneId === pane && entry.workspace) : undefined
)
