/**
 * Opener order for layout-tree tab strips (`lib/tab-opener.ts` holds the rule).
 *
 * Every tree write goes through the store's `commit`, so the relations are
 * derived there by diffing each zone's active tab between the old and new tree
 * instead of being threaded through every open/close path: a tab that appears
 * in a zone AND becomes its active tab was opened from the tab it replaced; the
 * active tab leaving the zone (close, dismiss, drag-out) fronts its opener when
 * that is still in the zone; any other activation change forgets the relation.
 * The relations are in-memory only, never persisted with the layout.
 */

import { closeTarget, openedFrom, type TabOpener } from '@/lib/tab-opener'

import { findGroup, groupLeafIds, type LayoutNode, setActivePane } from './model'

const openers = new Map<string, TabOpener>()

export function followTabOpeners(prev: LayoutNode | null, next: LayoutNode): LayoutNode {
  let out = next

  for (const groupId of groupLeafIds(next)) {
    const before = prev ? findGroup(prev, groupId) : null
    const after = findGroup(next, groupId)

    if (!before || !after) {
      openers.delete(groupId)

      continue
    }

    if (before.active === after.active) {
      continue
    }

    const relation = openers.get(groupId) ?? null
    openers.delete(groupId)

    if (!after.panes.includes(before.active)) {
      const target = closeTarget(relation, before.active, after.panes, after.active)

      if (target !== after.active) {
        out = setActivePane(out, groupId, target)
      }

      continue
    }

    const opened = before.panes.includes(after.active) ? null : openedFrom(after.active, before.active)

    if (opened) {
      openers.set(groupId, opened)
    }
  }

  return out
}

export function resetTabOpenersForTests() {
  openers.clear()
}
