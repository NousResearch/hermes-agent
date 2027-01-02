/**
 * Opener order for layout-tree tab strips (`lib/tab-opener.ts` holds the rule).
 *
 * Every tree write goes through the store's `commit`, so the relations are
 * derived there by diffing each zone's active tab between the old and new tree
 * instead of being threaded through every open/close path: a tab that appears
 * in a zone AND becomes its active tab was opened from the tab it replaced; the
 * active tab leaving the zone (close, dismiss, drag-out) fronts its opener when
 * that is still in the zone; any other activation change forgets the relation.
 *
 * Opening a session tab lands in TWO commits: adoption appends the pane behind
 * the active tab, then a reveal fronts it. A pane that arrives without being
 * fronted is remembered as pending against the tab active at that moment, and
 * fronting it straight from that tab records the relation the same way.
 * The relations are in-memory only, never persisted with the layout.
 */

import { closeTarget, openedFrom, type TabOpener } from '@/lib/tab-opener'

import { findGroup, groupLeafIds, type GroupNode, type LayoutNode, setActivePane } from './model'

const openers = new Map<string, TabOpener>()
/** Per zone: the pane most recently added behind its active tab, not fronted yet. */
const pendingOpens = new Map<string, TabOpener>()

function pruneRemovedZones(zones: ReadonlySet<string>) {
  for (const map of [openers, pendingOpens]) {
    for (const groupId of [...map.keys()]) {
      if (!zones.has(groupId)) {
        map.delete(groupId)
      }
    }
  }
}

/** Track a pane added without becoming active; drop the pending entry once its pane leaves. */
function notePendingOpen(groupId: string, before: GroupNode, after: GroupNode) {
  const added = after.panes.filter(pane => !before.panes.includes(pane)).at(-1)
  const pending = added ? openedFrom(added, after.active) : (pendingOpens.get(groupId) ?? null)

  if (pending && after.panes.includes(pending.tab)) {
    pendingOpens.set(groupId, pending)
  } else {
    pendingOpens.delete(groupId)
  }
}

/** True while a `holdTabOpeners` run is in progress. */
let holding = false

/**
 * Run `reveal` (one logical open that fronts other panes on the way, e.g. the
 * portal's Overview before the preview) as ONE change for opener tracking: its
 * inner commits are not diffed, the tree before and after the whole run is.
 * For reveals only: a tab closed inside the run is not re-fronted here.
 */
export function holdTabOpeners(reveal: () => void, currentTree: () => LayoutNode | null): void {
  if (holding) {
    reveal()

    return
  }

  const start = currentTree()
  holding = true

  try {
    reveal()
  } finally {
    holding = false
    const end = currentTree()

    if (end) {
      followTabOpeners(start, end, group => group.panes)
    }
  }
}

/** `shownPanes` names the tabs a zone's strip actually paints: an opener that
 *  is in the zone but hidden (chrome-hidden, route-collapsed, unregistered) must
 *  not be fronted. */
export function followTabOpeners(
  prev: LayoutNode | null,
  next: LayoutNode,
  shownPanes: (group: GroupNode) => readonly string[]
): LayoutNode {
  if (holding) {
    return next
  }

  const zones = new Set(groupLeafIds(next))
  let out = next

  pruneRemovedZones(zones)

  for (const groupId of zones) {
    const before = prev ? findGroup(prev, groupId) : null
    const after = findGroup(next, groupId)

    if (!before || !after) {
      openers.delete(groupId)
      pendingOpens.delete(groupId)

      continue
    }

    if (before.active === after.active) {
      notePendingOpen(groupId, before, after)

      continue
    }

    const relation = openers.get(groupId) ?? null
    const pending = pendingOpens.get(groupId) ?? null
    openers.delete(groupId)
    pendingOpens.delete(groupId)

    if (!after.panes.includes(before.active)) {
      const target = closeTarget(relation, before.active, shownPanes(after), after.active)

      if (target !== after.active) {
        out = setActivePane(out, groupId, target)
      }

      continue
    }

    const fromPending = pending?.tab === after.active && pending.opener === before.active ? pending : null
    const opened = before.panes.includes(after.active) ? fromPending : openedFrom(after.active, before.active)

    if (opened) {
      openers.set(groupId, opened)
    }
  }

  return out
}

/** A tab whose pane id changed keeps its opener, and stays the opener of the tab it opened. */
export function renameTabOpener(from: string, to: string): void {
  const rename = (pane: string) => (pane === from ? to : pane)

  for (const map of [openers, pendingOpens]) {
    for (const [groupId, relation] of map) {
      const next = openedFrom(rename(relation.tab), rename(relation.opener))

      if (next) {
        map.set(groupId, next)
      } else {
        map.delete(groupId)
      }
    }
  }
}

export function resetTabOpenersForTests() {
  openers.clear()
  pendingOpens.clear()
}
