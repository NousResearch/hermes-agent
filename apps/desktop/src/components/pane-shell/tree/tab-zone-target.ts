import { enterPane } from '@/store/fronted-chat'

import { $layoutEditMode } from '../edit-mode'

import { findGroup, type GroupNode } from './model'
import {
  $activeTreeGroup,
  $collapsedTreeSides,
  $hoveredTreeGroup,
  $layoutTree,
  activateTreePane,
  displayedPaneInGroup,
  isHideOnlyPane,
  isSessionStripPane,
  shownPanesInGroup,
  tabTargetGroup,
  treeSideOfPane
} from './store'

/** Is this zone on screen for the keyboard tab verbs (⌘W, ⌘1…⌘9, ⌃Tab)? The
 *  single visibility owner they share: a minimized zone, an empty one, or one
 *  whose side column is collapsed is off screen — unless layout edit mode is
 *  revealing collapsed sides. A stale `$activeTreeGroup` / `$hoveredTreeGroup`
 *  parked on such a zone must hand the key to the next rung, never switch or
 *  close tabs the user cannot see. */
export function isTreeZoneVisible(group: GroupNode, shown: readonly string[], displayed: string): boolean {
  if (group.minimized || shown.length === 0) {
    return false
  }

  if ($layoutEditMode.get()) {
    return true
  }

  const side = treeSideOfPane(displayed)

  return !(side && $collapsedTreeSides.get().has(side))
}

/** A visible zone painting a real tab strip (≥2 shown tabs) — what ⌘1…⌘9 index. */
function isVisibleTabStrip(group: GroupNode): boolean {
  const shown = shownPanesInGroup(group)

  return shown.length >= 2 && isTreeZoneVisible(group, shown, displayedPaneInGroup(group))
}

/** Shared target for tab-number hints and shortcut dispatch (⌘1…⌘9): the first
 *  of hovered / focused / workspace that is a visible tab strip. */
export function treeTabSlotTarget(): GroupNode | null {
  return tabTargetGroup(isVisibleTabStrip)
}

/** A keyboard switch in a chat strip is work in that zone, like clicking its tab: without the note, "the chat
 *  in front" stays on another split. A focused side panel keeps its focus unless the pointer picked the strip. */
function switchTreeTab(group: GroupNode, paneId: string): void {
  const tree = $layoutTree.get()
  const focusedId = $activeTreeGroup.get()
  const focused = focusedId && tree ? findGroup(tree, focusedId) : null
  const hostsChat = (zone: GroupNode) => zone.panes.some(isSessionStripPane)

  activateTreePane(group.id, paneId)

  if (hostsChat(group) && (!focused || hostsChat(focused) || $hoveredTreeGroup.get() === group.id)) {
    enterPane(group.id, paneId)
  }
}

/** ⌘1…⌘9: activate the Nth *visible* tab of the target zone — the first of
 *  hovered / focused / workspace that is a visible tab strip (≥2 shown panes).
 *  Pointing at a lone pane, a minimized zone, or a collapsed side therefore
 *  still switches main's tabs instead of dead-ending. Returns the activated
 *  pane id — the caller needs to know when the slot landed on the workspace
 *  tab (a full page covering it must also route back to the chat) — or null
 *  so it falls back to its default (profile switch) when no zone qualifies. */
export function activateTreeTabSlot(slot: number): null | string {
  const group = treeTabSlotTarget()
  const panes = group ? shownPanesInGroup(group) : []

  if (!group || slot < 1 || slot > panes.length) {
    return null
  }

  switchTreeTab(group, panes[slot - 1])

  return panes[slot - 1]
}

/** ⌃Tab / ⌃⇧Tab: cycle the target zone's *visible* tabs (wrapping) — the same
 *  zones ⌘1…⌘9 serve (chat / page / preview strips, the right side panel, the
 *  bottom tool panel), except a strip of only `hideOnly` chrome (the left
 *  sidebar's sessions / Bots): there ⌃Tab keeps meaning "recent session".
 *  Returns the activated pane id (see `activateTreeTabSlot` — landing on the
 *  workspace under a full page must route back to the chat), or null so the
 *  caller falls back to the recent-session switcher when no zone qualifies.
 *  `onlyGroupId`: the key was pressed in that zone's page, wherever the pointer is. */
export function cycleTreeTabInFocusedZone(direction: 1 | -1, onlyGroupId?: null | string): null | string {
  const qualifies = (candidate: GroupNode) =>
    isVisibleTabStrip(candidate) && !shownPanesInGroup(candidate).every(isHideOnlyPane)

  const tree = $layoutTree.get()
  const only = onlyGroupId && tree ? findGroup(tree, onlyGroupId) : null
  const group = onlyGroupId ? (only && qualifies(only) ? only : null) : tabTargetGroup(qualifies)

  if (!group) {
    return null
  }

  const panes = shownPanesInGroup(group)

  // Step from the tab the zone PAINTS — `group.active` may itself be hidden
  // (Files collapsed mid-cycle), and the zone then shows a stand-in chip.
  const idx = Math.max(0, panes.indexOf(displayedPaneInGroup(group)))
  const nextId = panes[(idx + direction + panes.length) % panes.length]
  switchTreeTab(group, nextId)

  // No strip repair here: cycling needs two shown tabs, which is exactly when
  // auto shows a strip anyway. A zone the user deliberately set to `never`
  // must not be argued with by a keystroke that was only asked to change tabs.
  return nextId
}
