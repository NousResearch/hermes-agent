// Multi-selection state for sidebar session rows (shift-click ranges, ⌘/⌃
// toggles). Every operation is a pure function over an immutable snapshot, so
// the anchor/range/toggle/reset rules — the part that's easy to get subtly
// wrong — are unit-testable without rendering the sidebar. The nanostores atom
// below is the only mutation point; the sidebar clears it on Escape.
//
// Ranges extend over the ORDER THE SIDEBAR ACTUALLY RENDERED, not over the
// session arrays: the callers pass the visible row keys (in DOM order within
// the sidebar's `[data-sidebar-selection-scope]` root), so rows behind a
// collapsed section, a show-more cap, or the virtualizer's window are outside
// the range by construction — only visible rows can be selected, and ranges
// stay correct across sections (Pinned and Recents share one scope).

import { atom } from 'nanostores'

/** Identity of one rendered row: the same `(profile, id)` key the lists key
 *  their rows on (#92454), so profile twins never share a selection. */
export function sidebarRowKey(session: { id: string; profile?: string }): string {
  return `${session.profile ?? ''}::${session.id}`
}

export interface SidebarRowSelection {
  /** The row key the last plain click / toggle landed on; a shift-click
   *  extends the selection from here to the clicked row. */
  anchor: null | string
  /** Row keys currently selected. */
  selected: ReadonlySet<string>
}

/** Escape / initial state: nothing selected, no anchor. */
export const EMPTY_ROW_SELECTION: SidebarRowSelection = { anchor: null, selected: new Set<string>() }

/** A plain click: collapses any multi-selection to just the clicked row and
 *  re-anchors there. */
export function selectRow(key: string): SidebarRowSelection {
  return { anchor: key, selected: new Set([key]) }
}

/** ⌘/⌃-click: adds the row to or removes it from the selection without
 *  disturbing the other members; the clicked row becomes the new anchor. */
export function toggleRow(selection: SidebarRowSelection, key: string): SidebarRowSelection {
  const selected = new Set(selection.selected)

  if (selected.has(key)) {
    selected.delete(key)
  } else {
    selected.add(key)
  }

  return { anchor: key, selected }
}

/** ⇧-click: the inclusive range from the anchor to the clicked row, computed
 *  over `visibleKeys` (the rows actually rendered, in display order), so it
 *  reads the same forward and backward and never reaches hidden rows. With no
 *  usable anchor — none clicked yet, or the anchor collapsed/scrolled out of
 *  the visible list — it selects just the clicked row. The original anchor
 *  survives the extension, so chained shift-clicks keep growing from the same
 *  anchor (file-manager semantics). */
export function extendRange(
  selection: SidebarRowSelection,
  visibleKeys: readonly string[],
  key: string
): SidebarRowSelection {
  const anchorIndex = selection.anchor === null ? -1 : visibleKeys.indexOf(selection.anchor)

  if (anchorIndex === -1) {
    return selectRow(key)
  }

  const targetIndex = visibleKeys.indexOf(key)

  if (targetIndex === -1) {
    return selectRow(key)
  }

  const [from, to] = anchorIndex <= targetIndex ? [anchorIndex, targetIndex] : [targetIndex, anchorIndex]
  // The range REPLACES the selection (file-manager semantics): the anchor's
  // own membership rides along because the range spans it inclusively.
  const selected = new Set(visibleKeys.slice(from, to + 1))

  return { anchor: selection.anchor, selected }
}

export const $sidebarRowSelection = atom<SidebarRowSelection>(EMPTY_ROW_SELECTION)

/** The visible flat row order for a shift-click: every row the sidebar
 *  rendered, in DOM order, within the clicked row's scope. Collapsed sections
 *  and truncated rows are not in the DOM, so they cannot appear here. */
export function visibleSidebarRowKeys(target: Element | null): string[] {
  const root: ParentNode =
    target?.closest('[data-sidebar-selection-scope]') ?? (target?.ownerDocument ?? document) as ParentNode

  return Array.from(root.querySelectorAll('[data-session-row]'))
    .map(row => row.getAttribute('data-session-row'))
    .filter((key): key is string => key !== null)
}
