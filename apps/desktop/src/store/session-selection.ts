import { atom } from 'nanostores'

// Explicit sidebar multi-select mode. Off by default: every existing row
// gesture (shift-click pin, alt+shift archive, ctrl/cmd-click new tab,
// ctrl/cmd+shift new window) keeps working unchanged until the user opts in
// via a row's "Select chats" menu item. Only while this is true do plain and
// shift clicks turn into selection toggles/ranges instead.
export const $selectionModeActive = atom(false)

export const $selectedSessionIds = atom<string[]>([])

export interface BulkSessionActions {
  archive: (sessionIds: string[]) => Promise<void>
  remove: (sessionIds: string[]) => Promise<void>
}

// Published by the wiring layer (ContribWiring) so the action bar — several
// prop layers away from where sessions are archived/removed — can call the
// real bulk verbs without threading them down.
export const $bulkSessionActions = atom<BulkSessionActions | null>(null)

export function registerBulkSessionActions(actions: BulkSessionActions | null): void {
  $bulkSessionActions.set(actions)
}

// The DATA order of each list's shown rows, published by the section that
// owns it (see sessions-section.tsx) under a per-section key. Range selection
// walks this order, not DOM order: virtualization only mounts a window, and a
// range spanning a scrolled-out row must still cover everything between its
// two ends. A plain module map, not a store: nothing renders off it.
const rowOrderByList = new Map<string, readonly string[]>()

// The last row touched by an explicit click (enter, toggle, or the target end
// of a previous range): the anchor a following shift-click ranges from.
let anchorId: string | null = null

export function registerSessionRowOrder(listKey: string, ids: readonly string[]): void {
  rowOrderByList.set(listKey, ids)
}

export function forgetSessionRowOrder(listKey: string): void {
  rowOrderByList.delete(listKey)
}

/** Row-menu entry point: start selection mode with exactly this row selected. */
export function enterSelectionMode(sessionId: string): void {
  anchorId = sessionId
  $selectedSessionIds.set([sessionId])
  $selectionModeActive.set(true)
}

/** Plain click while selection mode is active: add/remove just this row. */
export function toggleSessionSelection(sessionId: string): void {
  const current = $selectedSessionIds.get()

  anchorId = sessionId
  $selectedSessionIds.set(
    current.includes(sessionId) ? current.filter(id => id !== sessionId) : [...current, sessionId]
  )
}

/** Shift-click while selection mode is active: the contiguous run from the
 *  anchor to this row within the one list that holds both. Ranges never span
 *  two lists; with no anchor, or the anchor in another list (or a project lane
 *  that publishes no order), it degrades to a plain toggle. */
export function selectSessionRange(sessionId: string): void {
  const anchor = anchorId
  const order = anchor && [...rowOrderByList.values()].find(ids => ids.includes(anchor) && ids.includes(sessionId))

  if (!anchor || !order) {
    toggleSessionSelection(sessionId)

    return
  }

  const anchorIndex = order.indexOf(anchor)
  const targetIndex = order.indexOf(sessionId)
  const [start, end] = anchorIndex <= targetIndex ? [anchorIndex, targetIndex] : [targetIndex, anchorIndex]

  $selectedSessionIds.set(order.slice(start, end + 1))
}

/** A row click while selection mode is on: ⇧ ranges, anything else toggles. */
export function applySelectionClick(sessionId: string, shiftKey: boolean): void {
  if (shiftKey) {
    selectSessionRange(sessionId)
  } else {
    toggleSessionSelection(sessionId)
  }
}

/** Escape, click-out, or a bulk verb finishing: exit selection mode entirely. */
export function clearSessionSelection(): void {
  anchorId = null
  $selectedSessionIds.set([])
  $selectionModeActive.set(false)
}

/** Drop specific ids from the selection (rows that just left the list),
 *  exiting selection mode only if that emptied it — an archive/delete from a
 *  single row's own menu runs outside a bulk verb, so nothing else clears the
 *  "0 selected" action bar a lone removed row would otherwise leave behind. */
export function pruneSessionSelection(removedIds: readonly string[]): void {
  const removed = new Set(removedIds)
  const next = $selectedSessionIds.get().filter(id => !removed.has(id))

  $selectedSessionIds.set(next)

  if (next.length === 0) {
    $selectionModeActive.set(false)
  }
}
