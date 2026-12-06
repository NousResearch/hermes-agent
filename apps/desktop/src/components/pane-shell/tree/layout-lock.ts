/**
 * "All chats use this layout" — one arrangement for every chat.
 *
 * By default the arrangement is per SCOPE: the classic and redesigned shells
 * each keep their own, Advanced and Simple each keep their own, and in the
 * redesigned shell every chat also remembers which tools it had open
 * (app/redesign/chat-tool-panel.ts). That is the right default — but it means
 * opening another chat, or a bot chat, can put the window back into a
 * different arrangement than the one just picked.
 *
 * This module holds the opt-in lock: the user pins the arrangement from the
 * layout editor and the app then applies it everywhere — on a mode or shell
 * switch, and on boot in every window (a chat window that never persists a
 * layout of its own still opens on the pinned one).
 *
 * The lock is a persisted PREFERENCE (one per machine, like the mode), not a
 * layout scope of its own: unlocking hands every scope back the arrangement it
 * had, which is why the lock never writes the other scopes' keys.
 */

import { persistentAtom } from '@/lib/persisted'
import { modeLayout } from '@/store/interface-mode'

import { allPaneIds, findGroupOfPane, isLayoutNode, type LayoutNode } from './model'
import { stripPresetLivePanes, stripPresetResting } from './preset-tree'
import { $activePresetId, $dismissedPanes, $hiddenTreePanes, $layoutTree, applyTree } from './store'

const LAYOUT_LOCK_KEY = 'hermes.desktop.layoutLock.v1'

export interface LayoutLock {
  /** Is the pinned arrangement in force? */
  enabled: boolean
  /** The preset the arrangement came from, when it came from a named layout. */
  presetId: null | string
  /** Panes the arrangement leaves closed (hidden, dismissed or folded to a rail). */
  resting: string[]
  /** Panes chrome-toggled off at pin time. `$hiddenTreePanes` is memory-only, so
   *  a window that never saw that choice needs the record to restore it. */
  hidden: string[]
  /** Panes dismissed (removed from the tree) at pin time — per-scope storage
   *  cannot carry a pin into another scope on its own. */
  dismissed: string[]
  /** The arrangement every chat shows while the lock is on. */
  tree: LayoutNode | null
}

const EMPTY_LOCK: LayoutLock = { dismissed: [], enabled: false, hidden: [], presetId: null, resting: [], tree: null }

const stringList = (value: unknown): string[] =>
  Array.isArray(value) ? value.filter((id): id is string => typeof id === 'string' && id.length > 0) : []

/** Decode leniently: a record written by an older build, or one a person edited
 *  by hand, must never take the window down — an unusable tree simply unlocks. */
function decodeLock(raw: string): LayoutLock {
  const parsed = JSON.parse(raw) as unknown

  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
    return EMPTY_LOCK
  }

  const value = parsed as Partial<LayoutLock>
  const enabled = value.enabled === true && isLayoutNode(value.tree)

  if (!enabled) {
    // Keep no half-record: an enabled=false row is the same as no row at all.
    return EMPTY_LOCK
  }

  return {
    dismissed: stringList(value.dismissed),
    enabled: true,
    hidden: stringList(value.hidden),
    presetId: typeof value.presetId === 'string' && value.presetId.length > 0 ? value.presetId : null,
    resting: stringList(value.resting),
    tree: value.tree as LayoutNode
  }
}

export const $layoutLock = persistentAtom<LayoutLock>(LAYOUT_LOCK_KEY, EMPTY_LOCK, {
  decode: decodeLock,
  encode: value => (value.enabled && value.tree ? JSON.stringify(value) : null)
})

/** Read the lock without subscribing — for paths that only need the boolean. */
export const layoutLockEnabled = (): boolean => $layoutLock.get().enabled

/** The panes an arrangement leaves CLOSED, in the same shape a saved preset
 *  records: hidden (chrome toggled off), dismissed, or folded to its rail. */
function restingPanes(tree: LayoutNode): string[] {
  const hidden = $hiddenTreePanes.get()
  const dismissed = $dismissedPanes.get()

  return allPaneIds(tree).filter(
    id => hidden.has(id) || dismissed.has(id) || Boolean(findGroupOfPane(tree, id)?.minimized)
  )
}

/** Take the arrangement on screen and use it for every chat. Returns false when
 *  there is no tree to pin (a window that has not loaded a layout yet). */
export function lockLayoutToCurrent(): boolean {
  const tree = $layoutTree.get()

  if (!tree) {
    return false
  }

  // A lock is geometry, like a preset: live tiles (session / preview / route)
  // are snapshots of conversations open NOW, so they are stripped before the
  // arrangement is stored — `applyTree` adopts whatever tiles are open where
  // the lock lands.
  const geometry = stripPresetLivePanes(structuredClone(tree))

  if (!geometry) {
    return false
  }

  // Everything the record says about panes is filtered against the STRIPPED
  // geometry: a hidden or dismissed live tile names nothing on apply, and
  // writing its id here would put tile ids back into a stored layout (#94260
  // is the same leak through saved presets).
  const placed = new Set(allPaneIds(geometry))

  $layoutLock.set({
    dismissed: [...$dismissedPanes.get()].filter(id => placed.has(id)),
    enabled: true,
    hidden: [...$hiddenTreePanes.get()].filter(id => placed.has(id)),
    presetId: $activePresetId.get(),
    resting: stripPresetResting(restingPanes(tree), geometry),
    tree: geometry
  })

  return true
}

/** Re-pin the lock to a preset that was just applied to the current scope. Only
 *  a lock that is already on is updated: picking a layout while the box is
 *  unchecked must not switch the lock on. */
export function repinLayoutLock(presetId: string, tree: LayoutNode, resting: readonly string[] = []): void {
  if (!layoutLockEnabled()) {
    return
  }

  const geometry = stripPresetLivePanes(structuredClone(tree))

  if (!geometry) {
    return
  }

  const placed = new Set(allPaneIds(geometry))

  $layoutLock.set({
    dismissed: [...$dismissedPanes.get()].filter(id => placed.has(id)),
    enabled: true,
    hidden: [...$hiddenTreePanes.get()].filter(id => placed.has(id)),
    presetId,
    resting: stripPresetResting(resting, geometry),
    tree: geometry
  })
}

/** Stop forcing an arrangement; every scope keeps the layout it has now. */
export function disableLayoutLock(): void {
  if ($layoutLock.get().enabled) {
    $layoutLock.set(EMPTY_LOCK)
  }
}

const sameTree = (a: LayoutNode | null, b: LayoutNode | null): boolean => JSON.stringify(a) === JSON.stringify(b)

const sameMembers = (a: Iterable<string>, b: readonly string[]): boolean => {
  const left = new Set(a)

  return left.size === new Set(b).size && b.every(id => left.has(id))
}

/** Put the pinned arrangement on screen in the CURRENT scope. Returns true when
 *  it changed something, so callers can skip redundant work. */
export function applyLockedLayout(): boolean {
  const lock = $layoutLock.get()

  if (!lock.enabled || !lock.tree) {
    return false
  }

  const current = $layoutTree.get()
  const placed = new Set(allPaneIds(lock.tree))
  const hidden = lock.hidden.filter(id => placed.has(id))
  const dismissed = lock.dismissed.filter(id => placed.has(id))

  // Geometry alone is not the arrangement: a window or scope can already carry
  // the pinned tree and preset while showing a DIFFERENT set of panes (nothing
  // hidden, a rail unfolded). Comparing what is closed as well as what is
  // placed is what makes the pin mean "this layout, visibility included".
  const settled =
    sameTree(current, lock.tree) &&
    $activePresetId.get() === lock.presetId &&
    sameMembers(current ? restingPanes(current) : [], lock.resting) &&
    sameMembers($hiddenTreePanes.get(), hidden) &&
    sameMembers($dismissedPanes.get(), dismissed)

  if (settled) {
    return false
  }

  applyTree(structuredClone(lock.tree), lock.presetId ?? '', lock.resting)

  // `applyTree` runs each resting pane's closer, which covers the panes with an
  // open/closed store. Chrome-hidden and dismissed panes live in their own
  // stores and, for a window that never made that choice, only the record can
  // put them back. Written only when they differ: a fresh Set would notify
  // every zone for nothing.
  if (!sameMembers($hiddenTreePanes.get(), hidden)) {
    $hiddenTreePanes.set(new Set(hidden))
  }

  if (!sameMembers($dismissedPanes.get(), dismissed)) {
    $dismissedPanes.set(new Set(dismissed))
  }

  return true
}

/**
 * Keep the pinned arrangement in force for the life of the window.
 *
 * - Boot: a window opened while the lock is on starts on the pinned
 *   arrangement, including windows (chats opened separately) that never
 *   persist a layout of their own because `modeLayout` is memory-only there.
 * - Scope switch: entering Simple/Advanced or the redesigned shell re-applies
 *   the pinned arrangement instead of that scope's own stored one.
 *
 * The re-apply runs on a microtask: a scope restore keeps its write guard up
 * while it publishes, and a write made inside that guard would update the
 * screen but never reach the scope's storage — so the arrangement would
 * silently revert on the next switch.
 */
export function bindLayoutLock(): () => void {
  queueMicrotask(applyLockedLayout)

  const stopRestore = modeLayout.onRestore(() => {
    if (layoutLockEnabled()) {
      queueMicrotask(applyLockedLayout)
    }
  })

  // Another window (or the agent's `set_theme`) re-pinning the layout: this
  // window follows so "all chats" means every open chat, not just the last one
  // to be touched.
  const stopLock = $layoutLock.listen(() => {
    if (layoutLockEnabled()) {
      queueMicrotask(applyLockedLayout)
    }
  })

  return () => {
    stopRestore()
    stopLock()
  }
}
