import { computed } from 'nanostores'

import { Codecs, persistentAtom } from '@/lib/persisted'
import { readKey } from '@/lib/storage'
import { modeBound } from '@/store/interface-mode'
import { $statusbarStripAvailable } from '@/store/statusbar-strip'

// v1 (`hermes.desktop.statusbarHidden`) was seeded with the approval pill
// hidden, so every existing store carried an `approval-mode` the user never
// chose. v2 seeds from v1 minus that id: other customizations survive, the
// pill appears once on update, and hiding it again persists here. v3 seeds from
// v2 minus `context-usage`: that readout was hidden by default and became
// undiscoverable in the redesign (HADESK-708), so it now ships visible while
// every other choice survives; hiding it again persists here.
const STATUSBAR_HIDDEN_STORAGE_KEY = 'hermes.desktop.statusbarHidden.v3'
const LEGACY_HIDDEN_STORAGE_KEY = 'hermes.desktop.statusbarHidden.v2'
const ANCIENT_HIDDEN_STORAGE_KEY = 'hermes.desktop.statusbarHidden'
// v1 (`hermes.desktop.statusbarVisible`) shipped a stretch where the bar was
// opt-in, so many stores hold a `false` the user never chose. v2 is read fresh
// and the v1 key is deliberately NOT seeded from: every existing install comes
// back to "on" once, and hiding it again persists here.
const STATUSBAR_VISIBLE_STORAGE_KEY = 'hermes.desktop.statusbarVisible.v2'
const STATUSBAR_ORDER_STORAGE_KEY = 'hermes.desktop.statusbarOrder.v1'

// Whole-bar visibility, VS Code's `workbench.statusBar.visible`. On by default.
// Hiding it unmounts the bar (its 15s status poll goes with it), so the way back
// is the `view.toggleStatusbar` keybind or the ⌘K row, never the bar itself.
// Simple mode rests the bar hidden without touching this preference.
const $statusbarVisiblePref = persistentAtom(STATUSBAR_VISIBLE_STORAGE_KEY, true, Codecs.bool)

export const $statusbarVisible = modeBound('statusbarVisible', $statusbarVisiblePref, value =>
  $statusbarVisiblePref.set(value)
)

/** The strip is on screen: the shell has one and the (mode-resolved) preference shows it. */
export const $statusbarShown = computed(
  [$statusbarStripAvailable, $statusbarVisible],
  (available, visible) => available && visible
)

export function toggleStatusbarVisible() {
  if ($statusbarStripAvailable.get()) {
    $statusbarVisible.set(!$statusbarVisible.get())
  }
}

// Items the bar hides until the user turns them on from its context menu. The
// bar's job is to answer "is the backend healthy, where am I, what's it doing" —
// route shortcuts (cron/webhooks/agents) and the terminal toggle are
// navigation, not status, so they start out of the way. The approval pill
// (the yolo zap) stays: whether dangerous commands run unasked is state the
// user should see at a glance. Most per-turn diagnostics (the running/session
// timers, cache hit rate, tokens/sec) start hidden so the bar stays quiet
// mid-turn, but the context meter ships VISIBLE: with every readout hidden the
// bar carried no chat status at all, and users could no longer find the
// context-usage readout after the redesign (HADESK-708).
export const STATUSBAR_HIDDEN_BY_DEFAULT: readonly string[] = [
  'agents',
  'cache-hit-rate',
  'cron',
  'running-timer',
  'session-timer',
  'system-resources',
  'terminal',
  'tokens-per-second',
  'webhooks'
]

// Stored as the explicit hidden set (not the visible one) so an item added to
// the bar in a later version shows up for existing users instead of silently
// staying off. An empty array is a real value — the user turned everything on —
// so this uses a sanitizing json codec rather than Codecs.stringArray, which
// drops the key when empty and would resurrect the defaults on next launch.
const sanitizeHiddenIds = (value: unknown): string[] =>
  Array.isArray(value) ? value.filter((id): id is string => typeof id === 'string' && id.length > 0) : []

/** A stored hidden set, or null when the key is absent or unreadable. */
function storedHiddenIds(key: string): string[] | null {
  const raw = readKey(key)

  if (raw === null) {
    return null
  }

  try {
    return sanitizeHiddenIds(JSON.parse(raw))
  } catch {
    return null
  }
}

function legacyHiddenSeed(): string[] {
  // Each version surfaces the id it changed the default of, keeping the rest of
  // the user's layout. v2 dropped approval-mode; v3 drops context-usage.
  const v2 = storedHiddenIds(LEGACY_HIDDEN_STORAGE_KEY)

  if (v2) {
    return v2.filter(id => id !== 'context-usage')
  }

  const v1 = storedHiddenIds(ANCIENT_HIDDEN_STORAGE_KEY)

  // An install that never toggled under v2 jumps straight from v1: strip both
  // defaults this migration surfaces (approval-mode in v2, context-usage now).
  return v1
    ? v1.filter(id => id !== 'approval-mode' && id !== 'context-usage')
    : [...STATUSBAR_HIDDEN_BY_DEFAULT]
}

export const $statusbarHiddenIds = persistentAtom<string[]>(
  STATUSBAR_HIDDEN_STORAGE_KEY,
  legacyHiddenSeed(),
  Codecs.json<string[]>(sanitizeHiddenIds)
)

export function setStatusbarItemVisible(id: string, visible: boolean) {
  const hidden = $statusbarHiddenIds.get()

  if (visible === !hidden.includes(id)) {
    return
  }

  $statusbarHiddenIds.set(visible ? hidden.filter(entry => entry !== id) : [...hidden, id])
}

/** Pure so the menu can derive its reset row's disabled state from the hidden
 *  list it already subscribes to, rather than reading the atom out of band.
 *  Set-compared: order is incidental (items are appended as they're hidden) and
 *  a duplicated id shouldn't read as a customization. */
export function isStatusbarLayoutDefault(hidden: readonly string[]) {
  const ids = new Set(hidden)

  return ids.size === STATUSBAR_HIDDEN_BY_DEFAULT.length && STATUSBAR_HIDDEN_BY_DEFAULT.every(id => ids.has(id))
}

/** Put the show/hide set back to what ships. Only touches item layout — whole-bar
 *  visibility is a separate preference, and resetting from the bar's own menu
 *  shouldn't make the bar the user is right-clicking disappear. */
export function resetStatusbarLayout() {
  $statusbarHiddenIds.set([...STATUSBAR_HIDDEN_BY_DEFAULT])
}

// The order the user dragged the redesign's bar chips into. Stored as a rank
// list, not the bar's full layout: an empty list is the shipped order, and an id
// that isn't on the bar right now (hidden, a plugin not loaded this launch) just
// keeps its rank for when it comes back. Deduped so one id can't hold two slots.
const sanitizeOrder = (value: unknown): string[] =>
  Array.isArray(value) ? [...new Set(value.filter((id): id is string => typeof id === 'string' && id.length > 0))] : []

export const $statusbarOrder = persistentAtom<string[]>(
  STATUSBAR_ORDER_STORAGE_KEY,
  [],
  Codecs.json<string[]>(sanitizeOrder)
)

/** `ids` (in shipped order) laid out by the saved `order`. An id the order has
 *  never seen — an item added in a later version, a newly installed plugin —
 *  keeps its shipped slot; the ids the order knows fill the other slots in
 *  saved order. So a new item lands where it ships instead of at an arbitrary end. */
export function orderStatusbarIds(ids: readonly string[], order: readonly string[]): string[] {
  const rank = new Map<string, number>()

  for (const id of order) {
    if (!rank.has(id)) {
      rank.set(id, rank.size)
    }
  }

  const known = ids.filter(id => rank.has(id)).sort((a, b) => rank.get(a)! - rank.get(b)!)
  let next = 0

  return ids.map(id => (rank.has(id) ? known[next++] : id))
}

/** Record a move on the bar. `candidates` is everything that can sit on the bar,
 *  in shipped order (hidden ones too); `shown` is the new order of the chips on
 *  screen. Hidden candidates keep their slots, and ids from the old order that
 *  aren't candidates now are kept at the end so an unloaded plugin's place
 *  survives. Back in the shipped order, nothing is stored. */
export function moveStatusbarItems(candidates: readonly string[], shown: readonly string[]) {
  const saved = $statusbarOrder.get()
  const current = orderStatusbarIds(candidates, saved)
  const moved = new Set(shown)
  let next = 0
  const layout = current.map(id => (moved.has(id) ? (shown[next++] ?? id) : id))

  if (layout.every((id, index) => id === candidates[index])) {
    $statusbarOrder.set([])

    return
  }

  const present = new Set(candidates)

  $statusbarOrder.set([...layout, ...saved.filter(id => !present.has(id))])
}

/** Whether the bar is in its shipped order (the reset row's disabled state). */
export function isStatusbarOrderDefault(order: readonly string[]) {
  return order.length === 0
}

/** Put the chips back in their shipped order. Separate from
 *  `resetStatusbarLayout`, which the classic bar shares and which only owns show/hide. */
export function resetStatusbarOrder() {
  $statusbarOrder.set([])
}
