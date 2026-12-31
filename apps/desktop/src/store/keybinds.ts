import { atom, computed } from 'nanostores'

import { $registryVersion } from '@/contrib/registry'
import {
  declareKeybindAvailability,
  defaultBindings,
  keybindAction,
  keybindActionAvailable,
  keybindActionCatalog,
  type KeybindBindings
} from '@/lib/keybinds/actions'
import { followBrowserWindowKind } from '@/lib/keybinds/app-window'
import { canonicalizeCombo } from '@/lib/keybinds/combo'
import {
  composerComboAllowed,
  composerOwnedWinner,
  dispatchableActions,
  fixedComposerClashes,
  isComposerOwned
} from '@/lib/keybinds/composer-owned'
import { persistStore } from '@/lib/persist-store'
import { arraysEqual, persistString, storedString, type WriteOptions } from '@/lib/storage'

import { $portalPreferred, $portalShell } from './shell-variant'
import { $profileRailAvailable } from './statusbar-strip'

const STORAGE_KEY = 'hermes.desktop.keybinds'

// The user's raw stored overrides. Kept verbatim so an action CONTRIBUTED
// after module init (plugins register late) still resolves its saved rebind —
// `bindingsFor` consults this before falling back to shipped defaults.
function readStoredOverrides(): Record<string, string[]> {
  const raw = storedString(STORAGE_KEY)

  if (!raw) {
    return {}
  }

  try {
    const parsed = JSON.parse(raw) as Record<string, unknown>
    const out: Record<string, string[]> = {}

    for (const [id, value] of Object.entries(parsed)) {
      if (Array.isArray(value)) {
        out[id] = value.filter((combo): combo is string => typeof combo === 'string')
      }
    }

    return out
  } catch {
    // Corrupt storage falls back to defaults.
    return {}
  }
}

const storedOverrides = readStoredOverrides()

// Actions the user set themselves. A display-mode change moves shipped
// defaults (Ctrl+W in an app window, Alt+W in a tab) and must never move
// these, even when the user's combo equals the other mode's default. Every
// stored entry is one: older builds stored exactly the rebinds.
const explicitIds = new Set(Object.keys(storedOverrides))

// Defaults overlaid with the user's stored overrides. Unknown / stale action
// ids are dropped; actions added in a later release pick up their shipped
// default; late-registered contributed actions resolve via `bindingsFor`.
function loadBindings(): KeybindBindings {
  const base = defaultBindings()

  for (const id of Object.keys(base)) {
    // Empty combos are a cleared binding, not a missing one. Object.hasOwn
    // keeps a stored [] (sidebar unbound) from falling back to the shipped default.
    if (Object.hasOwn(storedOverrides, id)) {
      base[id] = storedOverrides[id]
    }
  }

  return base
}

// Persist the user's own bindings and nothing that still follows a shipped
// default, so changing a default never gets shadowed by a stored snapshot. A
// user binding is kept even while it equals the current default: it is the
// other window kind's default too, and storing a diff would drop it.
function persistBindings(bindings: KeybindBindings, options: WriteOptions): void {
  const defaults = defaultBindings()
  const diff: KeybindBindings = {}

  for (const action of keybindActionCatalog()) {
    // A plugin action registered after boot has no entry until this window
    // changes it. It keeps what is stored now (below), which another window
    // may have saved or cleared since this one started.
    const current = bindings[action.id]

    if (!current) {
      continue
    }

    if (explicitIds.has(action.id) || !arraysEqual(current, defaults[action.id] ?? [])) {
      diff[action.id] = current
    }
  }

  // Actions contributed after boot (plugins register late) are missing
  // from the registry when the boot-time subscribe fires. Carry their
  // stored overrides forward so the persist does not wipe them. Re-read
  // storage rather than the module-init snapshot: an override written after
  // boot (plugin registered → rebound → unloaded) is otherwise invisible here
  // and the next persist of any other action drops it.
  for (const [id, combos] of Object.entries(readStoredOverrides())) {
    if (!(id in defaults) || !(id in bindings)) {
      diff[id] = combos
    }
  }

  persistString(STORAGE_KEY, JSON.stringify(diff), options)
}

export const $bindings = atom<KeybindBindings>(loadBindings())

persistStore($bindings, persistBindings, defaultBindings())

// A default move that would land on a chord the user gave another action is
// skipped, so the user's binding is not silently shadowed; the action keeps
// its combo as a saved one, or a reload would bring the collision back.
function keepOffUserChords(id: string, combos: string[]): boolean {
  if (explicitIds.has(id)) {
    return true
  }

  const bindings = $bindings.get()
  const taken = combos.some(combo =>
    dispatchableActions(conflictsFor(id, combo, bindings), false).some(other => explicitIds.has(other))
  )

  if (taken) {
    explicitIds.add(id)
  }

  return taken
}

// "Open in Chrome" turns an app window into a tab without a reload.
followBrowserWindowKind($bindings, defaultBindings, keepOffUserChords)

// Window-dependent actions, declared beside the bindings every keybind surface (panel, dispatcher,
// hints) already reads, so none of them depends on which store happened to load first.
declareKeybindAvailability('view.toggleProfileRail', $profileRailAvailable)
// Back/Forward live in the redesign's band; the classic shell has no history controls.
declareKeybindAvailability('nav.back', $portalPreferred)
declareKeybindAvailability('nav.forward', $portalPreferred)
// "New agent" is the redesign's Agents-page button; classic has no such action, so ⌘N stays New chat.
declareKeybindAvailability('agents.new', $portalPreferred)
// The redesigned shell has no Command Center overlay; its chord would open nothing.
declareKeybindAvailability('nav.commandCenter', computed([$portalShell], portal => !portal))

/** Live combos for an action: explicit binding → stored override → default. */
export function bindingsFor(id: string, bindings: KeybindBindings = $bindings.get()): string[] {
  return bindings[id] ?? storedOverrides[id] ?? [...(keybindAction(id)?.defaults ?? [])]
}

/** Whether the user put `actionId` on `combo`. A default the action ships with never counts, also when a
 *  saved binding still lists it or a window change kept it there (`keepOffUserChords`): among defaults the
 *  shipped order holds, which layered actions (New agent over New chat) rely on. */
export function isUserChord(actionId: string, combo: string): boolean {
  const action = keybindAction(actionId)
  const key = canonicalizeCombo(combo)

  return (
    explicitIds.has(actionId) &&
    !(action?.everyDefault ?? action?.defaults ?? []).some(shipped => canonicalizeCombo(shipped) === key)
  )
}

// Reverse lookup combo → action ids for dispatch. The first action runs; a
// `passthrough` action that declines hands the chord to the next one. Actions
// the user put on the chord come first, or a default added in a later release
// would take a key the user already gave away; each half keeps KEYBIND_ACTIONS
// order. Keys go through `canonicalizeCombo` so a `ctrl+…` binding resolves
// everywhere. Recomputes on registry mutations so contributed actions dispatch
// live; `explicitIds` is no store, but it only changes with `$bindings`.
export const $comboIndex = computed([$bindings, $registryVersion], bindings => {
  const index = new Map<string, string[]>()

  for (const userSet of [true, false]) {
    for (const action of keybindActionCatalog()) {
      for (const combo of bindingsFor(action.id, bindings)) {
        if (isUserChord(action.id, combo) === userSet) {
          const key = canonicalizeCombo(combo)
          index.set(key, [...(index.get(key) ?? []), action.id])
        }
      }
    }
  }

  return index
})

/** The first combo that still reaches `actionId`, for a hint beside its button. A combo the user gave
 *  another action goes to that one, unless it is layered (`passthrough`). */
export function reachableCombo(actionId: string): string | undefined {
  return bindingsFor(actionId).find(combo => {
    const key = canonicalizeCombo(combo)
    const ids = $comboIndex.get().get(key) ?? []

    if (isComposerOwned(actionId)) {
      return composerOwnedWinner(key, ids) === actionId
    }

    return !dispatchableActions(ids.slice(0, Math.max(0, ids.indexOf(actionId))), false)
      .some(id => isUserChord(id, combo) && keybindActionAvailable(id) && !keybindAction(id)?.passthrough)
  })
}

export function setBinding(actionId: string, combos: string[]): void {
  const action = keybindAction(actionId)

  if (!action || (action.ownedBy && !combos.every(composerComboAllowed))) {
    return
  }

  // Picking the current default again is a reset, not a pin.
  if (arraysEqual(combos, [...action.defaults])) {
    explicitIds.delete(actionId)
  } else {
    explicitIds.add(actionId)
  }

  $bindings.set({ ...$bindings.get(), [actionId]: [...combos] })
}

/** Drop every combo. Empty is persisted, so a shipped default stays unbound. */
export function clearBinding(actionId: string): void {
  setBinding(actionId, [])
}

export function resetBinding(actionId: string): void {
  const action = keybindAction(actionId)

  if (!action) {
    return
  }

  explicitIds.delete(actionId)
  $bindings.set({ ...$bindings.get(), [actionId]: [...action.defaults] })
}

export function resetAllBindings(): void {
  explicitIds.clear()
  $bindings.set(defaultBindings())
}

// Other actions that already use `combo` (excluding `actionId` itself). A
// `passthrough` action layered over a later one shares the chord by design,
// so that pair is not reported from either side. Combos compare the way
// dispatch keys them, so `mod+tab` meets an app window's `ctrl+tab`.
export function conflictsFor(actionId: string, combo: string, bindings = $bindings.get()): string[] {
  const key = canonicalizeCombo(combo)
  // The order `$comboIndex` runs them in, on this chord.
  const actions = keybindActionCatalog().sort(
    (a, b) => Number(isUserChord(b.id, combo)) - Number(isUserChord(a.id, combo))
  )
  const self = actions.findIndex(action => action.id === actionId)
  // Two shipped defaults spelled differently (`ctrl+1` vs `mod+1`) overlap by
  // design off macOS; the alias only conflicts once a user binding (or a combo
  // being proposed for this action) is involved.
  const proposed = explicitIds.has(actionId) || !bindingsFor(actionId, bindings).includes(combo)

  const clashes = actions
    .filter((action, index) => {
      const userSide = proposed || explicitIds.has(action.id)

      const clashes = bindingsFor(action.id, bindings).some(
        other => other === combo || (userSide && canonicalizeCombo(other) === key)
      )

      if (index === self || !clashes) {
        return false
      }

      const earlier = index < self ? action : actions[self]

      return !earlier?.passthrough
    })
    .map(action => action.id)

  return [...clashes, ...fixedComposerClashes(actionId, combo)]
}

// ── Capture ─────────────────────────────────────────────────────────────────
// `$capture` is the action currently listening for its next keypress (a panel
// row armed for rebinding). Session-only — never persisted.

export const $capture = atom<string | null>(null)

/** The last key pressed while capturing was refused; capture stays open. */
export const $captureRefused = atom(false)

export function beginCapture(actionId: string): void {
  $captureRefused.set(false)
  $capture.set(actionId)
}

export function endCapture(): void {
  $capture.set(null)
}

export type CaptureStep = { type: 'cancel' } | { type: 'set'; combos: string[] } | { type: 'wait' }

// Capture-mode keydown. Bare Backspace/Delete record an empty combo so a shipped
// chord (sidebar mod+b) can be unbound. Escape cancels. A modifier-only press
// (`combo == null`) keeps waiting for a real key.
export function captureStep(key: string, combo: string | null): CaptureStep {
  if (key === 'Escape') {
    return { type: 'cancel' }
  }

  if ((key === 'Backspace' || key === 'Delete') && !combo?.endsWith(`+${key.toLowerCase()}`)) {
    return { type: 'set', combos: [] }
  }

  if (!combo) {
    return { type: 'wait' }
  }

  if (isComposerOwned($capture.get() ?? '') && !composerComboAllowed(combo)) {
    $captureRefused.set(true)

    return { type: 'wait' }
  }

  return { type: 'set', combos: [combo] }
}
