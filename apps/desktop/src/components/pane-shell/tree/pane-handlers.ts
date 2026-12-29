import { atom } from 'nanostores'

// Pane visibility owners register their Close and Open handlers here for the tree store to invoke.
const paneClosers: Record<string, () => void> = {}
const paneOpeners: Record<string, () => void> = {}

/** Pane ids whose Close an app store owns. True for the main workspace, whose
 *  pane can't leave the tree but whose TAB can still be emptied — the close
 *  GESTURE (⌘-click / middle-click) keys off this rather than `uncloseable`.
 *  An atom, not a lookup: a closer registered by a wiring EFFECT lands after
 *  the strip's first paint, and a plain read would leave that tab gestureless
 *  until something else happened to re-render it. */
export const $panesWithCloser = atom<ReadonlySet<string>>(new Set())

/** Route a pane's Close through the app store that owns its visibility.
 *  Passing no closer unregisters (a wiring effect's cleanup). */
export function registerPaneCloser(paneId: string, close?: () => void) {
  if (close) {
    paneClosers[paneId] = close
  } else {
    delete paneClosers[paneId]
  }

  $panesWithCloser.set(new Set(Object.keys(paneClosers)))
}

/**
 * Route a pane's "show it" intent through the app store that owns its
 * visibility — the mirror of `registerPaneCloser`, so a preset can reveal a
 * toggle-gated pane (e.g. the terminal, whose visibility ⌃`/`$terminalTakeover`
 * owns) while the toggle stays truthful. Applying a preset opens every pane it
 * places, except the ones it places resting.
 */
export function registerPaneOpener(paneId: string, open: () => void) {
  paneOpeners[paneId] = open
}

const paneIntents: Record<string, () => boolean> = {}

/** The owning store's own open/closed answer for a pane, apart from any
 *  environmental gate folded into its tree visibility (files hides while no
 *  workspace exists, yet ⌘J still reads open). Saving a layout rests a pane by
 *  this answer, so an apply never closes a side the user left open. */
export function registerPaneIntent(paneId: string, read: () => boolean) {
  paneIntents[paneId] = read
}

export const paneIntent = (paneId: string): (() => boolean) | undefined => paneIntents[paneId]

export const paneCloser = (paneId: string): (() => void) | undefined => paneClosers[paneId]

export const paneOpener = (paneId: string): (() => void) | undefined => paneOpeners[paneId]

type TabCloseHook = (paneId: string, close: () => void) => void

let tabCloseHook: TabCloseHook | undefined

/** ⌘⇧T's history (`store/closed-tabs.ts`) wraps every tab Close: it reads the
 *  pane BEFORE the close (a closer may unregister it, losing what it was) and
 *  records it AFTER, only if the close really took the pane off screen. */
export function onTabPaneClose(hook: TabCloseHook) {
  tabCloseHook = hook
}

export const runTabPaneClose = (paneId: string, close: () => void): void =>
  tabCloseHook ? tabCloseHook(paneId, close) : close()
