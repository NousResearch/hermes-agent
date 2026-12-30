/**
 * Imperative theme switching, for callers with no component to hang a hook on.
 *
 * `useTheme().setTheme` is the React door and covers every in-app surface, but
 * not every switch happens during a render: a plugin may want to repaint when a
 * connection comes up or a background event fires. Those callers write a name to
 * `$pendingThemePick`; the ThemeProvider drains it through `setTheme`, so an
 * imperative switch normalizes, persists per profile, and drops any preview
 * exactly like a manual pick — one policy, one owner. A skin the GATEWAY switched
 * to is not a pick and has its own door (`$pendingSkinApply`, backend-sync).
 */

import { atom } from 'nanostores'

import type { ThemeMode } from './context'
import { resolveTheme } from './user-themes'

/** One-shot theme pick the ThemeProvider drains through `setTheme` (it clears this). */
export const $pendingThemePick = atom<null | string>(null)

/**
 * Ask for a theme switch from outside React. Returns whether the name resolved.
 *
 * An unknown name is refused rather than coerced. `setTheme` falls back to the
 * default skin for anything it can't resolve, which is right for a person
 * picking from a list but wrong for code reacting to an event: a gateway naming
 * a theme the user never installed would silently reset their appearance
 * instead of leaving it alone. The boolean doubles as the availability check,
 * so a caller needs no separate lookup to know it got what it asked for.
 */
export function requestTheme(name: string): boolean {
  if (!resolveTheme(name)) {
    return false
  }

  $pendingThemePick.set(name)

  return true
}

/** One-shot light/dark/system switch the ThemeProvider drains through `setMode` (it clears this). */
export const $pendingModeApply = atom<null | ThemeMode>(null)

/** Ask for a mode switch from outside React; persisted per profile like a manual pick. */
export function requestMode(mode: ThemeMode): void {
  $pendingModeApply.set(mode)
}
