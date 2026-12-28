import { atom } from 'nanostores'

import { releaseTypingFocus } from '@/components/ui/keyboard-first'
import { openForTyping } from '@/lib/open-for-typing'

/** Whether the global command palette (Cmd/Ctrl+K) is currently open. */
export const $commandPaletteOpen = atom(false)

/** Optional nested page to open when the palette next opens (e.g. `pets`). */
export const $commandPalettePage = atom<string | null>(null)

/** Optional search text to prefill when the palette next opens (type-to-search
 *  from a surface: the keystroke that opened the palette must not be lost). */
export const $commandPaletteSeed = atom<string | null>(null)

interface SettingsSearchAgent {
  connectionId?: string
  profile: string
}

/** The agent page a settings search was opened from: its hits open there, not on the global page. */
export const $settingsSearchAgent = atom<null | SettingsSearchAgent>(null)

export function openCommandPalette(): void {
  setOpen(true)
}

/** Open the palette directly on a nested page (`theme`, `pets`, …). */
export function openCommandPalettePage(page: string, seed?: string): void {
  $commandPalettePage.set(page)

  if (seed) {
    $commandPaletteSeed.set(seed)
  }

  setOpen(true)
}

/** Settings search, from an agent's own page or (undefined) a global one. */
export function openSettingsSearch(agent: SettingsSearchAgent | undefined): void {
  $settingsSearchAgent.set(agent ?? null)
  openCommandPalettePage('settings')
}

// Closing hands the keyboard back to the composer — a hotkey-opened overlay
// owes typing focus to whatever the user was writing, not to its trigger.
// Skipped when the palette action itself moved focus (navigating to a route,
// opening a dialog): those surfaces claim focus after this runs.
function setOpen(open: boolean): void {
  if (open) {
    openForTyping(() => $commandPaletteOpen.set(true))

    return
  }

  const wasOpen = $commandPaletteOpen.get()

  $commandPaletteOpen.set(false)
  $commandPalettePage.set(null)
  $commandPaletteSeed.set(null)
  $settingsSearchAgent.set(null)

  if (wasOpen) {
    releaseTypingFocus()
  }
}

export function closeCommandPalette(): void {
  setOpen(false)
}

export function setCommandPaletteOpen(open: boolean): void {
  setOpen(open)
}

export function toggleCommandPalette(): void {
  setOpen(!$commandPaletteOpen.get())
}
