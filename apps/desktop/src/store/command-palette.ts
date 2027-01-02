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

// Closing hands the keyboard back to the composer — a hotkey-opened overlay
// owes typing focus to whatever the user was writing, not to its trigger.
// Skipped when the palette action itself moved focus (navigating to a route,
// opening a dialog): those surfaces claim focus after this runs.
function setOpen(open: boolean, release = true): void {
  if (open) {
    openForTyping(() => $commandPaletteOpen.set(true))

    return
  }

  const wasOpen = $commandPaletteOpen.get()

  $commandPaletteOpen.set(false)
  $commandPalettePage.set(null)
  $commandPaletteSeed.set(null)

  if (wasOpen && release) {
    releaseTypingFocus()
  }
}

export function closeCommandPalette(): void {
  setOpen(false)
}

/** Close for an action that runs once the palette is gone and may take focus itself (find bar, model
 *  menu). Its caller releases typing focus after the action, which then only fills a gap. */
export function closeCommandPaletteForAction(): void {
  setOpen(false, false)
}

export function setCommandPaletteOpen(open: boolean): void {
  setOpen(open)
}

export function toggleCommandPalette(): void {
  setOpen(!$commandPaletteOpen.get())
}
