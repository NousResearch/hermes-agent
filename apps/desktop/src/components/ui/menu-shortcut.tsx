import * as React from 'react'

import { Kbd } from '@/components/ui/kbd'

// Single-key mnemonics for menu rows (Claude Desktop's `A` for Archive).
//
// The key is declared on the ACTION, never derived from its label: a translated
// row keeps the same letter, so a locale change cannot silently rename the key
// or collide with a neighbour. Rows opt in, and the open menu looks them up by
// their `data-menu-shortcut` attribute, so the handler reaches rows built by any
// `items` render function — including submenus and components that render their
// own MenuItem (CopyButton).

/** A single-key mnemonic, e.g. `{ key: 'a' }` for Archive. */
export interface MenuShortcut {
  /** `KeyboardEvent.key`, matched case-insensitively — lower case for letters. */
  key: string
  /** What the chip shows; defaults to the upper-cased key. */
  label?: string
}

/** The right-aligned chip. `aria-hidden` keeps it out of the row's accessible name. */
export function MenuShortcutChip({ shortcut }: { shortcut: MenuShortcut }) {
  return (
    <Kbd aria-hidden className="ml-auto" size="sm" variant="ghost">
      {shortcut.label ?? shortcut.key.toUpperCase()}
    </Kbd>
  )
}

/** Attributes that both advertise the key and let the open menu find the row. */
export function menuShortcutAttributes(shortcut: MenuShortcut | undefined): Record<string, string> {
  if (!shortcut) {
    return {}
  }

  return {
    'aria-keyshortcuts': shortcut.label ?? shortcut.key.toUpperCase(),
    'data-menu-shortcut': shortcut.key.toLowerCase()
  }
}

// A field inside a menu owns its own typing (the searchable menus).
const TYPING_TARGET = 'input, textarea, select, [contenteditable="true"], [role="textbox"]'

/**
 * Runs a row when its key is pressed while the menu is open, instead of leaving
 * the key to Radix's typeahead (which only highlights a row, matches localized
 * labels, and still needs Enter). Attach to a menu content's `onKeyDown`.
 *
 * Ignores chords (those belong to the keybind registry), navigation keys, and
 * keeps `Escape` / arrows / Enter to Radix.
 */
export function menuShortcutKeydown(event: React.KeyboardEvent<HTMLElement>) {
  if (event.defaultPrevented || event.metaKey || event.ctrlKey || event.altKey || event.shiftKey) {
    return
  }

  // Single printable characters only; 'Escape', 'Enter', 'ArrowDown' are longer.
  if (event.key.length !== 1) {
    return
  }

  const content = event.currentTarget
  const target = event.target instanceof HTMLElement ? event.target : null

  // Only the menu the key was pressed in: an open submenu is its own menu and
  // must not run its parent's rows.
  if (!target || target.closest('[role="menu"]') !== content || target.closest(TYPING_TARGET)) {
    return
  }

  const key = event.key.toLowerCase()
  const row = Array.from(content.querySelectorAll<HTMLElement>('[data-menu-shortcut]')).find(
    element =>
      element.dataset.menuShortcut === key &&
      !element.hasAttribute('data-disabled') &&
      element.getAttribute('aria-disabled') !== 'true'
  )

  if (!row) {
    return
  }

  // preventDefault before Radix's typeahead sees the key, then run the row the
  // same way a click would: its own onSelect, haptic, and dialogs.
  event.preventDefault()
  row.click()
}
