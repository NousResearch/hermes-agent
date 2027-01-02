/** The parts of a DOM keydown or Electron `before-input-event` input the rule reads. */
export interface LetterKeyInput {
  code?: string
  isComposing?: boolean
  key?: string
}

/**
 * Whether the pressed key is `letter`, with the same layout rule as Desktop's
 * `comboFromEvent` (apps/desktop/src/lib/keybinds/combo.ts): a Latin letter in
 * `key` is the user's layout and wins (Dvorak / AZERTY follow the typed
 * character); a letter of another script, such as Russian `ц`, falls back to
 * the physical `code`. IME composition keystrokes are never chords.
 */
export function isLetterKey({ code, isComposing, key = '' }: LetterKeyInput, letter: string): boolean {
  if (/^[a-z]$/i.test(key)) {
    return key.toLowerCase() === letter
  }

  return !isComposing && /^\p{L}$/u.test(key) && code === `Key${letter.toUpperCase()}`
}
