/**
 * The composer's IME settle window.
 *
 * A CJK input method drives its candidate list with the same keys the composer
 * binds for itself: Space commits a typed URL/path as a chip, ArrowUp/ArrowDown
 * recall queue entries and sent history, digits pick a candidate.  The composer
 * has an `isComposing` guard, but the guard only covers keys Chromium stamps as
 * composition input — and that stamp is not reliable on this path:
 *
 *  - macOS IMEs (built-in 注音 included) commit the preedit and then deliver the
 *    *selection* key as an ordinary keydown with `isComposing` already false;
 *  - Chrome Remote Desktop's host injects keys with a Unicode string attached
 *    (`CGEventKeyboardSetUnicodeString`), which Chromium routes straight to the
 *    renderer as text: no compositionstart ever fires on the host side.
 *
 * In both cases the composer sees a bare Space/Arrow/digit and does its own
 * thing with it — under the candidate panel, while the user is picking a
 * character.  So the composer stops claiming those keys for a short window
 * after the last composition event and lets the platform insert them untouched.
 *
 * Keys that the user expects to act *immediately* after committing (Enter to
 * send, Tab to accept a completion, Escape to close a popover) are deliberately
 * not in the settle set: suppressing those reads as a dropped keystroke.
 */

/** Long enough to cover a candidate pick, short enough that a deliberate
 *  Space/Arrow a third of a second after committing still behaves normally. */
export const IME_SETTLE_MS = 300

const SETTLE_KEYS = new Set([
  ' ',
  'Spacebar', // legacy Chromium `key` value for Space
  'ArrowUp',
  'ArrowDown',
  'ArrowLeft',
  'ArrowRight'
])

/** Is `key` one the IME may be using to pick a character? */
export function isImeSettleKey(key: string): boolean {
  if (SETTLE_KEYS.has(key)) {
    return true
  }

  // Digit picks (1-9, 0) — the other half of "選字".
  return key.length === 1 && key >= '0' && key <= '9'
}

/** Is `now` inside the settle window that opened at `lastCompositionEventAt`?
 *
 *  A non-positive timestamp means no composition has been seen in this editor,
 *  so every key belongs to the app.  A negative delta (clock jumped backwards,
 *  or a stale stamp from another editor) is not a window either. */
export function inImeSettleWindow(
  now: number,
  lastCompositionEventAt: number,
  windowMs: number = IME_SETTLE_MS
): boolean {
  if (lastCompositionEventAt <= 0) {
    return false
  }

  const delta = now - lastCompositionEventAt

  return delta >= 0 && delta < windowMs
}
