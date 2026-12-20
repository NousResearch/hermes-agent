/**
 * The phone keyboard for a bot screen.
 *
 * A canvas never raises a touch device's on-screen keyboard, so the pane keeps a hidden textarea that its
 * Keyboard button focuses inside the tap itself (mobile browsers open the keyboard only for a focus made by
 * that gesture). Android keyboards report no usable key codes for text (keydown says "Unidentified",
 * keyCode 229) and edit through composition and autocorrect, so every `input` event is diffed against the
 * previous value and replayed as key presses: backspaces back to the first changed character, then the new
 * text. noVNC's own UI does the same (app/ui.js `keyInput`). The textarea keeps a run of filler so Backspace
 * always has something to delete, and is refilled when it runs out or grows long.
 *
 * Keys that never change the text (Enter, Tab, Escape, arrows, ...) come from `keydown` instead.
 *
 * An uppercase letter is typed with Shift held. Xvnc adds a missing Shift by itself, but X0tigervnc (the
 * mirror of an existing display) looks the keysym up in the current modifier state and otherwise binds it
 * to a spare key as a lowercase/uppercase pair, so a bare "A" would arrive as "a". Symbols on a shifted
 * level ("@", "!") need nothing: both servers find or bind them as they are.
 */

/** X keysyms used here (X11 keysymdef.h). */
export const XK = {
  Shift_L: 0xffe1,
  BackSpace: 0xff08,
  Tab: 0xff09,
  Return: 0xff0d,
  Escape: 0xff1b,
  Home: 0xff50,
  Left: 0xff51,
  Up: 0xff52,
  Right: 0xff53,
  Down: 0xff54,
  PageUp: 0xff55,
  PageDown: 0xff56,
  End: 0xff57,
  Delete: 0xffff
} as const

/** Send a key to the remote screen; `code` is the DOM `KeyboardEvent.code`, when known. Without `down` the
 *  key is pressed and released; with it, only pressed (true) or released (false), as noVNC's sendKey. */
export type SendKey = (keysym: number, code: null | string, down?: boolean) => void

/** What the textarea holds after a refill (noVNC's defaultKeyboardinputLen). */
export const KEYBOARD_FILLER = '_'.repeat(100)

const KEYDOWN_KEYSYMS: Record<string, number> = {
  Enter: XK.Return,
  Tab: XK.Tab,
  Escape: XK.Escape,
  ArrowLeft: XK.Left,
  ArrowUp: XK.Up,
  ArrowRight: XK.Right,
  ArrowDown: XK.Down,
  Home: XK.Home,
  End: XK.End,
  PageUp: XK.PageUp,
  PageDown: XK.PageDown,
  Delete: XK.Delete
}

function isHighSurrogate(unit: number): boolean {
  return unit >= 0xd800 && unit <= 0xdbff
}

/** The keys an edit from `before` to `after` typed: delete back to the first character that differs, then
 *  type the rest. Counted in characters (code points), never in halves of a surrogate pair. */
export function keyboardEdit(before: string, after: string): { backspaces: number; text: string } {
  const max = Math.min(before.length, after.length)
  let same = 0

  while (same < max && before[same] === after[same]) {
    same += 1
  }

  if (same > 0 && same < max && isHighSurrogate(before.charCodeAt(same - 1))) {
    same -= 1
  }

  return { backspaces: [...before.slice(same)].length, text: after.slice(same) }
}

/** The X keysym that types one character: Latin-1 is its own keysym, anything else its Unicode keysym
 *  (0x01000000 + code point), which the TigerVNC servers bind to a spare keycode on demand. */
export function charKeysym(ch: string): null | number {
  if (ch === '\n' || ch === '\r') {
    return XK.Return
  }

  if (ch === '\t') {
    return XK.Tab
  }

  const cp = ch.codePointAt(0)

  if (cp === undefined || cp < 0x20 || (cp >= 0x7f && cp < 0xa0)) {
    return null
  }

  return cp <= 0xff ? cp : 0x01000000 + cp
}

/** Whether a character is the uppercase half of a case pair, which is typed with Shift held. */
export function needsShift(ch: string): boolean {
  return ch !== ch.toLowerCase()
}

/** Wire the hidden textarea to `send`. Returns the unbind. */
export function bindPhoneKeyboard(input: HTMLTextAreaElement, send: SendKey): () => void {
  let last = KEYBOARD_FILLER

  const refill = () => {
    input.value = KEYBOARD_FILLER
    last = KEYBOARD_FILLER
    input.setSelectionRange(KEYBOARD_FILLER.length, KEYBOARD_FILLER.length)
  }

  const onKeyDown = (event: KeyboardEvent) => {
    const keysym = event.isComposing ? undefined : KEYDOWN_KEYSYMS[event.key]

    if (keysym === undefined) {
      return
    }

    event.preventDefault()
    send(keysym, event.code || null)
  }

  const onInput = () => {
    const value = input.value
    const { backspaces, text } = keyboardEdit(last, value)

    for (let i = 0; i < backspaces; i += 1) {
      send(XK.BackSpace, 'Backspace')
    }

    for (const ch of text) {
      const keysym = charKeysym(ch)

      if (keysym === null) {
        continue
      }

      if (needsShift(ch)) {
        send(XK.Shift_L, 'ShiftLeft', true)
        send(keysym, null)
        send(XK.Shift_L, 'ShiftLeft', false)
      } else {
        send(keysym, null)
      }
    }

    if (value.length > 2 * KEYBOARD_FILLER.length) {
      refill()
    } else if (value.length === 0) {
      // Backspace needs text to act on; Android only notices a refill after a blur (noVNC app/ui.js).
      refill()
      input.blur()
      setTimeout(() => input.focus({ preventScroll: true }), 0)
    } else {
      last = value
    }
  }

  refill()
  input.addEventListener('focus', refill)
  input.addEventListener('keydown', onKeyDown)
  input.addEventListener('input', onInput)

  return () => {
    input.removeEventListener('focus', refill)
    input.removeEventListener('keydown', onKeyDown)
    input.removeEventListener('input', onInput)
  }
}
