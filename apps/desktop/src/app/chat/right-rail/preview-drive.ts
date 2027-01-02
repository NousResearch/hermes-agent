/**
 * PREVIEW DRIVE — the agent's hand on the mouse and keyboard.
 *
 * Everything here goes out through `sendInputEvent`, so the guest page receives
 * ordinary trusted input: the pointer really moves across it, `:hover` really
 * matches, focus really lands, and a menu that only exists while hovered is
 * actually open by the time the click arrives. That last part is the whole
 * point — a synthetic `el.click()` on a dropdown item fires at a node the page
 * never rendered, which is why script-driven clicking quietly misses.
 *
 * The pointer is walked to its target in steps rather than teleported, for the
 * same reason: a page learns it is hovered from a stream of moves, and one
 * move from nowhere to the target skips every element in between. Fourteen
 * steps over ~280ms is what Playwright's action cursor settles on too.
 */

import { isMacPlatform } from '@/lib/platform'

import type { PreviewInputHandle } from './preview-input'

export interface DrivePoint {
  x: number
  y: number
}

/** The pointer JUMPS. These few steps over a couple of frames exist only so the
 *  page receives a move stream at all — `:hover`, `pointerenter` and the menus
 *  that hang off them need more than a single teleport to resolve — not so the
 *  travel can be watched. A machine does not sweep a mouse across a screen. */
const GLIDE_STEPS = 3
const GLIDE_MS = 36

/** Gap between keystrokes. Fast enough not to pad the turn, slow enough that a
 *  page debouncing its input handler still sees them as separate. */
const KEY_MS = 7

/** Notches in a wheel gesture, and how long the gesture takes. Sent as a stream
 *  rather than one big delta so scroll-linked effects — sticky headers, reveal
 *  animations, infinite-scroll loaders — get the same series of events a hand
 *  would produce, and so it looks like momentum rather than a jump cut. */
const WHEEL_STEPS = 12
const WHEEL_MS = 240

/** Where the pointer was left on each page, so the next glide starts from there
 *  instead of jumping. Per page, never shared: chats drive their pages at the
 *  same time, and a scroll must stay over the spot ITS page's pointer is on. */
const pointers = new WeakMap<PreviewInputHandle, DrivePoint>()

/** A placeholder, not a position — see `pointerPlaced`. */
const ORIGIN: DrivePoint = { x: 0, y: 0 }

const pointerOn = (input: PreviewInputHandle): DrivePoint => pointers.get(input.page ?? input) ?? ORIGIN

/** Whether the pointer has ever been sent anywhere on this page. Until it has,
 *  its notional spot is the top-left corner, which is a real coordinate a
 *  caller can wheel or click at by accident — so callers that only need it to
 *  be SOMEWHERE sensible have to know the difference. */
export function pointerPlaced(input: PreviewInputHandle): boolean {
  return pointers.has(input.page ?? input)
}

const wait = (ms: number) => new Promise(resolve => setTimeout(resolve, ms))

/** Decelerating, like a hand arriving at a target rather than a linear sweep. */
const easeOut = (t: number) => 1 - Math.pow(1 - t, 3)

/** Walk the pointer to `to`, letting the page hover everything on the way. */
export async function glideTo(input: PreviewInputHandle, to: DrivePoint): Promise<void> {
  const from = pointerOn(input)

  for (let step = 1; step <= GLIDE_STEPS; step++) {
    const progress = easeOut(step / GLIDE_STEPS)

    input.send({
      type: 'mouseMove',
      x: Math.round(from.x + (to.x - from.x) * progress),
      y: Math.round(from.y + (to.y - from.y) * progress)
    })
    await wait(GLIDE_MS / GLIDE_STEPS)
  }

  pointers.set(input.page ?? input, to)
}

/** Press and release at the pointer's current spot. `clicks` of 3 selects the
 *  text under it, which is how a field gets cleared without a modifier key. */
export async function clickAt(input: PreviewInputHandle, clicks = 1): Promise<void> {
  const pointer = pointerOn(input)

  for (let click = 1; click <= clicks; click++) {
    input.send({ button: 'left', clickCount: click, type: 'mouseDown', x: pointer.x, y: pointer.y })
    input.send({ button: 'left', clickCount: click, type: 'mouseUp', x: pointer.x, y: pointer.y })
    await wait(KEY_MS)
  }
}

/** Wheel `down` pixels' worth of notches at the pointer's current spot; negative
 *  scrolls up. Electron's wheel delta is the legacy `wheelDelta` sign — positive
 *  moves the content down, i.e. scrolls UP — so it is the inverse of the number
 *  a caller asks for, and of DOM `WheelEvent.deltaY`. */
export async function wheelBy(input: PreviewInputHandle, down: number): Promise<void> {
  const pointer = pointerOn(input)
  let sent = 0

  for (let step = 1; step <= WHEEL_STEPS; step++) {
    const so_far = Math.round(down * easeOut(step / WHEEL_STEPS))
    const notch = so_far - sent

    sent = so_far

    if (notch) {
      input.send({ deltaX: 0, deltaY: -notch, type: 'mouseWheel', x: pointer.x, y: pointer.y })
    }

    await wait(WHEEL_MS / WHEEL_STEPS)
  }
}

/** Electron's names for the keys the DOM calls something else. It takes a name
 *  it does not know as text, so 'ArrowDown' used to type "Arr" into a field.
 *  Looked up in lower case: Electron ignores the case of a key's name. */
const ELECTRON_KEYS = new Map([
  ['arrowdown', 'Down'],
  ['arrowleft', 'Left'],
  ['arrowright', 'Right'],
  ['arrowup', 'Up']
])

/** Electron's named keys that also enter a character, in any case. */
const CHARACTER_KEY = /^(enter|return|space|plus|num(\d|dec|add|sub|mult|div))$/i

/** Send one key the way a keyboard does: only a key that enters a character has
 *  a `char` phase. */
export async function pressKey(input: PreviewInputHandle, key: string): Promise<void> {
  if ([...key].length > 1 && !CHARACTER_KEY.test(key)) {
    await pressControlKey(input, ELECTRON_KEYS.get(key.toLowerCase()) ?? key)

    return
  }

  input.send({ keyCode: key, type: 'keyDown' })
  input.send({ keyCode: key, type: 'char' })
  input.send({ keyCode: key, type: 'keyUp' })
  await wait(KEY_MS)
}

/** Select-all inside whatever has focus, which for a focused field is that
 *  field's own text and nothing else. This replaced a triple-click: a triple
 *  click is a POINTER gesture, so it selects whatever paragraph sits under the
 *  cursor whenever the target turns out not to be a field, and the agent was
 *  leaving pages with their body text highlighted. There is no `char` phase —
 *  a chord is not text entry, and sending one types a literal 'a'.
 *
 *  The chord is the OS's select-all: Cmd+A on macOS, Ctrl+A everywhere else.
 *  Sending both modifiers at once is not a chord any platform acts on, so the
 *  select silently did nothing and typing APPENDED to the field's existing
 *  value — visible corruption (e.g. a 9.99 price became 19999.99). */
export async function selectAll(input: PreviewInputHandle): Promise<void> {
  const chord = isMacPlatform() ? ['meta'] : ['control']

  input.send({ keyCode: 'a', modifiers: chord, type: 'keyDown' })
  input.send({ keyCode: 'a', modifiers: chord, type: 'keyUp' })
  await wait(KEY_MS)
}

/** Press a control key (End, Backspace, …) with NO `char` phase. A `char`
 *  phase would type the key's literal meaning for editable content, which a
 *  deletion or caret move must never do. */
export async function pressControlKey(input: PreviewInputHandle, key: string): Promise<void> {
  input.send({ keyCode: key, type: 'keyDown' })
  input.send({ keyCode: key, type: 'keyUp' })
  await wait(KEY_MS)
}

/** Delete whatever is currently selected. One trusted key, not one per
 *  character: after select-all this is how a field or cell is emptied. */
export async function deleteSelection(input: PreviewInputHandle): Promise<void> {
  await pressControlKey(input, 'Delete')
}

/** Platform undo chord: Cmd+Z on macOS, Ctrl+Z elsewhere. No `char` phase. */
export async function undoChord(input: PreviewInputHandle): Promise<void> {
  const chord = isMacPlatform() ? ['meta'] : ['control']

  input.send({ keyCode: 'z', modifiers: chord, type: 'keyDown' })
  input.send({ keyCode: 'z', modifiers: chord, type: 'keyUp' })
  await wait(KEY_MS)
}

/** Empty the focused field deterministically: park the caret at the tail, then
 *  Backspace `count` characters. Independent of any active selection, so it
 *  still works when a re-render has just thrown a whole-field selection away —
 *  End collapses any selection to the caret, and each Backspace is a real,
 *  trusted key the page (React included) applies to the DOM as it stands.
 *  `count` is the field's value length in UTF-16 code units.
 *
 *  Last resort only: the fast path is select-all + Delete. */
export async function clearCharsBack(input: PreviewInputHandle, count: number): Promise<void> {
  await pressControlKey(input, 'End')

  for (let i = 0; i < count; i++) {
    await pressControlKey(input, 'Backspace')
  }
}

/** Break the line in a field that has lines, without the key press that sends a
 *  message in a chat box.
 *
 *  A text box takes the character alone, so the page sees a line break go in
 *  and no Enter key go down. A rich editor builds its own document from key
 *  presses, so it gets Shift+Enter, the one every chat editor keeps for a new
 *  line. The character carries Shift either way, for pages that still listen to
 *  `keypress`. */
async function breakLine(input: PreviewInputHandle, field: 'rich' | 'text'): Promise<void> {
  const modifiers = ['shift']

  if (field === 'rich') {
    input.send({ keyCode: 'Enter', modifiers, type: 'keyDown' })
  }

  input.send({ keyCode: field === 'rich' ? 'Enter' : '\r', modifiers, type: 'char' })

  if (field === 'rich') {
    input.send({ keyCode: 'Enter', modifiers, type: 'keyUp' })
  }

  await wait(KEY_MS)
}

/** Type `text` a character at a time into whatever currently has focus. `field`
 *  says what holds the text when it can hold more than one line.
 *
 *  Checks `signal` between characters. A timeout or interrupt aborts the
 *  signal while this loop is still queued; without the check those keystrokes
 *  keep landing after the tool has already given up. The character in flight
 *  has already been sent — the rest are not. Returns how many characters
 *  were actually sent before an abort. */
export async function typeText(
  input: PreviewInputHandle,
  text: string,
  signal?: AbortSignal,
  field?: 'rich' | 'text'
): Promise<number> {
  let typed = 0

  for (const character of text) {
    if (signal?.aborted) {
      return typed
    }

    await (field && character === '\n' ? breakLine(input, field) : pressKey(input, character))
    typed += 1

    if (signal?.aborted) {
      return typed
    }
  }

  return typed
}
